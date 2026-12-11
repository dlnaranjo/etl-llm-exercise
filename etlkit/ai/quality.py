"""Calidad de datos: detección determinista + explicación con IA.

El patrón ingenioso (y la buena práctica) es la separación de responsabilidades:

1. ``detect_anomalies`` encuentra problemas con reglas deterministas y baratas
   (nulos, duplicados, negativos, outliers por IQR, integridad referencial...).
   Esto es exacto y reproducible; no se delega a la IA.
2. ``explain_anomalies`` le pasa esos hallazgos al LLM para que los explique,
   los priorice por impacto y sugiera acciones, en lenguaje natural.

Así el LLM aporta donde es bueno (lenguaje, priorización) y no donde se equivoca
(aritmética). Además, ``detect_drift`` compara el esquema contra la última corrida
buena del registro, y el LLM explica el cambio.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import pandas as pd

from ..context import RunContext
from .prompts import ANOMALY_SYSTEM, ANOMALY_USER, DRIFT_SYSTEM, DRIFT_USER


@dataclass
class Finding:
    code: str
    column: Optional[str]
    severity: str          # "alta" | "media" | "baja"
    detail: str
    examples: List[str] = field(default_factory=list)

    def as_line(self) -> str:
        ex = f" (ej: {', '.join(self.examples)})" if self.examples else ""
        return f"[{self.severity}] {self.code}/{self.column or '-'}: {self.detail}{ex}"


def _examples(values: Iterable, limit: int = 3) -> List[str]:
    out: List[str] = []
    for v in values:
        out.append(str(v)[:40])
        if len(out) >= limit:
            break
    return out


def detect_anomalies(
    df: pd.DataFrame,
    *,
    keys: Optional[List[str]] = None,
    amount_cols: Optional[List[str]] = None,
    ref_sets: Optional[Dict[str, Iterable]] = None,
    max_examples: int = 3,
) -> List[Finding]:
    """Reglas deterministas de calidad. Devuelve hallazgos ordenables."""
    findings: List[Finding] = []
    n = len(df)
    if n == 0:
        return [Finding("dataset_vacio", None, "alta", "el dataset no tiene filas")]

    # Valores faltantes por columna.
    for col in df.columns:
        nulls = int(df[col].isna().sum())
        if nulls:
            ratio = nulls / n
            sev = "alta" if ratio > 0.20 else "media" if ratio > 0.05 else "baja"
            findings.append(
                Finding("valores_faltantes", str(col), sev, f"{nulls} nulos ({100*ratio:.0f}%)")
            )

    # Filas completamente duplicadas.
    dups = int(df.duplicated().sum())
    if dups:
        findings.append(Finding("filas_duplicadas", None, "media", f"{dups} filas duplicadas"))

    # Claves repetidas.
    if keys and all(k in df.columns for k in keys):
        dupe_keys = int(df.duplicated(subset=keys).sum())
        if dupe_keys:
            sample = df[df.duplicated(subset=keys, keep=False)][keys].astype(str)
            ex = _examples((" | ".join(r) for r in sample.values.tolist()), max_examples)
            findings.append(
                Finding("clave_duplicada", ",".join(keys), "alta",
                        f"{dupe_keys} claves repetidas", ex)
            )

    # Montos: negativos y outliers (IQR).
    for col in amount_cols or []:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            neg = df[df[col] < 0]
            if len(neg):
                findings.append(
                    Finding("valor_negativo", col, "alta", f"{len(neg)} valores negativos",
                            _examples(neg[col].tolist(), max_examples))
                )
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                hi = q3 + 3 * iqr
                outliers = df[df[col] > hi]
                if len(outliers):
                    findings.append(
                        Finding("outlier", col, "media",
                                f"{len(outliers)} valores por encima de {hi:.0f} (regla IQR)",
                                _examples(outliers[col].tolist(), max_examples))
                    )

    # Integridad referencial contra un catálogo conocido.
    for col, allowed in (ref_sets or {}).items():
        if col in df.columns:
            allowed_set = set(allowed)
            bad = df[df[col].notna() & ~df[col].isin(allowed_set)]
            if len(bad):
                findings.append(
                    Finding("integridad_referencial", col, "alta",
                            f"{len(bad)} valores fuera del catálogo",
                            _examples(pd.unique(bad[col]), max_examples))
                )

    # Columnas constantes (señal de columna muerta).
    for col in df.columns:
        if n > 1 and int(df[col].nunique(dropna=True)) <= 1:
            findings.append(Finding("columna_constante", str(col), "baja",
                                    "un solo valor en toda la columna"))

    sev_rank = {"alta": 0, "media": 1, "baja": 2}
    findings.sort(key=lambda f: sev_rank.get(f.severity, 9))
    return findings


def explain_anomalies(name: str, findings: List[Finding], ctx: RunContext) -> str:
    if not findings:
        return "Sin anomalías detectadas por las reglas deterministas."
    facts = "\n".join(f.as_line() for f in findings)
    return ctx.llm.complete(
        "TASK: anomalies\n" + ANOMALY_SYSTEM,
        ANOMALY_USER.format(name=name, findings=facts),
    )


def quality_report(name: str, df: pd.DataFrame, ctx: RunContext, **detect_kwargs) -> dict:
    findings = detect_anomalies(df, **detect_kwargs)
    explanation = explain_anomalies(name, findings, ctx)
    report = {"findings": findings, "explanation": explanation}
    ctx.add_artifact(f"quality::{name}", report)
    return report


# --------------------------------------------------------------------------- #
# Drift de esquema (usa el registro de corridas)                              #
# --------------------------------------------------------------------------- #
def detect_drift(prev_schema: Dict[str, str], cur_schema: Dict[str, str]) -> List[str]:
    drift: List[str] = []
    prev, cur = set(prev_schema), set(cur_schema)
    for col in sorted(cur - prev):
        drift.append(f"- nueva columna: {col} ({cur_schema[col]})")
    for col in sorted(prev - cur):
        drift.append(f"- columna eliminada: {col}")
    for col in sorted(cur & prev):
        if cur_schema[col] != prev_schema[col]:
            drift.append(f"- cambio de tipo en {col}: {prev_schema[col]} -> {cur_schema[col]}")
    return drift


def explain_drift(name: str, drift: List[str], ctx: RunContext) -> str:
    if not drift:
        return "Sin cambios de esquema respecto a la última corrida."
    return ctx.llm.complete(
        "TASK: drift\n" + DRIFT_SYSTEM,
        DRIFT_USER.format(name=name, drift="\n".join(drift)),
    )
