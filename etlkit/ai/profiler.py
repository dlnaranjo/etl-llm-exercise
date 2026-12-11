"""Perfilado de datasets con IA.

Idea: el código calcula los *hechos* (esquema, nulos, únicos, muestra) de forma
determinista y barata; el LLM solo los **redacta** en lenguaje de negocio. Así el
modelo nunca hace cuentas (donde se equivocaría) y el costo se mantiene bajo.

Privacidad: solo se envían esquema + estadísticas + una muestra pequeña, y las
columnas que parecen PII se enmascaran antes de salir del proceso.
"""
from __future__ import annotations

import pandas as pd

from ..context import RunContext
from .prompts import PROFILE_SYSTEM, PROFILE_USER

_PII_HINTS = (
    "email", "mail", "phone", "tel", "celular", "nombre", "name", "cedula",
    "dni", "passport", "pasaporte", "address", "direccion", "card", "tarjeta",
)


def is_pii(column: str) -> bool:
    low = column.lower()
    return any(hint in low for hint in _PII_HINTS)


def summarize_schema(df: pd.DataFrame, *, sample_values: int = 3, redact_pii: bool = True) -> str:
    """Resumen textual compacto del dataframe (esto es lo único que ve el LLM)."""
    n = len(df)
    lines = [f"Filas: {n} | Columnas: {df.shape[1]}", "Columnas:"]
    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        null_pct = (100 * nulls / n) if n else 0.0
        uniques = int(s.nunique(dropna=True))
        if redact_pii and is_pii(str(col)):
            sample = "<oculto por privacidad>"
        else:
            vals = list(pd.Series(s.dropna().unique()).head(sample_values))
            sample = ", ".join(str(v)[:30] for v in vals) if vals else "(sin datos)"
        lines.append(
            f"- {col} ({s.dtype}) nulos={nulls} ({null_pct:.0f}%) "
            f"únicos={uniques} ej: {sample}"
        )
    return "\n".join(lines)


def profile_dataset(name: str, df: pd.DataFrame, ctx: RunContext) -> str:
    """Devuelve una descripción en lenguaje natural + diccionario de datos."""
    facts = summarize_schema(
        df, sample_values=3, redact_pii=ctx.settings.redact_pii
    )
    text = ctx.llm.complete(
        "TASK: profile\n" + PROFILE_SYSTEM,
        PROFILE_USER.format(name=name, facts=facts),
    )
    ctx.add_artifact(f"profile::{name}", text)
    return text
