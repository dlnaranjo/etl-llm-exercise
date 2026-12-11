"""Tests de la detección determinista de anomalías y del drift."""
from __future__ import annotations

import pandas as pd

from etlkit.ai.quality import detect_anomalies, detect_drift


def test_detect_anomalies_covers_main_rules():
    df = pd.DataFrame({
        "id": [1, 2, 2, 3],
        "region": ["a", None, "b", "c"],
        "amount": [10.0, -5.0, 10.0, 10.0],
        "prod": ["P1", "P1", "P9", "P1"],
    })
    findings = detect_anomalies(
        df, keys=["id"], amount_cols=["amount"], ref_sets={"prod": {"P1"}}
    )
    codes = {f.code for f in findings}
    assert "valores_faltantes" in codes       # region tiene un nulo
    assert "clave_duplicada" in codes         # id=2 repetido
    assert "valor_negativo" in codes          # amount -5
    assert "integridad_referencial" in codes  # P9 no está en el catálogo


def test_findings_sorted_by_severity():
    df = pd.DataFrame({"id": [1, 1], "amount": [-1.0, 2.0]})
    findings = detect_anomalies(df, keys=["id"], amount_cols=["amount"])
    severities = [f.severity for f in findings]
    assert severities == sorted(severities, key={"alta": 0, "media": 1, "baja": 2}.get)


def test_empty_dataset():
    findings = detect_anomalies(pd.DataFrame({"a": []}))
    assert any(f.code == "dataset_vacio" for f in findings)


def test_detect_drift():
    prev = {"a": "int64", "b": "object"}
    cur = {"a": "float64", "c": "object"}
    drift = "\n".join(detect_drift(prev, cur))
    assert "nueva columna: c" in drift
    assert "columna eliminada: b" in drift
    assert "cambio de tipo en a" in drift
