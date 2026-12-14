"""Tests de la capa de IA: LLM simulado, caché, perfilado y redacción de PII."""
from __future__ import annotations

import pandas as pd

from etlkit import RunContext, Settings
from etlkit.ai.client import CachingLLM, ClaudeCLIClient, FakeLLM, get_llm
from etlkit.ai.profiler import is_pii, profile_dataset, summarize_schema
from etlkit.logging_conf import get_logger


def test_fake_llm_profile_mentions_columns():
    out = FakeLLM().complete("TASK: profile\nsys", "- col_a (int)\n- col_b (object)")
    assert "col_a" in out


def test_fake_llm_anomalies_counts_findings():
    user = "[alta] valor_negativo/amount: 1 negativos\n[baja] columna_constante/x: ..."
    out = FakeLLM().complete("TASK: anomalies\nsys", user)
    assert "2 hallazgos" in out


def test_pii_is_redacted():
    df = pd.DataFrame({"customer_email": ["a@b.com"], "monto": [5]})
    text = summarize_schema(df, redact_pii=True)
    assert "a@b.com" not in text
    assert "oculto" in text
    assert is_pii("customer_email")
    assert not is_pii("monto")


def test_caching_llm_hits_cache_once(tmp_path):
    class Counter:
        model = "c"

        def __init__(self):
            self.calls = 0

        def complete(self, system, user, *, max_tokens=None):
            self.calls += 1
            return "respuesta"

        def complete_image(self, *a, **k):
            return "img"

    inner = Counter()
    cached = CachingLLM(inner, str(tmp_path / "cache"))
    assert cached.complete("s", "u") == "respuesta"
    assert cached.complete("s", "u") == "respuesta"
    assert inner.calls == 1  # la segunda vez vino del disco


class _StubExtractLLM:
    """LLM de prueba: devuelve, por imagen y en orden, el JSON que le pasen."""
    model = "stub"

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.i = 0

    def complete(self, system, user, *, max_tokens=None):
        return "{}"

    def complete_image(self, system, prompt, image_bytes, media_type, *, max_tokens=None):
        p = self.payloads[self.i]
        self.i += 1
        return p


def test_vision_extract_crosschecks_and_flags(tmp_path):
    from etlkit.ai import VisionExtractTransform

    img_ok = tmp_path / "a.png"
    img_ok.write_bytes(b"x")  # el contenido no importa: el stub ignora los bytes
    img_bad = tmp_path / "b.png"
    img_bad.write_bytes(b"x")
    df = pd.DataFrame({"imagen": [str(img_ok), str(img_bad)]})
    stub = _StubExtractLLM([
        '{"sale_id": "S0001", "amount": 199.99}',   # cuadra con el CSV
        '```json\n{"sale_id": "S0003", "amount": 999.00}\n```',  # NO cuadra (CSV: 299.00)
    ])
    ref = pd.DataFrame({"sale_id": ["S0001", "S0003"], "amount": [199.99, 299.00]})
    settings = Settings(
        llm_mode="fake", model="f", max_tokens=10, cache_dir="",
        registry_path=str(tmp_path / "r.db"), sample_rows=5, redact_pii=True,
    )
    ctx = RunContext(run_id="t", job_name="t", settings=settings, llm=stub, logger=get_logger("t"))
    out = VisionExtractTransform(
        path_column="imagen", fields=["sale_id", "amount"],
        reference=ref, key="sale_id", compare=["amount"],
    ).run(df, ctx)

    assert list(out["sale_id"]) == ["S0001", "S0003"]
    assert bool(out["revision_requerida"].iloc[0]) is False
    assert bool(out["revision_requerida"].iloc[1]) is True   # 999 != 299
    assert "amount" in out["revision_motivo"].iloc[1]


def test_get_llm_cli_mode_builds_cli_client():
    # El modo "cli" arma el ClaudeCLIClient; el binario se resuelve perezosamente,
    # así que construirlo no requiere tener Claude Code instalado.
    settings = Settings(
        llm_mode="cli", model="claude-opus-5-5", max_tokens=100, cache_dir="",
        registry_path="r.db", sample_rows=5, redact_pii=True,
    )
    llm = get_llm(settings)
    assert isinstance(llm, ClaudeCLIClient)
    assert llm.model == "claude-opus-5-5"


def test_profile_dataset_stores_artifact(tmp_path):
    settings = Settings(
        llm_mode="fake", model="fake", max_tokens=100, cache_dir="",
        registry_path=str(tmp_path / "r.db"), sample_rows=5, redact_pii=True,
    )
    ctx = RunContext(run_id="t", job_name="t", settings=settings,
                     llm=FakeLLM(), logger=get_logger("t"))
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    profile_dataset("d", df, ctx)
    assert "profile::d" in ctx.artifacts
