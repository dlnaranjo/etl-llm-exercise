"""Configuración por variables de entorno.

Toda la config vive en un único objeto inmutable (``Settings``) que se arma una
sola vez. Así ninguna parte del código lee ``os.getenv`` suelto y el
comportamiento es fácil de testear (se construye un ``Settings`` a mano).
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_mode: str          # "fake" (offline, por defecto) | "anthropic" (API) | "cli" (Claude Code)
    model: str             # id del modelo cuando llm_mode == "anthropic" / "cli"
    max_tokens: int        # tope de tokens de salida por llamada
    cache_dir: str         # dónde cachear respuestas del LLM
    registry_path: str     # SQLite con el historial de corridas
    sample_rows: int       # filas de muestra que se envían al LLM
    redact_pii: bool       # enmascarar columnas sensibles antes de enviarlas


def load_settings() -> Settings:
    """Construye ``Settings`` desde el entorno, con defaults sensatos.

    Si no se fuerza ``ETLKIT_LLM``, se usa el modo real solo cuando hay
    ``ANTHROPIC_API_KEY``; de lo contrario, modo ``fake`` (el demo corre sin
    red ni credenciales). Con ``ETLKIT_LLM=cli`` usa el CLI de Claude Code
    (suscripción, sin API key) — útil donde el API no es accesible.
    """
    mode = os.getenv("ETLKIT_LLM", "").strip().lower()
    if not mode:
        mode = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "fake"

    return Settings(
        llm_mode=mode,
        # Default al modelo Opus actual; para volumen alto, claude-haiku-5-5
        # es mucho más barato (ver README § Costos).
        model=os.getenv("ETLKIT_MODEL", "claude-opus-5-5"),
        max_tokens=int(os.getenv("ETLKIT_MAX_TOKENS", "1500")),
        cache_dir=os.getenv("ETLKIT_CACHE_DIR", ".etlcache"),
        registry_path=os.getenv("ETLKIT_REGISTRY", "etl_runs.db"),
        sample_rows=int(os.getenv("ETLKIT_SAMPLE_ROWS", "15")),
        redact_pii=os.getenv("ETLKIT_REDACT_PII", "1") != "0",
    )
