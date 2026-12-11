"""Contexto de ejecución que se pasa a cada paso del pipeline.

Lleva lo que un paso puede necesitar sin acoplarlo a nada global: el id de la
corrida, el logger, la config, el cliente LLM y un espacio para dejar
*artefactos* (descripciones, reportes de calidad) y métricas.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict

from .config import Settings


@dataclass
class RunContext:
    run_id: str
    job_name: str
    settings: Settings
    llm: Any                      # etlkit.ai.client.LLMClient
    logger: logging.Logger
    artifacts: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def log(self, msg: str, *args: Any) -> None:
        self.logger.info(msg, *args)

    def add_artifact(self, key: str, value: Any) -> None:
        self.artifacts[key] = value
