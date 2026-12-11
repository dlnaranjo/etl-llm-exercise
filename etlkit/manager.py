"""ETLManager: el gestor de procesos.

Registra jobs (cada uno es un ``Pipeline``), resuelve dependencias entre ellos
con un orden topológico (detectando ciclos), los ejecuta, reintenta ante fallos
transitorios y deja todo registrado. Las dependencias se modelan como un DAG:
'ingest_sales' puede depender de 'ingest_products' porque necesita la tabla de
productos ya cargada en el almacén para poder cruzarla.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .config import Settings, load_settings
from .context import RunContext
from .exceptions import DependencyError, ETLError
from .logging_conf import get_logger
from .pipeline import Pipeline
from .registry import RunRegistry
from .retry import with_retry

# Resultado de una corrida: (dataframe final, contexto con artefactos y métricas)
JobResult = Tuple[Optional[pd.DataFrame], RunContext]


def _schema_snapshot(df: Optional[pd.DataFrame]) -> Optional[dict]:
    if df is None:
        return None
    return {str(col): str(dtype) for col, dtype in df.dtypes.items()}


class ETLManager:
    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        llm: object = None,
        registry: Optional[RunRegistry] = None,
        job_retries: int = 1,
    ) -> None:
        self.settings = settings or load_settings()
        self.registry = registry or RunRegistry(self.settings.registry_path)
        if llm is None:
            from .ai.client import get_llm  # import tardío: la IA es opcional
            llm = get_llm(self.settings)
        self.llm = llm
        self.jobs: Dict[str, Pipeline] = {}
        self.deps: Dict[str, List[str]] = {}
        self.job_retries = job_retries
        self.logger = get_logger("etlkit.manager")

    # -- registro -----------------------------------------------------------
    def register(self, pipeline: Pipeline, depends_on: Optional[List[str]] = None) -> "ETLManager":
        if pipeline.name in self.jobs:
            raise DependencyError(f"Job duplicado: {pipeline.name}")
        self.jobs[pipeline.name] = pipeline
        self.deps[pipeline.name] = list(depends_on or [])
        return self  # encadenable: mgr.register(a).register(b)

    # -- orden de ejecución -------------------------------------------------
    def _toposort(self, targets: List[str]) -> List[str]:
        order: List[str] = []
        visited: set[str] = set()
        visiting: set[str] = set()

        def visit(name: str, stack: List[str]) -> None:
            if name not in self.jobs:
                raise DependencyError(f"Job '{name}' no registrado (requerido por {stack}).")
            if name in visited:
                return
            if name in visiting:
                raise DependencyError(f"Ciclo de dependencias en '{name}' (ruta {stack}).")
            visiting.add(name)
            for dep in self.deps[name]:
                visit(dep, stack + [name])
            visiting.discard(name)
            visited.add(name)
            order.append(name)

        for target in targets:
            visit(target, [])
        return order

    # -- ejecución ----------------------------------------------------------
    def run(self, job: str) -> Dict[str, JobResult]:
        """Corre ``job`` y sus dependencias, en orden."""
        return self._run_sequence(self._toposort([job]))

    def run_all(self) -> Dict[str, JobResult]:
        """Corre todos los jobs registrados respetando el DAG."""
        return self._run_sequence(self._toposort(list(self.jobs)))

    def _run_sequence(self, order: List[str]) -> Dict[str, JobResult]:
        self.logger.info("plan de ejecución: %s", " -> ".join(order))
        results: Dict[str, JobResult] = {}
        for name in order:
            results[name] = self._run_one(name)
        return results

    def _run_one(self, name: str) -> JobResult:
        pipeline = self.jobs[name]
        run_id = self.registry.start_run(name)
        ctx = RunContext(
            run_id=run_id, job_name=name, settings=self.settings,
            llm=self.llm, logger=self.logger.getChild(name),
        )
        self.logger.info("[run] job '%s' (run %s)", name, run_id)

        runner = with_retry(attempts=self.job_retries, exceptions=(ETLError,))(pipeline.run)
        try:
            df = runner(ctx)
        except Exception as exc:  # noqa: BLE001 - se registra y se re-lanza
            self.registry.finish_run(run_id, "failed", error=str(exc), metrics=ctx.metrics)
            self.logger.error("[fail] job '%s': %s", name, exc)
            raise

        self.registry.finish_run(
            run_id, "success",
            rows_out=(None if df is None else len(df)),
            metrics=ctx.metrics,
            schema_json=json.dumps(_schema_snapshot(df)),
        )
        self.logger.info("[ok]   job '%s' -> %s filas", name, "n/a" if df is None else len(df))
        return df, ctx
