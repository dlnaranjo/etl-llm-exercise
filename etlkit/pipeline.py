"""El pipeline: una secuencia ordenada de pasos Extract -> Transform* -> Load*."""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from .context import RunContext
from .exceptions import ExtractError, LoadError, PipelineError, TransformError
from .steps import Extract, Load, Step, Transform

_ERROR_BY_KIND = {
    "extract": ExtractError,
    "transform": TransformError,
    "load": LoadError,
}


class Pipeline:
    """Encadena pasos y los corre en orden, propagando el dataframe.

    Valida en construcción que el primer paso sea un ``Extract``: fallar
    temprano y con un mensaje claro es mejor que reventar a mitad de corrida.
    """

    def __init__(self, name: str, steps: List[Step]) -> None:
        if not steps:
            raise PipelineError(f"El pipeline '{name}' no tiene pasos.")
        if not isinstance(steps[0], Extract):
            raise PipelineError(f"El pipeline '{name}' debe empezar con un paso Extract.")
        self.name = name
        self.steps = steps

    def run(self, ctx: RunContext) -> Optional[pd.DataFrame]:
        data: Optional[pd.DataFrame] = None
        for step in self.steps:
            ctx.log("· %-10s %s", step.kind, step.name)
            try:
                data = step.run(data, ctx)
            except PipelineError:
                raise
            except Exception as exc:  # noqa: BLE001 - se reempaqueta por fase
                error_cls = _ERROR_BY_KIND.get(step.kind, PipelineError)
                raise error_cls(f"[{self.name}/{step.name}] {exc}") from exc

            rows = None if data is None else len(data)
            ctx.metrics[f"{step.name}.rows_out"] = rows
        return data
