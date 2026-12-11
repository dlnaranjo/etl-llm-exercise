"""Transformaciones reutilizables.

``FunctionTransform`` es el comodín (envuelve cualquier función); el resto son
operaciones comunes de limpieza. Todas registran métricas útiles (cuántas filas
quitaron) en el contexto.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import pandas as pd

from ..context import RunContext
from ..steps import Transform


class FunctionTransform(Transform):
    """Envuelve una función ``(df, ctx) -> df`` como paso del pipeline."""

    def __init__(self, fn: Callable[[pd.DataFrame, RunContext], pd.DataFrame],
                 name: Optional[str] = None) -> None:
        super().__init__(name or getattr(fn, "__name__", "fn"))
        self.fn = fn

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        return self.fn(data, ctx)


class DropDuplicates(Transform):
    def __init__(self, subset: Optional[Sequence[str]] = None, name: str = "DropDuplicates") -> None:
        super().__init__(name)
        self.subset = list(subset) if subset else None

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        before = len(data)
        out = data.drop_duplicates(subset=self.subset)
        ctx.metrics[f"{self.name}.removed"] = before - len(out)
        return out


class Rename(Transform):
    def __init__(self, mapping: dict, name: str = "Rename") -> None:
        super().__init__(name)
        self.mapping = mapping

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        return data.rename(columns=self.mapping)


class Coerce(Transform):
    """Convierte columnas a numérico/fecha; deja NaN donde no puede (errors='coerce')."""

    def __init__(self, numeric: Sequence[str] = (), datetime: Sequence[str] = (),
                 name: str = "Coerce") -> None:
        super().__init__(name)
        self.numeric = tuple(numeric)
        self.datetime = tuple(datetime)

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        out = data.copy()
        for col in self.numeric:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")
        for col in self.datetime:
            if col in out.columns:
                out[col] = pd.to_datetime(out[col], errors="coerce", format="mixed")
        return out


class DropNulls(Transform):
    def __init__(self, subset: Optional[Sequence[str]] = None, name: str = "DropNulls") -> None:
        super().__init__(name)
        self.subset = list(subset) if subset else None

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        before = len(data)
        out = data.dropna(subset=self.subset)
        ctx.metrics[f"{self.name}.removed"] = before - len(out)
        return out
