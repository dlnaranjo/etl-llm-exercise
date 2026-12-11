"""Abstracciones de los pasos de un ETL.

Un ``Step`` recibe el *dataframe* que viene del paso anterior (``None`` para el
extractor) y devuelve el siguiente. Separar en Extract / Transform / Load no es
cosmético: el pipeline usa el ``kind`` para reportar métricas y envolver errores
en la excepción correcta.
"""
from __future__ import annotations

import abc
from typing import Optional

import pandas as pd

from .context import RunContext


class Step(abc.ABC):
    kind: str = "step"

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name or type(self).__name__

    @abc.abstractmethod
    def run(self, data: Optional[pd.DataFrame], ctx: RunContext) -> Optional[pd.DataFrame]:
        ...

    def __repr__(self) -> str:  # pragma: no cover - cosmético
        return f"<{self.kind}:{self.name}>"


class Extract(Step):
    """Produce el dataframe inicial; ignora ``data`` (llega como ``None``)."""
    kind = "extract"


class Transform(Step):
    """Recibe un dataframe y devuelve otro."""
    kind = "transform"


class Load(Step):
    """Escribe en el destino. Devuelve el dataframe (pass-through) para que
    pasos o análisis posteriores puedan seguir usándolo."""
    kind = "load"
