"""Extractores: producen el dataframe inicial del pipeline."""
from __future__ import annotations

import sqlite3
from typing import Optional

import pandas as pd

from ..context import RunContext
from ..steps import Extract


class CSVExtractor(Extract):
    """Lee un CSV de forma tolerante.

    Por defecto autodetecta el separador (coma o punto y coma) y acepta el BOM
    que escribe Excel, de modo que un mismo pipeline lee tanto archivos "de
    programador" (coma) como los que se editaron/guardaron desde Excel en
    configuración regional español (punto y coma). El autor puede forzar un
    comportamiento concreto pasando `sep=`/`encoding=` explícitos.
    """

    def __init__(self, path: str, name: Optional[str] = None, **read_csv_kwargs) -> None:
        super().__init__(name or f"CSV({path})")
        self.path = path
        self.read_csv_kwargs = read_csv_kwargs

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        ctx.log("leyendo %s", self.path)
        kwargs = dict(self.read_csv_kwargs)
        kwargs.setdefault("encoding", "utf-8-sig")  # tolera el BOM de Excel
        if "sep" not in kwargs and "delimiter" not in kwargs:
            # sep=None + engine python => autodeteccion del separador (, o ;)
            kwargs["sep"] = None
            kwargs["engine"] = "python"
        return pd.read_csv(self.path, **kwargs)


class DataFrameExtractor(Extract):
    """Inyecta un dataframe en memoria. Práctico para tests y para encadenar."""

    def __init__(self, frame: pd.DataFrame, name: str = "DataFrame") -> None:
        super().__init__(name)
        self._frame = frame

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        return self._frame.copy()


class SQLiteExtractor(Extract):
    def __init__(self, db_path: str, query: str, name: Optional[str] = None) -> None:
        super().__init__(name or f"SQLite({db_path})")
        self.db_path = db_path
        self.query = query

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(self.query, conn)
