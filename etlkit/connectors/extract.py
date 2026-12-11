"""Extractores: producen el dataframe inicial del pipeline."""
from __future__ import annotations

import sqlite3
from typing import Optional

import pandas as pd

from ..context import RunContext
from ..steps import Extract


class CSVExtractor(Extract):
    def __init__(self, path: str, name: Optional[str] = None, **read_csv_kwargs) -> None:
        super().__init__(name or f"CSV({path})")
        self.path = path
        self.read_csv_kwargs = read_csv_kwargs

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        ctx.log("leyendo %s", self.path)
        return pd.read_csv(self.path, **self.read_csv_kwargs)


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
