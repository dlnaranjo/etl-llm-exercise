"""Cargadores: escriben el dataframe final en el destino."""
from __future__ import annotations

import sqlite3
from typing import Optional

import pandas as pd

from ..context import RunContext
from ..steps import Load


class CSVLoader(Load):
    def __init__(self, path: str, name: Optional[str] = None, index: bool = False) -> None:
        super().__init__(name or f"CSV->{path}")
        self.path = path
        self.index = index

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        data.to_csv(self.path, index=self.index)
        ctx.log("escritas %d filas en %s", len(data), self.path)
        return data


class SQLiteLoader(Load):
    def __init__(self, db_path: str, table: str, if_exists: str = "replace",
                 name: Optional[str] = None) -> None:
        super().__init__(name or f"SQLite->{table}")
        self.db_path = db_path
        self.table = table
        self.if_exists = if_exists

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            data.to_sql(self.table, conn, if_exists=self.if_exists, index=False)
        ctx.log("escritas %d filas en %s::%s", len(data), self.db_path, self.table)
        return data
