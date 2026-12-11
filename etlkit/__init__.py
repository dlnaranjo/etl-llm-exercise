"""etlkit — un gestor de procesos ETL ligero con integración de IA.

API principal:
    from etlkit import ETLManager, Pipeline
    from etlkit.connectors import CSVExtractor, SQLiteLoader, Coerce
    from etlkit.ai import profile_dataset, quality_report
"""
from __future__ import annotations

from .config import Settings, load_settings
from .context import RunContext
from .exceptions import (
    DependencyError,
    ETLError,
    ExtractError,
    LLMError,
    LoadError,
    PipelineError,
    TransformError,
)
from .manager import ETLManager
from .pipeline import Pipeline
from .registry import RunRecord, RunRegistry
from .steps import Extract, Load, Step, Transform

__version__ = "0.1.0"

__all__ = [
    "Settings", "load_settings", "RunContext",
    "ETLManager", "Pipeline", "RunRegistry", "RunRecord",
    "Step", "Extract", "Transform", "Load",
    "ETLError", "ExtractError", "TransformError", "LoadError",
    "PipelineError", "DependencyError", "LLMError",
]
