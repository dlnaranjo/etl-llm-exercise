"""Jerarquía de errores del framework ETL.

Tener excepciones propias (en vez de lanzar ``Exception`` pelado) permite que
quien consume la librería capture justo lo que le interesa y que el *pipeline*
distinga en qué fase falló (extract / transform / load).
"""
from __future__ import annotations


class ETLError(Exception):
    """Error base de etlkit. Todo lo demás hereda de aquí."""


class ExtractError(ETLError):
    """Fallo leyendo la fuente de datos."""


class TransformError(ETLError):
    """Fallo aplicando una transformación."""


class LoadError(ETLError):
    """Fallo escribiendo en el destino."""


class PipelineError(ETLError):
    """Pipeline mal construido (sin pasos, sin extractor inicial, etc.)."""


class DependencyError(ETLError):
    """Dependencias entre jobs inválidas (ciclo o job inexistente)."""


class LLMError(ETLError):
    """Fallo hablando con el modelo de lenguaje."""
