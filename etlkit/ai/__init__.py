"""Integración con el LLM: cliente, perfilado, calidad y visión."""
from __future__ import annotations

from .client import AnthropicClient, CachingLLM, ClaudeCLIClient, FakeLLM, LLMClient, get_llm
from .profiler import profile_dataset, summarize_schema
from .quality import (
    Finding,
    detect_anomalies,
    detect_drift,
    explain_anomalies,
    explain_drift,
    quality_report,
)
from .vision import VisionCaptionTransform, VisionExtractTransform

__all__ = [
    "AnthropicClient", "CachingLLM", "ClaudeCLIClient", "FakeLLM", "LLMClient", "get_llm",
    "profile_dataset", "summarize_schema",
    "Finding", "detect_anomalies", "detect_drift", "explain_anomalies",
    "explain_drift", "quality_report",
    "VisionCaptionTransform", "VisionExtractTransform",
]
