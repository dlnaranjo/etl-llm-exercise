"""Tests del núcleo: pipeline, manager (DAG), transforms."""
from __future__ import annotations

import pandas as pd
import pytest

from etlkit import ETLManager, Pipeline, RunContext, Settings
from etlkit.ai.client import FakeLLM
from etlkit.connectors import Coerce, DataFrameExtractor, DropDuplicates, DropNulls, FunctionTransform
from etlkit.exceptions import DependencyError, PipelineError, TransformError
from etlkit.logging_conf import get_logger
from etlkit.steps import Load


def make_settings(tmp_path) -> Settings:
    return Settings(
        llm_mode="fake", model="fake", max_tokens=100, cache_dir="",
        registry_path=str(tmp_path / "runs.db"), sample_rows=5, redact_pii=True,
    )


def make_ctx(tmp_path) -> RunContext:
    return RunContext(
        run_id="t", job_name="t", settings=make_settings(tmp_path),
        llm=FakeLLM(), logger=get_logger("test"),
    )


class CollectLoad(Load):
    def __init__(self) -> None:
        super().__init__("collect")
        self.frame = None

    def run(self, data, ctx):
        self.frame = data
        return data


def df1() -> pd.DataFrame:
    return pd.DataFrame({"a": [1]})


def test_pipeline_requires_extract_first():
    with pytest.raises(PipelineError):
        Pipeline("x", [DropDuplicates()])


def test_pipeline_runs_steps_in_order(tmp_path):
    load = CollectLoad()
    pipe = Pipeline("p", [DataFrameExtractor(pd.DataFrame({"a": [1, 1, 2]})),
                          DropDuplicates(), load])
    mgr = ETLManager(settings=make_settings(tmp_path), llm=FakeLLM())
    mgr.register(pipe)
    out, _ = mgr.run("p")["p"]
    assert len(out) == 2
    assert load.frame is not None


def test_dag_topological_order(tmp_path):
    order = []

    def make(name):
        def fn(df, ctx):
            order.append(name)
            return df
        return Pipeline(name, [DataFrameExtractor(df1()), FunctionTransform(fn, name=name)])

    mgr = ETLManager(settings=make_settings(tmp_path), llm=FakeLLM())
    mgr.register(make("a"))
    mgr.register(make("b"), depends_on=["a"])
    mgr.register(make("c"), depends_on=["b"])
    mgr.run("c")
    assert order == ["a", "b", "c"]


def test_cycle_detection(tmp_path):
    mgr = ETLManager(settings=make_settings(tmp_path), llm=FakeLLM())
    mgr.register(Pipeline("a", [DataFrameExtractor(df1())]), depends_on=["b"])
    mgr.register(Pipeline("b", [DataFrameExtractor(df1())]), depends_on=["a"])
    with pytest.raises(DependencyError):
        mgr.run("a")


def test_missing_dependency(tmp_path):
    mgr = ETLManager(settings=make_settings(tmp_path), llm=FakeLLM())
    mgr.register(Pipeline("a", [DataFrameExtractor(df1())]), depends_on=["ghost"])
    with pytest.raises(DependencyError):
        mgr.run("a")


def test_failure_is_recorded_in_registry(tmp_path):
    def boom(df, ctx):
        raise ValueError("boom")

    mgr = ETLManager(settings=make_settings(tmp_path), llm=FakeLLM())
    mgr.register(Pipeline("bad", [DataFrameExtractor(df1()),
                                  FunctionTransform(boom, name="boom")]))
    with pytest.raises(TransformError):
        mgr.run("bad")
    history = mgr.registry.history("bad")
    assert history and history[0].status == "failed"


def test_coerce(tmp_path):
    ctx = make_ctx(tmp_path)
    df = pd.DataFrame({"n": ["1", "dos", "3"], "d": ["2026-01-01", "x", "2026-02-01"]})
    out = Coerce(numeric=["n"], datetime=["d"]).run(df, ctx)
    assert out["n"].iloc[0] == 1.0
    assert int(out["n"].isna().sum()) == 1
    assert int(out["d"].isna().sum()) == 1


def test_dropnulls(tmp_path):
    ctx = make_ctx(tmp_path)
    df = pd.DataFrame({"a": [1, None, 3]})
    out = DropNulls(subset=["a"]).run(df, ctx)
    assert len(out) == 2
