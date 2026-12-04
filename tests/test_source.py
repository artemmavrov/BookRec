import asyncio
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from bookrec.config import SourceSettings
from bookrec.inference import MlflowLoadedModel, load_mlflow_model, normalize_windows_code_path
from bookrec.source import (
    create_source_broker,
    create_source_inspector,
    iter_user_ids,
    main,
    run_source,
)
from tests.conftest import FakeInspector, FakeProducerBroker


def test_iter_user_ids_streams_lazily_and_respects_limit(tmp_path: Path) -> None:
    csv_path = tmp_path / "ratings.csv"
    csv_path.write_text("user_id,book_id,rating\n10,1,5\n20,2,4\n30,3,5\n", encoding="utf-8")

    result = list(iter_user_ids(csv_path, limit=2))

    assert result == [10, 20]


def test_iter_user_ids_rejects_missing_column(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("book_id,rating\n1,5\n", encoding="utf-8")

    with pytest.raises(ValueError, match="user_id"):
        list(iter_user_ids(csv_path, limit=5))


async def test_run_source_slows_down_under_backpressure_without_losing_tasks(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "ratings.csv"
    rows = "\n".join(f"{uid},1,5" for uid in range(1, 7))
    csv_path.write_text(f"user_id,book_id,rating\n{rows}\n", encoding="utf-8")

    inspector = FakeInspector(lag=0, active_consumers=2)
    broker = FakeProducerBroker(inspector=inspector)
    settings = SourceSettings(
        source_file=csv_path,
        source_limit=6,
        max_queue_depth=2,
        backoff_base_seconds=0.01,
        backoff_max_seconds=0.02,
    )
    observed_depths: list[int] = []

    async def simulate_worker_commits() -> None:
        for _ in range(12):
            await asyncio.sleep(0.015)
            if inspector.lag > 0:
                inspector.lag -= 1

    worker_sim = asyncio.create_task(simulate_worker_commits())
    summary = await run_source(
        settings=settings,
        inspector_factory=lambda _s: inspector,
        broker_factory=lambda _s: broker,
        on_publish=lambda _n, _t, depth, _w: observed_depths.append(depth),
    )
    await worker_sim

    assert summary.published == 6
    assert len(broker.published) == 6
    assert summary.backoff_events >= 1
    assert max(observed_depths) < settings.max_queue_depth
    assert inspector.closed
    assert broker.stopped


def test_source_cli_main_passes_arguments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "ratings.csv"
    csv_path.write_text("user_id,book_id,rating\n1,1,5\n", encoding="utf-8")
    captured: dict[str, SourceSettings] = {}

    async def fake_run_source(settings: SourceSettings) -> None:
        captured["settings"] = settings

    monkeypatch.setattr("bookrec.source.run_source", fake_run_source)
    main(["--file", str(csv_path), "--limit", "5", "--k", "7", "--max-queue-depth", "12"])

    assert captured["settings"].source_file == csv_path
    assert captured["settings"].source_limit == 5
    assert captured["settings"].source_default_k == 7
    assert captured["settings"].max_queue_depth == 12


def test_source_default_factories_construct_objects() -> None:
    settings = SourceSettings()
    assert create_source_inspector(settings) is not None
    assert create_source_broker(settings) is not None


def test_mlflow_loaded_model_predicts_and_applies_delay() -> None:
    class StubPyFunc:
        def predict(self, users: pd.DataFrame, params: dict[str, int]) -> pd.DataFrame:
            uid = int(users["user_id"].iloc[0])
            return pd.DataFrame(
                [
                    {
                        "user_id": uid,
                        "rank": 1,
                        "book_id": 55,
                        "title": "Foundation",
                        "authors": "Isaac Asimov",
                        "score": 0.99,
                        "cold_start": False,
                    }
                ][: params["k"]]
            )

    loaded = MlflowLoadedModel(
        name="bookrec-recommender",
        version="2",
        alias="champion",
        pyfunc_model=StubPyFunc(),
    )
    records = loaded.predict_sync(user_id=7, k=1, inference_delay_seconds=0.02)

    assert len(records) == 1
    assert records[0]["book_id"] == 55


def test_load_mlflow_model_uses_alias_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlflow
    import mlflow.pyfunc

    calls: dict[str, str] = {}

    class StubClient:
        def __init__(self, tracking_uri: str) -> None:
            calls["client_uri"] = tracking_uri

        def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
            calls["alias_lookup"] = f"{name}@{alias}"
            return SimpleNamespace(version="3")

    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: calls.setdefault("uri", uri))
    monkeypatch.setattr(mlflow, "MlflowClient", StubClient)
    monkeypatch.setattr(
        mlflow.pyfunc,
        "load_model",
        lambda model_uri: calls.setdefault("model_uri", model_uri),
    )

    loaded = load_mlflow_model("http://mlflow:5000", "bookrec-recommender", "champion")

    assert calls["model_uri"] == "models:/bookrec-recommender@champion"
    assert calls["alias_lookup"] == "bookrec-recommender@champion"
    assert loaded.version == "3"
    assert loaded.alias == "champion"


def test_normalize_windows_code_path_rewrites_backslash_paths(tmp_path: Path) -> None:
    mlmodel = tmp_path / "MLmodel"
    mlmodel.write_text(
        "flavors:\n  python_function:\n    model_code_path: C:\\Users\\dev\\serving.py\n",
        encoding="utf-8",
    )

    normalize_windows_code_path(tmp_path)

    assert "model_code_path: serving.py" in mlmodel.read_text(encoding="utf-8")
