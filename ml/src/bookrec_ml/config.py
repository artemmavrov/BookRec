import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RUN_FIELDS = {"model", "preprocessing", "description"}


@dataclass(frozen=True)
class MlflowConfig:
    tracking_uri: str
    eda_experiment: str
    experiment: str
    registered_model: str


@dataclass(frozen=True)
class DataConfig:
    dir: Path
    upstream: str
    positive_threshold: int
    to_read_weight: float


@dataclass(frozen=True)
class SplitConfig:
    seed: int
    test_fraction: float
    min_user_ratings: int


@dataclass(frozen=True)
class EvaluationConfig:
    k: int
    primary_metric: str


@dataclass(frozen=True)
class RunConfig:
    name: str
    model: str
    preprocessing: str
    description: str
    hyperparams: dict[str, Any]


@dataclass(frozen=True)
class Config:
    mlflow: MlflowConfig
    data: DataConfig
    split: SplitConfig
    evaluation: EvaluationConfig
    runs: dict[str, RunConfig]


def _run_config(name: str, raw: dict[str, Any]) -> RunConfig:
    return RunConfig(
        name=name,
        model=raw["model"],
        preprocessing=raw["preprocessing"],
        description=raw.get("description", ""),
        hyperparams={key: value for key, value in raw.items() if key not in RUN_FIELDS},
    )


def load_config(path: Path) -> Config:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent
    mlflow_raw = raw["mlflow"]
    data_raw = raw["data"]
    return Config(
        mlflow=MlflowConfig(
            tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", mlflow_raw["tracking_uri"]),
            eda_experiment=mlflow_raw["eda_experiment"],
            experiment=mlflow_raw["experiment"],
            registered_model=mlflow_raw["registered_model"],
        ),
        data=DataConfig(
            dir=(base / data_raw["dir"]).resolve(),
            upstream=data_raw["upstream"],
            positive_threshold=data_raw["positive_threshold"],
            to_read_weight=data_raw["to_read_weight"],
        ),
        split=SplitConfig(**raw["split"]),
        evaluation=EvaluationConfig(**raw["evaluation"]),
        runs={name: _run_config(name, run) for name, run in raw["runs"].items()},
    )
