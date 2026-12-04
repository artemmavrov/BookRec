import logging
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, ParamSchema, ParamSpec, Schema

from bookrec_ml import serving
from bookrec_ml.algorithms import build_recommender
from bookrec_ml.config import Config, RunConfig
from bookrec_ml.data import KEY, PreparedData, build_history, prepare, to_csr, uses_to_read
from bookrec_ml.diagnostics import write_diagnostics
from bookrec_ml.evaluation import evaluate
from bookrec_ml.serving import DEFAULT_K

log = logging.getLogger(__name__)

SERVING_CODE = Path(serving.__file__)
MODEL_ARTIFACT = "recommender"
RUNTIME_PACKAGES = ("mlflow", "numpy", "scipy", "pandas")
EXAMPLE_USERS = [1, 2, 99999999]
EXPERIMENT_NOTE = (
    "Top-N book recommendations on goodbooks-10k. Primary metric: NDCG@10 on a per-user random "
    "holdout of positive ratings. Every run logs its source, train and test datasets, a pyfunc "
    "model and diagnostic plots."
)


SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("long", "user_id")]),
    outputs=Schema(
        [
            ColSpec("long", "user_id"),
            ColSpec("long", "rank"),
            ColSpec("long", "book_id"),
            ColSpec("string", "title"),
            ColSpec("string", "authors"),
            ColSpec("double", "score"),
            ColSpec("boolean", "cold_start"),
        ]
    ),
    params=ParamSchema([ParamSpec("k", "long", DEFAULT_K)]),
)


def runtime_requirements() -> list[str]:
    return [f"{package}=={version(package)}" for package in RUNTIME_PACKAGES]


def books_table(books: pd.DataFrame) -> pd.DataFrame:
    return books[["id", "title", "authors"]].rename(columns={"id": "book_id"})


def directory_size_mb(path: Path) -> float:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / 2**20


def run_params(config: Config, run: RunConfig, n_users: int, n_interactions: int) -> dict:
    params = {
        "model": run.model,
        "preprocessing": run.preprocessing,
        "eval.k": config.evaluation.k,
        "data.positive_threshold": config.data.positive_threshold,
        "split.seed": config.split.seed,
        "split.test_fraction": config.split.test_fraction,
        "split.min_user_ratings": config.split.min_user_ratings,
        "train.users": n_users,
        "train.interactions": n_interactions,
    }
    if uses_to_read(run.preprocessing):
        params["data.to_read_weight"] = config.data.to_read_weight
    params.update({f"hp.{key}": value for key, value in run.hyperparams.items()})
    return params


def log_datasets(data: PreparedData, run: RunConfig) -> None:
    source = data.datasets["raw"]
    derived = {"derived_from": f"{source.name}@{source.digest}", "split": "per-user random holdout"}
    mlflow.log_input(source, context="source")
    mlflow.log_input(data.datasets["train"], context="training", tags=derived)
    mlflow.log_input(data.datasets["test"], context="evaluation", tags=derived)
    if uses_to_read(run.preprocessing):
        mlflow.log_input(data.datasets["to_read"], context="training", tags={"role": "auxiliary"})


def train_run(config: Config, data: PreparedData, run: RunConfig) -> str:
    k = config.evaluation.k
    history_frame = build_history(data, run.preprocessing, config.data)
    seen_frame = pd.concat([data.train[KEY], history_frame[KEY]]).drop_duplicates()
    user_ids = np.unique(seen_frame["user_id"].to_numpy())
    item_ids = np.sort(data.books["id"].to_numpy())
    history = to_csr(history_frame, user_ids, item_ids, "weight")
    seen = to_csr(seen_frame, user_ids, item_ids)
    relevant = data.test[data.test["rating"] >= config.data.positive_threshold][KEY]
    activity = data.ratings.groupby("user_id").size()
    books = books_table(data.books)
    tags = {"stage": "training", "model_kind": run.model, "preprocessing": run.preprocessing}

    with (
        mlflow.start_run(run_name=run.name, description=run.description, tags=tags) as active,
        tempfile.TemporaryDirectory() as tmp,
    ):
        workdir = Path(tmp)
        log_datasets(data, run)
        mlflow.log_params(run_params(config, run, len(user_ids), history.nnz))

        log.info("Fitting %s", run.name)
        started = time.perf_counter()
        recommender = build_recommender(run, history, seen, user_ids, item_ids, config.split.seed)
        fit_seconds = time.perf_counter() - started

        model_dir = workdir / MODEL_ARTIFACT
        recommender.save(model_dir)
        books_path = workdir / "books.csv"
        books.to_csv(books_path, index=False)
        example = pd.DataFrame({"user_id": np.array(EXAMPLE_USERS, dtype=np.int64)})
        example_params = {"k": DEFAULT_K}
        model_info = mlflow.pyfunc.log_model(
            name=MODEL_ARTIFACT,
            python_model=str(SERVING_CODE),
            artifacts={"recommender": str(model_dir), "books": str(books_path)},
            signature=SIGNATURE,
            input_example=(example, example_params),
            pip_requirements=runtime_requirements(),
            params={key: str(value) for key, value in run.hyperparams.items()},
            tags=tags,
            model_type="recommender",
        )

        log.info("Evaluating %s", run.name)
        evaluation = evaluate(recommender, relevant, activity, k)
        diagnostics = write_diagnostics(
            evaluation,
            data.train,
            relevant,
            data.books,
            k,
            run.name,
            config.split.seed,
            workdir / "diagnostics",
        )
        metrics = {
            **evaluation.metrics,
            **diagnostics,
            "fit_seconds": fit_seconds,
            "model_size_mb": directory_size_mb(model_dir),
        }
        mlflow.log_metrics(metrics, model_id=model_info.model_id, dataset=data.datasets["test"])
        mlflow.log_artifacts(str(workdir / "diagnostics"), artifact_path="diagnostics")
        primary = config.evaluation.primary_metric
        log.info(
            "Run %s finished: %s=%.4f, model %s",
            run.name,
            primary,
            metrics[primary],
            model_info.model_id,
        )
        return active.info.run_id


def train(config: Config, names: list[str] | None = None) -> list[str]:
    selected = names or list(config.runs)
    unknown = sorted(set(selected) - set(config.runs))
    if unknown:
        raise ValueError(f"Unknown runs: {', '.join(unknown)}")
    data = prepare(config)
    experiment = mlflow.set_experiment(config.mlflow.experiment)
    mlflow.MlflowClient().set_experiment_tag(
        experiment.experiment_id, "mlflow.note.content", EXPERIMENT_NOTE
    )
    return [train_run(config, data, config.runs[name]) for name in selected]
