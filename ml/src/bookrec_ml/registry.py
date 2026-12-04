import logging

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from bookrec_ml.config import Config

log = logging.getLogger(__name__)

CHAMPION = "champion"
CHALLENGER = "challenger"
MODEL_DESCRIPTION = (
    "Top-N book recommender for BookRec. Input: user_id column, params: k. "
    "The serving application loads the version behind the champion alias."
)


def ensure_registered_model(client: MlflowClient, name: str) -> None:
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name, description=MODEL_DESCRIPTION)
        log.info("Registered model %s created", name)


def logged_model_id(client: MlflowClient, experiment_id: str, run_id: str) -> str:
    models = client.search_logged_models(
        experiment_ids=[experiment_id], filter_string=f"source_run_id = '{run_id}'", max_results=1
    )
    if not models:
        raise LookupError(f"Run {run_id} has no logged model")
    return models[0].model_id


def register(config: Config, top: int, assign_aliases: bool = True) -> list[ModelVersion]:
    client = MlflowClient()
    name = config.mlflow.registered_model
    metric = config.evaluation.primary_metric
    experiment = client.get_experiment_by_name(config.mlflow.experiment)
    if experiment is None:
        raise LookupError(
            f"Experiment {config.mlflow.experiment} does not exist, run training first"
        )
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED' AND tags.stage = 'training'",
        order_by=[f"metrics.{metric} DESC"],
        max_results=top,
    )
    if not runs:
        raise LookupError("No finished training runs found")
    ensure_registered_model(client, name)
    existing = {
        version.run_id: version for version in client.search_model_versions(f"name = '{name}'")
    }

    by_run = {}
    for run in reversed(runs):
        run_id = run.info.run_id
        if run_id in existing:
            by_run[run_id] = existing[run_id]
            log.info(
                "Run %s is already registered as version %s",
                run.info.run_name,
                existing[run_id].version,
            )
            continue
        model_id = logged_model_id(client, experiment.experiment_id, run_id)
        score = run.data.metrics[metric]
        version = mlflow.register_model(
            f"models:/{model_id}",
            name,
            tags={
                "run_name": run.info.run_name,
                "model_kind": run.data.tags.get("model_kind", ""),
                "preprocessing": run.data.tags.get("preprocessing", ""),
                metric: f"{score:.4f}",
            },
        )
        client.update_model_version(
            name, version.version, description=f"{run.info.run_name}: {metric}={score:.4f}"
        )
        by_run[run_id] = version
        log.info("Run %s registered as version %s", run.info.run_name, version.version)

    if assign_aliases:
        set_alias(config, CHAMPION, by_run[runs[0].info.run_id].version)
        if len(runs) > 1:
            set_alias(config, CHALLENGER, by_run[runs[1].info.run_id].version)
    return [by_run[run.info.run_id] for run in runs]


def set_alias(config: Config, alias: str, version: str | int) -> None:
    name = config.mlflow.registered_model
    MlflowClient().set_registered_model_alias(name, alias, str(version))
    log.info("Alias %s of %s now points to version %s", alias, name, version)


def delete_alias(config: Config, alias: str) -> None:
    name = config.mlflow.registered_model
    MlflowClient().delete_registered_model_alias(name, alias)
    log.info("Alias %s of %s deleted", alias, name)


def versions_table(config: Config) -> pd.DataFrame:
    client = MlflowClient()
    name = config.mlflow.registered_model
    metric = config.evaluation.primary_metric
    rows = []
    for found in client.search_model_versions(f"name = '{name}'"):
        version = client.get_model_version(name, found.version)
        run = client.get_run(version.run_id)
        rows.append(
            {
                "version": int(version.version),
                "aliases": ",".join(version.aliases),
                "run_name": run.info.run_name,
                "run_id": version.run_id,
                "source": version.source,
                metric: run.data.metrics.get(metric),
            }
        )
    return pd.DataFrame(rows).sort_values("version").reset_index(drop=True)


def load_by_alias(config: Config, alias: str) -> tuple[mlflow.pyfunc.PyFuncModel, ModelVersion]:
    name = config.mlflow.registered_model
    version = MlflowClient().get_model_version_by_alias(name, alias)
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version.version}")
    return model, version
