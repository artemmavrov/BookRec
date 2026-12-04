import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

MLFLOW_CLIENT_ENV = {
    "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD": "false",
    "MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD": "false",
    "MLFLOW_UV_AUTO_DETECT": "false",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
}

for _env_key, _env_value in MLFLOW_CLIENT_ENV.items():
    os.environ.setdefault(_env_key, _env_value)


class InferenceModel(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def alias(self) -> str: ...

    def predict_sync(
        self,
        user_id: int,
        k: int,
        inference_delay_seconds: float,
    ) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class MlflowLoadedModel:
    name: str
    version: str
    alias: str
    pyfunc_model: Any

    def predict_sync(
        self,
        user_id: int,
        k: int,
        inference_delay_seconds: float,
    ) -> list[dict[str, Any]]:
        import pandas as pd

        started = time.perf_counter()
        users = pd.DataFrame({"user_id": [user_id]}, dtype="int64")
        frame = self.pyfunc_model.predict(users, params={"k": k})
        records: list[dict[str, Any]] = json.loads(frame.to_json(orient="records"))
        remaining = inference_delay_seconds - (time.perf_counter() - started)
        if remaining > 0:
            threading.Event().wait(remaining)
        return records


def load_mlflow_model(tracking_uri: str, model_name: str, alias: str) -> MlflowLoadedModel:
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_uri = f"models:/{model_name}@{alias}"
    version_info = client.get_model_version_by_alias(model_name, alias)
    pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    return MlflowLoadedModel(
        name=model_name,
        version=str(version_info.version),
        alias=alias,
        pyfunc_model=pyfunc_model,
    )
