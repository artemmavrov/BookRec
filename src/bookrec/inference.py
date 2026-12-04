import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Protocol

MLFLOW_CLIENT_ENV = {
    "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD": "false",
    "MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD": "false",
    "MLFLOW_UV_AUTO_DETECT": "false",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
}

for _env_key, _env_value in MLFLOW_CLIENT_ENV.items():
    os.environ.setdefault(_env_key, _env_value)

MODEL_CODE_PATH_RE = re.compile(r"^(\s*model_code_path:\s*)(.+)$", re.MULTILINE)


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


def normalize_windows_code_path(model_dir: Path) -> None:
    mlmodel_file = model_dir / "MLmodel"
    if not mlmodel_file.exists():
        return
    content = mlmodel_file.read_text(encoding="utf-8")

    def _replace(match: re.Match[str]) -> str:
        prefix, raw_path = match.group(1), match.group(2).strip().strip("'\"")
        if "\\" in raw_path or ":" in raw_path:
            return f"{prefix}{PureWindowsPath(raw_path).name}"
        return match.group(0)

    updated = MODEL_CODE_PATH_RE.sub(_replace, content)
    if updated != content:
        mlmodel_file.write_text(updated, encoding="utf-8")


def load_mlflow_model(tracking_uri: str, model_name: str, alias: str) -> MlflowLoadedModel:
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_uri = f"models:/{model_name}@{alias}"
    version_info = client.get_model_version_by_alias(model_name, alias)
    try:
        pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    except (MlflowException, OSError):
        dst_root = Path(tempfile.mkdtemp(prefix="bookrec-mlflow-model-"))
        downloaded = Path(
            mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=str(dst_root))
        )
        normalize_windows_code_path(downloaded)
        pyfunc_model = mlflow.pyfunc.load_model(str(downloaded))
    return MlflowLoadedModel(
        name=model_name,
        version=str(version_info.version),
        alias=alias,
        pyfunc_model=pyfunc_model,
    )
