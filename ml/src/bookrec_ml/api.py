import json
import logging
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from bookrec_ml.config import Config
from bookrec_ml.registry import CHAMPION, load_by_alias

log = logging.getLogger(__name__)


class ProcessRequest(BaseModel):
    user_id: int = Field(strict=True, ge=-(2**63), le=2**63 - 1)
    k: int = Field(default=10, strict=True, ge=1, le=100)


def create_app(config: Config, alias: str = CHAMPION) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        model, version = await run_in_threadpool(load_by_alias, config, alias)
        app.state.model = model
        app.state.model_version = version.version
        log.info("Loaded %s version %s via alias %s", version.name, version.version, alias)
        yield

    app = FastAPI(title="BookRec inference", openapi_url=None, lifespan=lifespan)

    @app.post("/process")
    async def process(body: ProcessRequest):
        users = pd.DataFrame({"user_id": [body.user_id]}, dtype="int64")
        recommendations = await run_in_threadpool(
            app.state.model.predict, users, params={"k": body.k}
        )
        return {
            "model_version": app.state.model_version,
            "recommendations": json.loads(recommendations.to_json(orient="records")),
        }

    return app
