import asyncio
import math
from datetime import UTC, datetime
from uuid import UUID, uuid4

import structlog
from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from bookrec.backpressure import OverloadError
from bookrec.config import get_settings
from bookrec.schemas import CreateTaskRequest, TaskCreatedResponse, TaskMessage, TaskResponse

router = APIRouter(prefix="/api/v1/tasks")
log = structlog.get_logger(__name__)


def _get_tracer(request: Request) -> trace.Tracer:
    telemetry = getattr(request.app.state, "telemetry", None)
    if telemetry is not None:
        return telemetry.tracer
    return trace.get_tracer("bookrec", "0.1.0")


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=TaskCreatedResponse,
)
async def create_task(
    body: CreateTaskRequest,
    request: Request,
    response: Response,
) -> TaskCreatedResponse | JSONResponse:
    settings = get_settings()
    gate = request.app.state.gate
    repository = request.app.state.repository
    broker = request.app.state.broker
    tracer = _get_tracer(request)
    current_span = trace.get_current_span()
    current_span.set_attribute("bookrec.user_id", body.user_id)
    current_span.set_attribute("bookrec.k", body.k)

    try:
        async with gate.try_reserve():
            task_id = uuid4()
            task_id_str = str(task_id)
            structlog.contextvars.bind_contextvars(task_id=task_id_str)
            current_span.set_attribute("bookrec.task_id", task_id_str)
            created_at = datetime.now(UTC)

            with tracer.start_as_current_span(
                "db.create_pending",
                attributes={
                    "db.system": "postgresql",
                    "db.operation": "INSERT",
                    "bookrec.task_id": task_id_str,
                    "bookrec.user_id": body.user_id,
                    "bookrec.k": body.k,
                },
            ):
                await repository.create_pending(
                    task_id=task_id,
                    user_id=body.user_id,
                    k=body.k,
                    created_at=created_at,
                )

            message = TaskMessage(
                task_id=task_id,
                user_id=body.user_id,
                k=body.k,
                created_at=created_at,
            )
            try:
                async with asyncio.timeout(settings.publish_timeout_seconds):
                    await broker.publish(
                        message.model_dump_json().encode("utf-8"),
                        topic=settings.kafka_tasks_topic,
                        key=task_id_str.encode("utf-8"),
                        headers={
                            "correlation_id": task_id_str,
                            "x-task-id": task_id_str,
                        },
                    )
            except Exception as exc:
                with tracer.start_as_current_span(
                    "db.delete_pending",
                    attributes={
                        "db.system": "postgresql",
                        "db.operation": "DELETE",
                        "bookrec.task_id": task_id_str,
                    },
                ):
                    await repository.delete_pending(task_id)
                retry_after = max(1, math.ceil(settings.publish_timeout_seconds))
                current_span.record_exception(exc)
                current_span.set_status(Status(StatusCode.ERROR, "Task broker is unavailable"))
                current_span.set_attribute("http.response.status_code", 503)
                current_span.set_attribute("bookrec.retry_after", retry_after)
                log.warning(
                    "task_publish_failed",
                    error=type(exc).__name__,
                    retry_after=retry_after,
                    exc_info=True,
                )
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    headers={"Retry-After": str(retry_after)},
                    content={"detail": "Task broker is unavailable"},
                )
    except OverloadError as exc:
        current_span.record_exception(exc)
        current_span.set_status(Status(StatusCode.ERROR, str(exc)))
        current_span.set_attribute("http.response.status_code", 503)
        current_span.set_attribute("bookrec.queue_depth", exc.queue_depth)
        current_span.set_attribute("bookrec.max_queue_depth", exc.max_queue_depth)
        current_span.set_attribute("bookrec.retry_after", exc.retry_after)
        log.warning(
            "task_shed",
            queue_depth=exc.queue_depth,
            max_queue_depth=exc.max_queue_depth,
            retry_after=exc.retry_after,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers={"Retry-After": str(exc.retry_after)},
            content={"detail": "Task queue is at capacity"},
        )

    log.info("task_accepted", user_id=body.user_id, k=body.k)
    response.headers["Location"] = f"/api/v1/tasks/{task_id}"
    return TaskCreatedResponse(
        task_id=task_id,
        user_id=body.user_id,
        k=body.k,
        status="PENDING",
        created_at=created_at,
    )


@router.get("/{task_id}", response_model=TaskResponse)
async def get_task(task_id: UUID, request: Request) -> TaskResponse:
    task_id_str = str(task_id)
    structlog.contextvars.bind_contextvars(task_id=task_id_str)
    trace.get_current_span().set_attribute("bookrec.task_id", task_id_str)
    task = await request.app.state.repository.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    return task
