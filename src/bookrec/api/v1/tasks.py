import asyncio
import math
from datetime import UTC, datetime
from uuid import UUID, uuid4

import structlog
from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from bookrec.backpressure import OverloadError
from bookrec.config import get_settings
from bookrec.schemas import CreateTaskRequest, TaskCreatedResponse, TaskMessage, TaskResponse

router = APIRouter(prefix="/api/v1/tasks")
log = structlog.get_logger(__name__)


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

    try:
        async with gate.try_reserve():
            task_id = uuid4()
            created_at = datetime.now(UTC)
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
                        key=str(task_id).encode("utf-8"),
                    )
            except Exception as exc:
                await repository.delete_pending(task_id)
                retry_after = max(1, math.ceil(settings.publish_timeout_seconds))
                log.warning(
                    "task_publish_failed",
                    task_id=str(task_id),
                    error=type(exc).__name__,
                    retry_after=retry_after,
                )
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    headers={"Retry-After": str(retry_after)},
                    content={"detail": "Task broker is unavailable"},
                )
    except OverloadError as exc:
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
    task = await request.app.state.repository.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    return task
