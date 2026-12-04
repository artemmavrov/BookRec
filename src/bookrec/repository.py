import json
from datetime import datetime
from typing import Any
from uuid import UUID

import asyncpg

from bookrec.schemas import RecommendationItem, TaskResponse

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inference_tasks (
    task_id UUID PRIMARY KEY,
    user_id BIGINT NOT NULL,
    k INTEGER NOT NULL CHECK (k BETWEEN 1 AND 100),
    status TEXT NOT NULL CHECK (status IN ('PENDING', 'COMPLETED', 'FAILED')),
    model_version TEXT,
    recommendations JSONB,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    processing_time_ms DOUBLE PRECISION
)
"""

CREATE_PENDING_SQL = """
INSERT INTO inference_tasks (task_id, user_id, k, status, created_at)
VALUES ($1, $2, $3, 'PENDING', $4)
"""

DELETE_PENDING_SQL = """
DELETE FROM inference_tasks
WHERE task_id = $1 AND status = 'PENDING'
"""

SAVE_COMPLETED_SQL = """
INSERT INTO inference_tasks (
    task_id,
    user_id,
    k,
    status,
    model_version,
    recommendations,
    created_at,
    completed_at,
    processing_time_ms
)
VALUES ($1, $2, $3, 'COMPLETED', $4, $5::jsonb, $6, NOW(), $7)
ON CONFLICT (task_id) DO UPDATE SET
    status = 'COMPLETED',
    model_version = EXCLUDED.model_version,
    recommendations = EXCLUDED.recommendations,
    error = NULL,
    completed_at = EXCLUDED.completed_at,
    processing_time_ms = EXCLUDED.processing_time_ms
WHERE inference_tasks.status = 'PENDING'
RETURNING task_id
"""

SAVE_FAILED_SQL = """
INSERT INTO inference_tasks (
    task_id,
    user_id,
    k,
    status,
    error,
    created_at,
    completed_at
)
VALUES ($1, $2, $3, 'FAILED', $4, $5, NOW())
ON CONFLICT (task_id) DO UPDATE SET
    status = 'FAILED',
    error = EXCLUDED.error,
    completed_at = EXCLUDED.completed_at
WHERE inference_tasks.status = 'PENDING'
RETURNING task_id
"""

IS_TERMINAL_SQL = """
SELECT status IN ('COMPLETED', 'FAILED')
FROM inference_tasks
WHERE task_id = $1
"""

GET_TASK_SQL = """
SELECT
    task_id,
    user_id,
    k,
    status,
    model_version,
    recommendations,
    error,
    created_at,
    completed_at,
    processing_time_ms
FROM inference_tasks
WHERE task_id = $1
"""


class TaskRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def ensure_schema(self) -> None:
        await self._pool.execute(SCHEMA_SQL)

    async def create_pending(
        self,
        task_id: UUID,
        user_id: int,
        k: int,
        created_at: datetime,
    ) -> None:
        await self._pool.execute(CREATE_PENDING_SQL, task_id, user_id, k, created_at)

    async def delete_pending(self, task_id: UUID) -> None:
        await self._pool.execute(DELETE_PENDING_SQL, task_id)

    async def is_terminal(self, task_id: UUID) -> bool:
        result = await self._pool.fetchval(IS_TERMINAL_SQL, task_id)
        return bool(result)

    async def save_completed(
        self,
        task_id: UUID,
        user_id: int,
        k: int,
        created_at: datetime,
        model_version: str,
        recommendations: list[dict[str, Any]],
        processing_time_ms: float,
    ) -> bool:
        updated = await self._pool.fetchval(
            SAVE_COMPLETED_SQL,
            task_id,
            user_id,
            k,
            model_version,
            json.dumps(recommendations),
            created_at,
            processing_time_ms,
        )
        return updated is not None

    async def save_failed(
        self,
        task_id: UUID,
        user_id: int,
        k: int,
        created_at: datetime,
        error: str,
    ) -> bool:
        updated = await self._pool.fetchval(
            SAVE_FAILED_SQL,
            task_id,
            user_id,
            k,
            error,
            created_at,
        )
        return updated is not None

    async def get_task(self, task_id: UUID) -> TaskResponse | None:
        row = await self._pool.fetchrow(GET_TASK_SQL, task_id)
        if row is None:
            return None
        raw_recommendations = row["recommendations"]
        items: list[RecommendationItem] | None = None
        if raw_recommendations is not None:
            parsed = (
                json.loads(raw_recommendations)
                if isinstance(raw_recommendations, str)
                else raw_recommendations
            )
            items = [RecommendationItem.model_validate(item) for item in parsed]
        return TaskResponse(
            task_id=row["task_id"],
            user_id=row["user_id"],
            k=row["k"],
            status=row["status"],
            model_version=row["model_version"],
            recommendations=items,
            error=row["error"],
            created_at=row["created_at"],
            completed_at=row["completed_at"],
            processing_time_ms=row["processing_time_ms"],
        )
