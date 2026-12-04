from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

TaskStatus = Literal["PENDING", "COMPLETED", "FAILED"]


class CreateTaskRequest(BaseModel):
    user_id: int = Field(strict=True, ge=-(2**63), le=2**63 - 1)
    k: int = Field(default=10, strict=True, ge=1, le=100)


class TaskMessage(BaseModel):
    task_id: UUID
    user_id: int = Field(strict=True, ge=-(2**63), le=2**63 - 1)
    k: int = Field(default=10, strict=True, ge=1, le=100)
    created_at: datetime
    simulate_failure: bool = False


class RecommendationItem(BaseModel):
    user_id: int
    rank: int
    book_id: int
    title: str | None = None
    authors: str | None = None
    score: float
    cold_start: bool


class TaskCreatedResponse(BaseModel):
    task_id: UUID
    user_id: int
    k: int
    status: TaskStatus
    created_at: datetime


class TaskResponse(BaseModel):
    task_id: UUID
    user_id: int
    k: int
    status: TaskStatus
    model_version: str | None = None
    recommendations: list[RecommendationItem] | None = None
    error: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
    processing_time_ms: float | None = None
