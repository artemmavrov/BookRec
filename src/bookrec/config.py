import socket
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SETTINGS_CONFIG = SettingsConfigDict(env_file=".env", env_prefix="BOOKREC_", extra="ignore")


class LoggingSettings(BaseSettings):
    model_config = SETTINGS_CONFIG

    log_level: str = Field(
        default="INFO",
        validation_alias=AliasChoices("LOG_LEVEL", "BOOKREC_LOG_LEVEL"),
    )
    log_json: bool = True
    service_name: str = Field(
        default="bookrec-api",
        validation_alias=AliasChoices("OTEL_SERVICE_NAME", "BOOKREC_SERVICE_NAME"),
    )
    service_version: str = Field(
        default="0.1.0",
        validation_alias=AliasChoices("BOOKREC_SERVICE_VERSION", "APP_VERSION"),
    )
    environment: str = Field(
        default="local",
        validation_alias=AliasChoices("BOOKREC_ENVIRONMENT", "DEPLOYMENT_ENVIRONMENT"),
    )
    instance_id: str = Field(
        default_factory=socket.gethostname,
        validation_alias=AliasChoices("BOOKREC_INSTANCE_ID", "HOSTNAME"),
    )


class KafkaSettings(LoggingSettings):
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_tasks_topic: str = "bookrec.tasks"
    kafka_dlq_topic: str = "bookrec.tasks.dlq"
    kafka_consumer_group: str = "bookrec-workers"
    kafka_num_partitions: int = Field(default=8, ge=1)
    max_queue_depth: int = Field(default=40, ge=0)
    worker_concurrency: int = Field(default=4, ge=1)
    prefetch_count: int = Field(default=4, ge=1)
    inference_delay_seconds: float = Field(default=0.4, ge=0.0)


class Settings(KafkaSettings):
    database_dsn: str
    health_check_timeout: float = Field(default=2.0, gt=0.0)
    publish_timeout_seconds: float = Field(default=3.0, gt=0.0)


class WorkerSettings(KafkaSettings):
    service_name: str = Field(
        default="bookrec-worker",
        validation_alias=AliasChoices("OTEL_SERVICE_NAME", "BOOKREC_SERVICE_NAME"),
    )
    database_dsn: str
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_model_name: str = "bookrec-recommender"
    mlflow_model_alias: str = "champion"
    max_retries: int = Field(default=3, ge=0)
    retry_backoff_seconds: float = Field(default=0.2, ge=0.0)
    worker_host: str = "127.0.0.1"
    worker_port: int = Field(default=8001, ge=1, le=65535)
    shutdown_timeout_seconds: float = Field(default=30.0, gt=0.0)


class SourceSettings(KafkaSettings):
    service_name: str = Field(
        default="bookrec-source",
        validation_alias=AliasChoices("OTEL_SERVICE_NAME", "BOOKREC_SERVICE_NAME"),
    )
    source_file: Path = Path("../data/ratings.csv")
    source_limit: int = Field(default=200, ge=1)
    source_default_k: int = Field(default=10, ge=1, le=100)
    backoff_base_seconds: float = Field(default=0.05, gt=0.0)
    backoff_max_seconds: float = Field(default=1.0, gt=0.0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
