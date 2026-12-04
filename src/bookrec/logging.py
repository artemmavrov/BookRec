import logging
import os
import re
import socket
import sys
from typing import Any

import structlog
from opentelemetry import trace

HANDLER_NAME = "bookrec-structlog"
REDACTED = "***"
URI_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/@\s]+:)([^@\s]+)(@)")
SENSITIVE_KEY_TOKENS = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "private_key",
)
NOISY_LOGGERS = (
    "aiokafka.conn",
    "aiokafka.consumer.fetcher",
    "aiokafka.consumer.group_coordinator",
    "urllib3",
)


def mask_uri_credentials(value: str) -> str:
    return URI_CREDENTIALS_RE.sub(rf"\1{REDACTED}\3", value)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(token in lowered for token in SENSITIVE_KEY_TOKENS)


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return mask_uri_credentials(value)
    if isinstance(value, dict):
        return {
            k: REDACTED if _is_sensitive_key(str(k)) else _sanitize_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_value(item) for item in value)
    return value


def redact_sensitive_data(
    _logger: Any,
    _method_name: str,
    event_dict: structlog.typing.EventDict,
) -> structlog.typing.EventDict:
    sanitized: structlog.typing.EventDict = {}
    for key, value in event_dict.items():
        if _is_sensitive_key(key):
            sanitized[key] = REDACTED
        else:
            sanitized[key] = _sanitize_value(value)
    return sanitized


def add_opentelemetry_context(
    _logger: Any,
    _method_name: str,
    event_dict: structlog.typing.EventDict,
) -> structlog.typing.EventDict:
    span = trace.get_current_span()
    span_context = span.get_span_context() if span is not None else None
    if span_context is not None and span_context.is_valid:
        event_dict.setdefault("trace_id", f"{span_context.trace_id:032x}")
        event_dict.setdefault("span_id", f"{span_context.span_id:016x}")
    return event_dict


def make_service_context_processor(
    service: str,
    env: str,
    instance: str,
) -> structlog.typing.Processor:
    def _add_service_context(
        _logger: Any,
        _method_name: str,
        event_dict: structlog.typing.EventDict,
    ) -> structlog.typing.EventDict:
        event_dict.setdefault("service", service)
        event_dict.setdefault("env", env)
        event_dict.setdefault("instance", instance)
        return event_dict

    return _add_service_context


def configure_logging(
    level: str = "INFO",
    json_logs: bool = True,
    service: str | None = None,
    env: str | None = None,
    instance: str | None = None,
) -> None:
    resolved_service = (
        service or os.environ.get("OTEL_SERVICE_NAME") or os.environ.get("BOOKREC_SERVICE_NAME")
    ) or "bookrec-api"
    resolved_env = (
        env or os.environ.get("BOOKREC_ENVIRONMENT") or os.environ.get("DEPLOYMENT_ENVIRONMENT")
    ) or "local"
    resolved_instance = (
        instance or os.environ.get("BOOKREC_INSTANCE_ID") or os.environ.get("HOSTNAME")
    ) or socket.gethostname()

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        make_service_context_processor(resolved_service, resolved_env, resolved_instance),
        add_opentelemetry_context,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        redact_sensitive_data,
    ]
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.EventRenamer("message"),
            renderer,
        ],
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.set_name(HANDLER_NAME)
    handler.setFormatter(formatter)

    resolved_level = level.upper()
    root = logging.getLogger()
    root.handlers = [h for h in root.handlers if h.get_name() != HANDLER_NAME]
    root.addHandler(handler)
    root.setLevel(resolved_level)

    for name in ("uvicorn", "uvicorn.error", "faststream", "faststream.access"):
        lib_logger = logging.getLogger(name)
        lib_logger.handlers.clear()
        lib_logger.propagate = True

    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = False

    if resolved_level != "DEBUG":
        for noisy_name in NOISY_LOGGERS:
            logging.getLogger(noisy_name).setLevel(logging.WARNING)
