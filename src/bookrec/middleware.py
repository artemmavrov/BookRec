import logging
import time
import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import Request, Response

log = structlog.get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
QUIET_PATHS = frozenset({"/healthz", "/metrics"})


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def _route_template(request: Request) -> str:
    route = request.scope.get("route")
    path_template = getattr(route, "path", None)
    if isinstance(path_template, str) and path_template:
        return path_template
    return "unmatched"


def _record_api_metrics(
    request: Request,
    status_code: int,
    duration_seconds: float,
) -> None:
    telemetry = getattr(request.app.state, "telemetry", None)
    if telemetry is None:
        return
    route = _route_template(request)
    if route in QUIET_PATHS:
        return
    attributes = {
        "method": request.method,
        "route": route,
        "status_code": str(status_code),
    }
    telemetry.metrics.api_requests.add(1, attributes)
    telemetry.metrics.api_request_duration.record(duration_seconds, attributes)


async def request_logging(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    request_id = request.headers.get(REQUEST_ID_HEADER, "")[:128] or uuid.uuid4().hex
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        request_id=request_id, method=request.method, path=request.url.path
    )
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        duration_seconds = time.perf_counter() - started
        _record_api_metrics(request, 500, duration_seconds)
        log.exception("request_failed", duration_ms=round(duration_seconds * 1000, 2))
        structlog.contextvars.clear_contextvars()
        raise

    duration_seconds = time.perf_counter() - started
    _record_api_metrics(request, response.status_code, duration_seconds)
    response.headers[REQUEST_ID_HEADER] = request_id
    level = logging.DEBUG if request.url.path in QUIET_PATHS else logging.INFO
    log.log(
        level,
        "request_completed",
        status_code=response.status_code,
        duration_ms=round(duration_seconds * 1000, 2),
    )
    structlog.contextvars.clear_contextvars()
    return response
