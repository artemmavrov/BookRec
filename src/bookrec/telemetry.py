import asyncio
import ctypes
import logging
import os
import socket
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from faststream.kafka.opentelemetry import KafkaTelemetryMiddleware
from opentelemetry import context as otel_context
from opentelemetry import metrics, propagate, trace
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
    OTLPMetricExporter as GrpcMetricExporter,
)
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
    OTLPSpanExporter as GrpcSpanExporter,
)
from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
    OTLPMetricExporter as HttpMetricExporter,
)
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter as HttpSpanExporter,
)
from opentelemetry.instrumentation.asyncpg import AsyncPGInstrumentor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.metrics import Counter, Histogram, Meter, Observation, UpDownCounter
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanProcessor
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_OFF,
    ALWAYS_ON,
    ParentBased,
    Sampler,
    TraceIdRatioBased,
)
from opentelemetry.trace import Tracer
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

log = logging.getLogger(__name__)

INFERENCE_LATENCY_BUCKETS = (
    0.05,
    0.1,
    0.2,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.6,
    0.75,
    1.0,
    1.5,
    2.5,
    5.0,
)
API_LATENCY_BUCKETS = (
    0.002,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
)

_ASYNCPG_INSTRUMENTED = False


def read_process_rss_bytes() -> int:
    statm = Path("/proc/self/statm")
    if statm.exists():
        try:
            parts = statm.read_text(encoding="ascii").split()
            if len(parts) >= 2:
                return int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            return 0
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(),
                ctypes.byref(counters),
                counters.cb,
            ):
                return int(counters.WorkingSetSize)
        except Exception:
            return 0
    return 0


def build_sampler(
    sampler_name: str | None = None,
    sampler_arg: str | None = None,
) -> Sampler:
    raw_name = (
        sampler_name
        if sampler_name is not None
        else os.environ.get("OTEL_TRACES_SAMPLER", "parentbased_always_on")
    )
    name = raw_name.strip().lower()
    raw_arg = (
        sampler_arg if sampler_arg is not None else os.environ.get("OTEL_TRACES_SAMPLER_ARG", "1.0")
    )
    try:
        ratio = max(0.0, min(1.0, float(raw_arg)))
    except ValueError:
        ratio = 1.0

    samplers: dict[str, Sampler] = {
        "always_on": ALWAYS_ON,
        "always_off": ALWAYS_OFF,
        "traceidratio": TraceIdRatioBased(ratio),
        "parentbased_always_on": ParentBased(ALWAYS_ON),
        "parentbased_always_off": ParentBased(ALWAYS_OFF),
        "parentbased_traceidratio": ParentBased(TraceIdRatioBased(ratio)),
    }
    return samplers.get(name, ParentBased(ALWAYS_ON))


def _parse_resource_attributes_env(raw: str) -> dict[str, str]:
    attributes: dict[str, str] = {}
    for item in raw.split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key and value:
            attributes[key] = value
    return attributes


def build_resource(
    default_service_name: str,
    service_version: str = "0.1.0",
    environment: str = "local",
    instance_id: str | None = None,
) -> Resource:
    env_attrs = _parse_resource_attributes_env(os.environ.get("OTEL_RESOURCE_ATTRIBUTES", ""))
    resolved_service = (
        os.environ.get("OTEL_SERVICE_NAME") or env_attrs.get("service.name") or default_service_name
    )
    resolved_instance = (
        instance_id
        or env_attrs.get("service.instance.id")
        or os.environ.get("BOOKREC_INSTANCE_ID")
        or os.environ.get("HOSTNAME")
        or socket.gethostname()
    )
    attributes: dict[str, str] = {
        "service.version": service_version,
        "deployment.environment.name": environment,
        **env_attrs,
        "service.name": resolved_service,
        "service.instance.id": resolved_instance,
    }
    return Resource.create(attributes)


def build_metric_views() -> list[View]:
    return [
        View(
            instrument_name="bookrec_worker_inference_duration",
            aggregation=ExplicitBucketHistogramAggregation(INFERENCE_LATENCY_BUCKETS),
        ),
        View(
            instrument_name="bookrec_api_request_duration",
            aggregation=ExplicitBucketHistogramAggregation(API_LATENCY_BUCKETS),
        ),
    ]


@dataclass(frozen=True)
class BookRecMetrics:
    api_requests: Counter
    api_request_duration: Histogram
    source_published: Counter
    source_broker_rejections: Counter
    source_wait_seconds: Counter
    worker_tasks: Counter
    worker_inference_duration: Histogram
    worker_tasks_in_flight: UpDownCounter
    worker_retries: Counter


def create_metrics(meter: Meter) -> BookRecMetrics:
    def _observe_rss(_options: Any) -> Iterable[Observation]:
        yield Observation(read_process_rss_bytes())

    meter.create_observable_gauge(
        name="process_resident_memory",
        callbacks=[_observe_rss],
        unit="By",
        description="Process resident set size in bytes",
    )
    return BookRecMetrics(
        api_requests=meter.create_counter(
            name="bookrec_api_requests",
            unit="{request}",
            description="Total HTTP requests handled by BookRec API",
        ),
        api_request_duration=meter.create_histogram(
            name="bookrec_api_request_duration",
            unit="s",
            description="Duration of HTTP requests handled by BookRec API",
        ),
        source_published=meter.create_counter(
            name="bookrec_source_published",
            unit="{task}",
            description="Total tasks published by batch source",
        ),
        source_broker_rejections=meter.create_counter(
            name="bookrec_source_broker_rejections",
            unit="{rejection}",
            description="Total queue-full backpressure rejections seen by source",
        ),
        source_wait_seconds=meter.create_counter(
            name="bookrec_source_wait_seconds",
            unit="s",
            description="Cumulative seconds spent waiting in source backpressure backoff",
        ),
        worker_tasks=meter.create_counter(
            name="bookrec_worker_tasks",
            unit="{task}",
            description="Total tasks processed by worker grouped by outcome",
        ),
        worker_inference_duration=meter.create_histogram(
            name="bookrec_worker_inference_duration",
            unit="s",
            description="MLflow model inference duration in seconds",
        ),
        worker_tasks_in_flight=meter.create_up_down_counter(
            name="bookrec_worker_tasks_in_flight",
            unit="{task}",
            description="Number of tasks currently in progress inside worker",
        ),
        worker_retries=meter.create_counter(
            name="bookrec_worker_retries",
            unit="{retry}",
            description="Total task redelivery retries published by worker",
        ),
    )


class TelemetryRuntime:
    def __init__(
        self,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        service_name: str,
        enabled: bool,
    ) -> None:
        self.tracer_provider = tracer_provider
        self.meter_provider = meter_provider
        self.service_name = service_name
        self.enabled = enabled
        self.tracer: Tracer = tracer_provider.get_tracer("bookrec", "0.1.0")
        self.meter: Meter = meter_provider.get_meter("bookrec", "0.1.0")
        self.metrics: BookRecMetrics = create_metrics(self.meter)

    def kafka_middleware(self) -> KafkaTelemetryMiddleware:
        return KafkaTelemetryMiddleware(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
            include_messages_counters=True,
        )

    def instrument_fastapi(self, app: Any) -> None:
        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
            excluded_urls="/healthz,/metrics",
        )

    def force_flush(self, timeout_millis: int = 3000) -> None:
        try:
            self.tracer_provider.force_flush(timeout_millis)
        except Exception:
            log.debug("tracer_flush_failed", exc_info=True)
        try:
            self.meter_provider.force_flush(timeout_millis)
        except Exception:
            log.debug("meter_flush_failed", exc_info=True)

    def shutdown(self) -> None:
        self.force_flush()
        try:
            self.tracer_provider.shutdown()
        except Exception:
            log.debug("tracer_shutdown_failed", exc_info=True)
        try:
            self.meter_provider.shutdown()
        except Exception:
            log.debug("meter_shutdown_failed", exc_info=True)


def _is_sdk_disabled() -> bool:
    return os.environ.get("OTEL_SDK_DISABLED", "").strip().lower() == "true"


def _otlp_timeout_seconds() -> float:
    raw = os.environ.get("OTEL_EXPORTER_OTLP_TIMEOUT", "2")
    try:
        return max(0.5, float(raw))
    except ValueError:
        return 2.0


def _metric_export_interval_ms() -> int:
    raw = os.environ.get("OTEL_METRIC_EXPORT_INTERVAL", "5000")
    try:
        return max(1000, int(raw))
    except ValueError:
        return 5000


def _build_otlp_exporters(endpoint: str) -> tuple[Any, Any]:
    protocol = os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc").strip().lower()
    timeout = _otlp_timeout_seconds()
    if protocol in {"http/protobuf", "http"}:
        base = endpoint.rstrip("/")
        return (
            HttpSpanExporter(endpoint=f"{base}/v1/traces", timeout=timeout),
            HttpMetricExporter(endpoint=f"{base}/v1/metrics", timeout=timeout),
        )
    insecure = not endpoint.lower().startswith("https://")
    return (
        GrpcSpanExporter(endpoint=endpoint, insecure=insecure, timeout=timeout),
        GrpcMetricExporter(endpoint=endpoint, insecure=insecure, timeout=timeout),
    )


def ensure_asyncpg_instrumented() -> None:
    global _ASYNCPG_INSTRUMENTED
    if _ASYNCPG_INSTRUMENTED:
        return
    AsyncPGInstrumentor().instrument()
    _ASYNCPG_INSTRUMENTED = True


def setup_telemetry(
    default_service_name: str,
    service_version: str = "0.1.0",
    environment: str = "local",
    instance_id: str | None = None,
    span_processors: list[SpanProcessor] | None = None,
    metric_readers: list[MetricReader] | None = None,
    set_global: bool = True,
    instrument_db: bool = True,
) -> TelemetryRuntime:
    propagate.set_global_textmap(
        CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])
    )
    resource = build_resource(
        default_service_name=default_service_name,
        service_version=service_version,
        environment=environment,
        instance_id=instance_id,
    )
    disabled = _is_sdk_disabled()
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    sampler = ALWAYS_OFF if disabled else build_sampler()

    processors: list[SpanProcessor] = list(span_processors or [])
    readers: list[MetricReader] = list(metric_readers or [])
    if not disabled and endpoint and not processors and not readers:
        span_exporter, metric_exporter = _build_otlp_exporters(endpoint)
        processors.append(BatchSpanProcessor(span_exporter))
        readers.append(
            PeriodicExportingMetricReader(
                metric_exporter,
                export_interval_millis=_metric_export_interval_ms(),
            )
        )

    tracer_provider = TracerProvider(resource=resource, sampler=sampler)
    for processor in processors:
        tracer_provider.add_span_processor(processor)

    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=readers,
        views=build_metric_views(),
    )

    if set_global:
        if not isinstance(trace.get_tracer_provider(), TracerProvider):
            trace.set_tracer_provider(tracer_provider)
        if not isinstance(metrics.get_meter_provider(), MeterProvider):
            metrics.set_meter_provider(meter_provider)

    if instrument_db and not disabled:
        ensure_asyncpg_instrumented()

    service_name = str(resource.attributes.get("service.name", default_service_name))
    return TelemetryRuntime(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        service_name=service_name,
        enabled=not disabled,
    )


async def run_in_executor_with_context[T](
    loop: asyncio.AbstractEventLoop,
    executor: Executor | None,
    func: Callable[..., T],
    *args: Any,
) -> T:
    captured_context = otel_context.get_current()

    def _run() -> T:
        token = otel_context.attach(captured_context)
        try:
            return func(*args)
        finally:
            otel_context.detach(token)

    return await loop.run_in_executor(executor, _run)
