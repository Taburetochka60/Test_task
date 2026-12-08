import os
from contextlib import contextmanager

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor


@contextmanager
def file_tracer(path):
    """OpenTelemetry tracer that writes one JSON span per line to `path` (run → tick → agent.step → llm/tool).
    With OTEL_EXPORTER_OTLP_ENDPOINT set (e.g. a local Jaeger, http://localhost:4318) it also sends them there."""
    with open(path, "w", encoding="utf-8") as out:
        provider = TracerProvider(resource=Resource.create({"service.name": "picos-trip"}))
        provider.add_span_processor(SimpleSpanProcessor(
            ConsoleSpanExporter(out=out, formatter=lambda span: span.to_json(indent=None) + "\n")))
        if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        try:
            yield provider.get_tracer("picos_trip")
        finally:
            provider.shutdown()  # flushes the OTLP batch too
