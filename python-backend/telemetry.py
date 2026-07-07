from __future__ import annotations

_configured = False


def configure_telemetry() -> None:
    """Bootstrap OpenTelemetry tracing for the OpenAI Agents SDK.

    Replaces the SDK's default OpenAI-backend exporter with an OTel
    TracerProvider that ships GenAI-convention spans to an OTLP endpoint.

    All tunables (endpoint, content capture, service name, metrics) are
    read from standard ``OTEL_*`` environment variables — load a ``.env``
    file *before* calling this function so the values are in ``os.environ``.
    """
    global _configured
    if _configured:
        return
    _configured = True

    from agents import set_trace_processors
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.openai_agents import OpenAIAgentsInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(
        resource=Resource.create({"service.name": "airline-agents-backend"}),
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)

    set_trace_processors([])

    OpenAIAgentsInstrumentor().instrument(tracer_provider=provider)
