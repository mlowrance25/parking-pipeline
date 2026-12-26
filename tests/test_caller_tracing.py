"""The LLM caller sends tags, token usage and model parameters to LangFuse (real SDK, no network)."""
import os, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
os.environ.update(LANGFUSE_PUBLIC_KEY="pk-lf-test", LANGFUSE_SECRET_KEY="sk-lf-test",
                  LANGFUSE_HOST="http://127.0.0.1:9")


class _R:
    usage = types.SimpleNamespace(prompt_tokens=1200, completion_tokens=340)
    choices = [types.SimpleNamespace(message=types.SimpleNamespace(content='{"signs":[]}'),
                                     finish_reason="stop")]


def test_tags_and_usage(monkeypatch):
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from langfuse import Langfuse
    import huggingface_hub
    import label_app as la
    monkeypatch.setattr(huggingface_hub, "InferenceClient",
                        lambda model: types.SimpleNamespace(chat_completion=lambda **k: _R))
    lf = Langfuse()
    exp = InMemorySpanExporter()
    lf._resources.tracer_provider.add_span_processor(SimpleSpanProcessor(exp))
    monkeypatch.setattr(la, "_langfuse", lambda: lf)
    _, meta = la.make_caller("org/model")("hello")
    assert meta["input_tokens"] == 1200 and meta["output_tokens"] == 340 and meta["trace_id"]
    a = dict(exp.get_finished_spans()[-1].attributes)
    assert a["langfuse.observation.usage_details"] == '{"input": 1200, "output": 340}'
    assert "project:parking-pipeline" in a["langfuse.trace.tags"]
    assert a["langfuse.trace.metadata.task_family"] == '"typed_spans"'
