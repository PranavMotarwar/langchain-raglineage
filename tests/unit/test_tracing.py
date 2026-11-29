import json

import langsmith as ls
import pytest
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.langchain import LangChainTracer
from langsmith.run_trees import RunTree
from pydantic import ValidationError

from langchain_raglineage import RAGLineageRetriever, TraceOptions
from langchain_raglineage.tracing import safe_callback_config, trace_payload


@pytest.fixture
def sdk_recording(monkeypatch):
    """Use real SDK context/RunTree APIs, replacing only transport boundaries."""
    posted, patched = [], []
    monkeypatch.setattr(RunTree, "post", lambda self, **kwargs: posted.append(self))
    monkeypatch.setattr(RunTree, "patch", lambda self, **kwargs: patched.append(self))
    client = ls.Client(
        api_url="https://example.invalid", api_key="test-only", auto_batch_tracing=False
    )
    yield client, posted, patched
    client.close()


def test_disabled_even_with_ambient_tracing(engine, sdk_recording, monkeypatch):
    client, posted, patched = sdk_recording
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    with ls.tracing_context(enabled=True, client=client):
        docs = RAGLineageRetriever(engine=engine).invoke("sensitive question")
    assert docs and not posted and not patched


def test_summary_only_and_nested_single_span(engine, sdk_recording):
    client, posted, patched = sdk_recording
    options = TraceOptions(enabled=True, client=client)
    with ls.tracing_context(enabled=True, client=client, metadata={"secret": "hidden"}):
        with ls.trace("Parent", inputs={}):
            docs = RAGLineageRetriever(engine=engine, tracing=options).invoke("private question")
    retrieval = [r for r in posted if r.run_type == "retriever"]
    assert len(retrieval) == 1
    run = retrieval[0]
    assert run.parent_run_id == posted[0].id
    assert run.inputs == {}
    assert run.outputs["document_count"] == len(docs)
    payload = json.dumps({"inputs": run.inputs, "outputs": run.outputs, "extra": run.extra})
    for secret in [
        "private question",
        "policy-0.txt",
        "hidden",
        docs[0].page_content,
        docs[0].metadata["lineage_id"],
        docs[0].metadata["content_hash"],
    ]:
        assert secret not in payload
    assert run in patched


async def test_async_trace_and_allowlist(engine, sdk_recording):
    client, posted, _ = sdk_recording
    options = TraceOptions(
        enabled=True, client=client, metadata_fields=("lineage_id", "source_ref")
    )
    docs = await RAGLineageRetriever(engine=engine, tracing=options).ainvoke("refund", top_k=1)
    assert len(posted) == 1
    assert posted[0].outputs["documents"] == [
        {
            "lineage_id": docs[0].metadata["lineage_id"],
            "source_ref": docs[0].metadata["source_ref"],
        }
    ]
    assert "page_content" not in json.dumps(posted[0].outputs)


def test_explicit_content_query_and_configuration(engine, sdk_recording):
    client, posted, _ = sdk_recording
    with pytest.raises(ValidationError):
        TraceOptions(enabled=True)
    with pytest.raises(ValidationError):
        TraceOptions(metadata_fields=("arbitrary_secret",))
    options = TraceOptions(enabled=True, client=client, include_query=True, include_content=True)
    docs = RAGLineageRetriever(engine=engine, tracing=options).invoke("refund")
    assert posted[0].inputs == {"query": "refund"}
    assert posted[0].outputs["documents"][0]["page_content"] == docs[0].page_content
    assert "client" not in options.model_dump()
    assert trace_payload([], "v1", TraceOptions())["version_consistency"] == "unknown"


def test_errors_do_not_transmit_original_exception(engine, sdk_recording, monkeypatch):
    client, posted, _ = sdk_recording

    def fail(*args, **kwargs):
        raise OSError("PRIVATE_PATH PRIVATE_QUERY")

    monkeypatch.setattr(engine, "retrieve", fail)
    with pytest.raises(RuntimeError):
        RAGLineageRetriever(
            engine=engine, tracing=TraceOptions(enabled=True, client=client)
        ).invoke("SECRET")
    assert len(posted) == 1
    assert posted[0].error == "RAGLineage retrieval failed (details withheld)"
    assert "PRIVATE" not in json.dumps(posted[0].model_dump(), default=str)


def test_existing_langchain_tracer_not_duplicated(engine, sdk_recording, monkeypatch):
    client, posted, _ = sdk_recording
    tracer = LangChainTracer(client=client)
    config = {"callbacks": [tracer]}
    assert safe_callback_config(config)["callbacks"] == []
    assert config["callbacks"] == [tracer]
    retriever = RAGLineageRetriever(
        engine=engine, tracing=TraceOptions(enabled=True, client=client)
    )
    # Real LC parent context and callback inheritance; mocked client writes.
    monkeypatch.setattr(ls.Client, "create_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(ls.Client, "update_run", lambda *args, **kwargs: None)
    chain = RunnableLambda(lambda q: q) | retriever
    with ls.tracing_context(enabled=True, client=client):
        assert chain.invoke("refund", config=config)
    assert len([r for r in posted if r.run_type == "retriever"]) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_langchain_tracing_context_is_suppressed(
    engine, sdk_recording, monkeypatch, enabled
):
    from langchain_core.tracers.context import tracing_v2_callback_var, tracing_v2_enabled

    client, posted, _ = sdk_recording
    writes = []
    monkeypatch.setattr(ls.Client, "create_run", lambda *a, **k: writes.append(k))
    monkeypatch.setattr(ls.Client, "update_run", lambda *a, **k: writes.append(k))
    with tracing_v2_enabled(client=client) as ambient:
        retriever = RAGLineageRetriever(
            engine=engine, tracing=TraceOptions(enabled=enabled, client=client)
        )
        assert retriever.invoke("private question")
        assert tracing_v2_callback_var.get() is ambient
    assert len(posted) == int(enabled)
    assert writes == []
