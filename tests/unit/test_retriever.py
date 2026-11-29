import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from pydantic import ValidationError
from raglineage import RagLineage

from langchain_raglineage import RAGLineageRetriever, RetrievalFilters
from langchain_raglineage.exceptions import (
    DatasetNotBuiltError,
    DatasetVersionError,
    HistoricalRetrievalUnsupportedError,
    ProvenanceError,
    RetrievalError,
)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
def test_invalid_k(engine, top_k):
    with pytest.raises(ValidationError):
        RAGLineageRetriever(engine=engine, top_k=top_k)
    with pytest.raises(ValidationError):
        RAGLineageRetriever(engine=engine).invoke("refund", top_k=top_k)


def test_constructor_and_errors(engine, tmp_path, monkeypatch):
    with pytest.raises(ValidationError):
        RAGLineageRetriever(engine="wrong")
    with pytest.raises(ValidationError):
        RetrievalFilters(customer_id="unsupported")
    with pytest.raises(ValidationError):
        RetrievalFilters(min_score=float("nan"))
    with pytest.raises(DatasetNotBuiltError):
        RAGLineageRetriever(engine=RagLineage(tmp_path)).invoke("refund")
    retriever = RAGLineageRetriever(engine=engine)
    for query in ["", " ", None, 3]:
        with pytest.raises(ValueError):
            retriever.invoke(query)
    monkeypatch.setattr(engine, "retrieve", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(RetrievalError) as caught:
        retriever.invoke("refund")
    assert isinstance(caught.value.__cause__, OSError)


def test_sync_and_supported_filters(engine):
    retriever = RAGLineageRetriever(engine=engine, top_k=3)
    docs = retriever.invoke("policy")
    assert len(docs) == 3 and len(retriever.invoke("policy", top_k=1)) == 1
    assert retriever.top_k == 3
    for doc in docs:
        node = engine.graph.get_node(doc.id)
        assert doc.metadata["content_hash"] == node.content_hash
    uri = str(engine.source / "policy-0.txt")
    filtered = RAGLineageRetriever(engine=engine, filters=RetrievalFilters(source_uri=uri))
    assert [d.metadata["source"] for d in filtered.invoke("refund")] == [uri]
    assert RAGLineageRetriever(engine=engine, filters={"source_type": "pdf"}).invoke("refund") == []
    assert RAGLineageRetriever(engine=engine, filters={"min_score": 1.1}).invoke("refund") == []


def test_dataset_versions(engine):
    assert RAGLineageRetriever(engine=engine, dataset_version="v1").invoke("refund")
    with pytest.raises(DatasetVersionError):
        RAGLineageRetriever(engine=engine, dataset_version="unknown").invoke("refund")
    engine.update("v2")
    with pytest.raises(HistoricalRetrievalUnsupportedError):
        RAGLineageRetriever(engine=engine, dataset_version="v1").invoke("refund")
    assert {
        d.metadata["dataset_version"]
        for d in RAGLineageRetriever(engine=engine, dataset_version="v2").invoke("refund")
    } == {"v2"}


def test_missing_node_is_not_silently_ignored(engine, monkeypatch):
    monkeypatch.setattr(engine.graph, "get_node", lambda _: None)
    with pytest.raises(ProvenanceError):
        RAGLineageRetriever(engine=engine).invoke("refund")


async def test_async_equivalence_and_event_loop_responsive(engine, monkeypatch):
    original = engine.retrieve
    threads = []

    def slow(*args, **kwargs):
        threads.append(threading.get_ident())
        time.sleep(0.08)
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "retrieve", slow)
    retriever = RAGLineageRetriever(engine=engine)
    task = asyncio.create_task(retriever.ainvoke("refund"))
    await asyncio.sleep(0.01)
    assert not task.done()
    docs = await task
    assert threads[0] != threading.get_ident()
    assert docs == retriever.invoke("refund")
    assert await retriever.abatch(["refund", "warranty"]) == retriever.batch(["refund", "warranty"])


def test_shared_engine_serializes_adapters(engine, monkeypatch):
    original = engine.retrieve
    active = 0
    maximum = 0

    def slow(*args, **kwargs):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        time.sleep(0.01)
        try:
            return original(*args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(engine, "retrieve", slow)
    retrievers = [RAGLineageRetriever(engine=engine) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert all(executor.map(lambda r: r.invoke("refund"), retrievers))
    assert maximum == 1


async def test_callbacks_and_runnable_apis(engine):
    class Recorder(BaseCallbackHandler):
        def __init__(self):
            self.started = 0
            self.ended = 0

        def on_retriever_start(self, *args, **kwargs):
            self.started += 1

        def on_retriever_end(self, documents, **kwargs):
            assert documents[0].metadata["lineage_id"]
            self.ended += 1

    cb = Recorder()
    retriever = RAGLineageRetriever(engine=engine).with_config(callbacks=[cb], tags=["test"])
    assert retriever.invoke("refund")
    assert await retriever.ainvoke("refund")
    assert cb.started == cb.ended == 2
    events = [e async for e in retriever.astream_events("refund", version="v2")]
    assert {e["event"] for e in events} >= {"on_retriever_start", "on_retriever_end"}
    assert len(list(retriever.stream("refund"))) == 1
