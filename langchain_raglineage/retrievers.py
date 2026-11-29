"""LangChain retriever backed by a built RAGLineage engine."""

import asyncio
import threading
from typing import Any
from weakref import WeakKeyDictionary

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from pydantic import ConfigDict, Field, PositiveInt, TypeAdapter
from raglineage import RagLineage

from langchain_raglineage.documents import hit_to_document
from langchain_raglineage.exceptions import (
    DatasetNotBuiltError,
    DatasetVersionError,
    HistoricalRetrievalUnsupportedError,
    ProvenanceError,
    RAGLineageError,
    RetrievalError,
)
from langchain_raglineage.metadata import RetrievalFilters
from langchain_raglineage.tracing import (
    TraceOptions,
    retrieval_span,
    safe_callback_config,
    trace_payload,
)

_LOCKS: WeakKeyDictionary[RagLineage, Any] = WeakKeyDictionary()
_LOCKS_GUARD = threading.Lock()
_TOP_K = TypeAdapter(PositiveInt)


def _engine_lock(engine: RagLineage) -> Any:
    with _LOCKS_GUARD:
        if engine not in _LOCKS:
            _LOCKS[engine] = threading.RLock()
        return _LOCKS[engine]


class RAGLineageRetriever(BaseRetriever):
    """Retrieve LangChain Documents with original source and lineage metadata.

    Args:
        engine: An existing, built RagLineage instance. No ingestion is implicit.
        top_k: Positive maximum number of hits. Override per invoke with top_k.
        filters: Supported source URI/type/minimum-score filters only.
        dataset_version: Optional assertion of the current indexed version.
            Historical manifests are not searchable snapshots.
        tracing: Optional explicit LangSmith client and privacy policy.

    Async methods run synchronous retrieval in a worker thread. Calls through
    adapters sharing an engine are serialized; do not mutate that engine or its
    files concurrently. After an external rebuild, create a fresh engine instance.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)
    engine: RagLineage = Field(exclude=True, repr=False)
    top_k: int = Field(default=5, gt=0, strict=True)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    dataset_version: str | None = None
    tracing: TraceOptions = Field(default_factory=TraceOptions, exclude=True, repr=False)

    def invoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        """Invoke with Runnable callbacks; telemetry is explicitly opt-in."""
        with retrieval_span(self.tracing, input, config) as span:
            documents = super().invoke(input, safe_callback_config(config), **kwargs)
            if self.tracing.enabled:
                span.finish(
                    trace_payload(documents, self.engine.stats().current_version, self.tracing)
                )
            return documents

    async def ainvoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        """Offload the synchronous invocation, preserving context and callbacks.

        Cancellation stops waiting, but does not interrupt the running worker.
        """
        return await asyncio.to_thread(self.invoke, input, config, **kwargs)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        top_k: int | None = None,
    ) -> list[Document]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        k = self.top_k if top_k is None else _TOP_K.validate_python(top_k, strict=True)
        with _engine_lock(self.engine):
            try:
                stats = self.engine.stats()
                if not stats.is_built:
                    raise DatasetNotBuiltError("Build the RAGLineage engine before retrieving")
                if self.dataset_version is not None:
                    if self.dataset_version not in stats.versions:
                        raise DatasetVersionError("Requested dataset version does not exist")
                    if self.dataset_version != stats.current_version:
                        raise HistoricalRetrievalUnsupportedError(
                            "RAGLineage 0.2.x retains only the current searchable index; "
                            "historical manifests cannot be retrieved"
                        )
                hits = self.engine.retrieve(
                    query,
                    k=k,
                    filters=self.filters.to_engine(self.dataset_version),
                )
                documents = []
                for hit in hits:
                    node = self.engine.graph.get_node(hit.ln_id)
                    if node is None:
                        raise ProvenanceError(
                            "Original lineage node is missing for a retrieved hit"
                        )
                    documents.append(hit_to_document(hit, node))
                return documents
            except RAGLineageError:
                raise
            except Exception as exc:
                raise RetrievalError(
                    "RAGLineage retrieval failed; inspect the chained cause"
                ) from exc
