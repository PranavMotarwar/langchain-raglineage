"""Explicit, allowlisted LangSmith tracing; no client is constructed implicitly."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import ensure_config
from pydantic import BaseModel, ConfigDict, Field, model_validator

from langchain_raglineage.documents import audit_documents

TraceField = Literal[
    "source",
    "source_ref",
    "lineage_id",
    "content_hash",
    "dataset_version",
    "transform_chain",
    "retrieval_score",
]


class TraceOptions(BaseModel):
    """Opt-in telemetry policy. Enabled tracing requires an explicit SDK Client.

    LangSmith is already a transitive LangChain dependency. The extra declares
    the supported SDK range for this optional functionality.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)
    enabled: bool = False
    client: Any = Field(default=None, exclude=True, repr=False)
    project_name: str = "raglineage"
    metadata_fields: tuple[TraceField, ...] = ()
    include_query: bool = False
    include_content: bool = False

    @model_validator(mode="after")
    def require_client(self) -> "TraceOptions":
        """Prevent accidental ambient credential/client activation."""
        if self.enabled and self.client is None:
            raise ValueError("Enabled tracing requires an explicit langsmith.Client")
        return self


def trace_payload(
    documents: Sequence[Document],
    current_version: str | None,
    options: TraceOptions,
) -> dict[str, Any]:
    """Prepare a JSON-safe payload without raw documents or identifiers by default."""
    report = audit_documents(documents, current_version)
    payload: dict[str, Any] = {
        "document_count": len(documents),
        "version_consistency": report.version_consistency,
        "staleness_check": report.staleness_check,
        "staleness_basis": "engine_version_heuristic",
        "transform_risk_count": len(report.transform_risk_flags),
    }
    if options.metadata_fields or options.include_content:
        payload["documents"] = [
            {
                **{
                    key: doc.metadata[key] for key in options.metadata_fields if key in doc.metadata
                },
                **({"page_content": doc.page_content} if options.include_content else {}),
            }
            for doc in documents
        ]
    return payload


def safe_callback_config(config: RunnableConfig | None) -> RunnableConfig:
    """Copy config, removing only SDK LangChainTracer callbacks to avoid duplicates.

    Application callbacks remain functional and receive full Documents. Their
    logging/network policy is controlled by the application, not this adapter.
    """
    from langchain_core.tracers.langchain import LangChainTracer

    copied = ensure_config(config)
    callbacks = copied.get("callbacks")
    if isinstance(callbacks, list):
        copied["callbacks"] = [cb for cb in callbacks if not isinstance(cb, LangChainTracer)]
    elif callbacks is not None:
        manager = callbacks.copy()
        for handler in list(manager.handlers):
            if isinstance(handler, LangChainTracer):
                manager.remove_handler(handler)
        copied["callbacks"] = manager
    return copied


@dataclass
class RetrievalSpan:
    """Invocation-local trace state; never shared between concurrent calls."""

    run: Any = None

    def finish(self, payload: dict[str, Any]) -> None:
        """End a configured span using only the prepared payload."""
        if self.run is not None:
            self.run.end(outputs=payload)


@contextmanager
def _suppress_automatic_tracing() -> Iterator[None]:
    """Suppress both SDK context and LangChain's explicit tracing context hook."""
    import langsmith as ls
    from langchain_core.tracers.context import tracing_v2_callback_var

    token = tracing_v2_callback_var.set(None)
    try:
        with ls.tracing_context(enabled=False):
            yield
    finally:
        tracing_v2_callback_var.reset(token)


@contextmanager
def retrieval_span(
    options: TraceOptions,
    query: str,
    config: RunnableConfig | None,
) -> Iterator[RetrievalSpan]:
    """Create one safe retrieval span and suppress automatic tracing inside it.

    SDK context propagation handles async/threaded calls. Exceptions are re-raised
    outside the trace context, so raw paths, queries and tracebacks are not sent.
    """
    import langsmith as ls
    from langsmith.run_trees import RunTree

    if not options.enabled:
        with _suppress_automatic_tracing():
            yield RetrievalSpan()
        return

    parent = ls.get_current_run_tree() or RunTree.from_runnable_config(dict(ensure_config(config)))
    error: BaseException | None = None
    with ls.tracing_context(
        enabled=True,
        client=options.client,
        parent=parent or False,
        metadata={},
        tags=[],
        inherit_parent_tags_and_metadata=False,
    ):
        with ls.trace(
            "RAGLineage Retrieval",
            run_type="retriever",
            inputs={"query": query} if options.include_query else {},
            client=options.client,
            project_name=options.project_name,
        ) as run:
            with _suppress_automatic_tracing():
                try:
                    yield RetrievalSpan(run)
                except BaseException as exc:
                    error = exc
                    run.end(error="RAGLineage retrieval failed (details withheld)")
    if error is not None:
        raise error
