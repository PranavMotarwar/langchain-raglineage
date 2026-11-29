# API reference

## RAGLineageRetriever

`RAGLineageRetriever(engine, top_k=5, filters=RetrievalFilters(),
dataset_version=None, tracing=TraceOptions())` is a Pydantic BaseRetriever: pass
constructor parameters **by keyword**. Engine and client are excluded from model
serialization and repr. Constructor configuration is frozen.

- `engine: RagLineage`: built engine, or a fresh instance pointing to an existing index.
- `top_k: int`: strict positive integer; bool, string, fractional and zero values rejected.
- `filters: RetrievalFilters | dict`: only the typed supported filter fields.
- `dataset_version: str | None`: optional active-version assertion.
- `tracing: TraceOptions`: opt-in telemetry policy; disabled by default.
- `invoke(input: str, config: RunnableConfig | None = None, *, top_k=None)`:
  returns `list[Document]`. Query must contain non-whitespace text.
- `ainvoke(...)`: equivalent in a worker thread; never blocks the event loop on
  synchronous engine retrieval. Cancellation does not stop the worker.
- Standard inherited `batch`, `abatch`, `stream`, `bind`, `with_config` and
  `astream_events` are supported. Per-call top_k does not mutate constructor state.

## RetrievalFilters

Immutable Pydantic model: `source_uri: str | None`,
`source_type: Literal['file','pdf','tabular','api'] | None`,
`min_score: float = 0.0` (finite). `to_engine(dataset_version=None)` constructs a
new core FilterConfig. Unknown fields raise Pydantic ValidationError.

## hit_to_document

`hit_to_document(hit: RetrievalHit, node: LineageNode | None = None) -> Document`.
Copies the original hit and full source reference. The hash is included only when
a matching original node is provided. Non-JSON score or mismatched node raises
ProvenanceError. Does not synthesize identifiers or hashes.

## audit_documents

`audit_documents(documents: Sequence[Document], current_version: str | None)
-> AuditReport`. Applies the public RAGLineage Auditor; see provenance.md for
heuristic and authenticity limits. Missing/invalid metadata raises ProvenanceError.

## TraceOptions and trace_payload

`TraceOptions(enabled=False, client=None, project_name='raglineage',
metadata_fields=(), include_query=False, include_content=False)`.
Enabled tracing requires an explicitly configured LangSmith Client. Client is
not serialized. Allowlisted metadata names are listed in provenance.md.

`trace_payload(documents, current_version, options) -> dict` prepares the
summary/allowlisted output locally. It does not send telemetry.

## Errors

Import exceptions from `langchain_raglineage.exceptions`:

- `RAGLineageError(RuntimeError)`: adapter operation base class.
- `DatasetNotBuiltError`: no persisted index.
- `DatasetVersionError`: unknown requested version.
- `HistoricalRetrievalUnsupportedError(DatasetVersionError)`: known, inactive manifest.
- `ProvenanceError`: missing/mismatched original node or invalid metadata.
- `RetrievalError`: unexpected engine failure; original exception in `__cause__`.

Invalid constructor values use Pydantic ValidationError. Invalid query text uses
ValueError. Unsupported invocation keywords raise TypeError. SDK failures are not
silently disguised as successful tracing.
