# LangSmith observability and privacy

Persistent lineage belongs to RAGLineage. LangSmith captures execution: what ran,
when, and optionally which provenance was returned. This adapter adds one retrieval
span using the supported `langsmith.trace` and `tracing_context` APIs.

## Default: no integration telemetry

`TraceOptions(enabled=False)` is the default. No Client is constructed, no
credential is required, and the adapter suppresses implicit LangSmith tracing for
its invocation even when LANGSMITH_TRACING is set. Returned Documents still carry
full provenance locally.

LangSmith is a transitive langchain-core dependency. Its **instrumentation** is
optional; the `langsmith` extra declares the tested SDK range, not removal of
LangChain's own SDK dependency.

## Explicit summary tracing

```python
from langsmith import Client
from langchain_raglineage import RAGLineageRetriever, TraceOptions

client = Client()  # Configure your credentials/endpoint outside source control.
retriever = RAGLineageRetriever(
    engine=engine,
    tracing=TraceOptions(enabled=True, client=client, project_name="raglineage-demo"),
)
documents = retriever.invoke("refund policy")
client.flush()
client.close()
```

Enabled tracing requires an explicit Client. The default span contains no query,
raw content, source paths, node IDs, hashes or version labels. It sends document
count, version-consistency status, staleness status and its heuristic basis,
and the number of transform-risk flags. SDK execution metadata such as timing,
runtime and run/parent identifiers are part of normal SDK tracing.

An existing LangChain/LangSmith parent run is preserved as the parent; otherwise
this is a root retrieval run. Inside an existing parent, SDK parent project/client
inheritance applies. Automatic LangChainRetriever traces are suppressed and
LangChainTracer callbacks are removed from a copied callback configuration for
this invocation, so the adapter emits one retrieval span, not two.

## Opt in to provenance details

```python
options = TraceOptions(
    enabled=True,
    client=client,
    metadata_fields=(
        "lineage_id",
        "dataset_version",
        "content_hash",
        "source_ref",
        "retrieval_score",
        "transform_chain",
    ),
    include_query=False,
    include_content=False,
)
```

Only allowlisted keys are included. `include_query=True` sends query text;
`include_content=True` sends chunk text. Both default to false. Source references,
content hashes and identifiers can themselves be sensitive; enable them only
under your application's data-handling policy. No generic metadata dictionary is
sent. Errors send a generic failure message, not exception text or tracebacks;
local callers still receive the exception and its cause.

## Scope of the privacy controls

These controls govern this adapter's span, not your entire application. Parent
chains/graphs can independently trace their inputs, state or final outputs
(including Documents). Custom callbacks intentionally supplied by your application
still receive full results. Configure their redaction separately. Debug logging,
external embedding providers and your LLM provider have independent policies.
The adapter does not alter global environment variables or globally disable tracing.

The default example prints the would-be summary payload locally:

```bash
python examples/langsmith_tracing.py
```

Only an explicit live invocation sends it (never run by default CI):

```bash
# Set LANGSMITH_API_KEY securely in your own environment first.
python examples/langsmith_tracing.py --send
```

Tests use real SDK context and run objects with mocked transport and prohibited
network sockets. Live upload was not performed as part of validation.

Sources:
- https://docs.langchain.com/langsmith/annotate-code
- https://github.com/langchain-ai/langsmith-python
