# Quickstart and application workflows

Run the README quickstart or `python examples/basic_retrieval.py` from this
checkout. It uses a temporary text corpus, NumPy and hash embeddings and prints
full Document provenance without making a network request.

## Existing engine

```python
from raglineage import RagLineage
from langchain_raglineage import RAGLineageRetriever, RetrievalFilters

engine = RagLineage(source="./my-built-dataset")
retriever = RAGLineageRetriever(
    engine=engine,
    top_k=3,
    filters=RetrievalFilters(source_type="file", min_score=0.1),
)
documents = retriever.invoke("What is the refund policy?")
```

Source URI filtering is exact matching, including path representation. Use a URI
from an existing document's `metadata['source']`. `min_score` is a retrieval score,
not a probability or confidence estimate. Negative finite thresholds are accepted.

## Runnables and asynchronous execution

```python
from langchain_core.runnables import RunnableLambda

sources = retriever | RunnableLambda(lambda docs: [doc.metadata for doc in docs])
print(sources.invoke("refunds"))
# Inside an async function:
# docs = await retriever.ainvoke('refunds')
# batches = await retriever.abatch(['refunds', 'support'])
```

`invoke(..., top_k=1)` and `bind(top_k=1)` override the limit for that call.
`batch`, `abatch`, `stream` (one complete document list), callbacks and
`astream_events(version='v2')` use standard Runnable behavior. Async operations
run in threads; cancellation stops waiting, not an in-flight engine operation.
Calls sharing the same engine object are serialized to protect lazy loading.
Do not concurrently build/update the engine or change the dataset files.
Create a fresh engine/retriever after changes performed by another process.

## RAG chain

`examples/langchain_rag.py` constructs a Runnable sequence:
question -> retrieval -> source-labelled context -> prompt -> fake chat model ->
answer plus original metadata. It preserves Documents until the final response.
Swap the fake model for your chosen configured chat model for actual synthesis.
Tracing and model-provider privacy policies must be configured separately.

## LangGraph

Install `.[langgraph]`, then run `examples/langgraph_workflow.py`.
The graph retrieves, validates provenance, generates an answer or refuses when
there is no current consistent evidence, and returns sources and the core audit.
It uses explicit current-version equality in addition to the core heuristic.
This validates version consistency, not factual correctness of the answer.

To demonstrate history, build v1 then update to v2 and invoke a retriever configured
with `dataset_version='v1'`: HistoricalRetrievalUnsupportedError is the expected
result. Old manifests cannot restore old searchable content. Keep separately
managed copies of entire datasets/indexes outside this adapter if your application
requires archival retrieval; no snapshot management is supplied here.
