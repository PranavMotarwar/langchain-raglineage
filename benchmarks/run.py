"""Reproducible offline baseline comparison; no remote model or telemetry."""

import argparse
import importlib.metadata
import json
import logging
import platform
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from raglineage import RagLineage

from langchain_raglineage import RAGLineageRetriever, RetrievalFilters

KEYS = {
    "source",
    "source_ref",
    "lineage_id",
    "content_hash",
    "dataset_version",
    "transform_chain",
    "retrieval_score",
}


def measure(call, queries, repeats):
    for query in queries[:5]:
        call(query)
    timings = []
    for i in range(repeats):
        start = time.perf_counter_ns()
        call(queries[i % len(queries)])
        timings.append((time.perf_counter_ns() - start) / 1_000_000)
    return {
        "median_ms": statistics.median(timings),
        "p95_ms": sorted(timings)[min(len(timings) - 1, int(len(timings) * 0.95))],
        "samples_ms": timings,
    }


def run(count, repeats):
    with TemporaryDirectory() as directory:
        path = Path(directory)
        for i in range(count):
            (path / f"record-{i:04}.txt").write_text(
                f"Product item{i:04} has a warranty of {i + 1} days. "
                f"Product group is group{i % 7}. Contact support for product item{i:04}."
            )
        engine = RagLineage(
            path,
            embed_backend="hash",
            store_backend="numpy",
            chunk_size=400,
            chunk_overlap=80,
            graph_depth=0,
        )
        start = time.perf_counter_ns()
        engine.build("v1")
        build_ms = (time.perf_counter_ns() - start) / 1_000_000
        retriever = RAGLineageRetriever(engine=engine, top_k=5)
        filters = RetrievalFilters().to_engine()
        queries = [f"warranty product item{i:04}" for i in range(min(count, 20))]

        def raw(query):
            return engine.retrieve(query, k=5, filters=filters)

        def plain(query):
            return [
                Document(page_content=h.content, metadata={"source": h.source.uri})
                for h in raw(query)
            ]

        baseline = RunnableLambda(plain)
        prompt = ChatPromptTemplate.from_template("Answer from context:\n{context}")
        fake = FakeListChatModel(responses=["Controlled fake-model answer."])
        format_docs = RunnableLambda(
            lambda docs: {"context": "\n".join(d.page_content for d in docs)}
        )
        baseline_chain = baseline | format_docs | prompt | fake | StrOutputParser()
        adapter_chain = retriever | format_docs | prompt | fake | StrOutputParser()
        baseline_results = measure(baseline.invoke, queries, repeats)
        adapter_results = measure(retriever.invoke, queries, repeats)
        raw_results = measure(raw, queries, repeats)
        chain_baseline_results = measure(baseline_chain.invoke, queries, repeats)
        chain_adapter_results = measure(adapter_chain.invoke, queries, repeats)
        matches, total_fields, retained_fields, baseline_fields = 0, 0, 0, 0
        for query in queries:
            hits, docs, plain_docs = raw(query), retriever.invoke(query), plain(query)
            matches += int([h.ln_id for h in hits] == [d.id for d in docs])
            for hit, doc, plain_doc in zip(hits, docs, plain_docs, strict=True):
                node = engine.graph.get_node(hit.ln_id)
                assert doc.page_content == hit.content
                assert doc.metadata["content_hash"] == node.content_hash
                assert doc.metadata["source_ref"] == hit.source.model_dump(mode="json")
                assert doc.metadata["transform_chain"] == hit.transform_chain
                assert doc.metadata["dataset_version"] == hit.dataset_version
                assert doc.metadata["retrieval_score"] == hit.score
                total_fields += len(KEYS)
                retained_fields += len(KEYS & doc.metadata.keys())
                baseline_fields += len(KEYS & plain_doc.metadata.keys())
        rebuilt = []
        for i in range(3):
            (path / "record-0000.txt").write_text(f"Updated product warranty revision {i}.")
            start = time.perf_counter_ns()
            engine.update(f"v{i + 2}")
            rebuilt.append((time.perf_counter_ns() - start) / 1_000_000)
        return {
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "dependencies": {
                    name: importlib.metadata.version(name)
                    for name in [
                        "raglineage",
                        "langchain-raglineage",
                        "langchain-core",
                        "langsmith",
                        "langgraph",
                        "numpy",
                    ]
                },
            },
            "configuration": {
                "documents": count,
                "repetitions": repeats,
                "queries": queries,
                "embedding": "hash",
                "store": "numpy",
                "graph_depth": 0,
                "top_k": 5,
                "tracing": False,
                "model": "FakeListChatModel",
                "warmup_queries": 5,
            },
            "raw_engine": raw_results,
            "plain_document_runnable": baseline_results,
            "adapter": adapter_results,
            "plain_rag_pipeline": chain_baseline_results,
            "adapter_rag_pipeline": chain_adapter_results,
            "adapter_minus_raw_median_ms": adapter_results["median_ms"] - raw_results["median_ms"],
            "adapter_minus_plain_median_ms": adapter_results["median_ms"]
            - baseline_results["median_ms"],
            "same_hit_order_queries": matches,
            "total_queries": len(queries),
            "metadata_completeness": retained_fields / total_fields,
            "plain_baseline_metadata_completeness": baseline_fields / total_fields,
            "provenance_value_checks": "passed",
            "build_ms": build_ms,
            "full_snapshot_update_ms": rebuilt,
            "historical_retrieval_consistency": (
                "unsupported: no retained searchable historical index"
            ),
            "limitations": (
                "Single local machine; synthetic data; warm retrieval; sequential trials; "
                "fake model. Plain baseline intentionally keeps only source. "
                "No speedup or answer-quality claim."
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.json"))
    args = parser.parse_args()
    if args.documents < 5 or args.repeats < 5:
        parser.error("Use at least five documents and repetitions")
    logging.disable(logging.INFO)
    result = run(args.documents, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k.endswith("median_ms")
                or k in {"metadata_completeness", "same_hit_order_queries", "total_queries"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
