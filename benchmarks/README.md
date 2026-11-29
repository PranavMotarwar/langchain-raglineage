# Reproducible benchmark

Run from the project root after installing `.[test,dev]`:

```bash
python benchmarks/run.py --documents 100 --repeats 100 --output benchmarks/results.json
```

The deterministic synthetic corpus has 100 text files with product identifiers,
warranty lengths and groups. Both paths share the same engine, index, hash
embeddings, NumPy store, graph_depth=0, top_k=5 and minimum-score filter. There
are 20 fixed queries, five warmups per path and 100 timed invocations per path.
Results include raw samples, exact dependencies, platform and configuration.

Baselines: direct engine retrieval and a LangChain Runnable returning plain
Documents with source-only metadata. The pipeline comparison adds the same prompt,
FakeListChatModel and output parser to each retriever. It makes no live LLM calls.
The plain baseline intentionally retains only source: metadata completeness is a
schema-retention comparison, not a claim that LangChain cannot carry provenance.

## Measured local results (2026-11-29)

| Path | Median ms | p95 ms |
|---|---:|---:|
| Direct engine retrieval | 0.0302 | 0.0318 |
| Plain Document Runnable | 0.0900 | 0.0961 |
| RAGLineageRetriever | 0.3114 | 0.3483 |
| Plain RAG pipeline with fake model | 0.3220 | 0.3432 |
| Adapter RAG pipeline with fake model | 0.5825 | 0.7831 |

Adapter overhead relative to raw engine median: **0.2813 ms**.
Relative to plain Document Runnable median: **0.2214 ms**.
The adapter does additional manifest checks, validates provenance, copies source
references, applies privacy context handling and constructs richer Documents.
These results do **not** claim a performance improvement.

- Hit IDs and ordering matched direct retrieval for 20/20 queries.
- Adapter metadata completeness: 100% of seven required keys.
- Plain source-only baseline completeness: 14.29%.
- Content, original hash, source reference, transform chain, version and score
  values were asserted against original hits/nodes, not merely checked for keys.
- Initial core build: 26.210 ms.
- Three full-snapshot updates after changing one file: 44.735, 41.855, 37.627 ms.
- Historical retrieval consistency: **unsupported**; no historical index exists.

Rebuild timings are core-engine measurements, not adapter improvements. All
measurements are single-machine, sequential, warm-index microbenchmarks. Order,
filesystem cache, workload and hardware affect results; use the script on your
own corpus before making latency commitments. The fake-model timing is not
representative of a remote LLM. No speed, accuracy or deterministic answer claim.

Raw results: [results.json](results.json).
