# Repository assessment and implementation plan

Assessment date: 2026-11-29. Core reviewed: raglineage 0.2.12, commit
8ec5435 (all package layers, tests, examples, README, packaging and workflows).

## Verified capabilities and limits

- `RagLineage.retrieve(question, k, filters)` returns typed `RetrievalHit` values;
  it lazily loads the index and graph. No native asynchronous API.
- `FilterConfig` supports exact source URI, source type, dataset version, and
  minimum score. Filtering follows a 2*k candidate search and graph expansion;
  fewer than k matches can result even when other matching nodes exist.
  Arbitrary user-metadata filtering is not supported.
- Hits carry content, score, ID, typed source, version and ordered transforms.
  They omit content hashes. `engine.graph.get_node(id)` is a public method
  returning the persisted LineageNode, including its actual content hash.
  Conversion will validate node/hit correspondence before copying that hash.
- File, PDF, tabular and API source models exist. Built-in ingestion handles
  text, CSV, JSON and optional text-based PDFs, not arbitrary API endpoints.
- Builds replace graph/index data. Manifests retain file hashes and version
  history; historical searchable snapshots do not exist. A version option will
  assert the current version, reject unknown versions, and explicitly reject
  historical retrieval rather than quietly returning no matches.
- `Auditor(current_version).audit(answer)` supports version consistency,
  transform warnings, and numeric-version staleness heuristics. It does not
  inspect changed source bytes, enforce TTL, or reliably order arbitrary tags.
  The integration will use this public auditor with a fresh current version
  and retain its results as heuristics, not guarantees.
- Core uses NumPy/hash offline by default; FAISS, local models and OpenAI are
  optional. Core update rebuilds a full index, despite older README claims of
  incremental embedding reuse. Deduplication may retain only one occurrence.
- Engine initialization/retrieval is mutable and not documented thread-safe.
  Adapter calls sharing an engine will share a lock; direct engine writes or
  other-process updates must not overlap retrieval.

## Architecture decision (before implementation)

Use a standalone sibling project, `langchain-raglineage/`, prepared for its own
repository under the maintainer's account. Independent versioning, dependencies,
CI and release policy avoid coupling releases or changing core APIs. No remote
repository or external submission is created without approval.

Current LangChain guidance explicitly calls for independent packages/repositories.
The supported SDK versions inspected are langchain-core 1.8.5, langsmith 0.16.2,
langgraph 1.2.24 and langchain-tests 1.2.0. Core/Smith now require Python >=3.11,
so this integration targets Python >=3.11 even though raglineage supports 3.10.
LangSmith is a transitive dependency of langchain-core: its *use* can be optional,
but promising its absence from the installed dependency tree would be incorrect.

## Implementation sequence

1. Typed BaseRetriever adapter using public retrieve/stats/graph APIs; sync,
   thread-offloaded async, top_k override, supported filters, explicit errors.
2. JSON-safe Document conversion preserving full source references and original
   hashes. Fail on mismatched provenance; omit hash only if no node was supplied
   to standalone conversion. Adapter requires the original node.
3. Disabled-by-default tracing. One opt-in LangSmith retrieval span; suppress
   automatic duplicate LangChain spans for this adapter; summary-only payloads
   by default, explicit metadata allowlist/query/content opt-ins. Preserve
   non-LangSmith callbacks, whose data policies belong to the application.
   Parent pipelines may independently trace their own inputs/outputs.
4. Offline runnable chain/graph examples with fake model; public Auditor-based
   provenance validation; honest history/staleness limitations.
5. Unit, real-engine, official retriever standard, privacy, concurrency and
   package tests. Default tests disable external sockets; mock LangSmith.
6. Reproducible benchmark comparing identical engine retrieval versus adapter,
   plus a plain-Document LC baseline. Report overhead and provenance retention;
   explicitly mark historical retrieval unavailable.
7. Docs, API reference, independent wheel/sdist, lint/type checks, CI and a
   manually triggered, protected release workflow. Prepare listing issue draft.

## Upstream sources reviewed

- https://docs.langchain.com/oss/python/contributing/integrations-langchain
- https://docs.langchain.com/oss/python/contributing/publish-langchain
- https://docs.langchain.com/oss/python/contributing/standard-tests-langchain
- https://docs.langchain.com/langsmith/annotate-code
- https://github.com/langchain-ai/docs
- https://github.com/langchain-ai/langsmith-python

Installed SDK source was inspected for BaseRetriever callbacks, Runnable
interfaces, LangSmith trace/context APIs and official retriever standard tests.
Current listing process: publish first, then Integration listing issue; automation
opens the docs PR. Hosted guides require >=50K monthly downloads or featured
status. No claim of LangChain endorsement is made.

PyPI name availability check: `https://pypi.org/pypi/langchain-raglineage/json`
returned HTTP 404 on the assessment date. This is not a reservation; recheck
immediately before an approved publication.
