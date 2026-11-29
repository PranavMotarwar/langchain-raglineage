# Executed validation

Validation date: 2026-11-29. This report distinguishes local evidence from planned
remote checks. Version 0.1.0 is published on PyPI; the external listing request
is submitted and awaits LangChain maintainer review.

## Tests and static checks

| Check | Executed result |
|---|---|
| Python 3.12.16 integration suite | 44 passed, no skips or xfails |
| Python 3.11.12 minimum-SDK suite | 44 passed, no skips or xfails |
| Official langchain-tests retriever suite | All four inherited tests passed within each suite |
| Adapter line coverage | 100% (195 executable statements); not a branch-coverage claim |
| Ruff lint | Passed |
| Ruff formatting | Passed |
| Strict mypy | Passed, six source modules |
| Unmodified raglineage 0.2.12 regression suite | 35 passed, including FAISS and HTTP tests |

SDK versions: langchain-core 1.8.5, langsmith 0.16.2, langgraph 1.2.24,
langchain-tests 1.2.0, raglineage 0.2.12. Python 3.11 dependency resolution selected
NumPy 2.4.6 / NetworkX 3.6.1; Python 3.12 used NumPy 2.5.5 / NetworkX 3.7.
This tests the declared minimum SDK versions, not minimum versions of every
transitive dependency. Existing core datetime.utcnow deprecation warnings remain.

Tests exercised sync/async and batching, loop responsiveness, shared-engine
serialization, callbacks/events, empty results, initialization validation,
unknown/historical versions, engine errors, missing/mismatched lineage nodes,
all source model types, actual PDF/CSV parsing and saved-index reloads, lossless
conversion/JSON serialization, audit heuristics, chain/graph examples, and
privacy/parent trace handling using the real SDK with transport mocked.
Both ambient SDK tracing and the explicit LangChain tracing context were tested.
All default tests prohibited external network sockets. No live LLM or LangSmith
service was contacted. Graph generation uses a documented fake chat model.

## Packaging

- Built independent wheel and source distribution with Hatchling 1.33.0.
- `twine check` passed for both artifacts.
- Wheel contains all six modules, py.typed and the Apache-2.0 license.
- Source distribution includes tests, examples, docs and benchmarks.
- Rebuilt a wheel from the extracted sdist successfully.
- Installed the wheel in a fresh Python 3.12.11 environment without extras, outside
  the repository. Sync/async retrieval and metadata serialization passed using
  installed raglineage from PyPI. Network connections were blocked even with
  LANGSMITH_TRACING=true. This verifies base installation does not require an
  application-configured tracing client, LangGraph or model credentials.

The first build-isolation attempt could not download its backend in the restricted
sandbox. After installing Hatchling in the isolated development environment,
`python -m build --no-isolation` succeeded. No package code workaround was needed.

## Benchmarks

See ../benchmarks/README.md and results.json for raw samples, exact environment,
methodology and measurements. All 20 query result ID/order comparisons matched;
all seven required metadata keys and their provenance values were preserved.
The adapter adds measured latency overhead; no performance improvement is claimed.

## Remote CI and remaining release prerequisites

- GitHub Actions: all five jobs passed on Python 3.11–3.14 plus minimum SDKs.
  Evidence: https://github.com/PranavMotarwar/langchain-raglineage/actions/runs/46246039600
- Python 3.13/3.14: passed on Linux in GitHub Actions; not locally executed.
- Live LangSmith delivery and live model inference: intentionally not run.
- Historical retrieval: unsupported by the engine; explicit rejection tested.
- PyPI: https://pypi.org/project/langchain-raglineage/0.1.0/
- Repository: https://github.com/PranavMotarwar/langchain-raglineage
- Trusted Publishing release succeeded after maintainer approval:
  https://github.com/PranavMotarwar/langchain-raglineage/actions/runs/46304000316
- A fresh Python 3.12 environment installed `langchain-raglineage==0.1.0` directly
  from public PyPI. `pip check` passed, as did sync/async retrieval, equality with
  stored engine content/hashes, seven provenance fields and JSON serialization.
  The resolved LangSmith SDK was 0.16.3. A first smoke assertion assumed unchanged
  input punctuation; the core chunker adds a period. The corrected assertion
  verifies exact equality with the stored engine content. No package changes
  were needed.
- Listing request: https://github.com/langchain-ai/docs/issues/8192 (pending review).

These are explicit boundaries, not passing test claims. Core source files were
not modified; existing user draft/test_local files were left untouched.
