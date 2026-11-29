# Development, testing and release

## Local checks

```bash
python -m pip install -e '.[test,dev,langsmith,langgraph]'
pytest
ruff check .
ruff format --check .
mypy
python -m build
python -m twine check dist/*
python benchmarks/run.py --documents 100 --repeats 100
```

Default tests prohibit network sockets, allow Unix sockets for the asyncio event
loop, use offline hash embeddings and real persisted engine indexes, and mock
LangSmith transport. `tests/integration/test_standard.py` subclasses the official
`RetrieversIntegrationTests` from pinned langchain-tests 1.2.0 without skips or
xfails. Tests cover invocation, per-call top_k, asynchronous retrieval, source/hash
preservation, errors, history rejection, trace privacy and Runnable/graph behavior.

Live API upload is intentionally separate: `examples/langsmith_tracing.py --send`
requires local credentials and explicit operator choice. No credentials are stored
in fixtures or configuration. The fake model examples are functional tests, not
LLM quality evaluation. See validation.md for actual executed results.

CI is configured for Python 3.11–3.14 and a minimum-SDK job. A separate wheel smoke
test installs outside the checkout. All five initial GitHub CI jobs passed; evidence is recorded in validation.md.

## Release preparation (maintainer approval required)

1. Repository creation is approved and complete:
   `https://github.com/PranavMotarwar/langchain-raglineage`.
2. Configure that repository's `pypi` environment with required reviewers. A YAML
   environment name alone does not enforce approval; configure reviewers in GitHub.
3. For a new package, recheck name availability with PyPI; HTTP 404 is not a reservation.
4. Approve publication. Configure PyPI Trusted Publishing for this repository,
   workflow `release.yml`, environment `pypi`. No stored API token is needed.
5. Verify version in pyproject.toml and langchain_raglineage/__init__.py, update
   CHANGELOG, run checks and inspect wheel/sdist. Commit/tag the reviewed release.
6. Manually dispatch `Approved PyPI release` from the existing tag, supplying the
   same tag as input: `gh workflow run release.yml --ref v0.1.0 -f tag=v0.1.0`.
   It checks tag/version consistency, runs tests/lint/type/build checks and publishes
   only after the protected environment's approval.
7. Install from public PyPI in a fresh environment, execute quickstart, and then
   approve the prepared LangChain integration listing issue.

Version 0.1.0 was published through Trusted Publishing after maintainer approval.
The `pypi` environment requires PranavMotarwar's review, allows self-review, and
permits only `v*` tags. Public installation and retrieval were verified.
The [LangChain listing request](https://github.com/langchain-ai/docs/issues/8192)
is submitted and awaits maintainer review. The existing raglineage release
workflow remains unchanged.

## Maintainer boundaries

The adapter pins the inspected core API series and a tested LangChain major.
Review upstream changes before widening ranges. The privacy wrapper scopes the
public LangChain tracing context hook and SDK context; regression tests ensure
both are restored and prevent duplicate spans. Custom callbacks and surrounding
chains are outside the adapter's privacy boundary.

No core code is copied except the Apache-2.0 license text; core APIs are consumed
as dependencies. Preserve license and notices in future distributions.
