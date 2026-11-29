# Installation and compatibility

This independently versioned package is prepared for a dedicated maintainer-owned
repository. Until publication, install the local checkout with `pip install .`.
Do not mistake the future PyPI installation examples for an already available release.

| Dependency | Constraint | Role |
|---|---|---|
| Python | >=3.11,<4 | Current LangChain core / LangSmith minimum |
| raglineage | >=0.2.12,<0.3 | Engine; bounded to the inspected API series |
| langchain-core | >=1.8.5,<2 | BaseRetriever, Document, Runnable |
| pydantic | >=2.7,<3 | Configuration validation |
| langsmith extra | >=0.16.2,<0.17 | Supported opt-in trace SDK range |
| langgraph extra | >=1.2.24,<2 | Graph examples |

LangSmith is already installed transitively by langchain-core. The `langsmith`
extra declares the tested SDK range, and its instrumentation remains optional.
A fully LangSmith-free installation of current LangChain is not promised.
No full `langchain` package is needed: the supported core interfaces are enough.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[langsmith,langgraph]'
```

Optional PDF support belongs to the core engine:

```bash
python -m pip install 'raglineage[pdf]>=0.2.12,<0.3'
```

Build the index before constructing the retriever's first invocation. The adapter
never ingests automatically. A missing index raises DatasetNotBuiltError.
Use `RagLineage(source=...)` to reload a previously built index; its stored
embedding/store choices are respected by the engine.

The CI matrix targets Python 3.11–3.14; local executed versions are recorded in
validation.md. A configured matrix is not evidence that remote jobs have run.
