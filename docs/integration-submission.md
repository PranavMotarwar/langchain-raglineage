# Draft LangChain integration listing issue

**Local draft only. Do not submit until the maintainer approves and the package
is published.** This follows the current official Integration listing form:
https://github.com/langchain-ai/docs/blob/main/.github/ISSUE_TEMPLATE/06-integration-submission.yml

The current process uses an issue, then maintainer-triggered automation to create
a docs listing PR. Do not submit a manual listing PR or hosted guide by default.

## Proposed issue title

[ integration ] langchain-raglineage / RAGLineageRetriever

## Form fields

- Display or class name: **RAGLineageRetriever**
- Language: **Python**
- Component type: **retrievers**
- PyPI package name: **langchain-raglineage**
- npm package name: leave blank
- Docs URL (proposed; verify after repository creation):
  `https://github.com/PranavMotarwar/langchain-raglineage/blob/main/README.md`
- Source repository (proposed, not yet created): `PranavMotarwar/langchain-raglineage`
- Short provider description:
  **Retriever for RAGLineage with source references, stored content hashes, dataset versions, transformation history, and opt-in LangSmith tracing.**
- Capability flags: leave blank; the current form primarily defines chat/vector-store flags.
- Confirmation that package is already published: **NOT YET — do not check or submit.**

## Technical differentiation

The retriever preserves persistent engine lineage in standard LangChain Documents
using original IDs, source references and stored content hashes. LangChain handles
orchestration; LangSmith handles execution traces. It does not replace either,
implement a new vector store, duplicate a tracing backend, or claim official
LangChain endorsement.

Supports synchronous and thread-offloaded async retrieval, Runnable pipelines,
source/type/score filters, active-version assertions, and LangGraph workflows.
LangSmith enrichment is optional and explicitly configured; default traces omit
query/content and sensitive provenance identifiers.

Historical search is not supported by the current engine. The adapter rejects
inactive versions explicitly. Staleness follows the engine's version heuristic,
not live file verification. No deterministic generated-answer promise.

## Installation after approved publication

```bash
pip install langchain-raglineage
pip install 'langchain-raglineage[langsmith,langgraph]'
```

Until then: `pip install .` from this standalone checkout. Python >=3.11.

## Usage

```python
from raglineage import RagLineage
from langchain_raglineage import RAGLineageRetriever

engine = RagLineage(source="./built-dataset")
retriever = RAGLineageRetriever(engine=engine, top_k=5)
documents = retriever.invoke("What are the key financial risks?")
print(documents[0].metadata)
```

The README supplies a self-contained corpus-building quickstart; examples include
an offline RAG Runnable, LangGraph validation/generation, and opt-in tracing.

## Validation evidence

See validation.md for exact executed versions/results and benchmarks/README.md
for measured latency/metadata preservation. Official langchain-tests retriever
contract is implemented, not simulated by a similarly named local suite. Default
checks require no remote services. Live LangSmith delivery remains untested.

## Maintainer and references

- Maintainer: Pranav Motarwar, GitHub `PranavMotarwar`.
- Existing engine: https://github.com/PranavMotarwar/raglineage
- Core package: https://pypi.org/project/raglineage/
- Integration PyPI URL after publication: https://pypi.org/project/langchain-raglineage/
- Repository/docs URLs above are proposed destinations; confirm before submitting.

## Proposed documentation change

Request an external retriever listing linking to the package README/guide and a
provider card describing preserved provenance. The official automation owns the
actual YAML/download table/provider-card edits. No hosted guide eligibility is
claimed (>=50K monthly downloads or featured status would be required).

Before submission: approve/create the public repository, confirm maintainer
contact, publish an approved release, verify all links and installation, and
replace the local validation reference with a public permalink/CI URL.
