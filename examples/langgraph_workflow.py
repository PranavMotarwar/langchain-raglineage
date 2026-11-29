"""Offline LangGraph retrieval -> validation -> answer, retaining provenance."""

from tempfile import TemporaryDirectory
from typing import Any, TypedDict

from _sample import build_sample
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.graph import END, START, StateGraph

from langchain_raglineage import RAGLineageRetriever, audit_documents


class State(TypedDict, total=False):
    question: str
    documents: list[Document]
    audit: dict[str, Any]
    valid: bool
    answer: str
    sources: list[dict[str, Any]]


def build_graph(retriever: RAGLineageRetriever):
    model = FakeListChatModel(responses=["Refunds are available within thirty days."])

    def retrieve(state: State) -> State:
        return {"documents": retriever.invoke(state["question"])}

    def validate(state: State) -> State:
        current = retriever.engine.stats().current_version
        report = audit_documents(state["documents"], current)
        valid = (
            bool(state["documents"])
            and all(doc.metadata["dataset_version"] == current for doc in state["documents"])
            and report.version_consistency == "single_version"
        )
        return {"audit": report.model_dump(mode="json"), "valid": valid}

    def answer(state: State) -> State:
        context = "\n".join(doc.page_content for doc in state["documents"])
        message = model.invoke(f"Context: {context}\nQuestion: {state['question']}")
        return {
            "answer": str(message.content),
            "sources": [doc.metadata for doc in state["documents"]],
        }

    def refuse(state: State) -> State:
        return {"answer": "No current, consistent evidence was retrieved.", "sources": []}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("validate", validate)
    graph.add_node("answer", answer)
    graph.add_node("refuse", refuse)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "validate")
    graph.add_conditional_edges("validate", lambda s: "answer" if s["valid"] else "refuse")
    graph.add_edge("answer", END)
    graph.add_edge("refuse", END)
    return graph.compile()


def main() -> None:
    with TemporaryDirectory() as directory:
        retriever = RAGLineageRetriever(
            engine=build_sample(directory), top_k=1, dataset_version="v1"
        )
        result = build_graph(retriever).invoke({"question": "What is the refund policy?"})
        print({k: result[k] for k in ("answer", "sources", "audit")})


if __name__ == "__main__":
    main()
