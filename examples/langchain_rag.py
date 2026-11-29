"""Runnable retrieval -> prompt -> fake LLM; replace fake model in your own app."""

from tempfile import TemporaryDirectory

from _sample import build_sample
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from langchain_raglineage import RAGLineageRetriever


def build_chain(retriever: RAGLineageRetriever):
    prompt = ChatPromptTemplate.from_template(
        "Answer using the following context.\n{context}\nQuestion: {question}"
    )
    # This model is a fixture, NOT an answer-quality or reproducibility claim.
    model = FakeListChatModel(responses=["Refunds are available within thirty days."])
    context = RunnableLambda(
        lambda docs: "\n".join(f"[{doc.metadata['source']}] {doc.page_content}" for doc in docs)
    )
    return (
        RunnablePassthrough.assign(documents=RunnableLambda(lambda x: x["question"]) | retriever)
        | RunnablePassthrough.assign(context=RunnableLambda(lambda x: x["documents"]) | context)
        | RunnablePassthrough.assign(answer=prompt | model | StrOutputParser())
        | RunnableLambda(
            lambda x: {
                "answer": x["answer"],
                "sources": [d.metadata for d in x["documents"]],
            }
        )
    )


def main() -> None:
    with TemporaryDirectory() as directory:
        chain = build_chain(RAGLineageRetriever(engine=build_sample(directory), top_k=1))
        print(chain.invoke({"question": "What is the refund policy?"}))


if __name__ == "__main__":
    main()
