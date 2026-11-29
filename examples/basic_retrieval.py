"""Run: python examples/basic_retrieval.py. No services or credentials needed."""

import asyncio
import json
from tempfile import TemporaryDirectory

from _sample import build_sample

from langchain_raglineage import RAGLineageRetriever


def main() -> None:
    with TemporaryDirectory() as directory:
        retriever = RAGLineageRetriever(engine=build_sample(directory), top_k=1)
        documents = retriever.invoke("What is the refund policy?")
        print(json.dumps([doc.model_dump() for doc in documents], indent=2))
        assert asyncio.run(retriever.ainvoke("What is the refund policy?")) == documents


if __name__ == "__main__":
    main()
