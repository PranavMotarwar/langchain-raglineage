import importlib.util
import runpy
import sys
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableLambda
from raglineage import RagLineage

from langchain_raglineage import RAGLineageRetriever

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def load_example(name, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chain_preserves_provenance(engine, monkeypatch):
    module = load_example("langchain_rag", monkeypatch)
    result = module.build_chain(RAGLineageRetriever(engine=engine, top_k=1)).invoke(
        {"question": "refund"}
    )
    assert "thirty" in result["answer"]
    assert result["sources"][0]["content_hash"]
    assert result["sources"][0]["source_ref"]["type"] == "file"


async def test_graph_validation_generation_and_refusal(engine, monkeypatch):
    module = load_example("langgraph_workflow", monkeypatch)
    graph = module.build_graph(RAGLineageRetriever(engine=engine, top_k=1))
    result = await graph.ainvoke({"question": "refund"})
    assert result["valid"] and result["sources"][0]["lineage_id"]
    assert result["audit"]["version_consistency"] == "single_version"
    empty = module.build_graph(RAGLineageRetriever(engine=engine, filters={"min_score": 1.1}))
    assert not empty.invoke({"question": "refund"})["valid"]
    assert empty.invoke({"question": "refund"})["sources"] == []


@pytest.mark.parametrize(
    "name", ["basic_retrieval", "langchain_rag", "langgraph_workflow", "langsmith_tracing"]
)
def test_documented_examples_offline(name, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    monkeypatch.setattr(sys, "argv", [name])
    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")


def test_reload_batch_and_json(engine):
    loaded = RagLineage(engine.source)
    retriever = RAGLineageRetriever(engine=loaded, top_k=1)
    documents = retriever.batch(["refund", "warranty"])
    assert [d[0].metadata["source"] for d in documents] == [
        str(engine.source / "policy-0.txt"),
        str(engine.source / "policy-1.txt"),
    ]
    assert (retriever | RunnableLambda(lambda docs: docs[0].metadata)).invoke("refund")[
        "content_hash"
    ]


def test_pdf_and_tabular_provenance(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    page = writer.add_blank_page(width=612, height=792)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/F1"): DictionaryObject(
                        {
                            NameObject("/Type"): NameObject("/Font"),
                            NameObject("/Subtype"): NameObject("/Type1"),
                            NameObject("/BaseFont"): NameObject("/Helvetica"),
                        }
                    ),
                }
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 72 720 Td (Warranty lasts two years.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(tmp_path / "manual.pdf")
    (tmp_path / "data.csv").write_text("name,price\nWidget,99\n")
    engine = RagLineage(tmp_path)
    engine.build("v1")
    docs = RAGLineageRetriever(engine=RagLineage(tmp_path)).invoke("warranty")
    pdf = next(d for d in docs if d.metadata["source_ref"]["type"] == "pdf")
    assert pdf.metadata["source_ref"]["page"] == 2
    tabular = next(d for d in docs if d.metadata["source_ref"]["type"] == "tabular")
    assert tabular.metadata["source_ref"]["row"] == 0
    assert all(d.metadata["content_hash"] for d in docs)
