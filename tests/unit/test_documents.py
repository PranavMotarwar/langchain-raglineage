import json

import pytest
from langchain_core.documents import Document
from raglineage.schemas.audit import RetrievalHit
from raglineage.schemas.lineage_node import (
    APISource,
    FileSource,
    LineageNode,
    PDFSource,
    TabularSource,
)

from langchain_raglineage import audit_documents, hit_to_document
from langchain_raglineage.exceptions import ProvenanceError


@pytest.mark.parametrize(
    "source",
    [
        FileSource(uri="guide.txt", line_start=1, line_end=4),
        PDFSource(uri="report.pdf", page=14, section="Risk"),
        TabularSource(uri="data.csv", row=0, column="risk"),
        APISource(uri="https://example.invalid/data", request_id="r1", timestamp="2026-01-01"),
    ],
)
def test_conversion_preserves_source_and_stored_hash(source):
    hit = RetrievalHit(
        content="original",
        score=0.6,
        ln_id="id1",
        source=source,
        dataset_version="v1",
        transform_chain=["read", "normalize"],
    )
    node = LineageNode(**hit.model_dump(exclude={"score"}), content_hash="stored-hash")
    doc = hit_to_document(hit, node)
    assert doc.id == "id1" and doc.page_content == "original"
    assert doc.metadata == {
        "source": source.uri,
        "source_ref": source.model_dump(mode="json"),
        "lineage_id": "id1",
        "dataset_version": "v1",
        "content_hash": "stored-hash",
        "transform_chain": ["read", "normalize"],
        "retrieval_score": 0.6,
    }
    assert json.loads(json.dumps(doc.metadata, allow_nan=False)) == doc.metadata
    doc.metadata["transform_chain"].append("changed")
    doc.metadata["source_ref"]["uri"] = "changed"
    assert hit.transform_chain == ["read", "normalize"]
    assert hit.source.uri == source.uri
    assert "content_hash" not in hit_to_document(hit).metadata


@pytest.mark.parametrize(
    "field,value",
    [
        ("ln_id", "wrong"),
        ("content", "changed"),
        ("dataset_version", "v2"),
        ("transform_chain", ["changed"]),
        ("source", FileSource(uri="other.txt")),
    ],
)
def test_mismatched_node_rejected(engine, field, value):
    hit = engine.retrieve("refund", k=1)[0]
    node = engine.graph.get_node(hit.ln_id).model_copy(update={field: value})
    with pytest.raises(ProvenanceError):
        hit_to_document(hit, node)


def test_non_json_score_rejected(engine):
    hit = engine.retrieve("refund", k=1)[0].model_copy(update={"score": float("nan")})
    with pytest.raises(ProvenanceError):
        hit_to_document(hit)


def test_audit_uses_engine_heuristic(engine):
    doc = hit_to_document(engine.retrieve("refund", k=1)[0])
    assert audit_documents([doc], "v1").staleness_check == "pass"
    assert audit_documents([doc], "v1.5").staleness_check == "warning"
    assert audit_documents([doc], "v3").staleness_check == "fail"
    other = doc.model_copy(deep=True)
    other.metadata["dataset_version"] = "v2"
    assert audit_documents([doc, other], "v2").version_consistency == "mixed_versions"
    assert audit_documents([], "v2").version_consistency == "unknown"
    assert audit_documents([], "v2").staleness_check == "warning"
    with pytest.raises(ProvenanceError):
        audit_documents([Document(page_content="no provenance")], "v1")
