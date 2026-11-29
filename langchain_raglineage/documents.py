"""Lossless conversion of supported retrieval provenance into Documents."""

import json
from collections.abc import Sequence

from langchain_core.documents import Document
from raglineage.audit.auditor import Auditor
from raglineage.schemas.audit import AnswerWithLineage, AuditReport, LineageEntry, RetrievalHit
from raglineage.schemas.lineage_node import LineageNode

from langchain_raglineage.exceptions import ProvenanceError
from langchain_raglineage.metadata import ProvenanceMetadata


def hit_to_document(hit: RetrievalHit, node: LineageNode | None = None) -> Document:
    """Copy provenance; copy a stored hash only from a matching original node.

    Without a node, content_hash is omitted, never recomputed or invented.
    A mismatched node or non-JSON score raises ProvenanceError.
    """
    metadata: ProvenanceMetadata = {
        "source": hit.source.uri,
        "source_ref": hit.source.model_dump(mode="json"),
        "lineage_id": hit.ln_id,
        "dataset_version": hit.dataset_version,
        "transform_chain": list(hit.transform_chain),
        "retrieval_score": hit.score,
    }
    if node is not None:
        if any(
            (
                node.ln_id != hit.ln_id,
                node.content != hit.content,
                node.source != hit.source,
                node.dataset_version != hit.dataset_version,
                node.transform_chain != hit.transform_chain,
            )
        ):
            raise ProvenanceError("Retrieved hit does not match its original lineage node")
        metadata["content_hash"] = node.content_hash
    try:
        json.dumps(metadata, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ProvenanceError("Retrieved provenance must be JSON-serializable") from exc
    return Document(id=hit.ln_id, page_content=hit.content, metadata=dict(metadata))


def audit_documents(documents: Sequence[Document], current_version: str | None) -> AuditReport:
    """Apply the core auditor to document provenance, without generating an answer.

    Staleness is the engine's version heuristic, not a source-file freshness check.
    This validates metadata shape, not authenticity of caller-supplied Documents.
    """
    try:
        entries = [
            LineageEntry(
                ln_id=doc.metadata["lineage_id"],
                score=doc.metadata["retrieval_score"],
                source=doc.metadata["source_ref"],
                dataset_version=doc.metadata["dataset_version"],
                transform_chain=doc.metadata["transform_chain"],
            )
            for doc in documents
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise ProvenanceError("Documents lack valid RAGLineage provenance") from exc
    return Auditor(current_version).audit(
        AnswerWithLineage(question="", answer="", lineage=entries)
    )
