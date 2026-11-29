"""LangChain integration for RAGLineage."""

from langchain_raglineage.documents import audit_documents, hit_to_document
from langchain_raglineage.metadata import ProvenanceMetadata, RetrievalFilters
from langchain_raglineage.retrievers import RAGLineageRetriever
from langchain_raglineage.tracing import TraceOptions

__version__ = "0.1.0"
__all__ = [
    "RAGLineageRetriever",
    "RetrievalFilters",
    "ProvenanceMetadata",
    "TraceOptions",
    "audit_documents",
    "hit_to_document",
]
