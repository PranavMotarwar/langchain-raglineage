"""Typed retrieval filters and provenance schema."""

from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field
from raglineage.retrieval.filters import FilterConfig


class ProvenanceMetadata(TypedDict):
    """JSON-safe metadata; source_ref retains page/row/line and other source details."""

    source: str
    source_ref: dict[str, Any]
    lineage_id: str
    dataset_version: str
    transform_chain: list[str]
    retrieval_score: float
    content_hash: NotRequired[str]


class RetrievalFilters(BaseModel):
    """Only filters implemented by RAGLineage; arbitrary metadata is rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    source_uri: str | None = None
    source_type: Literal["file", "pdf", "tabular", "api"] | None = None
    min_score: float = Field(default=0.0, allow_inf_nan=False)

    def to_engine(self, dataset_version: str | None = None) -> FilterConfig:
        """Return a fresh engine filter without mutating caller-owned state."""
        return FilterConfig(dataset_version=dataset_version, **self.model_dump())
