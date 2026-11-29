"""Actionable integration errors; original engine failures retain their cause."""


class RAGLineageError(RuntimeError):
    """Base error for adapter operations."""


class DatasetNotBuiltError(RAGLineageError):
    """Build the engine before retrieval."""


class DatasetVersionError(RAGLineageError):
    """Requested version does not exist."""


class HistoricalRetrievalUnsupportedError(DatasetVersionError):
    """Manifests exist but the engine retains only its current searchable index."""


class ProvenanceError(RAGLineageError):
    """A retrieval hit cannot be reconciled with its persisted lineage node."""


class RetrievalError(RAGLineageError):
    """The underlying engine failed during retrieval."""
