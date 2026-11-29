"""Offline fixtures; all default tests run with external sockets disabled."""

from pathlib import Path

import pytest
from raglineage import RagLineage


@pytest.fixture(autouse=True)
def no_ambient_credentials(monkeypatch):
    for name in (
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_TRACING",
        "LANGSMITH_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def engine(tmp_path: Path):
    docs = tmp_path / "data"
    docs.mkdir()
    for i, text in enumerate(
        [
            "Refund policy: refunds are available for thirty days.",
            "Warranty policy: warranties last two years.",
            "Support policy: support opens at eight AM.",
            "Security policy: encrypt all stored records.",
        ]
    ):
        (docs / f"policy-{i}.txt").write_text(text)
    rag = RagLineage(docs, embed_backend="hash", store_backend="numpy")
    rag.build("v1")
    return rag
