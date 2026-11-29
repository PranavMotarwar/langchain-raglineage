"""Deterministic, disposable offline sample dataset shared by the examples."""

from pathlib import Path

from raglineage import RagLineage


def build_sample(directory: str) -> RagLineage:
    path = Path(directory)
    (path / "policy.txt").write_text("Refunds are available within thirty days of purchase.")
    (path / "support.txt").write_text("Support is available Monday through Friday.")
    engine = RagLineage(path, embed_backend="hash", store_backend="numpy")
    engine.build("v1")
    return engine
