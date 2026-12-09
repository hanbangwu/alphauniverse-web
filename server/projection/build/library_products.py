from functools import cache

from alphauniverse.data import hugging_face_root
from alphauniverse.encoding.store import CellFiles, Cells
from alphauniverse.predictions.build.embeddings import (
    JointEmbedding,
    JointEmbeddingFiles,
)


@cache
def encoded() -> Cells:
    """The library's ``encoded`` product, read from :func:`hugging_face_root`."""
    return CellFiles(hugging_face_root(), "encoded")


@cache
def joint_embedding() -> JointEmbedding:
    """The library's ``joint_embedding`` product, read from :func:`hugging_face_root`."""
    return JointEmbeddingFiles(hugging_face_root())
