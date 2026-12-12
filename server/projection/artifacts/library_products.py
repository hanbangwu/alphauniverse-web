from functools import cache

from alphauniverse.data import hugging_face_root
from alphauniverse.encoding.store import CellFiles, Cells


@cache
def encoded() -> Cells:
    """The library's ``encoded`` product, read from :func:`hugging_face_root`."""
    return CellFiles(hugging_face_root(), "encoded")
