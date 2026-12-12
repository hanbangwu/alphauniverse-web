from functools import cache
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import torch
from alphauniverse.config import MODES, tensor, tensor_array

from server.config import ANYWHERE_GRAMS, GRAM_NAMES, server_artifact

PARTS = ("queries", "galleries", "offsets")


class TokenSearch(Protocol):
    """Each gram's factorization, in ``tokens`` order."""

    def parts(self, name: str) -> dict[str, np.ndarray]:
        """A gram's query vectors, gallery vectors and offsets, one row per galaxy."""
        ...

    def save(
        self, name: str, object_ids: pa.Array, parts: dict[str, np.ndarray]
    ) -> None: ...


class TokenSearchFiles:
    def parts(self, name: str) -> dict[str, np.ndarray]:
        found = ds.dataset(
            server_artifact(f"token_search_{name}"), format="arrow"
        ).to_table()
        return {part: tensor(found.column(part)) for part in PARTS}

    def save(
        self, name: str, object_ids: pa.Array, parts: dict[str, np.ndarray]
    ) -> None:
        table = pa.table(
            {"object_id": object_ids}
            | {part: tensor_array(parts[part]) for part in PARTS}
        )
        path = str(server_artifact(f"token_search_{name}"))
        with pa.ipc.new_file(path, table.schema) as writer:
            writer.write_table(table)


TOKEN_SEARCH_STORE: TokenSearch = TokenSearchFiles()


@cache
def stored(name: str) -> dict[str, torch.Tensor]:
    return {
        part: torch.from_numpy(values)
        for part, values in TOKEN_SEARCH_STORE.parts(name).items()
    }


def scores(queries: torch.Tensor, found: dict[str, torch.Tensor]) -> torch.Tensor:
    return queries @ found["galleries"].T + found["offsets"]


def whole_mode_totals(galaxies: np.ndarray) -> dict[str, np.ndarray]:
    totals = {}
    for mode, name in zip(MODES, ANYWHERE_GRAMS, strict=True):
        found = stored(name)
        totals[mode] = scores(found["queries"][galaxies], found).double().numpy()
    return totals


def contributions(totals: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        mode: (values - values.mean(axis=-1, keepdims=True))
        / values.std(axis=-1, keepdims=True)
        / len(totals)
        for mode, values in totals.items()
    }


def scaled(block: np.ndarray) -> np.ndarray:
    centered = block - block.mean(axis=0)
    return centered / np.sqrt((centered**2).sum(axis=1).mean())


def joint_embedding() -> np.ndarray:
    """Every galaxy's gallery vectors of every gram, each gram's centered and
    scaled to unit mean square norm, side by side: ``float32``, galaxies ×
    (``SEARCH_RANK`` × the number of grams)."""
    return np.concatenate(
        [scaled(TOKEN_SEARCH_STORE.parts(name)["galleries"]) for name in GRAM_NAMES],
        axis=1,
    )
