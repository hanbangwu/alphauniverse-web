from functools import cache
from typing import Protocol

import numpy as np
import pyarrow.dataset as ds
import torch
from alphauniverse.config import MODES, tensor

from server.config import ANYWHERE_GRAMS, server_artifact

PARTS = ("queries", "galleries", "offsets")


class TokenSearch(Protocol):
    def parts(self, name: str) -> dict[str, np.ndarray]:
        """A gram's query vectors, gallery vectors and offsets, one row per galaxy."""
        ...


class TokenSearchFiles:
    def parts(self, name: str) -> dict[str, np.ndarray]:
        found = ds.dataset(
            server_artifact(f"token_search_{name}"), format="arrow"
        ).to_table()
        return {part: tensor(found.column(part)) for part in PARTS}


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
