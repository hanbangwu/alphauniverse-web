from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import LegacySurveyImage
from alphauniverse.config import (
    IMAGE_MODES,
    PROBABILITY_FLOOR,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_FLOOR,
    WIDTHS,
    device,
)
from alphauniverse.data import data
from alphauniverse.encoding.store import object_ids
from alphauniverse.predictions import store as predictions
from alphauniverse.predictions.store import fitted_basis
from tqdm import tqdm

from server.config import SEARCH_RANK, TOKEN_GRAMS
from server.projection.artifacts.whole_mode import TOKEN_SEARCH_STORE

ALIGNMENT = 32
ROWS = 64 * LegacySurveyImage.num_tokens


class Forms(NamedTuple):
    dense: Callable[[slice], torch.Tensor]
    shift: float
    floor: float
    count: int


def padded(vocabulary: int) -> int:
    return vocabulary + -vocabulary % ALIGNMENT


def stacked(
    store: predictions.Predictions,
    parts: Callable[[predictions.PredictionRows], tuple[np.ndarray, ...]],
) -> list[torch.Tensor]:
    count = store.count()
    stored, start = [], 0
    for rows in store.batches():
        tensors = [torch.tensor(array) for array in parts(rows)]
        if not stored:
            stored = [
                tensor.new_empty((count, *tensor.shape[1:]), device=device())
                for tensor in tensors
            ]
        for target, tensor in zip(stored, tensors, strict=True):
            target[start : start + rows.num_rows] = tensor
        start += rows.num_rows
    return stored


def image_forms(store: predictions.Predictions, survey: str) -> Forms:
    def parts(rows: predictions.PredictionRows) -> tuple[np.ndarray, ...]:
        codes, probabilities, spread = predictions.query_image_tokens(
            rows, survey, slice(None)
        )
        return codes.astype(np.int64), probabilities, spread

    codes, probabilities, spread = stacked(store, parts)

    def dense(part: slice) -> torch.Tensor:
        tile = spread.new_zeros(
            (*spread[part].shape, padded(MODALITY_INFO["tok_image"]["vocab_size"]))
        )
        tile[..., : MODALITY_INFO["tok_image"]["vocab_size"]] = spread[part, :, None]
        return tile.scatter_(-1, codes[part], probabilities[part])

    return Forms(dense, 0.0, PROBABILITY_FLOOR, store.count())


def spectrum_forms(store: predictions.Predictions, survey: str) -> Forms:
    _, _, mean_square, projected_mean = fitted_basis(store)[survey]
    (coefficients,) = stacked(
        store,
        lambda rows: (
            predictions.spectrum_token_coefficients(rows, survey, slice(None))
            + projected_mean,
        ),
    )
    return Forms(
        lambda part: coefficients[part],
        float(mean_square - projected_mean @ projected_mean),
        SPECTRUM_TOKEN_FLOOR,
        store.count(),
    )


def table_forms(store: predictions.Predictions, mode: str) -> Forms:
    def parts(rows: predictions.PredictionRows) -> tuple[np.ndarray]:
        values = rows.table_values(mode)
        padding = padded(values.shape[-1]) - values.shape[-1]
        return (np.pad(values, ((0, 0), (0, 0), (0, padding))),)

    (values,) = stacked(store, parts)
    return Forms(lambda part: values[part], 0.0, PROBABILITY_FLOOR, store.count())


def forms(store: predictions.Predictions, mode: str) -> Forms:
    if mode in IMAGE_MODES:
        return image_forms(store, IMAGE_MODES[mode])
    if mode in SPECTRUM_MODES:
        return spectrum_forms(store, SPECTRUM_MODES[mode])
    return table_forms(store, mode)


def summed(overlaps: torch.Tensor, forms: Forms, dim: int) -> torch.Tensor:
    return (
        (overlaps + forms.shift)
        .clamp_min_(forms.floor)
        .log_()
        .sum(dim, dtype=torch.float64)
    )


def scores(
    left: torch.Tensor, right: torch.Tensor, forms: Forms
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count, slots, _ = left.shape
    products = (left.flatten(0, 1) @ right.flatten(0, 1).T).view(
        count, slots, len(right), slots
    )
    return (
        summed(products.diagonal(dim1=1, dim2=3), forms, -1),
        summed(products.amax(dim=3), forms, 1),
        summed(products.amax(dim=1), forms, 2),
    )


def grams(mode: str, galaxies: Forms) -> dict[str, torch.Tensor]:
    """Every galaxy's score against every galaxy for each gram of ``mode`` in
    ``TOKEN_GRAMS``: matching slot by slot, then at any position."""
    size = ROWS // WIDTHS[mode]
    found = {
        name: torch.empty(galaxies.count, galaxies.count, device=device())
        for name in TOKEN_GRAMS[mode]
    }
    for first in tqdm(range(0, galaxies.count, size), desc=mode):
        rows = slice(first, first + size)
        left = galaxies.dense(rows)
        for second in range(first, galaxies.count, size):
            columns = slice(second, second + size)
            right = left if second == first else galaxies.dense(columns)
            same, forward, backward = scores(left, right, galaxies)
            for matrix, direct, transposed in zip(
                found.values(), (same, forward), (same.T, backward.T)
            ):
                matrix[rows, columns] = direct
                if second > first:
                    matrix[columns, rows] = transposed
    return found


def centered(gram: torch.Tensor) -> torch.Tensor:
    return gram - gram.mean(dim=1, keepdim=True) - gram.mean(dim=0) + gram.mean()


def token_search(gram: torch.Tensor) -> dict[str, np.ndarray]:
    """A gram's factorization into ``SEARCH_RANK`` query and gallery components,
    whose products less ``offsets`` approximate it."""
    matrix = centered(gram)
    values, vectors = torch.linalg.eigh(matrix.T @ matrix)
    rank = min(SEARCH_RANK, len(gram) - 1)
    right = vectors[:, -rank:].flip(1)
    scale = values[-rank:].flip(0).clamp_min(0).sqrt().sqrt()
    found = {
        "queries": matrix @ right / scale,
        "galleries": right * scale,
        "offsets": gram.mean(dim=0),
    }
    return {part: values.float().cpu().numpy() for part, values in found.items()}


def generate_token_search() -> None:
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    try:
        for mode in TOKEN_GRAMS:
            for name, gram in grams(mode, forms(data().predictions, mode)).items():
                TOKEN_SEARCH_STORE.save(
                    name, object_ids(data().tokens), token_search(gram.double())
                )
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
