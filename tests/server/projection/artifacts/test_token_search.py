import numpy as np
import pytest
import torch
from alphauniverse.config import REDSHIFT, WIDTHS

from server.projection.artifacts import token_search
from tests.products import GALAXIES, Fakes


def test_tiled_grams_equal_one_tile_s(
    products: Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Filling a gram tile by tile, each mirrored below the diagonal, gives the gram of one tile."""
    forms = token_search.forms(products.predictions, REDSHIFT)
    whole = token_search.grams(REDSHIFT, forms)[REDSHIFT]
    monkeypatch.setattr(token_search, "ROWS", 5 * WIDTHS[REDSHIFT])

    tiled = token_search.grams(REDSHIFT, forms)[REDSHIFT]

    assert whole.shape == (GALAXIES, GALAXIES)
    torch.testing.assert_close(tiled, whole)


def test_token_search_scores_rank_each_query_as_its_gram_row() -> None:
    """At full rank, queries against galleries plus offsets are each gram row shifted by a constant."""
    gram = torch.from_numpy(np.random.default_rng(0).normal(size=(GALAXIES, GALAXIES)))

    found = token_search.token_search(gram)

    scores = found["queries"] @ found["galleries"].T + found["offsets"]
    shift = scores - gram.numpy()
    np.testing.assert_allclose(
        shift, np.broadcast_to(shift[:, :1], shift.shape), atol=1e-4
    )
