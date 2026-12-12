from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pytest

from server.projection.artifacts import parametric_umap as umap_module
from server.projection.artifacts.parametric_umap import stream
from tests.products import Fakes, fakes, identifiers, populate, using

GALAXIES = 4


@pytest.fixture(scope="module")
def runs(products: Fakes) -> Iterator[list[dict[str, pa.Table]]]:
    with pytest.MonkeyPatch.context() as patch, using(fakes()) as found:
        patch.setattr(umap_module, "WANDB_MODE", "disabled")
        patch.setattr(umap_module, "EPOCHS", 1)
        populate(found, GALAXIES)
        tables = []
        for _ in range(2):
            umap_module.generate_projections()
            tables.append(
                {
                    "mean_points": found.mean_points.table(),
                    "full_points": found.full_points.table(),
                }
            )
        yield tables


def test_each_galaxy_gets_one_mean_point_in_galaxy_order(
    runs: list[dict[str, pa.Table]],
) -> None:
    """Mean points follow the stored galaxy order, one per galaxy."""
    mean_points = runs[0]["mean_points"]

    assert mean_points.column("object_id").to_pylist() == identifiers(GALAXIES)


def test_projections_are_deterministic(runs: list[dict[str, pa.Table]]) -> None:
    """Two builds from the same products give the same points."""
    first, second = runs

    for role in first:
        assert first[role].equals(second[role])


def test_scan_returns_each_chosen_embedding_in_the_order_asked(products: Fakes) -> None:
    """A scan for a sample of embeddings returns them in the sample's order."""
    streamed = np.concatenate([values for _, _, values in stream()])
    chosen = np.random.default_rng(0).permutation(len(streamed))[: len(streamed) // 3]

    _, taken = umap_module.scan(products.tokens.count(), chosen)

    np.testing.assert_array_equal(taken, streamed[chosen])


def test_scan_rejects_a_sample_past_the_streamed_embeddings(products: Fakes) -> None:
    """A sample index past the last embedding is an error, not a short result."""
    with pytest.raises(ValueError, match="streamed embeddings"):
        umap_module.scan(
            products.tokens.count(), np.array([umap_module.embedding_count()])
        )
