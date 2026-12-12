from server.projection.artifacts import maps
from tests.products import GALAXIES, Fakes


def test_each_galaxy_s_neighbors_are_every_other_galaxy_once(products: Fakes) -> None:
    """With room for every galaxy, a galaxy's neighbors are all the others, never itself."""
    found = maps.nearest(GALAXIES, GALAXIES - 1)[1]

    for galaxy, neighbors in enumerate(found.tolist()):
        assert sorted(neighbors) == [
            other for other in range(GALAXIES) if other != galaxy
        ]
