import io

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from aion.modalities import DESISpectrum, LegacySurveyImage
from alphauniverse.config import N_TABLE_VALUES, REDSHIFT
from alphauniverse.search import pql
from astropy.table import Table
from fastapi.testclient import TestClient

from server.config import REDSHIFT_TABLE_VALUE
from tests.products import Fakes

ARROW = "application/vnd.apache.arrow.stream"
WIDTHS = {
    "ls_image": LegacySurveyImage.num_tokens,
    "hsc_image": LegacySurveyImage.num_tokens,
    "desi_spectrum": DESISpectrum.num_tokens - 1,
    "sdss_spectrum": DESISpectrum.num_tokens - 1,
    "table_values": N_TABLE_VALUES,
}


def _search(client: TestClient, path: str = "/search", **query) -> pa.Table:
    response = client.get(path, params=query)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == ARROW
    return pa.ipc.open_stream(io.BytesIO(response.content)).read_all()


def test_search_returns_the_galaxy_then_its_matches_with_every_map(
    client: TestClient,
) -> None:
    """The query galaxy leads, and every match carries a full-width map of every mode."""
    table = _search(client, galaxy="galaxy-2", ls_image=[100, 101], matches=5)

    assert 1 < table.num_rows <= 6
    assert table.column("galaxy")[0].as_py() == "galaxy-2"
    for name, width in WIDTHS.items():
        assert len(table.column(name)[0]) == width
        assert np.isfinite(np.asarray(table.column(name).to_pylist())).all()


def test_only_selected_modes_have_a_sum(client: TestClient) -> None:
    """A mode's score column is filled only when the selection touches it, the redshift included."""
    table = _search(
        client,
        galaxy="galaxy-0",
        sdss_spectrum=[10, 11],
        table_values=[REDSHIFT_TABLE_VALUE, 1],
        matches=5,
    )

    sums = {
        name
        for name in table.column_names
        if name.endswith("_sum") and table.column(name).null_count == 0
    }
    assert sums == {"sdss_spectrum_sum", "redshift_sum", "ls_table_sum"}
    assert table.column("score").null_count == 0


def test_only_selected_token_modes_have_positions(client: TestClient) -> None:
    """Each selected image or spectrum mode reports one best position per selected token."""
    table = _search(
        client, galaxy="galaxy-0", ls_image=[3, 4], desi_spectrum=[10], matches=5
    )

    assert {
        len(places) for places in table.column("ls_image_positions").to_pylist()
    } == {2}
    assert {
        len(places) for places in table.column("desi_spectrum_positions").to_pylist()
    } == {1}
    assert table.column("hsc_image_positions").null_count == table.num_rows


def test_saliency_returns_one_row_with_every_map(client: TestClient) -> None:
    """Saliency is one row with a full-width map of every mode."""
    response = client.get(
        "/saliency", params={"galaxy": "galaxy-2", "ls_image": [100, 101]}
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == ARROW
    table = pa.ipc.open_stream(io.BytesIO(response.content)).read_all()
    assert table.num_rows == 1
    assert {name: len(table.column(name)[0]) for name in table.column_names} == WIDTHS


def test_has_flags_say_which_galaxies_observed_each_mode(
    client: TestClient, products: Fakes
) -> None:
    """Each has_ flag is the matched galaxy's own observation, not the query's."""
    table = _search(client, galaxy="galaxy-1", ls_image=[100], matches=11)

    galaxies = pc.index_in(
        table.column("galaxy"), products.tokens.object_ids()
    ).to_numpy()
    for column in ("ls", "hsc", "desi", "sdss", REDSHIFT):
        np.testing.assert_array_equal(
            table.column(f"has_{column}").to_numpy(zero_copy_only=False),
            products.tokens.cells(column)
            .is_valid()
            .to_numpy(zero_copy_only=False)[galaxies],
        )


@pytest.mark.parametrize(
    "table_value",
    [pql.TABLE_SLOTS.index(("hsc_table", 0)), REDSHIFT_TABLE_VALUE],
)
def test_a_catalog_value_the_galaxy_lacks_is_searched_on_its_prediction(
    client: TestClient, table_value: int
) -> None:
    """A table value selects its catalog's mode even when the query galaxy lacks that catalog."""
    table = _search(client, galaxy="galaxy-1", table_values=[table_value], matches=5)

    assert table.column("galaxy")[0].as_py() == "galaxy-1"
    assert table.column("predicted")[0].as_py()


def test_whole_mode_search_names_the_observations_matched_on_prediction(
    client: TestClient,
) -> None:
    """Whole-mode search names, per galaxy, the observations it matched on AION's prediction."""
    table = _search(
        client,
        "/search/modes",
        galaxy="galaxy-1",
        modes=["ls_image", "desi_spectrum"],
        matches=5,
    )

    assert table.column("galaxy")[0].as_py() == "galaxy-1"
    assert table.column("predicted")[0].as_py() == ["DESI spectrum"]
    assert len(table.column("ls_image")[0]) == LegacySurveyImage.num_tokens


@pytest.mark.parametrize(
    ("path", "query"),
    [
        ("/search/download", {"ls_image": [25]}),
        ("/search/modes/download", {"modes": ["redshift"]}),
    ],
)
def test_search_downloads_are_ecsv_with_the_galaxy_and_its_matches(
    client: TestClient, path: str, query: dict
) -> None:
    """Both downloads are ECSV tables of the query galaxy and the same matches as the search."""
    response = client.get(path, params={"galaxy": "galaxy-2", "matches": 5, **query})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    searched = _search(
        client, path.removesuffix("/download"), galaxy="galaxy-2", matches=5, **query
    )
    assert len(Table.read(response.text, format="ascii.ecsv")) == searched.num_rows


def test_search_without_a_selection_is_rejected(client: TestClient) -> None:
    """The library's refusal of an empty selection reaches the client as a 422."""
    assert client.get("/search", params={"galaxy": "galaxy-0"}).status_code == 422
