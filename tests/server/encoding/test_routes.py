import numpy as np
import pytest
from aion.modalities import DESISpectrum, LegacySurveyImage
from alphauniverse.config import DATASET_LS_SUFFIX, TOKEN_SURVEYS
from fastapi.testclient import TestClient

from tests.products import Fakes


@pytest.mark.parametrize("galaxy", [0, 1, 6])
def test_coverage_reports_every_survey(
    client: TestClient, products: Fakes, galaxy: int
) -> None:
    """Each survey flag says whether the galaxy has tokens from that survey."""
    rows = client.get(f"/galaxy/galaxy-{galaxy}").json()

    assert rows.keys() == {"object_id", "ra", "dec", *TOKEN_SURVEYS}
    for survey in TOKEN_SURVEYS:
        assert rows[survey] is products.tokens.cells(survey)[galaxy].is_valid


def test_galaxy_is_named_by_its_legacy_survey_object_and_position(
    client: TestClient, products: Fakes
) -> None:
    """A galaxy's identity comes from its own dataset row."""
    rows = client.get("/galaxy/galaxy-3").json()

    stored = products.dataset()[3]
    assert (rows["object_id"], rows["ra"], rows["dec"]) == (
        stored[f"object_id{DATASET_LS_SUFFIX}"],
        stored[f"ra{DATASET_LS_SUFFIX}"],
        stored[f"dec{DATASET_LS_SUFFIX}"],
    )


@pytest.mark.parametrize(
    ("survey", "path"),
    [("hsc", "image/hsc/false_color"), ("desi", "spectrum/desi/false_color")],
)
def test_unmatched_observations_are_not_found(
    client: TestClient, products: Fakes, survey: str, path: str
) -> None:
    """False color of an observation the galaxy lacks is a 404, not an empty body."""
    unmatched = products.tokens.cells(survey).is_valid().to_pylist().index(False)

    assert client.get(f"/galaxy/galaxy-{unmatched}/{path}").status_code == 404


@pytest.mark.parametrize(
    ("survey", "kind", "slots"),
    [
        ("ls", "image", LegacySurveyImage.num_tokens),
        ("hsc", "image", LegacySurveyImage.num_tokens),
        ("desi", "spectrum", DESISpectrum.num_tokens - 1),
        ("sdss", "spectrum", DESISpectrum.num_tokens - 1),
    ],
)
def test_false_color_is_an_rgb_byte_per_channel_per_slot(
    client: TestClient, products: Fakes, survey: str, kind: str, slots: int
) -> None:
    """False color skips each cell's non-slot tokens and sends three bytes per slot."""
    galaxy = int(np.flatnonzero(products.tokens.cells(survey).is_valid())[-1])

    response = client.get(f"/galaxy/galaxy-{galaxy}/{kind}/{survey}/false_color")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert len(response.content) == slots * 3


@pytest.mark.parametrize(
    "path",
    [
        "/galaxy/{galaxy}/image/ls",
        "/galaxy/{galaxy}/image/hsc/false_color",
        "/galaxy/{galaxy}/image/hsc/aion_prediction/false_color",
        "/galaxy/{galaxy}/image/hsc/aion_prediction",
        "/galaxy/{galaxy}",
        "/galaxy/{galaxy}/spectrum/sdss",
        "/galaxy/{galaxy}/spectrum/desi/false_color",
        "/galaxy/{galaxy}/spectrum/desi/aion_prediction/false_color",
        "/galaxy/{galaxy}/spectrum/sdss/aion_prediction",
        "/galaxy/{galaxy}/table",
    ],
)
def test_an_unknown_galaxy_is_not_found(client: TestClient, path: str) -> None:
    """Every per-galaxy route resolves the galaxy and answers 404 for an unknown one."""
    assert client.get(path.format(galaxy="unknown")).status_code == 404
