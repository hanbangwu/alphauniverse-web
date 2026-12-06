from pathlib import Path
from typing import get_args

import pytest
from fastapi.testclient import TestClient

from server.config import Projection
from tests.products import Fakes


@pytest.mark.parametrize("projection", get_args(Projection))
def test_projection_head_is_served(client: TestClient, projection: str) -> None:
    """Every projection named in the API has a file to serve."""
    assert client.head(f"/projections/{projection}").status_code == 200


def test_missing_properties_file_is_not_found(
    client: TestClient, products: Fakes, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing properties file is a 404, not a 500."""
    monkeypatch.setattr(products.properties, "file", lambda: tmp_path / "missing")

    assert client.get("/galaxies/property").status_code == 404
