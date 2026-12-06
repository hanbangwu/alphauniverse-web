import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from tests.products import Fakes


@pytest.fixture(scope="session")
def password() -> str:
    os.environ["ACCESS_PASSWORD"] = "test-password"
    return os.environ["ACCESS_PASSWORD"]


@pytest.fixture(scope="session")
def client(products: Fakes, password: str) -> Iterator[TestClient]:
    from server.main import app

    headers = {"Authorization": f"Bearer {password}"}
    with TestClient(app, headers=headers) as opened:
        yield opened
