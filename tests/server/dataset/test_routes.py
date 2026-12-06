import pyarrow as pa
from fastapi.testclient import TestClient

from tests.products import Fakes

ARROW = "application/vnd.apache.arrow.stream"


def test_positions_are_in_galaxy_order(client: TestClient, products: Fakes) -> None:
    """Row i of /positions is galaxy i, as the web app indexes it."""
    response = client.get("/positions")

    positions = pa.ipc.open_stream(response.content).read_all()
    assert response.headers["content-type"] == ARROW
    assert positions.num_rows == products.tokens.count()
    galaxy = client.get("/galaxy/galaxy-6").json()
    assert positions.column("ra")[6].as_py() == galaxy["ra"]
    assert positions.column("dec")[6].as_py() == galaxy["dec"]
