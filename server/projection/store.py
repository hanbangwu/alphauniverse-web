from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Protocol

import pyarrow as pa
import pyarrow.parquet as pq

from server.config import POINTS, server_artifact


class PointWriter(Protocol):
    def write_table(self, table: pa.Table) -> None: ...


class Points(Protocol):
    """One projection's points, ``POINTS`` rows."""

    def file(self) -> Path:
        """The Parquet file the server sends."""
        ...

    def table(self, columns: list[str] | None = None) -> pa.Table:
        """The points, or only ``columns`` of them."""
        ...

    def writer(self) -> AbstractContextManager[PointWriter]:
        """Write the points, a table of ``POINTS`` rows at a time."""
        ...


class PointFiles:
    def __init__(self, role: str) -> None:
        self.role = role

    def file(self) -> Path:
        return server_artifact(self.role)

    def table(self, columns: list[str] | None = None) -> pa.Table:
        return pq.read_table(self.file(), columns=columns)

    @contextmanager
    def writer(self) -> Iterator[PointWriter]:
        with pq.ParquetWriter(self.file(), POINTS, compression="zstd") as writer:
            yield writer


MEAN_POINTS_STORE: Points = PointFiles("mean_points")
FULL_POINTS_STORE: Points = PointFiles("full_points")
MAP_POINTS_STORE: Points = PointFiles("any_position_points")


class Properties(Protocol):
    """Each galaxy's measured and predicted properties, ``PROPERTIES`` rows in ``tokens`` order."""

    def file(self) -> Path:
        """The Parquet file the server sends."""
        ...

    def table(self, columns: list[str] | None = None) -> pa.Table:
        """The properties, or only ``columns`` of them."""
        ...

    def save(self, table: pa.Table) -> None: ...


class PropertyFiles:
    def file(self) -> Path:
        return server_artifact("properties")

    def table(self, columns: list[str] | None = None) -> pa.Table:
        return pq.read_table(self.file(), columns=columns)

    def save(self, table: pa.Table) -> None:
        pq.write_table(table, self.file())


PROPERTIES_STORE: Properties = PropertyFiles()
