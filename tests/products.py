import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import DESISpectrum, LegacySurveyImage
from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    AION_MODALITIES,
    AION_SPECTRUM_GRID,
    DATASET_LS_SUFFIX,
    HSC_BANDS,
    HSC_TABLE_COLUMNS,
    IMAGE_MODES,
    KEPT,
    LS_BANDS,
    LS_TABLE_COLUMNS,
    MODES,
    REDSHIFT,
    REDSHIFT_COLUMNS,
    SEARCH_RANK,
    SEED,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_RANK,
    STORE_COLUMNS,
    TABLE_MODES,
    TABLE_VALUE_COLUMNS,
    TOKEN_SURVEYS,
    TOP_CODES,
    WEMM_DIM,
    WIDTHS,
    store_schema,
)
from alphauniverse.dataset import dataset as dataset_module
from alphauniverse.encoding import store as encoding_store
from alphauniverse.predictions import store as predictions_store
from alphauniverse.predictions.build import embeddings, grams
from alphauniverse.search import store as search_store
from alphauniverse.text_search import text_search
from alphauniverse.text_search.build import text_regression, text_views
from datasets import Dataset, Features, Sequence, Value
from numpy.typing import ArrayLike
from scipy.special import softmax

from server.config import ANYWHERE_GRAMS, POINTS, PROBED, PROPERTIES, points
from server.projection import store as projection_store
from server.projection.build import parametric_umap, whole_mode

Predicted = dict[str, np.ndarray]
PACKAGES = ("alphauniverse", "server")

TOKEN_COUNTS = {
    "ls": LegacySurveyImage.num_tokens + len(LS_TABLE_COLUMNS),
    "hsc": LegacySurveyImage.num_tokens + len(HSC_TABLE_COLUMNS),
    "desi": DESISpectrum.num_tokens,
    "sdss": DESISpectrum.num_tokens,
    REDSHIFT: 1,
}
BATCH = 4


def forget() -> None:
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] not in PACKAGES:
            continue
        for value in vars(module).values():
            if getattr(value, "__module__", None) == name and hasattr(
                value, "cache_clear"
            ):
                value.cache_clear()


class FakeCells:
    """A store of cells held as Python lists."""

    def __init__(self, role: str) -> None:
        self.type = store_schema(role).field(STORE_COLUMNS[0]).type
        self.rows: list[dict] = []

    def count(self) -> int:
        return len(self.rows)

    def object_ids(self) -> pa.Array:
        return pa.array([row["object_id"] for row in self.rows], pa.string())

    def cells(self, survey: str) -> pa.ChunkedArray:
        return pa.chunked_array(
            [pa.array([row.get(survey) for row in self.rows], self.type)]
        )

    @contextmanager
    def writer(self) -> Iterator["FakeCells"]:
        self.rows = []
        yield self

    def write(self, rows: list[dict]) -> None:
        self.rows.extend(rows)


SPECTRUM_SLOTS = DESISpectrum.num_tokens - 1
IMAGE_FIELDS = {
    "image_codes": ("codes", KEPT),
    "image_probabilities": ("probabilities", KEPT),
    "image_rest": ("rest", None),
    "image_query_codes": ("query_codes", TOP_CODES - KEPT),
    "image_query_probabilities": ("query_probabilities", TOP_CODES - KEPT),
    "image_tails": ("tails", None),
}
SPECTRUM_FIELDS = {
    "spectrum_coefficients": ("coefficients", SPECTRUM_TOKEN_RANK),
    "spectrum_offsets": ("offsets", None),
    "spectrum_steps": ("steps", None),
}


class ArrayRows:
    """Predictions of some galaxies held as arrays, keyed by accessor and survey or mode."""

    def __init__(self, fields: dict[tuple[str, str], np.ndarray], ids: np.ndarray):
        self.fields, self.ids = fields, ids

    @classmethod
    def from_records(cls, records: list[Predicted]) -> "ArrayRows":
        fields = {}
        for survey in IMAGE_MODES.values():
            for accessor, (name, width) in IMAGE_FIELDS.items():
                shape = (LegacySurveyImage.num_tokens,) + ((width,) if width else ())
                fields[accessor, survey] = np.stack(
                    [record[f"{survey}_{name}"].reshape(shape) for record in records]
                )
        for survey in SPECTRUM_MODES.values():
            for accessor, (name, width) in SPECTRUM_FIELDS.items():
                shape = (SPECTRUM_SLOTS,) + ((width,) if width else ())
                fields[accessor, survey] = np.stack(
                    [record[f"{survey}_{name}"].reshape(shape) for record in records]
                )
        for mode, (column, count, vocabulary) in TABLE_MODES.items():
            fields["table_values", mode] = np.stack(
                [record[column].reshape(count, vocabulary) for record in records]
            )
        ids = np.concatenate([record["object_id"] for record in records])
        return cls(fields, ids)

    @property
    def num_rows(self) -> int:
        return len(self.ids)

    def taken(self, galaxies: np.ndarray | slice) -> "ArrayRows":
        return ArrayRows(
            {key: value[galaxies] for key, value in self.fields.items()},
            self.ids[galaxies],
        )

    def slice(self, start: int, length: int) -> "ArrayRows":
        return self.taken(slice(start, start + length))

    def object_ids(self) -> pa.Array:
        return pa.array(self.ids, pa.string())

    def image_codes(self, survey: str) -> np.ndarray:
        return self.fields["image_codes", survey]

    def image_probabilities(self, survey: str) -> np.ndarray:
        return self.fields["image_probabilities", survey]

    def image_rest(self, survey: str) -> np.ndarray:
        return self.fields["image_rest", survey]

    def image_query_codes(self, survey: str) -> np.ndarray:
        return self.fields["image_query_codes", survey]

    def image_query_probabilities(self, survey: str) -> np.ndarray:
        return self.fields["image_query_probabilities", survey]

    def image_tails(self, survey: str) -> np.ndarray:
        return self.fields["image_tails", survey]

    def spectrum_coefficients(self, survey: str) -> np.ndarray:
        return self.fields["spectrum_coefficients", survey]

    def spectrum_offsets(self, survey: str) -> np.ndarray:
        return self.fields["spectrum_offsets", survey]

    def spectrum_steps(self, survey: str) -> np.ndarray:
        return self.fields["spectrum_steps", survey]

    def table_values(self, mode: str) -> np.ndarray:
        return self.fields["table_values", mode]


class FakePredictions:
    """Predictions held as arrays, in batches of ``BATCH`` galaxies."""

    def __init__(self) -> None:
        self.records: list[Predicted] = []
        self.rows: ArrayRows | None = None
        self.bases: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def count(self) -> int:
        return self.rows.num_rows

    def batches(self) -> list[ArrayRows]:
        return [
            self.rows.slice(start, BATCH) for start in range(0, self.count(), BATCH)
        ]

    def take(self, galaxies: ArrayLike) -> ArrayRows:
        return self.rows.taken(np.asarray(galaxies))

    def basis(self, survey: str) -> tuple[np.ndarray, np.ndarray]:
        return self.bases[survey]

    @contextmanager
    def writer(self) -> Iterator["FakePredictions"]:
        self.records = []
        yield self
        self.rows = ArrayRows.from_records(self.records)

    def write(self, records: list[Predicted]) -> None:
        self.records.extend(records)

    def save_basis(self, fitted: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        self.bases = fitted


class FakeAionPredictions:
    def __init__(self) -> None:
        self.values: dict[str, list[np.ndarray]] = {}

    def prediction(self, mode: str, galaxies: ArrayLike) -> np.ndarray:
        return np.concatenate(self.values[mode])[np.asarray(galaxies)]

    @contextmanager
    def writer(self) -> Iterator["FakeAionPredictions"]:
        self.values = {}
        yield self

    def write(self, object_ids: pa.Array, found: dict[str, np.ndarray]) -> None:
        for mode, values in found.items():
            self.values.setdefault(mode, []).append(values.astype(np.float32))


class FakeGrams:
    def __init__(self) -> None:
        self.grams: dict[str, np.ndarray] = {}

    def gram(self, name: str) -> np.ndarray:
        return self.grams[name]

    def save(self, name: str, gram: np.ndarray) -> None:
        self.grams[name] = gram


class FakeTokenEmbeddings:
    def __init__(self) -> None:
        self.saved: dict[str, dict[str, np.ndarray]] = {}

    def parts(self, name: str) -> dict[str, np.ndarray]:
        return self.saved[name]

    def save(self, name: str, parts: dict[str, np.ndarray]) -> None:
        self.saved[name] = parts


class FakeJointEmbedding:
    def __init__(self) -> None:
        self.object_ids: pa.Array | None = None
        self.saved: np.ndarray | None = None

    def embedding(self) -> np.ndarray:
        return self.saved

    def save(self, object_ids: pa.Array, embedding: np.ndarray) -> None:
        self.object_ids, self.saved = object_ids, embedding


class FakeTextViews:
    def __init__(self) -> None:
        self.parts: dict[int | None, pa.Table] = {}

    def exists(self, part: int | None) -> bool:
        return part in self.parts

    def views(self, part: int | None) -> pa.Table:
        return self.parts[part]

    def save(self, part: int | None, views: pa.Table) -> None:
        self.parts[part] = views


class FakeTextRegression:
    def __init__(self) -> None:
        self.saved: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] = ({}, {})

    def bases(self) -> dict[str, np.ndarray]:
        return self.saved[0]

    def weights(self) -> dict[str, np.ndarray]:
        return self.saved[1]

    def save(self, bases: dict[str, np.ndarray], weights: dict[str, np.ndarray]):
        self.saved = bases, weights


class FakeTextVectors:
    def __init__(self) -> None:
        self.object_ids: pa.Array | None = None
        self.saved: np.ndarray | None = None
        self.mean: np.ndarray | None = None

    def vectors(self) -> np.ndarray:
        return self.saved

    def query_mean(self) -> np.ndarray:
        return self.mean

    def save_vectors(self, object_ids: pa.Array, vectors: np.ndarray) -> None:
        self.object_ids, self.saved = object_ids, vectors

    def save_query_mean(self, mean: np.ndarray) -> None:
        self.mean = mean


class FakeIndex:
    def __init__(self, schema: pa.Schema) -> None:
        self.schema = schema
        self.arrays: dict[str, np.ndarray] = {}
        self.batches: dict[str, list[pa.RecordBatch]] = {}

    def master_menu(self) -> dict[str, np.ndarray]:
        return self.arrays

    def menus(self, modality: str, clusters: list[int]) -> pa.Table:
        return pa.Table.from_batches(
            [self.batches[modality][cluster] for cluster in clusters], self.schema
        )

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = arrays

    @contextmanager
    def menu_writer(self, modality: str) -> Iterator[search_store.MenuBatches]:
        self.batches[modality] = []
        yield search_store.MenuBatches(
            SimpleNamespace(write_batch=self.batches[modality].append), self.schema
        )


class FakeTokenSearch:
    def __init__(self) -> None:
        self.saved: dict[str, dict[str, np.ndarray]] = {}

    def parts(self, name: str) -> dict[str, np.ndarray]:
        return self.saved[name]


class FakeParquet:
    """A table held in memory, written to a temporary file only when served."""

    def __init__(self, schema: pa.Schema) -> None:
        self.schema = schema
        self.parts: list[pa.Table] = []
        self.directory = TemporaryDirectory()
        self.served: Path | None = None

    def file(self) -> Path:
        if self.served is None:
            self.served = Path(self.directory.name) / "served.parquet"
            pq.write_table(self.table(), self.served)
        return self.served

    def table(self, columns: list[str] | None = None) -> pa.Table:
        found = (
            pa.concat_tables(self.parts) if self.parts else self.schema.empty_table()
        )
        return found.select(columns or self.schema.names)

    @contextmanager
    def writer(self) -> Iterator["FakeParquet"]:
        self.parts, self.served = [], None
        yield self

    def write_table(self, table: pa.Table) -> None:
        self.parts.append(table)

    def save(self, table: pa.Table) -> None:
        self.parts, self.served = [table], None


class FakeUmapWeights:
    def __init__(self) -> None:
        self.saved: dict[str, Any] = {}

    def weights(self) -> dict[str, Any]:
        return self.saved

    def save(self, weights: dict[str, Any]) -> None:
        self.saved = weights


class FakeDataset:
    def __init__(self) -> None:
        self.rows: Dataset | None = None

    def __call__(self) -> Dataset:
        return self.rows


class Fakes(NamedTuple):
    tokens: FakeCells
    encoded: FakeCells
    predictions: FakePredictions
    aion_predictions: FakeAionPredictions
    grams: FakeGrams
    token_embeddings: FakeTokenEmbeddings
    joint_embedding: FakeJointEmbedding
    text_views: FakeTextViews
    text_regression: FakeTextRegression
    text_vectors: FakeTextVectors
    slot_index: FakeIndex
    whole_mode_index: FakeIndex
    token_search: FakeTokenSearch
    mean_points: FakeParquet
    full_points: FakeParquet
    map_points: FakeParquet
    properties: FakeParquet
    umap_weights: FakeUmapWeights
    dataset: FakeDataset


def stores() -> Fakes:
    return Fakes(
        tokens=encoding_store.TOKENS_STORE,
        encoded=encoding_store.ENCODED_STORE,
        predictions=predictions_store.PREDICTIONS_STORE,
        aion_predictions=predictions_store.AION_PREDICTIONS_STORE,
        grams=grams.GRAMS_STORE,
        token_embeddings=embeddings.TOKEN_EMBEDDINGS_STORE,
        joint_embedding=embeddings.JOINT_EMBEDDING_STORE,
        text_views=text_views.TEXT_VIEWS_STORE,
        text_regression=text_regression.TEXT_REGRESSION_STORE,
        text_vectors=text_search.TEXT_VECTORS_STORE,
        slot_index=search_store.SLOT_INDEX_STORE,
        whole_mode_index=search_store.WHOLE_MODE_INDEX_STORE,
        token_search=whole_mode.TOKEN_SEARCH_STORE,
        mean_points=projection_store.MEAN_POINTS_STORE,
        full_points=projection_store.FULL_POINTS_STORE,
        map_points=projection_store.MAP_POINTS_STORE,
        properties=projection_store.PROPERTIES_STORE,
        umap_weights=parametric_umap.UMAP_WEIGHTS_STORE,
        dataset=dataset_module.dataset,
    )


def fakes() -> Fakes:
    return Fakes(
        FakeCells("tokens"),
        FakeCells("encoded"),
        FakePredictions(),
        FakeAionPredictions(),
        FakeGrams(),
        FakeTokenEmbeddings(),
        FakeJointEmbedding(),
        FakeTextViews(),
        FakeTextRegression(),
        FakeTextVectors(),
        FakeIndex(search_store.SLOT_MENU),
        FakeIndex(search_store.WHOLE_MODE_MENU),
        FakeTokenSearch(),
        FakeParquet(POINTS),
        FakeParquet(POINTS),
        FakeParquet(POINTS),
        FakeParquet(PROPERTIES),
        FakeUmapWeights(),
        FakeDataset(),
    )


@contextmanager
def using(found: Fakes) -> Iterator[Fakes]:
    """Replace every binding of each stored product's file implementation with a fake."""
    replacements = {id(real): fake for real, fake in zip(stores(), found, strict=True)}
    with pytest.MonkeyPatch.context() as patch:
        for name, module in list(sys.modules.items()):
            if name.partition(".")[0] not in PACKAGES:
                continue
            for attribute, value in list(vars(module).items()):
                if id(value) in replacements:
                    patch.setattr(module, attribute, replacements[id(value)])
        forget()
        try:
            yield found
        finally:
            forget()


STRIDE = {"ls": 1, "hsc": 2, "desi": 3, "sdss": 4, REDSHIFT: 6}
GALAXIES = 12
CLUSTERS = 64
NOISE = 0.05
IMAGE_UNITS = {"ls": 1.0, "hsc": 10**1.8}
SPECTRUM_VOCABULARY = MODALITY_INFO["tok_spectrum_desi"]["vocab_size"]


def covered(survey: str, galaxy: int) -> bool:
    return galaxy % STRIDE[survey] == 0


def identifiers(count: int) -> list[str]:
    return [f"galaxy-{galaxy}" for galaxy in range(count)]


def write_cells(rng: np.random.Generator, count: int) -> None:
    centers = rng.standard_normal((CLUSTERS, AION_EMBEDDING_DIM)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    tokens, encoded = [], []
    for galaxy, name in enumerate(identifiers(count)):
        token_row, encoded_row = {"object_id": name}, {"object_id": name}
        for survey, width in TOKEN_COUNTS.items():
            if not covered(survey, galaxy):
                continue
            assigned = rng.integers(len(centers), size=width)
            vectors = centers[assigned] + NOISE * rng.standard_normal(
                (width, AION_EMBEDDING_DIM)
            )
            token_row[survey] = assigned.tolist()
            encoded_row[survey] = vectors.astype(np.float16).tolist()
        tokens.append(token_row)
        encoded.append(encoded_row)
    for store, rows in (
        (encoding_store.TOKENS_STORE, tokens),
        (encoding_store.ENCODED_STORE, encoded),
    ):
        with store.writer() as writer:
            writer.write(rows)


def image_record(rng: np.random.Generator, survey: str, columns: int) -> Predicted:
    mass = rng.dirichlet(np.full(TOP_CODES + 1, 0.3), LegacySurveyImage.num_tokens)
    codes = (
        rng.random(
            (LegacySurveyImage.num_tokens, MODALITY_INFO["tok_image"]["vocab_size"])
        )
        .argpartition(TOP_CODES, axis=1)[:, :TOP_CODES]
        .astype(np.uint16)
    )
    probabilities = -np.sort(-mass[:, :TOP_CODES], axis=1)
    return {
        f"{survey}_codes": codes[:, :KEPT].reshape(-1),
        f"{survey}_query_codes": codes[:, KEPT:].reshape(-1),
        f"{survey}_probabilities": probabilities[:, :KEPT]
        .astype(np.float32)
        .reshape(-1),
        f"{survey}_query_probabilities": probabilities[:, KEPT:]
        .astype(np.float16)
        .reshape(-1),
        f"{survey}_rest": (probabilities[:, KEPT:].sum(axis=1) + mass[:, -1]).astype(
            np.float32
        ),
        f"{survey}_tails": mass[:, -1].astype(np.float32),
        f"{survey}_table_values": softmax(
            3 * rng.standard_normal((columns, SPECTRUM_VOCABULARY)), axis=-1
        )
        .astype(np.float32)
        .reshape(-1),
    }


def spectrum_record(rng: np.random.Generator, survey: str) -> Predicted:
    steps = rng.uniform(1e-6, 3e-6, SPECTRUM_SLOTS).astype(np.float32)
    return {
        f"{survey}_coefficients": rng.integers(
            256, size=SPECTRUM_SLOTS * SPECTRUM_TOKEN_RANK, dtype=np.uint8
        ),
        f"{survey}_offsets": -128 * steps,
        f"{survey}_steps": steps,
    }


def write_stored_predictions(rng: np.random.Generator, count: int) -> None:
    orthogonal, _ = np.linalg.qr(
        np.hstack(
            (
                np.ones((SPECTRUM_VOCABULARY, 1)),
                rng.standard_normal((SPECTRUM_VOCABULARY, SPECTRUM_TOKEN_RANK)),
            )
        )
    )
    predictions_store.PREDICTIONS_STORE.save_basis(
        {
            survey: (
                np.full(SPECTRUM_VOCABULARY, 1 / SPECTRUM_VOCABULARY),
                orthogonal[:, 1:].T,
            )
            for survey in SPECTRUM_MODES.values()
        }
    )
    records = [
        {
            "object_id": np.asarray([name]),
            REDSHIFT: softmax(
                3 * rng.standard_normal(MODALITY_INFO["tok_z"]["vocab_size"])
            ).astype(np.float32),
        }
        | image_record(rng, "ls", len(LS_TABLE_COLUMNS))
        | image_record(rng, "hsc", len(HSC_TABLE_COLUMNS))
        | spectrum_record(rng, "desi")
        | spectrum_record(rng, "sdss")
        for name in identifiers(count)
    ]
    with predictions_store.PREDICTIONS_STORE.writer() as writer:
        for chunk in batched(records, BATCH):
            writer.write(list(chunk))


def write_aion_predictions(rng: np.random.Generator, count: int) -> Predicted:
    size = MODALITY_INFO["tok_image"]["input_size"]
    rows, columns = np.indices((size, size))
    radius = np.hypot(rows - (size - 1) / 2, columns - (size - 1) / 2)
    profile = np.exp(-0.5 * (radius / rng.uniform(2, 8, (count, 1, 1, 1))) ** 2)
    made = {}
    for mode, survey in IMAGE_MODES.items():
        bands = len(HSC_BANDS if survey == "hsc" else LS_BANDS)
        peaks = rng.uniform(0.02, 0.5, (count, bands, 1, 1))
        noise = 0.003 * rng.standard_normal((count, bands, *radius.shape))
        made[mode] = IMAGE_UNITS[survey] * (peaks * profile + noise)
    for mode in SPECTRUM_MODES:
        tilt = rng.uniform(-0.3, 0.3, (count, 1))
        centers = rng.uniform(4000, 9500, (count, 1))
        line = rng.uniform(0, 2, (count, 1))
        made[mode] = (
            1
            + tilt * (AION_SPECTRUM_GRID / AION_SPECTRUM_GRID.mean() - 1)
            + line * np.exp(-0.5 * ((AION_SPECTRUM_GRID - centers) / 4) ** 2)
            + 0.02 * rng.standard_normal((count, len(AION_SPECTRUM_GRID)))
        )
    for mode, (_, width, _) in TABLE_MODES.items():
        made[mode] = rng.lognormal(size=(count, width))
    with predictions_store.AION_PREDICTIONS_STORE.writer() as writer:
        writer.write(pa.array(identifiers(count)), made)
    return made


def observed_cells(survey: str, count: int, cell: Callable[[int], dict]) -> list:
    return [
        cell(galaxy) if covered(survey, galaxy) else None for galaxy in range(count)
    ]


def write_dataset(rng: np.random.Generator, count: int, made: Predicted) -> None:
    spectrum_feature = {
        "lambda": Sequence(Value("float32")),
        "flux": Sequence(Value("float32")),
        "ivar": Sequence(Value("float32")),
        "mask": Sequence(Value("bool")),
    }
    bands = {
        "ls": [band.lower() for band in LS_BANDS],
        "hsc": [band.lower() for band in HSC_BANDS],
    }
    columns = {
        f"object_id{DATASET_LS_SUFFIX}": identifiers(count),
        f"ra{DATASET_LS_SUFFIX}": rng.uniform(149.5, 150.5, count),
        f"dec{DATASET_LS_SUFFIX}": rng.uniform(1.5, 2.5, count),
        **{
            TOKEN_SURVEYS[survey]: observed_cells(
                survey,
                count,
                lambda galaxy, survey=survey: {
                    "band": bands[survey],
                    "flux": made[f"{survey}_image"][galaxy],
                },
            )
            for survey in IMAGE_MODES.values()
        },
        **{
            TOKEN_SURVEYS[survey]: observed_cells(
                survey,
                count,
                lambda galaxy, survey=survey: {
                    "lambda": AION_SPECTRUM_GRID,
                    "flux": rng.uniform(0.5, 5) * made[f"{survey}_spectrum"][galaxy],
                    "ivar": np.ones(len(AION_SPECTRUM_GRID)),
                    "mask": np.zeros(len(AION_SPECTRUM_GRID), dtype=bool),
                },
            )
            for survey in SPECTRUM_MODES.values()
        },
        **{column: rng.lognormal(size=count) for column in LS_TABLE_COLUMNS},
        **{
            column: [
                value if covered("hsc", galaxy) else None
                for galaxy, value in enumerate(rng.lognormal(size=count))
            ]
            for column in HSC_TABLE_COLUMNS
        },
    }
    for survey, names in REDSHIFT_COLUMNS.items():
        for column, values in zip(
            names,
            (
                rng.uniform(0, 1, count),
                rng.uniform(0, 1e-3, count),
                np.zeros(count, dtype=int),
            ),
            strict=True,
        ):
            columns[column] = [
                found if covered(survey, galaxy) else None
                for galaxy, found in enumerate(values)
            ]
    dataset_module.dataset.rows = Dataset.from_dict(
        columns,
        features=Features(
            {
                f"object_id{DATASET_LS_SUFFIX}": Value("string"),
                f"ra{DATASET_LS_SUFFIX}": Value("float64"),
                f"dec{DATASET_LS_SUFFIX}": Value("float64"),
                **{
                    TOKEN_SURVEYS[survey]: {
                        "band": Sequence(Value("string")),
                        "flux": Sequence(Sequence(Sequence(Value("float32")))),
                    }
                    for survey in IMAGE_MODES.values()
                },
                **{
                    TOKEN_SURVEYS[survey]: spectrum_feature
                    for survey in SPECTRUM_MODES.values()
                },
                **{column: Value("float32") for column in TABLE_VALUE_COLUMNS},
                **{
                    column: Value("int64" if column == names[2] else "float32")
                    for names in REDSHIFT_COLUMNS.values()
                    for column in names
                },
            }
        ),
    )


def write_index(
    index: search_store.VectorIndex, rng: np.random.Generator, count: int, slotted: bool
) -> None:
    arrays = {}
    for mode, modalities in AION_MODALITIES.items():
        for position, modality in enumerate(modalities):
            slots = (
                np.arange(WIDTHS[mode])
                if len(modalities) == 1
                else np.array([position])
            )
            galaxies = np.repeat(np.arange(count), len(slots) if slotted else 1)
            vectors = rng.standard_normal((len(galaxies), AION_EMBEDDING_DIM))
            arrays[f"{modality}_centroids"] = rng.standard_normal(
                (1, AION_EMBEDDING_DIM)
            ).astype(np.float16)
            arrays[f"{modality}_embedding"] = rng.standard_normal(
                (MODALITY_INFO[modality]["vocab_size"], AION_EMBEDDING_DIM)
            ).astype(np.float16)
            columns = {"galaxy": galaxies, "vector": vectors.astype(np.float16)}
            if slotted:
                columns["slot"] = np.tile(slots, count)
            with index.menu_writer(modality) as writer:
                writer.write(columns)
    index.save_master_menu(arrays)


def write_text_vectors(rng: np.random.Generator, count: int) -> None:
    store = text_search.TEXT_VECTORS_STORE
    store.save_vectors(
        pa.array(identifiers(count)),
        rng.standard_normal((count, len(MODES), WEMM_DIM), np.float32) / 64,
    )
    store.save_query_mean(rng.standard_normal(WEMM_DIM, np.float32))


def write_token_search(rng: np.random.Generator, count: int) -> None:
    whole_mode.TOKEN_SEARCH_STORE.saved = {
        name: {
            "queries": rng.standard_normal((count, SEARCH_RANK), np.float32),
            "galleries": rng.standard_normal((count, SEARCH_RANK), np.float32),
            "offsets": rng.standard_normal(count, np.float32),
        }
        for name in ANYWHERE_GRAMS
    }


def write_projections(rng: np.random.Generator, count: int) -> None:
    ids = pa.array(identifiers(count))
    anchors = np.stack(
        [
            np.asarray(cell, np.float32)
            for cell in encoding_store.ENCODED_STORE.cells("ls").to_pylist()
        ]
    )
    basis = rng.standard_normal((AION_EMBEDDING_DIM, 2)).astype(np.float32)

    def projected(rows: np.ndarray) -> np.ndarray:
        return rows / np.linalg.norm(rows, axis=-1, keepdims=True) @ basis

    written = {
        projection_store.MEAN_POINTS_STORE: points(
            ids, projected(anchors.mean(axis=1))
        ),
        projection_store.FULL_POINTS_STORE: points(
            ids.take(np.repeat(np.arange(count), anchors.shape[1])),
            projected(anchors.reshape(-1, AION_EMBEDDING_DIM)),
        ),
        projection_store.MAP_POINTS_STORE: points(
            ids, rng.standard_normal((count, 2)).astype(np.float32)
        ),
    }
    for store, table in written.items():
        with store.writer() as writer:
            writer.write_table(table)
    measured = {f"{label}_measured": np.arange(count) % 3 != 0 for label in PROBED}
    measured[f"{REDSHIFT}_measured"] = np.array(
        [covered(REDSHIFT, galaxy) for galaxy in range(count)]
    )
    projection_store.PROPERTIES_STORE.save(
        pa.table(
            {"object_id": ids}
            | {
                name: pa.array(
                    rng.random(count, np.float32),
                    mask=~measured.get(name, np.ones(count, dtype=bool)),
                )
                for name in PROPERTIES.names[1:]
            },
            schema=PROPERTIES,
        )
    )


def populate(count: int) -> None:
    """Write ``count`` galaxies of random products into the stores in use."""
    rng = np.random.default_rng(SEED)
    write_cells(rng, count)
    write_stored_predictions(rng, count)
    made = write_aion_predictions(rng, count)
    write_dataset(rng, count, made)
    write_index(search_store.SLOT_INDEX_STORE, rng, count, slotted=True)
    write_index(search_store.WHOLE_MODE_INDEX_STORE, rng, count, slotted=False)
    write_text_vectors(rng, count)
    write_token_search(rng, count)
    write_projections(rng, count)
    forget()
