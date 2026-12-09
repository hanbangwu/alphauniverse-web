from collections.abc import Iterator
from io import BytesIO
from itertools import batched
from pathlib import Path
from typing import Literal, Protocol

import modal
import numpy as np
import PIL.Image
import pyarrow as pa
import pyarrow.parquet as pq
from aion.modalities import DESISpectrum
from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    AION_SPECTRUM_ORIGIN,
    PLOT_INCHES,
    TOKEN_SURVEYS,
    WEMM_DIM,
)
from alphauniverse.data import data
from alphauniverse.encoding.store import object_ids
from alphauniverse.source import image, samples
from alphauniverse.text_search.text_search import BATCH, text_model
from tqdm import tqdm

from modal_app import CACHE_PATH, build_image, cache_volume
from server.config import AION_SPECTRUM_TOKEN_WIDTH, SPECTRUM_SURVEY
from server.dataset.dataset import smoothed, source
from server.projection.build.library_products import encoded

app = modal.App("alphauniverse-pairs")
CHUNK = 128
modal_image = build_image.add_local_python_source("modal_app")

TextModality = Literal["image", "spectrum"]
TEXT_SURVEYS: dict[TextModality, str] = {
    "image": "ls",
    "spectrum": SPECTRUM_SURVEY,
}
PAIRS = pa.schema(
    [
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("aion", pa.list_(pa.float32(), AION_EMBEDDING_DIM)),
        pa.field("wemm", pa.list_(pa.float32(), WEMM_DIM)),
    ]
)


class Pairs(Protocol):
    """Per modality, each observed galaxy's mean AION embedding and WeMM-Embedding of its plot, ``PAIRS`` rows."""

    def exists(self, modality: TextModality) -> bool: ...

    def pairs(self, modality: TextModality, columns: list[str]) -> pa.Table: ...

    def save(self, modality: TextModality, table: pa.Table) -> None: ...


class PairFiles:
    def path(self, modality: TextModality) -> Path:
        return Path(CACHE_PATH, "artifacts", f"pairs_{modality}.parquet")

    def exists(self, modality: TextModality) -> bool:
        return self.path(modality).exists()

    def pairs(self, modality: TextModality, columns: list[str]) -> pa.Table:
        return pq.read_table(self.path(modality), columns=columns)

    def save(self, modality: TextModality, table: pa.Table) -> None:
        pq.write_table(table, self.path(modality), compression="zstd")


PAIRS_STORE: Pairs = PairFiles()


def spectrum_plot(spectrum: dict[str, np.ndarray]) -> PIL.Image.Image:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=PLOT_INCHES)
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(spectrum["wavelength"], smoothed(spectrum["flux"]), color="gray")
    axes.set_xlim(
        AION_SPECTRUM_ORIGIN,
        AION_SPECTRUM_ORIGIN
        + (DESISpectrum.num_tokens - 1) * AION_SPECTRUM_TOKEN_WIDTH,
    )
    canvas.draw()
    return PIL.Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")


def photos(galaxy: np.ndarray) -> Iterator[list[PIL.Image.Image]]:
    for batch in batched(galaxy.tolist(), BATCH):
        yield [PIL.Image.open(BytesIO(image(source(), index, "ls"))) for index in batch]


def plots(galaxy: np.ndarray) -> Iterator[list[PIL.Image.Image]]:
    cells = source().data.column(TOKEN_SURVEYS[SPECTRUM_SURVEY])
    for batch in batched(galaxy.tolist(), BATCH):
        yield [spectrum_plot(samples(cells[index])) for index in batch]


DOCUMENTS = {"image": photos, "spectrum": plots}


def mean_embeddings(survey: str) -> tuple[np.ndarray, np.ndarray]:
    count = len(source())
    means = np.zeros((count, AION_EMBEDDING_DIM), dtype=np.float32)
    held = np.zeros(count, dtype=bool)
    column = encoded().cells(survey).combine_chunks()
    for start in tqdm(range(0, len(column), CHUNK), desc=survey):
        stored = column.slice(start, CHUNK)
        valid = stored.is_valid()
        cells = stored.filter(valid)
        galaxies = start + np.flatnonzero(valid.to_numpy(zero_copy_only=False))
        offsets = np.asarray(cells.offsets, dtype=np.intp)
        offsets -= offsets[0]
        values = np.asarray(cells.flatten().flatten(), dtype=np.float32).reshape(
            -1, AION_EMBEDDING_DIM
        )
        sizes = np.diff(offsets)[:, None]
        means[galaxies] = np.add.reduceat(values, offsets[:-1]) / sizes
        held[galaxies] = True
    galaxy = np.flatnonzero(held).astype(np.int32)
    return galaxy, means[galaxy]


def generate_pairs() -> None:
    for modality, survey in TEXT_SURVEYS.items():
        galaxy, aion = mean_embeddings(survey)
        wemm = np.concatenate(
            [
                text_model().encode_document(batch, normalize_embeddings=True)
                for batch in tqdm(DOCUMENTS[modality](galaxy), desc=modality)
            ]
        )
        PAIRS_STORE.save(
            modality,
            pa.table(
                {
                    "object_id": object_ids(data().tokens).take(galaxy),
                    "aion": pa.FixedSizeListArray.from_arrays(
                        aion.ravel(), AION_EMBEDDING_DIM
                    ),
                    "wemm": pa.FixedSizeListArray.from_arrays(wemm.ravel(), WEMM_DIM),
                },
                schema=PAIRS,
            ),
        )


@app.function(
    image=modal_image,
    gpu="L40S",
    cpu=16,
    memory=(16 * 1024, 64 * 1024),
    timeout=2 * 60 * 60,
    volumes={CACHE_PATH: cache_volume},
)
def pairs() -> None:
    if not all(PAIRS_STORE.exists(modality) for modality in TEXT_SURVEYS):
        generate_pairs()
        cache_volume.commit()


@app.local_entrypoint()
def main() -> None:
    pairs.remote()
