from pathlib import Path

import numpy as np
import pyarrow as pa
from alphauniverse import config
from alphauniverse.config import AION_EMBEDDING_DIM, GRAM_NAMES, WEMM_DIM, artifact
from safetensors.numpy import load_file

BENCHMARK_ARTIFACTS: dict[str, str] = {
    "pairs_image": "parquet",
    "pairs_spectrum": "parquet",
    **{f"aion_prediction_embedding_{name}": "npz" for name in GRAM_NAMES},
}
PAIRS = pa.schema(
    [
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("aion", pa.list_(pa.float32(), AION_EMBEDDING_DIM)),
        pa.field("wemm", pa.list_(pa.float32(), WEMM_DIM)),
    ]
)


def benchmark_artifact(role: str) -> Path:
    return config.BUILD_DIR / f"{role}.{BENCHMARK_ARTIFACTS[role]}"


def arrays(role: str) -> dict[str, np.ndarray]:
    path = benchmark_artifact(role) if role in BENCHMARK_ARTIFACTS else artifact(role)
    if path.suffix == ".npz":
        with np.load(path) as stored:
            return dict(stored)
    return load_file(path)


def missing(roles: list[str]) -> bool:
    return not all(benchmark_artifact(role).exists() for role in roles)
