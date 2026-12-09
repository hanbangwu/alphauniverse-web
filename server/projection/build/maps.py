import numpy as np
import torch
from alphauniverse.config import SEED
from alphauniverse.data import data
from alphauniverse.encoding.store import object_ids
from alphauniverse.predictions.build.embeddings import BATCH
from tqdm import tqdm
from umap import UMAP

from server.config import points
from server.projection.build.library_products import joint_embedding
from server.projection.build.whole_mode import contributions, whole_mode_totals
from server.projection.store import MAP_POINTS_STORE

NEIGHBORS = UMAP().n_neighbors - 1


def nearest(galaxies: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    parts = []
    for rows in tqdm(torch.arange(galaxies).split(BATCH), desc="search"):
        totals = whole_mode_totals(rows.numpy())
        scored = torch.from_numpy(sum(contributions(totals).values()))
        scored[torch.arange(len(rows)), rows] = -torch.inf
        parts.append(scored.topk(count, dim=1))
    return (
        torch.cat([part.values for part in parts]),
        torch.cat([part.indices for part in parts]),
    )


def placed(
    found: tuple[torch.Tensor, torch.Tensor], features: np.ndarray
) -> np.ndarray:
    scores, indices = (part[:, :NEIGHBORS].numpy() for part in found)
    own = np.arange(len(features))[:, None]
    knn = (
        np.hstack([own, indices]),
        np.hstack([np.zeros(own.shape), 1 + scores[:, :1] - scores]).astype(np.float32),
    )
    return UMAP(random_state=SEED, precomputed_knn=knn).fit_transform(features)


def generate_maps() -> None:
    features = joint_embedding().embedding()
    placements = placed(nearest(len(features), NEIGHBORS), features)
    with MAP_POINTS_STORE.writer() as writer:
        writer.write_table(points(object_ids(data().tokens), placements))
