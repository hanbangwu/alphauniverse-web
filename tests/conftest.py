import json
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def galaxies() -> int:
    from scripts.fixture import GALAXIES

    return GALAXIES


@pytest.fixture(scope="session")
def tree() -> Iterator[Path]:
    from alphauniverse import config
    from alphauniverse.dataset import dataset as dataset_module
    from datasets import load_from_disk

    from scripts.fixture import GALAXIES, build
    from server import config as server_config

    fixtures = Path(__file__).parent.parent / ".fixtures"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "BUILD_DIR", fixtures)
        patch.setattr(server_config, "SERVER_DIR", fixtures)
        patch.setattr(
            dataset_module,
            "load_dataset",
            lambda *_, **__: load_from_disk(config.BUILD_DIR / "dataset"),
        )
        yield build(GALAXIES)


@pytest.fixture(scope="module")
def random_weights() -> Iterator[None]:
    import torch
    from aion.codecs import config as codec_config
    from alphauniverse.encoding.build import encode as encode_module

    configs = Path(__file__).parent / "aion"

    def load(codec_class: type, repository: str, modality: type) -> object:
        torch.manual_seed(0)
        path = configs / "codecs" / modality.name / "config.json"
        return codec_class(**json.loads(path.read_text())).eval()

    encode_module.CodecManager._load_codec_from_hf.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        for codec_class in set(codec_config.MODALITY_CODEC_MAPPING.values()):
            patch.setattr(codec_class, "from_pretrained", classmethod(load))
        yield
    encode_module.CodecManager._load_codec_from_hf.cache_clear()
