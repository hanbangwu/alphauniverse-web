import importlib
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.products import GALAXIES, Fakes, fakes, populate, using


@pytest.fixture(scope="session")
def products(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Fakes]:
    from alphauniverse import config

    importlib.import_module("server.main")
    directory = tmp_path_factory.mktemp("products")
    with pytest.MonkeyPatch.context() as patch, using(fakes()) as found:
        patch.setattr(config, "BUILD_DIR", directory)
        populate(GALAXIES)
        yield found


@pytest.fixture(scope="module")
def random_weights() -> Iterator[None]:
    from aion.codecs import config as codec_config
    from alphauniverse.encoding.build import encode as encode_module

    configs = Path(__file__).parent / "aion"

    def load(codec_class: type, repository: str, modality: type) -> object:
        import torch

        torch.manual_seed(0)
        path = configs / "codecs" / modality.name / "config.json"
        return codec_class(**json.loads(path.read_text())).eval()

    encode_module.CodecManager._load_codec_from_hf.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        for codec_class in set(codec_config.MODALITY_CODEC_MAPPING.values()):
            patch.setattr(codec_class, "from_pretrained", classmethod(load))
        yield
    encode_module.CodecManager._load_codec_from_hf.cache_clear()
