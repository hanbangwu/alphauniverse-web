from collections.abc import Callable

import numpy as np
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from alphauniverse.predictions.artifacts import aion_predictions

from server.encoding.false_color import image_lattice, spectrum_lattice


@pytest.mark.parametrize(
    ("lattice", "mode", "modality"),
    [
        (image_lattice, "ls_image", "tok_image"),
        (spectrum_lattice, "desi_spectrum", "tok_spectrum_desi"),
    ],
)
def test_lattice_is_the_codec_s_codebook(
    random_weights: None,
    lattice: Callable[[], np.ndarray],
    mode: str,
    modality: str,
) -> None:
    """False colors are drawn from the codec's own codes, in code order."""
    codebook = aion_predictions.codebook(
        aion_predictions.decoder(mode), MODALITY_INFO[modality]["vocab_size"]
    )

    np.testing.assert_array_equal(lattice(), codebook.cpu().numpy())
