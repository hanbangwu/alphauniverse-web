import os
from functools import cache

import numpy as np
import pyarrow as pa
from alphauniverse.config import (
    AION_SPECTRUM_GRID,
    DATASET_LS_SUFFIX,
    TOKEN_SURVEYS,
    SpectrumSurvey,
)
from alphauniverse.source import samples, source_dataset
from astropy.convolution import Gaussian1DKernel, convolve
from datasets import Dataset

from server.config import CATALOGS, SPECTRUM_SMOOTHING_SIGMA, Catalog


def source() -> Dataset:
    """The dataset the library's products were built from, ``ALPHAUNIVERSE_SOURCE_REPO``."""
    return source_dataset(os.environ["ALPHAUNIVERSE_SOURCE_REPO"])


def fitted(shape: np.ndarray, galaxy: int, survey: SpectrumSurvey) -> np.ndarray:
    cell = source().data.column(TOKEN_SURVEYS[survey])[galaxy]
    if not cell.is_valid:
        return shape
    wavelength, flux, ivar, mask = (
        np.asarray(cell[field].values) for field in ("lambda", "flux", "ivar", "mask")
    )
    unmasked = (wavelength > 0) & ~mask
    model = np.interp(wavelength[unmasked], AION_SPECTRUM_GRID, shape)
    weights = ivar[unmasked]
    amplitude = (weights * flux[unmasked] * model).sum() / (weights * model**2).sum()
    return amplitude * shape


def catalog(column: str) -> Catalog | None:
    _, separator, suffix = column.partition("-")
    return CATALOGS.get(separator + suffix)


@cache
def table_columns() -> tuple[str, ...]:
    return tuple(
        field.name
        for field in source().data.schema
        if (
            pa.types.is_integer(field.type)
            or pa.types.is_floating(field.type)
            or pa.types.is_boolean(field.type)
        )
        and catalog(field.name) is not None
    )


def table(galaxy: int) -> dict[str, float | int | bool | None]:
    return {
        column: source().data.column(column)[galaxy].as_py()
        for column in table_columns()
    }


def identity(galaxy: int) -> dict[str, str | float]:
    return {
        name: source().data.column(f"{name}{DATASET_LS_SUFFIX}")[galaxy].as_py()
        for name in ("object_id", "ra", "dec")
    }


def positions() -> pa.Table:
    return pa.table(
        {
            name: source().data.column(f"{name}{DATASET_LS_SUFFIX}")
            for name in ("object_id", "ra", "dec")
        }
    )


def smoothed(flux: np.ndarray) -> np.ndarray:
    return convolve(flux, Gaussian1DKernel(SPECTRUM_SMOOTHING_SIGMA), preserve_nan=True)


def spectrum(galaxy: int, survey: SpectrumSurvey) -> pa.Table | None:
    cell = source().data.column(TOKEN_SURVEYS[survey])[galaxy]
    if not cell.is_valid:
        return None
    return pa.table(samples(cell))
