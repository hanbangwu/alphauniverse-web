from typing import Annotated

from alphauniverse.config import N_TABLE_VALUES, ModeName
from alphauniverse.search.pql import ImageTokens, Matches, SpectrumTokens
from pydantic import BaseModel, Field


class Selection(BaseModel):
    galaxy: str
    ls_image: ImageTokens = ()
    hsc_image: ImageTokens = ()
    desi_spectrum: SpectrumTokens = ()
    sdss_spectrum: SpectrumTokens = ()
    table_values: Annotated[
        tuple[Annotated[int, Field(ge=0, lt=N_TABLE_VALUES)], ...],
        Field(max_length=N_TABLE_VALUES),
    ] = ()


class Search(Selection):
    observed_only: bool = False
    matches: Matches = 32


class ModeSearch(BaseModel):
    galaxy: str
    modes: Annotated[frozenset[ModeName], Field(min_length=1)]
    observed_only: bool = False
    matches: Matches = 32
