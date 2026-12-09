from typing import Annotated

from alphauniverse.data import data
from alphauniverse.encoding.store import rows
from fastapi import Depends, HTTPException


def located(galaxy: str) -> int:
    try:
        return int(rows(data().tokens, [galaxy])[0])
    except ValueError:
        raise HTTPException(404, f"no galaxy {galaxy}") from None


Row = Annotated[int, Depends(located)]
