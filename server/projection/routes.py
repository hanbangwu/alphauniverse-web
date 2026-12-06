from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response

from server.config import Projection
from server.projection.store import (
    FULL_POINTS_STORE,
    MAP_POINTS_STORE,
    MEAN_POINTS_STORE,
    PROPERTIES_STORE,
)
from server.responses import BINARY_OCTET, RevalidatedRoute, file

router = APIRouter(tags=["projection"], route_class=RevalidatedRoute)


@router.get(
    "/projections/{projection}",
    response_class=FileResponse,
    responses={200: {"content": BINARY_OCTET}},
)
def get_projections(projection: Projection, request: Request) -> Response:
    stored = {
        "mean": MEAN_POINTS_STORE,
        "full": FULL_POINTS_STORE,
        "any_position": MAP_POINTS_STORE,
    }
    return file(stored[projection].file(), request)


@router.head("/projections/{projection}", include_in_schema=False)
def head_projections(projection: Projection, request: Request) -> Response:
    return get_projections(projection, request)


@router.get(
    "/galaxies/property",
    response_class=FileResponse,
    responses={200: {"content": BINARY_OCTET}},
)
def get_properties(request: Request) -> Response:
    return file(PROPERTIES_STORE.file(), request)


@router.head("/galaxies/property", include_in_schema=False)
def head_properties(request: Request) -> Response:
    return get_properties(request)
