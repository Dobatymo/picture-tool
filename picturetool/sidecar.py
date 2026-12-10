"""Read and replay Picture Tool JSON sidecars."""

import json
import logging
import math
from functools import lru_cache, partial
from importlib.resources import read_text
from operator import methodcaller
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from jsonschema import Draft202012Validator, ValidationError
from PIL import Image

from .darktable import (
    Edit,
    Point,
    Sidecar,
    _check_clockwise_quad,
    _find_sidecar_file,
    _quad_transform,
    _warp_perspective,
)
from .filters import (
    autocontrast,
    despeckle,
    equalize_histogram,
    grayscale,
    invert,
    li_threshold,
    local_contrast,
    otsu_threshold,
    sauvola_threshold,
)

logger = logging.getLogger(__name__)
SIDECAR_NAME = "picture-tool-sidecar"
WARP_EDIT = "picture-tool-warp"
FILTERS = {
    "grayscale": grayscale,
    "autocontrast": autocontrast,
    "invert": invert,
    "equalize_histogram": equalize_histogram,
    "otsu_threshold": otsu_threshold,
    "despeckle": despeckle,
    "local_contrast": local_contrast,
    "sauvola_threshold": sauvola_threshold,
    "li_threshold": li_threshold,
}
TRANSPOSES = {
    "rotate_left": Image.Transpose.ROTATE_90,
    "rotate_right": Image.Transpose.ROTATE_270,
    "rotate_180": Image.Transpose.ROTATE_180,
    "flip_horizontal": Image.Transpose.FLIP_LEFT_RIGHT,
    "flip_vertical": Image.Transpose.FLIP_TOP_BOTTOM,
}
CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
MAX_SIDECAR_BYTES = 1024 * 1024


def find_json_sidecar(photo: Path) -> Optional[Sidecar]:
    return _find_sidecar_file(photo.with_name(photo.name + ".json"))


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    return Draft202012Validator(json.loads(read_text("picturetool", "sidecar.schema.json", encoding="utf-8")))


def _warp_document(points: Sequence[Point], image: Image.Image) -> Image.Image:
    if not all(0 <= x <= image.width and 0 <= y <= image.height for x, y in points):
        raise ValueError("Warp corners must lie within the image")
    a, b, c, d = points
    width = round((math.dist(a, b) + math.dist(d, c)) / 2)
    height = round((math.dist(a, d) + math.dist(b, c)) / 2)
    target = ((0, 0), (width, 0), (width, height), (0, height))
    return _warp_perspective(image, (width, height), _quad_transform(points, target))


def _crop_document(box: Tuple[int, int, int, int], image: Image.Image) -> Image.Image:
    if box[2] > image.width or box[3] > image.height:
        raise ValueError("Crop rectangle must lie within the image")
    return image.crop(box)


def _read_edit(op: Mapping[str, Any]) -> Edit:
    name = op["name"]
    if name in FILTERS:
        return name, FILTERS[name]
    if name in TRANSPOSES:
        return name, methodcaller("transpose", TRANSPOSES[name])
    if name == "crop":
        left, top, right, bottom = (int(op[edge]) for edge in ("left", "top", "right", "bottom"))
        if left >= right or top >= bottom:
            raise ValueError("Crop rectangle must have positive width and height")
        return name, partial(_crop_document, (left, top, right, bottom))

    points = [tuple(op[corner]) for corner in CORNERS]
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError("Warp coordinates must be finite")
    _check_clockwise_quad(points)
    return WARP_EDIT, partial(_warp_document, points)


def read_json_sidecar(path: Path) -> Optional[Tuple[Edit, ...]]:
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_SIDECAR_BYTES + 1)
        if len(data) > MAX_SIDECAR_BYTES:
            raise ValueError("Sidecar is too large")
        document = json.loads(data)
        if not isinstance(document, dict) or document.get("name") != SIDECAR_NAME:
            return None
        _validator().validate(document)
        return tuple(_read_edit(op) for op in document["ops"])
    except (OSError, ValueError, ValidationError, OverflowError, RecursionError) as exc:
        message = exc.message if isinstance(exc, ValidationError) else str(exc)
        logger.warning("Cannot read Picture Tool sidecar <%s>: %s", path, message)
        return None
