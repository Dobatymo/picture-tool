"""Create and replay perspective edits in darktable XMP sidecars."""

import base64
import logging
import math
import stat
import struct
import zlib
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

import numpy as np
from PIL import ExifTags, Image, ImageOps

from .filters import grayscale_preview, is_high_bit_grayscale

if TYPE_CHECKING:
    from PySide6.QtGui import QTransform

logger = logging.getLogger(__name__)
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
DT = "{http://darktable.sf.net/}"
XMP = "{http://ns.adobe.com/xap/1.0/}"
DC = "{http://purl.org/dc/elements/1.1/}"
LR = "{http://ns.adobe.com/lightroom/1.0/}"
CLIPPING_PARAMS = struct.Struct("<15f6i")
CROP_PARAMS = {"2": struct.Struct("<4f3i"), "3": struct.Struct("<4f2i")}
FLIP_PARAMS = struct.Struct("<i")
CANVAS_PARAMS = struct.Struct("<4fi")
STRAIGHTEN_PARAMS = {"4": struct.Struct("<8f3i4f"), "5": struct.Struct("<8f2i4f836x")}
MAX_XMP_BYTES = 32 * 1024 * 1024
GEOMETRY_OPERATIONS = ("lens", "ashift", "flip", "enlargecanvas", "clipping", "crop")
COLOR_LABELS = {"0": "Red", "1": "Yellow", "2": "Green", "3": "Blue", "4": "Purple"}
CANVAS_COLORS = ("#00ff00", "#ff0000", "#0000ff", "#000000", "#ffffff")
EXIF_ORIENTATIONS = (1, 4, 2, 3, 5, 6, 8, 7)
Box = Tuple[float, float, float, float]
Point = Tuple[float, float]
Edit = Tuple[str, Callable[[Image.Image], Image.Image]]
OperationKey = Tuple[str, int]


class Sidecar(NamedTuple):
    path: Path
    modified_ns: int
    size: int


class SidecarMetadata(NamedTuple):
    rating: Optional[int] = None
    color_labels: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()


class SidecarData(NamedTuple):
    metadata: SidecarMetadata = SidecarMetadata()
    orientation: Optional[int] = None
    edits: Tuple[Edit, ...] = ()
    orientation_index: int = 0


def sidecar_path(photo: Path) -> Path:
    return photo.with_name(photo.name + ".xmp")


def _find_sidecar_file(path: Path) -> Optional[Sidecar]:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.warning("Cannot inspect sidecar <%s>: %s", path, exc)
        return None
    if stat.S_ISREG(info.st_mode):
        return Sidecar(path, info.st_mtime_ns, info.st_size)
    return None


def find_sidecar(photo: Path) -> Optional[Sidecar]:
    return _find_sidecar_file(sidecar_path(photo))


class _XmpTree(ET.TreeBuilder):
    def doctype(self, name: str, pubid: Optional[str], system: Optional[str]) -> None:
        raise ValueError("XMP cannot contain a document type declaration")


def _property(element: ET.Element, name: str, default: str = "", namespace: str = DT) -> str:
    key = namespace + name
    return element.attrib[key] if key in element.attrib else element.findtext(key, default)


def _metadata(root: ET.Element) -> SidecarMetadata:
    rating = None
    labels = []
    flat_tags = []
    hierarchical_tags = []
    for description in root.iter(RDF + "Description"):
        value = _property(description, "Rating", namespace=XMP).strip()
        if value in ("-1", "0", "1", "2", "3", "4", "5"):
            rating = int(value)
        for tag, values in (
            (DT + "colorlabels", labels),
            (DC + "subject", flat_tags),
            (LR + "hierarchicalSubject", hierarchical_tags),
        ):
            values.extend(
                item.text.strip() for item in description.findall(f"{tag}/*/{RDF}li") if item.text and item.text.strip()
            )
    return SidecarMetadata(
        rating,
        tuple(dict.fromkeys(COLOR_LABELS[value] for value in labels if value in COLOR_LABELS)),
        tuple(dict.fromkeys(hierarchical_tags or flat_tags)),
    )


def _active_operations(root: ET.Element) -> Tuple[Dict[OperationKey, ET.Element], List[OperationKey]]:
    for description in root.iter(RDF + "Description"):
        history = description.find(f"{DT}history/{RDF}Seq")
        if history is not None:
            break
    else:
        return {}, [("flip", 0)]

    end = int(_property(description, "history_end", str(len(history))))
    operations = {}
    for index, item in enumerate(history):
        resource = item.find(RDF + "Description")
        if resource is None:
            resource = item
        if int(_property(resource, "num", str(index))) < end:
            operation = _property(resource, "operation")
            if operation in GEOMETRY_OPERATIONS:
                priority = int(_property(resource, "multi_priority", "0"))
                operations[(operation, priority)] = resource

    required = operations.keys() | {("flip", 0)}
    saved_order = _property(description, "iop_order_list").strip()
    if saved_order:
        # Darktable stores alternating operation names and instance numbers.
        fields = saved_order.split(",")
        if len(fields) % 2:
            raise ValueError("Invalid darktable module order")
        order = [
            (name, int(instance)) for name, instance in zip(fields[::2], fields[1::2]) if name in GEOMETRY_OPERATIONS
        ]
        if len(order) != len(set(order)) or not required.issubset(order):
            raise ValueError("Invalid darktable geometry module order")
    else:
        order = sorted(required, key=lambda key: (GEOMETRY_OPERATIONS.index(key[0]), key[1]))
    return operations, order


def _unpack_params(element: ET.Element, layout: struct.Struct) -> tuple:
    encoded = _property(element, "params").strip()
    if encoded.startswith("gz"):
        compressed = base64.b64decode(encoded[4:], validate=True)
        decoder = zlib.decompressobj()
        data = decoder.decompress(compressed, layout.size + 1)
        if not decoder.eof:
            raise ValueError("Invalid compressed parameters")
    else:
        data = bytes.fromhex(encoded)
    return layout.unpack(data)


def _crop_box(left: float, top: float, right: float, bottom: float) -> Box:
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Invalid crop bounds")
    return left, top, right, bottom


def _crop(bounds: Box, image: Image.Image) -> Image.Image:
    # Darktable computes the normalized offsets and extents in float32 before truncating.
    left, top, right, bottom = map(np.float32, bounds)
    image_width, image_height = map(np.float32, image.size)
    x, y = int(left * image_width), int(top * image_height)
    width = max(1, int(image_width * (right - left)))
    height = max(1, int(image_height * (bottom - top)))
    return image.crop((x, y, x + width, y + height))


class LegacyOriginalCrop(NamedTuple):
    bounds: Box
    flipped: bool

    def for_source(self, size: Tuple[int, int], exif_orientation: int) -> Callable[[Image.Image], Image.Image]:
        # Darktable's v2 migration uses the source dimensions and orientation before other edits.
        if min(size) <= 4:
            return partial(_crop, self.bounds)

        width, height = map(np.float32, size)
        left, top, right, bottom = map(np.float32, self.bounds)
        ratio = width / height
        swap_axes = exif_orientation in (5, 6, 7, 8)
        oriented_width, oriented_height = (height, width) if swap_axes else (width, height)
        crop_width = (right - left) * oriented_width
        crop_height = (bottom - top) * oriented_height
        tolerance = np.float32(0.01)
        if abs(crop_width / crop_height - ratio) < tolerance or abs(crop_height / crop_width - ratio) < tolerance:
            return partial(_crop, self.bounds)

        if not swap_axes and not self.flipped:
            bottom = min(np.float32(1.0), (crop_width / ratio + top * oriented_height) / oriented_height)
        else:
            new_width = crop_height * ratio if swap_axes and self.flipped else crop_height / ratio
            right = min(np.float32(1.0), (new_width + left * oriented_width) / oriented_width)
        bounds = float(left), float(top), float(right), float(bottom)
        return partial(_crop, bounds)

    def __call__(self, image: Image.Image) -> Image.Image:
        return self.for_source(image.size, 1)(image)


def _check_size(size: Tuple[int, int], image: Image.Image) -> None:
    if min(size) < 1 or (
        Image.MAX_IMAGE_PIXELS and size[0] * size[1] > max(image.width * image.height, Image.MAX_IMAGE_PIXELS)
    ):
        raise ValueError("Darktable output size is out of bounds")


def _warp(
    image: Image.Image, size: Tuple[int, int], method: Image.Transform, coefficients: Tuple[float, ...]
) -> Image.Image:
    _check_size(size, image)
    if image.mode == "I;16N":
        image = Image.frombytes("I;16", image.size, image.tobytes(), "raw", "I;16N")
    if image.mode.startswith("I;16"):
        # Pillow resamples these modes byte by byte. In mode I it uses the full sample.
        result = image.convert("I").transform(size, method, coefficients, Image.Resampling.BICUBIC)
        return result.convert(image.mode)
    if image.mode not in ("L", "LA", "RGB", "RGBA", "CMYK", "I", "F"):
        image = image.convert("RGBA")
    return image.transform(size, method, coefficients, Image.Resampling.BICUBIC)


def _straighten(angle: float, crop: Box, image: Image.Image) -> Image.Image:
    if angle == 0 and crop == (0, 0, 1, 1):
        return image
    cos = math.cos(math.radians(angle))
    sin = math.sin(math.radians(angle))
    width, height = image.width - 1, image.height - 1
    full_width = abs(cos) * width + abs(sin) * height + 1
    full_height = abs(sin) * width + abs(cos) * height + 1
    left, top, right, bottom = crop
    crop_width, crop_height = right - left, bottom - top
    size = int(full_width * crop_width), int(full_height * crop_height)
    if min(size) < 4:
        return image

    # Darktable maps pixel centers and measures its saved crop in the rotated canvas.
    x = min(0, cos * width) + min(0, sin * height) + size[0] * left / crop_width - 0.5
    y = min(0, -sin * width) + min(0, cos * height) + size[1] * top / crop_height - 0.5
    matrix = (cos, -sin, cos * x - sin * y + 0.5, sin, cos, sin * x + cos * y + 0.5)
    return _warp(image, size, Image.Transform.AFFINE, matrix)


def _expand_canvas(percentages: Box, fill: str, image: Image.Image) -> Image.Image:
    left, right, top, bottom = percentages
    margins = (
        int(image.width * left / 100),
        int(image.height * top / 100),
        int(image.width * right / 100),
        int(image.height * bottom / 100),
    )
    _check_size((image.width + margins[0] + margins[2], image.height + margins[1] + margins[3]), image)
    if not any(margins):
        return image
    if is_high_bit_grayscale(image.mode):
        if fill in ("#000000", "#ffffff"):
            if image.mode.startswith("I;16"):
                low, high = 0, 65535
            else:
                low, high = image.getextrema()
                if not (math.isfinite(low) and math.isfinite(high)):
                    low, high = 0, 255
                elif low == high:
                    low, high = min(0, low), max(255, high)
            return ImageOps.expand(image, border=margins, fill=low if fill == "#000000" else high)
        image = grayscale_preview(image)
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
    return ImageOps.expand(image, border=margins, fill=fill)


def _check_clockwise_quad(points: Sequence[Point]) -> None:
    for index, (ax, ay) in enumerate(points):
        bx, by = points[(index + 1) % 4]
        cx, cy = points[(index + 2) % 4]
        if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) <= 0:
            raise ValueError("Corners must form a convex quadrilateral in TL, TR, BR, BL order")


def _keystone_rectangle(points: Sequence[Point]) -> Box:
    a, b, c, d = points
    _check_clockwise_quad(points)

    # In full-keystone mode darktable uses the averages of the four opposing edges.
    left, right = (a[0] + d[0]) / 2, (b[0] + c[0]) / 2
    top, bottom = (a[1] + b[1]) / 2, (c[1] + d[1]) / 2
    if not (left < right and top < bottom):
        raise ValueError("Start at the top-left corner and follow the document edges clockwise")
    return left, top, right, bottom


def _quad_transform(points: Sequence[Point], target_points: Sequence[Point]) -> "QTransform":
    try:
        from PySide6 import QtCore, QtGui
    except ImportError:
        from PySide2 import QtCore, QtGui

    source = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in points])
    target = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in target_points])
    transform = QtGui.QTransform()
    if not QtGui.QTransform.quadToQuad(source, target, transform):
        raise ValueError("Singular perspective transform")
    return transform


def _warp_perspective(
    image: Image.Image, size: Tuple[int, int], transform: "QTransform", origin: Point = (0, 0)
) -> Image.Image:
    inverse, invertible = transform.inverted()
    if not invertible:
        raise ValueError("Singular perspective transform")
    inverse = type(transform).fromTranslate(*origin) * inverse
    scale = inverse.m33()
    if not scale or not math.isfinite(scale):
        raise ValueError("Invalid inverse perspective transform")
    coefficients = (
        inverse.m11() / scale,
        inverse.m21() / scale,
        inverse.dx() / scale,
        inverse.m12() / scale,
        inverse.m22() / scale,
        inverse.dy() / scale,
        inverse.m13() / scale,
        inverse.m23() / scale,
    )

    return _warp(image, size, Image.Transform.PERSPECTIVE, coefficients)


def _perspective(corners: Tuple[float, ...], crop: Box, image: Image.Image) -> Image.Image:
    width, height = image.size
    points = [(x * width, y * height) for x, y in zip(corners[::2], corners[1::2])]
    left, top, right, bottom = _keystone_rectangle(points)
    transform = _quad_transform(points, ((left, top), (right, top), (right, bottom), (left, bottom)))

    # Match the clipping module's canvas bounds, including its limits on extension.
    outer = [(0, 0), (width, 0), (width, height), (0, height)]
    mapped = []
    for x, y in outer:
        denominator = transform.m13() * x + transform.m23() * y + transform.m33()
        if denominator == 0:
            raise ValueError("Perspective projects a corner to infinity")
        mapped.append(
            (
                (transform.m11() * x + transform.m21() * y + transform.dx()) / denominator,
                (transform.m12() * x + transform.m22() * y + transform.dy()) / denominator,
            )
        )
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in mapped):
        raise ValueError("Invalid perspective bounds")
    xs, ys = zip(*mapped)
    left, top = max(min(xs), -width), max(min(ys), -height)
    right, bottom = min(max(xs), 2 * width), min(max(ys), 2 * height)
    x0, y0, x1, y1 = crop
    origin_x, origin_y = left + x0 * (right - left), top + y0 * (bottom - top)
    size = int((right - left) * (x1 - x0)), int((bottom - top) * (y1 - y0))
    if min(size) < 4:
        raise ValueError("Invalid perspective output size")

    return _warp_perspective(image, size, transform, (origin_x, origin_y))


def _read_geometry_edit(operation: str, element: ET.Element) -> Edit:
    version = _property(element, "modversion")
    if operation == "ashift":
        layout = STRAIGHTEN_PARAMS.get(version)
        if layout is None:
            raise ValueError("Unsupported darktable straighten version")
        params = _unpack_params(element, layout)
        angle, vertical, horizontal, shear = params[:4]
        if not math.isfinite(angle) or any((vertical, horizontal, shear)) or (params[8] != 0 and params[7] != 1):
            raise ValueError("Darktable rotate and perspective supports only straightening in the viewer")
        left, right, top, bottom = params[-4:]
        bounds = _crop_box(left, top, right, bottom)
        return "darktable-straighten", partial(_straighten, angle, bounds)

    if operation == "enlargecanvas":
        if version != "1":
            raise ValueError("Unsupported darktable enlarge canvas version")
        left, right, top, bottom, color = _unpack_params(element, CANVAS_PARAMS)
        percentages = (left, right, top, bottom)
        if not 0 <= color < len(CANVAS_COLORS) or not all(0 <= value <= 100 for value in percentages):
            raise ValueError("Invalid darktable canvas parameters")
        return "darktable-canvas", partial(_expand_canvas, percentages, CANVAS_COLORS[color])

    if operation == "clipping":
        if version != "5":
            raise ValueError("Unsupported darktable keystone version")
        params = _unpack_params(element, CLIPPING_PARAMS)
        angle, left, top, right, bottom = params[:5]
        corners = params[7:15]
        keystone_type, _symmetry, applied = params[15:18]
        if keystone_type != 3 or applied != 1 or angle != 0 or not all(0 <= value <= 1 for value in corners):
            raise ValueError("Invalid or unsupported darktable keystone parameters")
        bounds = _crop_box(left, top, right, bottom)
        return "darktable-perspective", partial(_perspective, corners, bounds)

    layout = CROP_PARAMS.get(version)
    if layout is None:
        raise ValueError("Unsupported darktable crop version")
    params = _unpack_params(element, layout)
    bounds = _crop_box(*params[:4])
    ratio_n, ratio_d = params[4:6]
    if version == "2" and ratio_n == 0 and abs(ratio_d) == 1:
        return "darktable-crop", LegacyOriginalCrop(bounds, flipped=ratio_d < 0)
    return "darktable-crop", partial(_crop, bounds)


def read_sidecar(path: Path, *, original: bool = False) -> SidecarData:
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_XMP_BYTES + 1)
        if len(data) > MAX_XMP_BYTES:
            raise ValueError("XMP is too large")
        root = ET.fromstring(data, parser=ET.XMLParser(target=_XmpTree()))  # noqa: S314 (rejects DTDs)
    except (OSError, ET.ParseError, LookupError, ValueError) as exc:
        logger.warning("Cannot read darktable sidecar <%s>: %s", path, exc)
        return SidecarData()

    metadata = _metadata(root)
    if original:
        return SidecarData(metadata)

    orientation = None
    orientation_index = None
    edits: List[Edit] = []
    try:
        operations, order = _active_operations(root)
        flip = operations.get(("flip", 0))
        if flip is not None:
            if _property(flip, "enabled") != "1":
                orientation = 1  # A disabled flip module bypasses EXIF orientation.
            else:
                if _property(flip, "modversion") != "2":
                    raise ValueError("Unsupported darktable orientation version")
                (value,) = _unpack_params(flip, FLIP_PARAMS)
                if not -1 <= value < len(EXIF_ORIENTATIONS):
                    raise ValueError("Invalid darktable orientation")
                if value != -1:
                    orientation = EXIF_ORIENTATIONS[value]

        for key in order:
            operation, _ = key
            if operation == "flip":
                orientation_index = len(edits)
                continue
            element = operations.get(key)
            if element is None or _property(element, "enabled") != "1":
                continue
            if operation == "lens":
                # Later geometry needs the canvas produced by lens correction.
                break
            edits.append(_read_geometry_edit(operation, element))
    except (ValueError, struct.error, zlib.error) as exc:
        logger.warning("Cannot read darktable geometry from <%s>: %s", path, exc)

    if orientation_index is None:
        orientation_index = len(edits)
    return SidecarData(metadata, orientation, tuple(edits), orientation_index)


def sidecar_xml(corners: Sequence[Point], width: int, height: int) -> str:
    if len(corners) != 4 or not all(0 <= x <= width and 0 <= y <= height for x, y in corners):
        raise ValueError("Enter four corners within the displayed image")
    _keystone_rectangle(corners)

    points = [value for x, y in corners for value in (x / width, y / height)]
    full_image_crop = (0.0, 0.0, 1.0, 1.0)
    # Full keystone in the legacy clipping module accepts normalized corners directly.
    params = CLIPPING_PARAMS.pack(
        0.0,  # rotation
        *full_image_crop,
        0.0,
        0.0,  # legacy keystone factors
        *points,
        3,  # full keystone
        0,  # symmetry
        1,  # apply keystone
        0,  # automatic crop
        -1,
        -1,  # crop aspect ratio
    ).hex()

    return f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about="" xmlns:darktable="http://darktable.sf.net/"
                     darktable:xmp_version="4" darktable:history_end="1">
      <darktable:history>
        <rdf:Seq>
          <rdf:li rdf:parseType="Resource">
            <darktable:num>0</darktable:num>
            <darktable:operation>clipping</darktable:operation>
            <darktable:enabled>1</darktable:enabled>
            <darktable:modversion>5</darktable:modversion>
            <darktable:params>{params}</darktable:params>
            <darktable:multi_priority>0</darktable:multi_priority>
          </rdf:li>
        </rdf:Seq>
      </darktable:history>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""


def main() -> None:
    parser = ArgumentParser(description="Write a darktable XMP sidecar from the four corners of a flat document.")
    parser.add_argument("photo", type=Path, help="Path to the original photo")
    parser.add_argument(
        "coordinates",
        nargs=8,
        type=float,
        metavar="PIXEL",
        help="Four x y pairs in TL, TR, BR, BL order, measured after applying EXIF orientation",
    )
    parser.add_argument("-o", "--output", type=Path, help="Write to this path instead of PHOTO.ext.xmp")
    args = parser.parse_args()

    output = args.output or sidecar_path(args.photo)
    try:
        with Image.open(args.photo) as image:
            exif = image.getexif()
            width, height = image.size
            if image.format == "TIFF":
                # TIFF dimensions reported at open can already be oriented.
                width = exif.get(ExifTags.Base.ImageWidth, width)
                height = exif.get(ExifTags.Base.ImageLength, height)
            if exif.get(ExifTags.Base.Orientation) in (5, 6, 7, 8):
                width, height = height, width
        corners = list(zip(args.coordinates[::2], args.coordinates[1::2]))
        xml = sidecar_xml(corners, width, height)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(xml)
    except FileExistsError:
        parser.error(f"Output already exists: {output}. Choose another path with --output.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(output)


if __name__ == "__main__":
    main()
