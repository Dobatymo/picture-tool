import logging
import os
import struct
from copy import deepcopy
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import piexif
import pillow_avif  # noqa: F401
import rawpy
import turbojpeg
from genutility.pillow import NoActionNeeded, fix_orientation
from piexif._load import _ExifReader
from PIL import ExifTags, Image
from PIL import TiffImagePlugin as tiff
from pillow_heif import register_heif_opener
from typing_extensions import Self

from .darktable import Edit, LegacyOriginalCrop, SidecarData, read_sidecar
from .filters import grayscale_preview, is_high_bit_grayscale
from .sidecar import FILTERS, read_json_sidecar
from .utils import extensions_raw, get_exif_dates

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtGui import QAction
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets
    from PySide2.QtWidgets import QAction

try:
    import c2pa  # noqa: F401

    from .c2pa_utils import C2paError, c2pa_json

    has_c2pa = True
except ModuleNotFoundError as e:
    has_c2pa = False
    logging.info("C2PA verification not available: %s", e)

register_heif_opener()

logger = logging.getLogger(__name__)

suffix2format = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


class ImperfectTransform(Exception):
    pass


class QPixmapWithMeta:
    pixmap: QtGui.QPixmap
    meta: Dict[str, Any]

    def __init__(self, pixmap: QtGui.QPixmap, meta: Dict[str, Any]) -> None:
        self.pixmap = pixmap
        self.meta = meta

    def transformed(self, tr: QtGui.QTransform, name: str) -> "QPixmapWithMeta":
        pixmap = self.pixmap.transformed(tr)
        meta = deepcopy(self.meta)
        meta["transforms"].append(name)
        return QPixmapWithMeta(pixmap, meta)

    def size(self) -> QtCore.QSize:
        return self.pixmap.size()

    def to_pillow(self) -> Image.Image:
        logger.warning("depth %s, width %s, height %s", self.pixmap.depth(), self.pixmap.width(), self.pixmap.height())

        buffer = QtCore.QBuffer()
        buffer.open(QtCore.QBuffer.ReadWrite)
        try:
            # preserve alpha channel with png
            # otherwise ppm is more friendly with Image.open
            if self.pixmap.hasAlphaChannel():
                self.pixmap.save(buffer, "png")
            else:
                self.pixmap.save(buffer, "ppm")
            b = BytesIO()
            b.write(buffer.data())
            b.seek(0)

            return Image.open(b)
        finally:
            buffer.close()


class QImageWithBuffer:
    def __init__(self, image: QtGui.QImage, buffer: QtCore.QByteArray, meta: Dict[str, Any]) -> None:
        self.image = image
        self.buffer = buffer
        self.meta = meta

    def get_pixmap(self) -> QPixmapWithMeta:
        pixmap = QtGui.QPixmap.fromImage(self.image)
        return QPixmapWithMeta(pixmap, self.meta)

    @property
    def width(self) -> int:
        return self.image.width()

    @property
    def height(self) -> int:
        return self.image.height()


def piexif_get(d: Dict[str, Dict[int, Any]], idx1: str, idx2: int, dtype: str) -> Any:
    try:
        val = d[idx1][idx2]
    except KeyError:
        return None

    try:
        if dtype == "ascii":
            return val.decode("ascii").rstrip("\0")
        elif dtype == "utf-8":
            return val.decode("utf-8")
        elif dtype == "int":
            return int(val)
        elif dtype == "float":
            return float(val)
        elif dtype == "rational":
            return Fraction(*val)
        elif dtype == "tuple-of-rational":
            return tuple(Fraction(*v) for v in val)
        else:
            raise ValueError(f"Unsupported dtype {dtype}")
    except (ValueError, TypeError) as e:
        logger.warning("Invalid exif value. %s: %s", type(e).__name__, e)
        return None
    except ZeroDivisionError:
        if dtype in ("rational", "tuple-of-rational"):
            return None
        raise


ImageTransformT = Callable[[Image.Image], Image.Image]

mode_bits_per_channel = {
    "1": 1,
    "L": 8,
    "P": 8,
    "RGB": 8,
    "RGBA": 8,
    "CMYK": 8,
    "YCbCr": 8,
    "LAB": 8,
    "HSV": 8,
    "LA": 8,
    "PA": 8,
    "RGBX": 8,
    "RGBa": 8,
    "I;16": 16,
    "BGR;24": 8,
}


def adjust_gamma(img: Image.Image, inv_gamma_in: float, inv_gamma_out: float = 1 / 2.2) -> None:
    import cv2

    if img.mode in ("L", "RGB", "BGR;24", "RGBX"):
        pass
    elif img.mode in ("RGBA", "RGBa"):  # alpha channel should be unaffected by gamma according to PNG specs
        raise ValueError(f"Unsupported image mode: {img.mode!r}")
    else:
        raise ValueError(f"Unsupported image mode: {img.mode!r}")

    max_int = 2 ** mode_bits_per_channel[img.mode]

    clut = (((np.arange(0, max_int) / (max_int - 1)) ** (inv_gamma_out / inv_gamma_in)) * (max_int - 1)).astype("uint8")
    image_data = Image.fromarray(cv2.LUT(np.array(img), clut), img.mode)
    img.paste(image_data)


def _orient(image: Image.Image, orientation: int) -> Image.Image:
    if orientation == 1:
        return image
    return fix_orientation(image, {"0th": {piexif.ImageIFD.Orientation: orientation}})


def _apply_edits(
    image: Image.Image, edits: Sequence[Edit], transforms: List[str], path: Path
) -> Tuple[Image.Image, Optional[str]]:
    for name, edit in edits:
        try:
            image = edit(image)
        except (ValueError, OSError) as exc:
            logger.warning("Applying %s to <%s> failed: %s", name, path, exc)
            return image, f"Could not apply {name}. {exc}"
        transforms.append(name)
    return image, None


def _apply_geometry(
    image: Image.Image,
    settings: SidecarData,
    picture_edits: Tuple[Edit, ...],
    exif_orientation: int,
    auto_rotate: bool,
    transforms: List[str],
    path: Path,
) -> Tuple[Image.Image, Optional[str]]:
    edits = tuple(
        (name, edit.for_source(image.size, exif_orientation) if isinstance(edit, LegacyOriginalCrop) else edit)
        for name, edit in settings.edits
    )
    index = settings.orientation_index
    image, warning = _apply_edits(image, edits[:index], transforms, path)
    remaining = () if warning is not None else edits[index:] + picture_edits

    restore_orientation = 1
    if settings.orientation is not None:
        image = _orient(image, settings.orientation)
        transforms.append("darktable-orientation")
    elif exif_orientation != 1 and (auto_rotate or any(name not in FILTERS for name, _ in remaining)):
        try:
            image = _orient(image, exif_orientation)
        except ValueError as exc:
            logger.warning("Could not fix orientation of <%s>: %s", path, exc)
        else:
            if auto_rotate:
                transforms.append("rotate")
            else:
                # Geometry uses oriented coordinates even when viewer EXIF auto-rotate is off.
                restore_orientation = {6: 8, 8: 6}.get(exif_orientation, exif_orientation)

    if warning is None:
        image, warning = _apply_edits(image, remaining, transforms, path)
    return _orient(image, restore_orientation), warning


def read_qt_image(
    path: Path,
    frame: int = 0,
    auto_rotate: bool = True,
    process: Optional[Iterable[ImageTransformT]] = None,
    darktable_sidecar: Optional[Path] = None,
    original: bool = False,
    picture_sidecar: Optional[Path] = None,
) -> QImageWithBuffer:
    """Uses `pillow` to read a QPixmap from `path`.
    This supports more image formats than Qt directly.
    """

    """ doesn't work...
    # import this one late to use the correct qt lib
    from PIL.ImageQt import toqpixmap
    with Image.open(path) as img:
        return toqpixmap(img)
    """

    modemap = {
        "1": (QtGui.QImage.Format_Mono, 1),
        "L": (QtGui.QImage.Format_Grayscale8, 8),
        "I;16": (QtGui.QImage.Format_Grayscale16, 16),
        "RGB": (QtGui.QImage.Format_RGB888, 24),
        "BGR;24": (QtGui.QImage.Format_BGR888, 24),
        "RGBA": (QtGui.QImage.Format_RGBA8888, 32),
        "RGBX": (QtGui.QImage.Format_RGBX8888, 32),
        "RGBa": (QtGui.QImage.Format_RGBA8888_Premultiplied, 32),
    }

    _path = os.fspath(path)
    picture_edits = ()
    if picture_sidecar is not None and not original:
        picture_edits = read_json_sidecar(picture_sidecar) or ()
    json_geometry = any(name not in FILTERS for name, _ in picture_edits)
    sidecar = SidecarData()
    if darktable_sidecar is not None:
        sidecar = read_sidecar(darktable_sidecar, original=original or json_geometry)
    has_geometry = json_geometry or sidecar.orientation is not None or bool(sidecar.edits)

    meta: Dict[str, Any] = {
        "transforms": [],
        "sidecar-metadata": sidecar.metadata,
    }

    if has_c2pa:
        try:
            validation_state = c2pa_json(_path)["validation_state"]
            if validation_state == "Valid":
                meta["c2pa"] = True
            elif validation_state == "Invalid":
                meta["c2pa"] = False
            else:
                logger.warning("Invalid c2pa validation state: %s", validation_state)
                meta["c2pa"] = None
        except C2paError.ManifestNotFound:
            meta["c2pa"] = None
    else:
        meta["c2pa"] = None

    exif_orientation = 1
    if path.suffix.lower() in extensions_raw:
        with rawpy.imread(_path) as raw:
            if has_geometry:
                exif_orientation = {3: 3, 5: 8, 6: 6}.get(raw.sizes.flip, 1)
                rgb = raw.postprocess(user_flip=0)
            else:
                rgb = raw.postprocess()  # ndarray[h,w,c]
            meta["transforms"].append("raw-to-rgb")

            """with pyexiv2.Image(path) as metafile:
                exif = metafile.read_exif()
                xmp = metafile.read_xmp()
                icc = metafile.read_icc()"""

            img = Image.fromarray(rgb)
        try:
            r = _ExifReader(_path)
        except piexif.InvalidImageDataError as e:
            logger.debug("Failed to read %r using piexif: %s", _path, e)
        else:
            img.info["exif"] = r.tiftag

    else:
        img = Image.open(_path)

    with img:
        meta["format"] = img.format
        try:
            meta["n_frames"] = getattr(img, "n_frames", 1)
        except TypeError:
            logger.exception("Failed to load `n_frames` from %r", _path)
            meta["n_frames"] = 1

        if meta["n_frames"] > 1 and frame > 0:
            img.seek(frame)

        gamma = img.info.get("gamma", None)
        srgb = img.info.get("srgb", None)

        if srgb is None and gamma is not None:
            try:
                adjust_gamma(img, gamma)
            except ValueError as e:
                logger.warning("Adjusting gamma failed for %r [frame=%d]: %s", _path, frame, e)
            else:
                meta["transforms"].append("gamma")

        elif srgb is not None:
            meta["srgb-rendering-intent"] = srgb

        if img.format == "TIFF":
            tiff_orientation = img.getexif().get(ExifTags.Base.Orientation, 1)
            if tiff_orientation in (5, 6, 7, 8):
                # Pillow can memory-map unrotated TIFF pixels using the oriented dimensions.
                img.filename = ""
            img.load()
            if has_geometry:
                # Pillow applies EXIF while loading. Restore the sensor orientation for the sidecar pipeline.
                exif_orientation = tiff_orientation
                if exif_orientation in range(2, 9):
                    img = _orient(img, {6: 8, 8: 6}.get(exif_orientation, exif_orientation))
        else:
            img.load()  # necessary for PNG EXIF data to be available

        if img.info.get("exif"):
            exif = piexif.load(img.info["exif"])
            exif_orientation = exif["0th"].get(piexif.ImageIFD.Orientation, exif_orientation)
            exif_gamma = exif["Exif"].get(piexif.ExifIFD.Gamma, None)
            if exif_gamma is not None:
                logger.info("exif.gamma: %s", exif_gamma)

            meta.update(
                {
                    "make": piexif_get(exif, "0th", piexif.ImageIFD.Make, "ascii"),
                    "model": piexif_get(exif, "0th", piexif.ImageIFD.Model, "ascii"),
                    "exposure-time": piexif_get(exif, "Exif", piexif.ExifIFD.ExposureTime, "rational"),
                    "f-number": piexif_get(exif, "Exif", piexif.ExifIFD.FNumber, "rational"),
                    "iso-speed": piexif_get(exif, "Exif", piexif.ExifIFD.ISOSpeed, "int"),
                    "aperture-value": piexif_get(exif, "Exif", piexif.ExifIFD.ApertureValue, "rational"),
                    "focal-length": piexif_get(exif, "Exif", piexif.ExifIFD.FocalLength, "rational"),
                    "iso": piexif_get(exif, "Exif", piexif.ExifIFD.ISOSpeedRatings, "int"),
                    "gps-lat": piexif_get(exif, "GPS", piexif.GPSIFD.GPSLatitude, "tuple-of-rational"),
                    "gps-lat-ref": piexif_get(exif, "GPS", piexif.GPSIFD.GPSLatitudeRef, "ascii"),
                    "gps-lon": piexif_get(exif, "GPS", piexif.GPSIFD.GPSLongitude, "tuple-of-rational"),
                    "gps-lon-ref": piexif_get(exif, "GPS", piexif.GPSIFD.GPSLongitudeRef, "ascii"),
                }
            )
            meta.update(get_exif_dates(exif))

        if "depth_images" in img.info:
            meta["depth_images"] = img.info["depth_images"]
        else:
            meta["depth_images"] = []

        img, warning = _apply_geometry(
            img, sidecar, picture_edits, exif_orientation, auto_rotate, meta["transforms"], path
        )
        if warning is not None:
            meta["sidecar-warning"] = warning

        if process and not original:
            applied_filters = tuple(FILTERS[name] for name in meta["transforms"] if name in FILTERS)
            for func in process:
                if any(func is applied for applied in applied_filters):
                    continue
                try:
                    img = func(img)
                    meta["transforms"].append(func.__name__)
                except OSError:
                    logger.debug(
                        "Applying %s to <%s> [frame=%d, mode=%s] failed", func.__name__, _path, frame, img.mode
                    )
                    raise

        if img.mode not in modemap and is_high_bit_grayscale(img.mode):
            img = grayscale_preview(img)
            meta["transforms"].append("convert-grayscale-for-preview")
        if img.mode not in modemap or (img.mode in ("1", "L", "RGB") and "transparency" in img.info):
            img = img.convert("RGBA")
            meta["transforms"].append("convert-color-to-rgba")

        width, height = img.size
        qimg_format, bits_per_pixel = modemap[img.mode]
        bytes_per_line = (width * bits_per_pixel + 7) // 8
        b = QtCore.QByteArray(img.tobytes())

    qimg = QtGui.QImage(b, width, height, bytes_per_line, qimg_format)
    if qimg_format == QtGui.QImage.Format_Mono:
        qimg.setColorTable([0xFF000000, 0xFFFFFFFF])
    # QImage simply references the QByteArray. So you need to keep it around.
    return QImageWithBuffer(qimg, b, meta)


def read_qt_pixmap(path: Path) -> QtGui.QPixmap:
    return read_qt_image(path).get_pixmap()


class AspectRatioPixmapLabel(QtWidgets.QLabel):
    pm: Optional[QPixmapWithMeta]

    def __init__(
        self,
        fit_to_widget: bool = True,
        fixed_size: Optional[QtCore.QSize] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        """If `fit_to_widget` is True, the label will be resized to match the parent widgets size.
        If it's False, it will be resized to the images original size.
        """

        super().__init__(parent)
        self.setMinimumSize(1, 1)
        self.setScaledContents(False)  # we do the scaling ourselves
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.pm = None

        # set properties
        self.fit_to_widget = fit_to_widget
        self.fixed_size = fixed_size
        self._scale_factor = 1.0
        self._transforms: List[str] = []

    @property
    def transforms(self) -> List[str]:
        if self.pm is None:
            return self._transforms
        else:
            return self.pm.meta.get("transforms", []) + self._transforms

    def _scaled_pixmap(self, size: QtCore.QSize) -> QtGui.QPixmap:
        assert self.pm is not None

        new_size = size * self.scale_factor
        if self.pm.size() == new_size:
            self._transforms = []
            return self.pm.pixmap
        else:
            self._transforms = ["scale"]
            return self.pm.pixmap.scaled(
                size * self.scale_factor, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
            )

    def resize_pixmap(self, size: QtCore.QSize) -> None:
        # don't overwrite `super().resize()` here by accident
        super().setPixmap(self._scaled_pixmap(size))

    def scale(self) -> None:
        assert self.pm is not None
        if self.fixed_size:
            self.resize_pixmap(self.fixed_size)
            self.adjustSize()
        elif self.fit_to_widget:
            self.resize_pixmap(self.size())
        else:
            self.resize_pixmap(self.pm.size())
            self.adjustSize()

    @property
    def fit_to_widget(self) -> bool:
        return self._fit_to_widget

    @fit_to_widget.setter
    def fit_to_widget(self, value: bool) -> None:
        self._fit_to_widget = value
        if self.pm is not None:
            self.scale()

    @property
    def fixed_size(self) -> Optional[QtCore.QSize]:
        return self._fixed_size

    @fixed_size.setter
    def fixed_size(self, value: Optional[QtCore.QSize]) -> None:
        self._fixed_size = value
        if self.pm is not None:
            self.scale()

    @property
    def scale_factor(self) -> float:
        return self._scale_factor

    @scale_factor.setter
    def scale_factor(self, value: float) -> None:
        self._scale_factor = value
        if self.pm is not None:
            self.scale()

    def transform(self, tr: QtGui.QTransform, name: str) -> None:
        assert self.pm is not None
        self.setPixmap(self.pm.transformed(tr, name))

    # qt funcs

    def clear(self) -> None:
        super().clear()
        self.pm = None

    def setPixmap(self, pm: QPixmapWithMeta) -> None:
        self.pm = pm
        self.scale()

    # qt event handlers

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        # The label doesn't get `resizeEvent`s when `QScrollArea.widgetResizable()` is False.
        # `resizeEvent`s are however triggered by the labels `self.adjustSize()`,
        # so when setting a new pixmap, a resize event could still be triggered
        # even if `self.fit_to_widget` is False.

        # print("resizeEvent", self.fit_to_widget, self.fixed_size)

        if self.pm is not None and self.fit_to_widget and self.fixed_size is None:
            self.scale()
        super().resizeEvent(event)


class PixmapViewer(QtWidgets.QScrollArea):
    scale_changed = QtCore.Signal(float)

    arrow_keys = (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right, QtCore.Qt.Key_Up, QtCore.Qt.Key_Down)

    label: AspectRatioPixmapLabel
    fit_to_window: bool

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.label = AspectRatioPixmapLabel(parent=parent)
        self.setAlignment(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignVCenter)
        self.setWidget(self.label)

        # set properties
        self._fixed_size: Optional[Tuple[int, int]] = None  # set first
        self.fit_to_window = True

    @property
    def fixed_size(self) -> Optional[Tuple[int, int]]:
        return self._fixed_size

    @fixed_size.setter
    def fixed_size(self, value: Optional[Tuple[int, int]]) -> None:
        self._fixed_size = value
        if value is None:
            self.setWidgetResizable(self.label.fit_to_widget)
            self.label.fixed_size = None
        else:
            self.setWidgetResizable(False)
            self.label.fixed_size = QtCore.QSize(*value)

    @property  # type: ignore[no-redef]
    def fit_to_window(self) -> bool:
        return self._fit_to_window

    @fit_to_window.setter
    def fit_to_window(self, value: bool) -> None:
        self._fit_to_window = value
        if self.fixed_size is None:
            self.setWidgetResizable(value)
            self.label.fit_to_widget = value
        else:
            self.label._fit_to_widget = value

    # pass-through

    def setPixmap(self, pm: QPixmapWithMeta) -> None:
        self.label.setPixmap(pm)
        self.scale_changed.emit(self.label.scale_factor)

    def clear(self) -> None:
        self.label.clear()

    # qt event handlers

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() in self.arrow_keys and event.modifiers() == QtCore.Qt.NoModifier:
            event.ignore()
        elif event.key() == QtCore.Qt.Key_0 and event.modifiers() == QtCore.Qt.ControlModifier:
            new_scale = 1.0
            self.label.scale_factor = new_scale
            self.scale_changed.emit(new_scale)
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        units = event.angleDelta().y()
        if event.modifiers() == QtCore.Qt.ControlModifier and units != 0:
            inc = 1 + (abs(units) / 120) * 0.2

            if units > 0:
                new_scale = self.label.scale_factor * inc
                if new_scale <= 8:
                    self.label.scale_factor = new_scale
                    self.scale_changed.emit(new_scale)
            else:
                new_scale = self.label.scale_factor / inc
                if new_scale >= 0.01:
                    self.label.scale_factor = new_scale
                    self.scale_changed.emit(new_scale)

            event.accept()
        else:
            event.ignore()


class QSystemTrayIconWithMenu(QtWidgets.QSystemTrayIcon):
    doubleclicked = QtCore.Signal()

    def __init__(self, icon: QtGui.QIcon, menu: QtWidgets.QMenu, parent: Optional[QtWidgets.QWidget] = None) -> None:
        assert icon
        super().__init__(icon, parent)
        assert menu

        self.menu = menu
        self.setContextMenu(menu)

        # self.menu.aboutToHide.connect(self.on_aboutToHide)
        # self.menu.aboutToShow.connect(self.on_aboutToShow)
        # self.menu.hovered.connect(self.on_hovered)
        self.menu.triggered.connect(self.on_triggered)

        self.activated.connect(self.on_activated)

    @QtCore.Slot(QtWidgets.QSystemTrayIcon.ActivationReason)
    def on_activated(self, reason: QtWidgets.QSystemTrayIcon.ActivationReason) -> None:
        logger.debug("%s", self.menu)
        if reason == QtWidgets.QSystemTrayIcon.ActivationReason.Context:
            self.menu.show()
        elif reason == QtWidgets.QSystemTrayIcon.ActivationReason.DoubleClick:
            self.doubleclicked.emit()

    """
    @QtCore.Slot()
    def on_aboutToHide(self):
        logger.debug("called")

    @QtCore.Slot()
    def on_aboutToShow(self):
        logger.debug("called")
    """

    """
    @QtCore.Slot(QAction)
    def on_hovered(self, action):
        logger.debug("%s", action)
    """

    @QtCore.Slot(QAction)
    def on_triggered(self, action) -> None:
        logger.debug("%s", action)


def _equalize_hist_cv2(img: Image.Image) -> Image.Image:
    """Histogram equalization using opencv.
    Only supports 8-bit grayscale images.
    Other grayscale images are converted to 8-bit first.
    fast: 0.05s
    """

    import cv2
    import numpy as np

    arr = np.array(img)
    if img.mode == "L":
        pass
    elif img.mode == "I;16":
        arr = (arr / 256).astype(np.uint8)
    else:
        raise ValueError("Only grayscale images can be equalized")
    arr = cv2.equalizeHist(arr)
    return Image.fromarray(arr, "L")


class TranslateTjException:
    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if (
            isinstance(exc_value, RuntimeError)
            and exc_value.args
            and exc_value.args[0] == "tj3Transform(): Transform is not perfect"
        ):
            raise ImperfectTransform("Perfectly lossless rotation not possible") from exc_value


def _tj_fix_orientation(img: bytes, orientation: int, perfect: bool = True) -> bytes:
    with TranslateTjException():
        if orientation == 1:
            raise NoActionNeeded("File already properly rotated")
        elif orientation == 2:
            img = turbojpeg.transform(img, turbojpeg.OP.HFLIP, perfect=perfect)
        elif orientation == 3:
            img = turbojpeg.transform(img, turbojpeg.OP.ROT180, perfect=perfect)
        elif orientation == 4:
            img = turbojpeg.transform(img, turbojpeg.OP.VFLIP, perfect=perfect)
        elif orientation == 5:
            img = turbojpeg.transform(img, turbojpeg.OP.TRANSPOSE, perfect=perfect)
        elif orientation == 6:
            img = turbojpeg.transform(img, turbojpeg.OP.ROT90, perfect=perfect)
        elif orientation == 7:
            img = turbojpeg.transform(img, turbojpeg.OP.TRANSVERSE, perfect=perfect)
        elif orientation == 8:
            img = turbojpeg.transform(img, turbojpeg.OP.ROT270, perfect=perfect)
        else:
            raise ValueError(f"Unsupported orientation: {orientation}")

    return img


def tj_fix_orientation(img: bytes, exif: dict, perfect: bool = True) -> bytes:
    orientation = exif["0th"][piexif.ImageIFD.Orientation]
    img = _tj_fix_orientation(img, orientation, perfect)
    exif["0th"][piexif.ImageIFD.Orientation] = 1

    return img


def _update_jpeg_exif(data: bytes, orientation: Optional[int], thumbnail: Optional[bytes]) -> bytes:
    """Update Orientation and the existing thumbnail through Piexif."""
    if orientation is not None:
        metadata = piexif.load_bytes(data, preserve_fields=True)
        byteorder = metadata["0th"].byteorder
        try:
            orientation_data = struct.pack(byteorder + "H", orientation)
        except struct.error as e:
            raise ValueError("Invalid EXIF orientation") from e
        orientation_field = piexif.RawField(piexif.TYPES.Short, 1, orientation_data, byteorder)
        data = piexif.patch_bytes(
            data,
            {"0th": {piexif.ImageIFD.Orientation: orientation_field}},
            unrestricted=True,
        )

    if thumbnail is not None:
        data = piexif.replace_thumbnail_bytes(data, thumbnail)
    return data


def _fix_thumbnail(
    data: bytes,
    exif: dict,
    *,
    orientation: Optional[int] = None,
    op: Optional[turbojpeg.OP] = None,
    perfect: bool = True,
) -> bytes:
    if (orientation is None) == (op is None):
        raise ValueError("Either orientation or op must be given")

    if exif.get("thumbnail") is not None:
        assert exif["thumbnail"], exif["thumbnail"]
        try:
            if orientation is not None:
                exif["thumbnail"] = _tj_fix_orientation(exif["thumbnail"], orientation, perfect)
            elif op is not None:
                with TranslateTjException():
                    exif["thumbnail"] = turbojpeg.transform(exif["thumbnail"], op, perfect=perfect)
        except ImperfectTransform:
            img = Image.fromarray(turbojpeg.decompress(data))
            img.thumbnail((160, 120), Image.Resampling.LANCZOS)
            exif["thumbnail"] = turbojpeg.compress(np.array(img), 90, turbojpeg.SAMP.Y420)

    return _update_jpeg_exif(data, 1 if orientation is not None else None, exif.get("thumbnail"))


def jpeg_fix_orientation(data: bytes, perfect: bool = True) -> bytes:
    exif = piexif.load(data)
    try:
        orientation = exif["0th"][piexif.ImageIFD.Orientation]
        transformed = _tj_fix_orientation(data, orientation, perfect)
    except (NoActionNeeded, KeyError, ValueError):
        return data
    return _fix_thumbnail(transformed, exif, orientation=orientation, perfect=perfect)


def crop_half_save(path: Path, target: str) -> None:
    img = path.read_bytes()

    outpath = path.with_suffix(f".cropped{path.suffix}")
    if outpath.exists():
        raise FileExistsError(outpath)

    img = jpeg_fix_orientation(img)
    info = turbojpeg.decompress_header(img)

    if target == "top":
        x = 0
        y = info["height"] // 2
        y -= y % 16
        width = info["width"]
        height = info["height"] - y
    elif target == "bottom":
        x = 0
        y = 0
        width = info["width"]
        height = info["height"] // 2
    elif target == "left":
        x = info["width"] // 2
        x -= x % 16
        y = 0
        width = info["width"] - x
        height = info["height"]
    elif target == "right":
        x = 0
        y = 0
        width = info["width"] // 2
        height = info["height"]
    else:
        raise ValueError(f"Unsupported target: {target}")

    with TranslateTjException():
        img = turbojpeg.transform(img, crop=True, x=x, y=y, w=width, h=height)

    outpath.write_bytes(img)


def rotate_save(path: Path, target: str, format: Optional[str] = None) -> None:
    if format is None:
        try:
            format = suffix2format[path.suffix]
        except KeyError:
            raise ValueError(f"Unsupported file extension: {path.suffix}") from None

    if target in ("cw", "180", "ccw"):
        outpath = path.with_suffix(f".rotated{path.suffix}")
    elif target in ("hflip", "vflip"):
        outpath = path.with_suffix(f".flipped{path.suffix}")
    else:
        raise ValueError(f"Unsupported target: {target}")

    if outpath.exists():
        raise FileExistsError(outpath)

    if format == "JPEG":
        imgb = path.read_bytes()
        imgb = jpeg_fix_orientation(imgb, perfect=True)
        exif = piexif.load(imgb)

        if target == "cw":
            op = turbojpeg.OP.ROT90
        elif target == "180":
            op = turbojpeg.OP.ROT180
        elif target == "ccw":
            op = turbojpeg.OP.ROT270
        elif target == "hflip":
            op = turbojpeg.OP.HFLIP
        elif target == "vflip":
            op = turbojpeg.OP.VFLIP
        else:
            raise ValueError(f"Unsupported target: {target}")

        with TranslateTjException():
            imgb = turbojpeg.transform(imgb, op, perfect=True)

        imgb = _fix_thumbnail(imgb, exif, op=op)

        outpath.write_bytes(imgb)
    elif format == "TIFF":
        with Image.open(path) as img:
            format = img.format
            compression = img.info["compression"]
            exif = img.info.get("exif")
            mode = img.mode
            dpi = img.info["dpi"]
            icc_profile = img.info.get("icc_profile")
            tiffinfo = img.tag_v2

            # these are set correctly by the tiff image writer
            del tiffinfo[tiff.IMAGEWIDTH]
            del tiffinfo[tiff.IMAGELENGTH]
            del tiffinfo[tiff.X_RESOLUTION]
            del tiffinfo[tiff.Y_RESOLUTION]

            try:
                n_frames = getattr(img, "n_frames", 1)
            except TypeError as e:
                raise ValueError("Failed to read `n_frames` from TIFF file") from e

            if format != "TIFF" or compression not in [
                "raw",
                "tiff_lzw",
                "tiff_adobe_deflate",
                "tiff_deflate",
                "packbits",
            ]:
                raise ValueError("Only lossless TIFF formats are supported")

            if n_frames != 1:
                raise ValueError("Only single image tiff files are supported")
            if exif or icc_profile:
                raise ValueError("TIFF files with EXIF or ICC profile are currently not supported")

            if target == "cw":
                op = Image.Transpose.ROTATE_270
                dpi = (dpi[1], dpi[0])
            elif target == "180":
                op = Image.Transpose.ROTATE_180
            elif target == "ccw":
                op = Image.Transpose.ROTATE_90
                dpi = (dpi[1], dpi[0])
            elif target == "hflip":
                op = Image.Transpose.FLIP_LEFT_RIGHT
            elif target == "vflip":
                op = Image.Transpose.FLIP_TOP_BOTTOM
            else:
                raise ValueError(f"Unsupported target: {target}")

            img = img.transpose(op)
            assert mode == img.mode, f"Mode changed from {mode} to {img.mode}"

            kwargs = {"compression": compression, "tiffinfo": tiffinfo, "dpi": dpi}
            kwargs = {k: v for k, v in kwargs.items() if v is not None}
            img.save(outpath, format=format, **kwargs)
    else:
        raise ValueError(f"Unsupported format: {format}")


def rotate_save_meta(path: Path, target: str) -> None:
    img = path.read_bytes()

    if target in ("cw", "180", "ccw"):
        outpath = path.with_suffix(f".rotated{path.suffix}")
    elif target in ("hflip", "vflip"):
        outpath = path.with_suffix(f".flipped{path.suffix}")
    else:
        raise ValueError(f"Unsupported target: {target}")

    if outpath.exists():
        raise FileExistsError(outpath)

    exif = piexif.load(img)

    try:
        orientation = exif["0th"][piexif.ImageIFD.Orientation]
    except KeyError:
        orientation = 1

    if target == "cw":
        d = {
            1: 6,
            8: 1,
            3: 8,
            6: 3,
        }
    elif target == "180":
        d = {
            1: 3,
            8: 6,
            3: 1,
            6: 8,
        }
    elif target == "ccw":
        d = {
            1: 8,
            8: 3,
            3: 6,
            6: 1,
        }
    elif target == "hflip":
        d = {
            1: 2,
            2: 1,
            8: 5,
            5: 8,
            3: 4,
            4: 3,
            6: 7,
            7: 6,
        }
    elif target == "vflip":
        d = {
            1: 4,
            4: 1,
            8: 7,
            7: 8,
            3: 2,
            2: 3,
            6: 5,
            5: 6,
        }
    else:
        raise ValueError(f"Unsupported target: {target}")

    try:
        orientation_new = d[orientation]
    except KeyError:
        raise ValueError(f"Unsupported orientation: {orientation}") from None

    exif["0th"][piexif.ImageIFD.Orientation] = orientation_new

    logging.warning("Converting %s %s to %s", target, orientation, orientation_new)

    exif_bytes = piexif.dump(exif)
    piexif.insert(exif_bytes, img, os.fspath(outpath))
