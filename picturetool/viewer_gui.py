import logging
import os
import sys
import webbrowser
from collections import deque
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from datetime import datetime, timedelta
from enum import Enum
from fractions import Fraction
from functools import lru_cache, partial
from html import escape
from itertools import count
from multiprocessing.connection import Client, Listener
from operator import itemgetter
from pathlib import Path
from queue import Full, Queue
from threading import Lock, Thread
from typing import Any, Callable, Deque, Dict, Generic, List, NamedTuple, Optional, Sequence, Set, Tuple, Type, TypeVar

import humanize
from genutility.time import MeasureTime
from houtu import ReverseGeocode
from natsort import os_sorted
from typing_extensions import Concatenate

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtGui import QAction, QActionGroup
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets
    from PySide2.QtWidgets import QAction, QActionGroup


from .cache import CacheInfo, evictable_lru_cache
from .darktable import Sidecar, SidecarMetadata, find_sidecar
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
from .shared_gui import (
    ImageTransformT,
    ImperfectTransform,
    PixmapViewer,
    QImageWithBuffer,
    QSystemTrayIconWithMenu,
    crop_half_save,
    read_qt_image,
    rotate_save,
    rotate_save_meta,
)
from .sidecar import find_json_sidecar
from .utils import MyFraction, extensions_images, show_in_file_manager

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from backports.strenum import StrEnum

logger = logging.getLogger(__name__)

T = TypeVar("T")
IMAGE_LOADER_NUM_WORKERS = 2
IMAGE_CACHE_SIZE = 10
UNDO_LIST_SIZE = 10
QT_DEFAULT_WINDOW_FLAGS = QtCore.Qt.WindowFlags()


class GpsDms(NamedTuple):
    lat: Sequence[Fraction]
    lon: Sequence[Fraction]


class Action(StrEnum):
    MOVE_FILES = "move-files"
    RENAME_FILES = "rename-files"


def gps_dms_to_dd(dms: Sequence[Fraction]) -> float:
    """Degrees Minutes Seconds to Decimal Degrees"""

    return float(dms[0] + dms[1] / 60 + dms[2] / 3600)


def nice_meta(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return MyFraction(obj).limit(4, 9)
    return obj


def get_sidecars(path: Path) -> List[Path]:
    candidates = [path.with_suffix(ext) for ext in (".acr", ".on1")]
    if path.suffix.upper() in (".JPG", ".HEIC", ".PNG"):
        candidates.append(path.with_suffix(".AAE"))
    candidates.extend(path.with_name(path.name + ext) for ext in (".pp3", ".out.pp3", ".dop"))
    sidecars = [candidate for candidate in candidates if candidate.is_file()]
    for find_companion in (find_sidecar, find_json_sidecar):
        companion = find_companion(path)
        if companion is not None:
            sidecars.append(companion.path)
    return sidecars


def _rename_files(actions: Sequence[Tuple[Path, Path]]) -> None:
    completed = []
    try:
        for source, target in actions:
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"<{target}> already exists")
            source.rename(target)
            completed.append((source, target))
    except OSError:
        for source, target in reversed(completed):
            try:
                if source.exists() or source.is_symlink():
                    raise FileExistsError(f"<{source}> already exists")
                target.rename(source)
            except OSError:
                logger.exception("Could not roll back rename of <%s> to <%s>", target, source)
        raise


class PictureCache(QtCore.QObject):
    pic_loaded = QtCore.Signal(Path, int, QImageWithBuffer)
    pic_load_failed = QtCore.Signal(Path, int, Exception)
    pic_load_skipped = QtCore.Signal(Path, int)
    _load_finished = QtCore.Signal(object, Path, int, object)

    auto_rotate: bool
    process: List[ImageTransformT]

    def _call(
        self,
        path: Path,
        frame: int,
        auto_rotate: bool,
        process: Tuple[ImageTransformT, ...],
        sidecar: Optional[Sidecar],
        original: bool,
        picture_sidecar: Optional[Sidecar],
    ) -> Future:
        future = self.executor.submit(
            read_qt_image,
            path,
            frame,
            auto_rotate,
            process,
            sidecar.path if sidecar else None,
            original,
            picture_sidecar.path if picture_sidecar else None,
        )
        with self.futures_lock:
            self.futures.add(future)
        return future

    @QtCore.Slot(object, Path, int, object)
    def _deliver_load(self, load_id: int, path: Path, frame: int, future: Future) -> None:
        # Check on the GUI thread because a completed load can still be queued when a photo is deleted.
        if self._pending_loads.pop(load_id, None) is None or load_id < self._last_delivered:
            self.pic_load_skipped.emit(path, frame)
            return
        self._last_delivered = load_id

        try:
            image = future.result()
        except CancelledError as e:
            logger.debug("Cache load cancelled <%s> [frame=%d]", path, frame)
            self.pic_load_failed.emit(path, frame, e)
        except Exception as e:
            logger.exception("Cache load error <%s> [frame=%d]", path, frame)
            self.pic_load_failed.emit(path, frame, e)
        else:
            logger.debug("Cache load fulfilled <%s> [frame=%d]", path, frame)
            self.pic_loaded.emit(path, frame, image)

    def __init__(self, size: Optional[int] = None) -> None:
        super().__init__()
        self.executor = ThreadPoolExecutor(max_workers=IMAGE_LOADER_NUM_WORKERS)
        self.get = evictable_lru_cache(maxsize=size)(self._call)

        self.auto_rotate = True
        self.process = []
        self.original = False

        self._load_ids = count()
        self._pending_loads: Dict[int, Path] = {}
        self._last_delivered = -1
        self._load_finished.connect(self._deliver_load)
        self.futures: Set[Future] = set()  # set of non-cached futures
        self.futures_lock = Lock()

    def _get(self, path: Path, frame: int, process: Tuple[ImageTransformT, ...]) -> Future:
        sidecar = find_sidecar(path)
        picture_sidecar = find_json_sidecar(path)
        original = self.original and (sidecar is not None or picture_sidecar is not None)
        return self.get(path, frame, self.auto_rotate, process, sidecar, original, picture_sidecar)

    def set_original(self, original: bool) -> None:
        self.original = original
        self._pending_loads.clear()

    def put(self, path: Path, frame: int = 0) -> None:
        """Put image in cache using threadpool.
        If the image is already in the cache, do nothing.

        If the `put` or `load` methods are called from the same thread,
        it's guaranteed that all calls after the first one load from cache
        (if it wasn't already evicted again).
        """

        process = () if self.original else tuple(self.process)
        logger.debug("Cache put <%s> [frame=%d] [auto_rotate=%s] %r", path, frame, self.auto_rotate, process)
        try:
            future = self._get(path, frame, process)
        except RuntimeError as e:
            logger.info("Failed to put to cache: %s", e)
        else:
            future.add_done_callback(partial(self.on_put_done, path, frame, self.auto_rotate, process))

    def load(self, path: Path, frame: int = 0) -> None:
        """Load image using threadpool.
        If the image is not in the cache yet, put it there.

        If the `put` or `load` methods are called from the same thread,
        it's guaranteed that all calls after the first one load from cache
        (if it wasn't already evicted again).
        """

        process = () if self.original else tuple(self.process)
        logger.debug("Cache load <%s> [frame=%d] [auto_rotate=%s] %r", path, frame, self.auto_rotate, process)
        try:
            future = self._get(path, frame, process)
        except RuntimeError as e:
            logger.info("Failed to load from cache: %s", e)
            self.pic_load_skipped.emit(path, frame)
        else:
            load_id = next(self._load_ids)
            self._pending_loads[load_id] = path
            future.add_done_callback(partial(self.on_load_done, load_id, path, frame))

    def cache_info(self) -> CacheInfo:
        return self.get.cache_info()

    def cache_clear(self) -> None:
        self.get.cache_clear()

    def evict(self, path: Path) -> None:
        removed_path = path
        self.get.cache_evict(lambda path, *_args, **_kwargs: path == removed_path)
        for load_id, pending_path in list(self._pending_loads.items()):
            if pending_path == path:
                del self._pending_loads[load_id]

    def on_put_done(
        self, path: Path, frame: int, auto_rotate: bool, process: Tuple[ImageTransformT, ...], future: Future
    ) -> None:
        try:
            with self.futures_lock:
                self.futures.remove(future)
            cached = False
        except KeyError:
            cached = True

        try:
            future.result()
            logger.debug(
                "Cache put fulfilled (cached=%s) <%s> [frame=%d] [auto_rotate=%s] %r",
                cached,
                path,
                frame,
                auto_rotate,
                process,
            )
        except CancelledError:
            logger.debug(
                "Cache put cancelled (cached=%s) <%s> [frame=%d] [auto_rotate=%s] %r",
                cached,
                path,
                frame,
                auto_rotate,
                process,
            )
        except Exception:
            logger.exception(
                "Cache put error (cached=%s) <%s> [frame=%d] [auto_rotate=%s] %r",
                cached,
                path,
                frame,
                auto_rotate,
                process,
            )

    def on_load_done(self, load_id: int, path: Path, frame: int, future: Future) -> None:
        with self.futures_lock:
            self.futures.discard(future)
        self._load_finished.emit(load_id, path, frame, future)

    def close(self) -> None:
        self._pending_loads.clear()
        # make a thread-safe copy of the set, since `cancel` can modify the set during iteration.
        # don't call `cancel` under the lock,
        # since this might immediately call the callback method which will deadlock
        with self.futures_lock:
            futures = self.futures.copy()
        for future in futures:
            future.cancel()
        self.executor.shutdown(wait=True)  # python39: cancel_futures=True
        assert not self.futures
        logger.info("clearing cache")
        self.cache_clear()


class WindowManager(Generic[T]):
    app_name: str

    def __init__(self, app_name: str, window_cls: Type[T]) -> None:
        self.app_name = app_name
        self.window_cls = window_cls

        self.windows: Set[T] = set()  # keep references to windows around
        self.tray: Optional[QSystemTrayIconWithMenu] = None
        self.create_kwargs: Dict[str, Any] = {}

    def set_create_args(self, **kwargs: Any) -> None:
        self.create_kwargs = kwargs

    def make_tray(self, app: QtCore.QCoreApplication) -> None:
        assert self.tray is None
        app.setQuitOnLastWindowClosed(False)

        icon = QtWidgets.QFileIconProvider().icon(QtWidgets.QFileIconProvider.Computer)
        menu = QtWidgets.QMenu()

        action_open = QAction("Open new window", menu)
        action_open.triggered.connect(self.create)

        action_about = QAction("About", menu)
        action_about.setMenuRole(QAction.AboutRole)
        action_about.triggered.connect(self.about)

        action_quit = QAction("Close app", menu)
        action_quit.setMenuRole(QAction.QuitRole)
        action_quit.triggered.connect(app.quit)

        menu.addAction(action_open)
        menu.addAction(action_about)
        menu.addAction(action_quit)

        self.tray = QSystemTrayIconWithMenu(icon, menu)
        self.tray.setToolTip(self.app_name)
        self.tray.doubleclicked.connect(self.create)

    def _create(self, *, maximized: bool, resolve_city_names: bool, mode: str, config: dict) -> T:
        kwargs = locals()
        kwargs.pop("self")
        logger.debug("Created new window: %s", kwargs)
        window = self.window_cls(self, resolve_city_names, config)
        self.windows.add(window)
        window.set_fit_to_window(mode == "fit")
        if maximized:
            window.showMaximized()
        else:
            window.show()
        window.activateWindow()
        if self.tray is not None:
            self.tray.setVisible(False)
        return window

    @QtCore.Slot()
    def create(self) -> T:
        return self._create(**self.create_kwargs)

    @QtCore.Slot()
    def about(self) -> None:
        pass

    @QtCore.Slot(dict)
    def create_from_args(self, args: dict) -> None:
        kwargs = self.create_kwargs.copy()
        kwargs.update(args)
        paths = kwargs.pop("paths", [])
        _ = kwargs.pop("verbose")  # ignore
        window = self._create(**kwargs)
        window.load_pictures(paths)

    def destroy(self, window: T) -> None:
        logger.debug("Destroying one window. Currently %d window(s).", len(self.windows))
        window.close()
        self.windows.remove(window)
        if not self.windows and self.tray is not None:
            self.tray.setVisible(True)


class BeepThread(Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.q: Queue[Tuple[int, float]] = Queue(maxsize=2)
        self.start()

    def run(self) -> None:
        from winsound import Beep

        while True:
            frequency, duration = self.q.get()
            Beep(frequency, int(duration * 1000))

    def __call__(self, frequency: int, duration: float) -> bool:
        """Play a beep sound. Frequency in Hz and duration in seconds."""

        try:
            self.q.put_nowait((frequency, duration))
            return True
        except Full:
            return False


class SortBy(Enum):
    Name = 0
    ModDate = 1


class PictureWindow(QtWidgets.QMainWindow):
    displayed_path_changed = QtCore.Signal(object)
    rg: ReverseGeocode = None

    last_action: str
    loaded: Optional[dict]  # information about currently loaded picture
    path_idx: int  # index of the picture which is supposed to be loaded

    extensions = extensions_images
    cache_size = IMAGE_CACHE_SIZE
    deleted_subdir = "deleted"
    delete_mode = "move-to-subdir"

    def _show_sidecar_metadata(self, metadata: Optional[SidecarMetadata], warning: Optional[str] = None) -> None:
        parts = []
        tags: Tuple[str, ...] = ()
        if metadata is not None:
            if metadata.rating is not None:
                parts.append("Rejected" if metadata.rating == -1 else f"{metadata.rating}/5 stars")
            if metadata.color_labels:
                parts.append(", ".join(metadata.color_labels))
            tags = metadata.tags
        if tags:
            parts.append("1 tag" if len(tags) == 1 else f"{len(tags)} tags")
        tooltip_lines = [*parts, *tags]
        if warning is not None:
            parts.append("Sidecar warning")
            tooltip_lines.append(warning)
        self.statusbar_sidecar.setText(" · ".join(parts))
        tooltip = "<br>".join(escape(value) for value in tooltip_lines)
        self.statusbar_sidecar.setToolTip(tooltip)

    def _view_clear(self, *, keep_selection: bool = False) -> None:
        if not keep_selection:
            self.path_idx = -1
        self.loaded = None
        self.setWindowTitle(self.wm.app_name)
        self.statusbar_number.setText(None)
        self.statusbar_number_multi.setText(None)
        self.statusbar_filename.setText(None)
        self.statusbar_filename.setToolTip(None)
        self.statusbar_filesize.setText(None)
        self.statusbar_resolution.setText(None)
        self.statusbar_make.setText(None)
        self.statusbar_model.setText(None)
        self.statusbar_info.setText(None)
        self._show_sidecar_metadata(None)
        self.statusbar_c2pa.setText(None)
        self.button_file_saveas.setEnabled(False)
        self.button_view_depthmap.setEnabled(False)
        self.action_google_maps.setEnabled(False)
        self.multi_menu.setEnabled(False)

        self.viewer.clear()
        self.displayed_path_changed.emit(None)

    def _toggle_filter(self, func: ImageTransformT, checked: bool) -> None:
        if checked:
            self.cache.process.append(func)
        else:
            self.cache.process.remove(func)
        self.reload()

    def __init__(
        self,
        wm: WindowManager,
        resolve_city_names: bool,
        config: dict,
        parent: Optional[QtWidgets.QWidget] = None,
        flags: QtCore.Qt.WindowFlags = QT_DEFAULT_WINDOW_FLAGS,
    ) -> None:
        super().__init__(parent, flags)

        self.last_action = "none"
        self.num_busy = 0
        self.sort_by = SortBy.Name

        self.wm = wm
        self.resolve_city_names = resolve_city_names
        self.viewer = PixmapViewer(self)
        self.setCentralWidget(self.viewer)

        self.statusbar_number = QtWidgets.QLabel(self)
        self.statusbar_number_multi = QtWidgets.QLabel(self)
        self.statusbar_filename = QtWidgets.QLabel(self)
        self.statusbar_filesize = QtWidgets.QLabel(self)
        self.statusbar_resolution = QtWidgets.QLabel(self)
        self.statusbar_make = QtWidgets.QLabel(self)
        self.statusbar_model = QtWidgets.QLabel(self)
        self.statusbar_info = QtWidgets.QLabel(self)
        self.statusbar_sidecar = QtWidgets.QLabel(self)
        self.statusbar_sidecar.setTextFormat(QtCore.Qt.PlainText)
        self.statusbar_c2pa = QtWidgets.QLabel(self)
        self.statusbar_scale = QtWidgets.QLabel(self)
        self.statusbar_transforms = QtWidgets.QLabel(self)
        self.statusbar = QtWidgets.QStatusBar(self)
        self.statusbar.setMinimumWidth(1)

        self.statusbar_number.setToolTip("Current image position / total number of images collection (eg. directory)")
        self.statusbar_number_multi.setToolTip("Current frame / total frames of multi-frame image")
        self.statusbar_filesize.setToolTip("Filesize")
        self.statusbar_resolution.setToolTip("Resolution")
        self.statusbar_make.setToolTip("Camera make")
        self.statusbar_model.setToolTip("Camera model")

        self.statusbar.addWidget(self.statusbar_number)
        self.statusbar.addWidget(self.statusbar_number_multi)
        self.statusbar.addWidget(self.statusbar_filename)
        self.statusbar.addWidget(self.statusbar_filesize)
        self.statusbar.addWidget(self.statusbar_resolution)
        self.statusbar.addWidget(self.statusbar_make)
        self.statusbar.addWidget(self.statusbar_model)
        self.statusbar.addWidget(self.statusbar_info)
        self.statusbar.addWidget(self.statusbar_sidecar)
        self.statusbar.addWidget(self.statusbar_c2pa)
        self.statusbar.addWidget(self.statusbar_scale)
        self.statusbar.addWidget(self.statusbar_transforms)
        self.setStatusBar(self.statusbar)

        button_file_open = QAction("&Open", self)
        button_file_open.setStatusTip("Open file(s)")
        button_file_open.setShortcut(QtGui.QKeySequence.Open)
        button_file_open.triggered.connect(self.on_file_open)

        button_file_rename = QAction("Rename", self)
        button_file_rename.setStatusTip("Rename current file")
        button_file_rename.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key_F2))
        button_file_rename.triggered.connect(self.on_file_rename)

        self.button_file_saveas = QAction("Save as", self)
        self.button_file_saveas.setStatusTip("Save copy of the file under a different name")
        self.button_file_saveas.setShortcut(QtGui.QKeySequence.SaveAs)
        self.button_file_saveas.triggered.connect(self.on_file_saveas)

        self.button_view_depthmap = QAction("View depth map", self)
        self.button_view_depthmap.setStatusTip("Open the first depth map of the image")
        self.button_view_depthmap.setShortcut(QtGui.QKeySequence(QtCore.Qt.CTRL | QtCore.Qt.Key_D))
        self.button_view_depthmap.triggered.connect(self.on_view_depthmap)

        button_file_close = QAction("Close window", self)
        button_file_close.setStatusTip("Close window")
        button_file_close.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape))
        button_file_close.triggered.connect(self.close)

        button_file_quit = QAction("Close app", self)
        button_file_quit.setStatusTip("Close app")
        button_file_quit.setMenuRole(QAction.QuitRole)
        button_file_quit.setShortcut(QtGui.QKeySequence(QtCore.Qt.CTRL | QtCore.Qt.Key_Q))
        button_file_quit.triggered.connect(QtCore.QCoreApplication.instance().quit)

        self.button_fit_to_window = QAction("Fit to window", self)
        self.button_fit_to_window.setCheckable(True)
        self.button_fit_to_window.setChecked(True)
        self.button_fit_to_window.setStatusTip("Resize picture to fit to window")
        self.button_fit_to_window.setShortcut(QtGui.QKeySequence(QtCore.Qt.SHIFT | QtCore.Qt.Key_F))
        self.button_fit_to_window.triggered[bool].connect(self.on_fit_to_window)

        button_view_original = QAction("&Original", self)
        button_view_original.setCheckable(True)
        button_view_original.setStatusTip("Show the image without sidecar edits and filters")
        button_view_original.toggled.connect(self.on_view_original)

        button_view_rotate_cw = QAction("Rotate clockwise", self)
        button_view_rotate_cw.setStatusTip("Rotate picture clockwise (view only)")
        button_view_rotate_cw.setShortcut(QtGui.QKeySequence(QtCore.Qt.CTRL | QtCore.Qt.Key_Period))
        button_view_rotate_cw.triggered.connect(self.on_view_rotate_cw)

        button_view_rotate_ccw = QAction("Rotate counter-clockwise", self)
        button_view_rotate_ccw.setStatusTip("Rotate picture counter-clockwise (view only)")
        button_view_rotate_ccw.setShortcut(QtGui.QKeySequence(QtCore.Qt.CTRL | QtCore.Qt.Key_Comma))
        button_view_rotate_ccw.triggered.connect(self.on_view_rotate_ccw)

        button_view_fullscreen = QAction("Fullscreen", self)
        button_view_fullscreen.setCheckable(True)
        button_view_fullscreen.setChecked(False)
        button_view_fullscreen.setStatusTip("Show picture in fullscreen mode")
        button_view_fullscreen.setShortcut(QtGui.QKeySequence.FullScreen)
        button_view_fullscreen.triggered[bool].connect(self.on_view_fullscreen)

        button_crop_bottom = QAction("&Crop bottom half", self)
        button_crop_bottom.setStatusTip("Losslessly crop away the bottom half of the image (create new file)")
        button_crop_bottom.triggered[bool].connect(self.on_crop_bottom)

        button_crop_top = QAction("&Crop top half", self)
        button_crop_top.setStatusTip("Losslessly crop away the top half of the image (create new file)")
        button_crop_top.triggered[bool].connect(self.on_crop_top)

        button_edit_rotate_cw = QAction("&Rotate clockwise", self)
        button_edit_rotate_cw.setStatusTip("Losslessly rotate picture clockwise (create new file)")
        button_edit_rotate_cw.triggered.connect(self.on_edit_rotate_cw)

        button_edit_rotate_180 = QAction("&Rotate 180 degrees", self)
        button_edit_rotate_180.setStatusTip("Losslessly rotate picture 180 degrees (create new file)")
        button_edit_rotate_180.triggered.connect(self.on_edit_rotate_180)

        button_edit_rotate_ccw = QAction("&Rotate counter-clockwise", self)
        button_edit_rotate_ccw.setStatusTip("Losslessly rotate picture counter-clockwise (create new file)")
        button_edit_rotate_ccw.triggered.connect(self.on_edit_rotate_ccw)

        button_edit_rotate_hflip = QAction("&Flip horizontally (left-right)", self)
        button_edit_rotate_hflip.setStatusTip("Losslessly flip picture horizontally (left-right) (create new file)")
        button_edit_rotate_hflip.triggered.connect(self.on_edit_rotate_hflip)

        button_edit_rotate_vflip = QAction("&Flip vertically (top-bottom)", self)
        button_edit_rotate_vflip.setStatusTip("Losslessly flip picture vertically (top-bottom) (create new file)")
        button_edit_rotate_vflip.triggered.connect(self.on_edit_rotate_vflip)

        button_edit_rotate_cw_meta = QAction("&Rotate clockwise (using metadata)", self)
        button_edit_rotate_cw_meta.setStatusTip(
            "Losslessly rotate picture clockwise by modifying metadata (create new file)"
        )
        button_edit_rotate_cw_meta.triggered.connect(self.on_edit_rotate_cw_meta)

        button_edit_rotate_180_meta = QAction("&Rotate 180 degrees (using metadata)", self)
        button_edit_rotate_180_meta.setStatusTip(
            "Losslessly rotate picture 180 degrees by modifying metadata (create new file)"
        )
        button_edit_rotate_180_meta.triggered.connect(self.on_edit_rotate_180_meta)

        button_edit_rotate_ccw_meta = QAction("&Rotate counter-clockwise (using metadata)", self)
        button_edit_rotate_ccw_meta.setStatusTip(
            "Losslessly rotate picture counter-clockwise by modifying metadata (create new file)"
        )
        button_edit_rotate_ccw_meta.triggered.connect(self.on_edit_rotate_ccw_meta)

        button_edit_rotate_hflip_meta = QAction("&Flip horizontally (left-right) (using metadata)", self)
        button_edit_rotate_hflip_meta.setStatusTip(
            "Losslessly flip picture horizontally (left-right) by modifying metadata (create new file)"
        )
        button_edit_rotate_hflip_meta.triggered.connect(self.on_edit_rotate_hflip_meta)

        button_edit_rotate_vflip_meta = QAction("&Flip vertically (top-bottom) (using metadata)", self)
        button_edit_rotate_vflip_meta.setStatusTip(
            "Losslessly flip picture vertically (top-bottom) by modifying metadata (create new file)"
        )
        button_edit_rotate_vflip_meta.triggered.connect(self.on_edit_rotate_vflip_meta)

        self.menu = self.menuBar()
        file_menu = self.menu.addMenu("&File")
        file_menu.menuAction().setStatusTip("Basic app operations")
        file_menu.addAction(button_file_open)
        file_menu.addAction(button_file_rename)
        file_menu.addAction(self.button_file_saveas)
        file_menu.addAction(button_file_close)
        file_menu.addAction(button_file_quit)

        sort_group = QActionGroup(self)

        button_sort_name = QAction("&Name", sort_group)
        button_sort_name.setCheckable(True)
        button_sort_name.setChecked(True)
        button_sort_name.triggered[bool].connect(self.on_sort_name)
        button_sort_mod_date = QAction("&Modification date", sort_group)
        button_sort_mod_date.setCheckable(True)
        button_sort_mod_date.triggered[bool].connect(self.on_sort_mod_date)

        view_menu = self.menu.addMenu("&View")
        view_menu.menuAction().setStatusTip("Actions here only affect the view, they don't modify the image file")
        view_menu.addAction(button_view_original)
        view_menu.addAction(self.button_fit_to_window)
        view_menu.addAction(button_view_rotate_cw)
        view_menu.addAction(button_view_rotate_ccw)
        view_menu.addAction(button_view_fullscreen)
        sort_menu = view_menu.addMenu("&Sort")
        sort_menu.addAction(button_sort_name)
        sort_menu.addAction(button_sort_mod_date)
        view_menu.addAction(self.button_view_depthmap)

        filters_menu = self.menu.addMenu("&Filters")
        filters_menu.menuAction().setStatusTip("Actions here only affect the view, they don't modify the image file")
        auto_rotate = filters_menu.addAction("&Auto-rotate")
        auto_rotate.setCheckable(True)
        auto_rotate.setChecked(True)
        auto_rotate.setStatusTip("Rotate image automatically based on metadata")
        auto_rotate.triggered[bool].connect(self.on_filter_auto_rotate)

        filters = (
            ("&Grayscale", grayscale, "Convert to grayscale", QtCore.Qt.SHIFT | QtCore.Qt.Key_G),
            (
                "&Maximize (normalize) image contrast",
                autocontrast,
                "Stretch visible tones across the available range",
                None,
            ),
            (
                "&Histogram equalization",
                equalize_histogram,
                "Redistribute grayscale tones across the available range.",
                QtCore.Qt.SHIFT | QtCore.Qt.Key_H,
            ),
            ("&Invert colors", invert, "Display a color or grayscale negative", None),
            ("&Despeckle", despeckle, "Remove isolated specks with a median filter", None),
            ("&Local contrast (CLAHE)", local_contrast, "Improve contrast in darker and lighter regions", None),
        )
        binarization_filters = (
            ("&Otsu", otsu_threshold, "Choose a threshold automatically and display only black and white", None),
            ("&Sauvola", sauvola_threshold, "Choose black or white from the nearby pixels", None),
            ("&Li", li_threshold, "Select a single black-and-white threshold by minimum cross entropy", None),
        )
        binarization_menu = QtWidgets.QMenu("&Binarization", filters_menu)
        for menu, entries in ((filters_menu, filters), (binarization_menu, binarization_filters)):
            for label, func, tip, shortcut in entries:
                action = menu.addAction(label)
                action.setCheckable(True)
                action.setStatusTip(tip)
                if shortcut is not None:
                    action.setShortcut(QtGui.QKeySequence(shortcut))
                action.triggered[bool].connect(partial(self._toggle_filter, func))
        filters_menu.addMenu(binarization_menu)

        edit_menu = self.menu.addMenu("&Edit")
        edit_menu.menuAction().setStatusTip("Actions here save an edited version of the file to disk")
        edit_menu.addAction(button_crop_bottom)
        edit_menu.addAction(button_crop_top)
        edit_menu.addSeparator()
        edit_menu.addAction(button_edit_rotate_cw)
        edit_menu.addAction(button_edit_rotate_180)
        edit_menu.addAction(button_edit_rotate_ccw)
        edit_menu.addAction(button_edit_rotate_hflip)
        edit_menu.addAction(button_edit_rotate_vflip)
        edit_menu.addSeparator()
        edit_menu.addAction(button_edit_rotate_cw_meta)
        edit_menu.addAction(button_edit_rotate_180_meta)
        edit_menu.addAction(button_edit_rotate_ccw_meta)
        edit_menu.addAction(button_edit_rotate_hflip_meta)
        edit_menu.addAction(button_edit_rotate_vflip_meta)

        action_undo = QAction("&Undo", self)
        action_undo.setShortcut(QtGui.QKeySequence.Undo)
        action_undo.triggered[bool].connect(self.on_undo)

        actions_menu = self.menu.addMenu("&Actions")
        actions_menu.menuAction().setStatusTip("Global actions")
        actions_menu.addAction(action_undo)

        action_explorer = QAction("&Explorer", self)
        action_explorer.triggered[bool].connect(self.on_explorer)
        action_explorer.setStatusTip("Open Windows Explorer")

        self.action_google_maps = QAction("&Google Maps", self)
        self.action_google_maps.triggered[bool].connect(self.on_google_maps)
        self.action_google_maps.setStatusTip("Open Google Maps at GPS location")

        open_menu = self.menu.addMenu("&Open")
        open_menu.menuAction().setStatusTip("Open with other app or web tools")
        open_menu.addAction(action_explorer)
        open_menu.addAction(self.action_google_maps)

        self.multi_next = QAction("&Next", self)
        self.multi_next.triggered[bool].connect(self.on_multi_next)
        self.multi_next.setShortcut(QtGui.QKeySequence(QtCore.Qt.CTRL | QtCore.Qt.Key_Right))
        self.multi_next.setStatusTip("Next frame")

        self.multi_prev = QAction("&Previous", self)
        self.multi_prev.triggered[bool].connect(self.on_multi_prev)
        self.multi_prev.setShortcut(QtGui.QKeySequence(QtCore.Qt.CTRL | QtCore.Qt.Key_Left))
        self.multi_prev.setStatusTip("Previous frame")

        self.multi_menu = self.menu.addMenu("&Multi-frame")
        self.multi_menu.menuAction().setStatusTip("Navigate files with multiple frames")
        self.multi_menu.addAction(self.multi_next)
        self.multi_menu.addAction(self.multi_prev)

        self.cache = PictureCache(self.cache_size)
        self.cache.pic_loaded.connect(self.on_pic_loaded)
        self.cache.pic_load_failed.connect(self.on_pic_load_failed)
        self.cache.pic_load_skipped.connect(self.on_pic_load_skipped)

        self.viewer.scale_changed.connect(self.on_scale_changed)

        self.paths: List[Path] = []
        self._view_clear()

        if self.resolve_city_names and PictureWindow.rg is None:
            PictureWindow.rg = ReverseGeocode()

        self.user_events: Dict[QtCore.Qt.Key, Tuple[Callable[Concatenate[Path, ...], None], tuple]] = {}
        self.events: Dict[str, Tuple[Callable, tuple]] = {}

        user_funcs_map: Dict[str, Callable[Concatenate[Path, ...], None]] = {
            "move_to_subdir": self.move_to_subdir,
        }
        event_classes: Dict[str, Callable[[], Callable]] = {"beep": BeepThread}

        for k, (funcname, args) in config.get("user_events", {}).items():
            assert isinstance(args, list)
            try:
                key = getattr(QtCore.Qt.Key, k)
            except AttributeError:
                logger.error("Invalid Qt.Key %s", k)
                continue

            try:
                func = user_funcs_map[funcname]
            except KeyError:
                logger.error("Invalid function name %s", funcname)
                continue

            self.user_events[key] = (func, tuple(args))

        event_class_instances: Dict[str, Callable[..., None]] = {}
        for key, (funcname, args) in config.get("events", {}).items():
            assert isinstance(args, list)
            try:
                obj = event_class_instances[funcname]
            except KeyError:
                try:
                    cls = event_classes[funcname]
                except KeyError:
                    logger.error("Invalid function name %s", funcname)
                    continue
                else:
                    obj = event_class_instances[funcname] = cls()
            self.events[key] = (obj, tuple(args))

        self.confirm_move_sidecare = config.get("confirm_move_sidecare", True)
        self.actions: Deque[Tuple[Action, List[Tuple[Path, Path]]]] = deque(maxlen=UNDO_LIST_SIZE)

    def _gps(self) -> GpsDms:
        if self.loaded is None:
            raise ValueError("GPS not available")

        meta = self.loaded["meta"]
        lat = meta.get("gps-lat")
        lon = meta.get("gps-lon")
        if lat and lon:
            if meta.get("gps-lat-ref") == "S":
                lat = tuple(-component for component in lat)
            if meta.get("gps-lon-ref") == "W":
                lon = tuple(-component for component in lon)
            return GpsDms(lat, lon)
        else:
            raise ValueError("GPS not available")

    def busy_add(self) -> None:
        if self.num_busy == 0:
            self.setCursor(QtCore.Qt.BusyCursor)
        self.num_busy += 1

    def busy_sub(self) -> None:
        self.num_busy -= 1
        if self.num_busy == 0:
            self.unsetCursor()

    def _get_pic_paths(self, path: Path) -> List[Path]:
        with MeasureTime() as stopwatch:
            paths = [
                (p, p.stat().st_mtime_ns) for p in path.iterdir() if p.is_file() and p.suffix.lower() in self.extensions
            ]
            time_delta_1 = humanize.precisedelta(timedelta(seconds=stopwatch.get()))
        with MeasureTime() as stopwatch:
            if self.sort_by == SortBy.Name:
                out = os_sorted(paths, key=itemgetter(0))
            elif self.sort_by == SortBy.ModDate:
                out = sorted(paths, key=itemgetter(1))
            else:
                assert False

            time_delta_2 = humanize.precisedelta(timedelta(seconds=stopwatch.get()))
        logger.debug(
            "Found %d pictures in <%s>. Reading took %s, sorting %s", len(paths), path, time_delta_1, time_delta_2
        )
        return list(map(itemgetter(0), out))

    def try_preload(self, idx: int) -> None:
        if idx >= 0 and idx < len(self.paths):
            self.cache.put(self.paths[idx])

    def load_pictures(self, paths: Sequence[Path]) -> None:
        logger.debug("Loading pictures from: %s", ", ".join(f"<{os.fspath(p)}>" for p in paths))
        if len(paths) == 0:
            return
        elif len(paths) == 1:
            p = paths[0]
            if p.is_file():
                self.paths = self._get_pic_paths(p.parent)
                try:
                    self.path_idx = self.paths.index(p)
                except ValueError:
                    # force load unsupported file extension
                    # in this case don't load other files and see what happens
                    self.paths = [p]
                    self.path_idx = 0

            elif p.is_dir():
                self.paths = self._get_pic_paths(p)
                self.path_idx = 0
            else:
                # fixme: this can happen on refresh when the file was deleted in the meantime
                raise ValueError(f"Path <{p}> is neither file nor directory")
        else:
            self.path_idx = 0
            self.paths = []
            for p in paths:
                if p.is_file():
                    self.paths.append(p)
                elif p.is_dir():
                    self.paths.extend(self._get_pic_paths(p))
                else:
                    logger.warning("Path <%s> is neither file nor directory", p)

        if self.paths:
            path = self.paths[self.path_idx]
            self.busy_add()
            self.cache.load(path)
            self.try_preload(self.path_idx + 1)
            self.try_preload(self.path_idx - 1)
        else:
            self._view_clear()

    def reload(self) -> None:
        if self.path_idx >= 0:
            path = self.paths[self.path_idx]
            frame = self.loaded["frame"] if self.loaded and self.loaded["path"] == path else 0
            self.busy_add()
            self.cache.load(path, frame)

    def load_next(self) -> None:
        if self.path_idx < len(self.paths) - 1:
            self.path_idx += 1
            self.busy_add()
            self.cache.load(self.paths[self.path_idx])
            self.try_preload(self.path_idx + 1)
            self.last_action = "next"

    def load_prev(self) -> None:
        if self.path_idx > 0:
            self.path_idx -= 1
            self.busy_add()
            self.cache.load(self.paths[self.path_idx])
            self.try_preload(self.path_idx - 1)
            self.last_action = "prev"

    def load_first(self) -> None:
        if self.path_idx != 0:
            self.path_idx = 0
            self.busy_add()
            self.cache.load(self.paths[self.path_idx])
            self.try_preload(self.path_idx + 1)
            self.last_action = "first"

    def load_last(self) -> None:
        if self.path_idx != len(self.paths) - 1:
            self.path_idx = len(self.paths) - 1
            self.busy_add()
            self.cache.load(self.paths[self.path_idx])
            self.try_preload(self.path_idx - 1)
            self.last_action = "last"

    def set_fit_to_window(self, checked: bool) -> None:
        self.button_fit_to_window.setChecked(checked)
        self.viewer.fit_to_window = checked

    def _load_after_image_gone(self, idx: int) -> None:
        first_idx = 0
        last_idx = len(self.paths) - 1

        if self.last_action in ("none", "next", "last"):
            self.path_idx = min(idx, last_idx)
        elif self.last_action in ("prev", "first"):
            self.path_idx = max(first_idx, idx - 1)
        else:
            assert False, f"Unhandled last action: {self.last_action}"

        if self.paths:
            self.busy_add()
            self.cache.load(self.paths[self.path_idx])
        else:
            self._view_clear()

    def _remove_from_view(self, path: Path) -> None:
        if self.loaded and self.loaded["path"] == path:
            self._view_clear(keep_selection=True)
        if path not in self.paths:
            return

        selected_removed = self.paths[self.path_idx] == path
        self.path_idx -= self.paths[: self.path_idx].count(path)
        self.paths = [candidate for candidate in self.paths if candidate != path]

        if selected_removed:
            self._load_after_image_gone(self.path_idx)
        elif self.loaded and self.loaded["path"] not in self.paths:
            self.statusbar_number.clear()
        else:
            idx = self.paths.index(self.loaded["path"]) if self.loaded else self.path_idx
            self.statusbar_number.setText(f"{idx + 1}/{len(self.paths)}")

    def _exec_file_dialog(self, dialog: QtWidgets.QDialog, path: Path, set_notice: Callable[[str], None]) -> int:
        title = dialog.windowTitle()
        notice = "File not currently displayed"
        hidden_title = f"{title} ({notice.lower()})"

        def update_notice(displayed_path: Optional[Path]) -> None:
            is_displayed = displayed_path == path
            dialog.setWindowTitle(title if is_displayed else hidden_title)
            set_notice("" if is_displayed else notice)

        update_notice(self.loaded["path"] if self.loaded else None)
        self.displayed_path_changed.connect(update_notice)
        try:
            return dialog.exec_()
        finally:
            self.displayed_path_changed.disconnect(update_notice)

    def _confirm_file_action(self, path: Path, title: str, text: str) -> bool:
        buttons = QtWidgets.QMessageBox.StandardButton
        dialog = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, title, text, buttons.Yes | buttons.No, self)
        dialog.setTextFormat(QtCore.Qt.PlainText)
        try:
            self._exec_file_dialog(dialog, path, dialog.setInformativeText)
            return dialog.clickedButton() == dialog.button(buttons.Yes)
        finally:
            dialog.deleteLater()

    def _confirmed_sidecars(self, path: Path, verb: str) -> List[Path]:
        sidecars = get_sidecars(path)
        if not self.confirm_move_sidecare or not sidecars:
            return sidecars

        paths = ", ".join(f"<{os.fspath(sidecar)}>" for sidecar in sidecars)
        if self._confirm_file_action(
            path, f"{verb.capitalize()} sidecar files?", f"Do you want to {verb} sidecar files: {paths}?"
        ):
            return sidecars
        return []

    def move_to_subdir(self, path: Path, subdir: str, mode: str, ask: bool) -> None:
        verb = {
            "move": ("move", "moved", "Move"),
            "delete": ("delete", "deleted", "Delete"),
        }[mode]

        if ask and not self._confirm_file_action(path, f"{verb[2]} file?", f"Do you want to {verb[0]} <{path}>?"):
            return

        target_dir = path.parent / subdir
        target_dir.mkdir(parents=False, exist_ok=True)

        target = target_dir / path.name
        rename_actions = [(path, target)]
        for sidecar in self._confirmed_sidecars(path, verb[0]):
            rename_actions.append((sidecar, target_dir / sidecar.name))

        try:
            _rename_files(rename_actions)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, f"Cannot {verb[0]} files", str(exc))
            if not isinstance(exc, FileNotFoundError) or path.exists():
                return
        else:
            self.actions.append((Action.MOVE_FILES, rename_actions))  # doesn't undo `mkdir`
        self.cache.evict(path)

        self._remove_from_view(path)

    def delete_current(self) -> None:
        if self.loaded is None:
            return
        path: Path = self.loaded["path"]

        if self.delete_mode == "move-to-subdir":
            self.move_to_subdir(path, self.deleted_subdir, mode="delete", ask=True)
        else:
            raise RuntimeError("Not implemented yet")

    def refresh_folder(self) -> None:
        if self.loaded is not None:
            self.load_pictures([self.loaded["path"]])
        elif self.path_idx >= 0:
            self.load_pictures([self.paths[self.path_idx]])

    @classmethod
    @lru_cache(1000)
    def get_location(cls, lat: Sequence[Fraction], lon: Sequence[Fraction]) -> Optional[str]:
        assert cls.rg is not None
        _coords, _distance, city = cls.rg.lat_lon(gps_dms_to_dd(lat), gps_dms_to_dd(lon), "degrees")
        return city.name

    def make_cam_info_string(self, meta: Dict[str, Any]) -> str:
        if self.resolve_city_names:
            try:
                lat, lon = self._gps()
            except ValueError:
                pass
            else:
                with MeasureTime() as stopwatch:
                    meta["city"] = self.get_location(lat, lon)
                    time_delta = humanize.precisedelta(timedelta(seconds=stopwatch.get()))
                logger.debug("Resolving GPS coordinates took %s", time_delta)

        meta["num-depth-maps"] = len(meta["depth_images"])

        vals = {
            "FL (mm)": "focal-length",
            "F": "f-number",
            "E (s)": "exposure-time",
            "ISO": "iso",
            "A": "aperture-value",
            "City": "city",
            "Depth maps": "num-depth-maps",
        }

        return ", ".join(f"{k}: {nice_meta(meta[v])}" for k, v in vals.items() if meta.get(v) is not None)

    def handle_user_event(self, key: QtCore.Qt.Key) -> None:
        if self.loaded is None:
            return

        func, args = self.user_events[key]
        path: Path = self.loaded["path"]

        try:
            func(path, *args)
        except Exception:
            logger.exception("Failed to run user event %s with args %r", func, args)

    # signal handlers

    def on_date_changed(self, prev_date: Optional[datetime], current_date: Optional[datetime]) -> None:
        try:
            func, args = self.events["on_date_changed"]
        except KeyError:
            pass
        else:
            if prev_date and current_date:
                date_changed = current_date.date() != prev_date.date()
            else:
                date_changed = False

            if date_changed:
                func(*args)

    @QtCore.Slot(bool)
    def on_sort_name(self, checked: bool) -> None:
        assert checked
        if self.sort_by != SortBy.Name:
            self.sort_by = SortBy.Name
            self.refresh_folder()

    @QtCore.Slot(bool)
    def on_sort_mod_date(self, checked: bool) -> None:
        assert checked
        if self.sort_by != SortBy.ModDate:
            self.sort_by = SortBy.ModDate
            self.refresh_folder()

    def _show_filename(self, path: Path) -> None:
        self.setWindowTitle(f"{path.name} - {self.wm.app_name}")
        self.statusbar_filename.setText(path.name)
        self.statusbar_filename.setToolTip(os.fspath(path))

    @QtCore.Slot(Path, QImageWithBuffer)
    def on_pic_loaded(self, path: Path, frame: int, image: QImageWithBuffer) -> None:
        try:
            idx = self.paths.index(path)
        except ValueError:
            self.busy_sub()
            return
        if self.loaded:
            prev_date = self.loaded["meta"].get("original")
        else:
            prev_date = None

        self.loaded = {"path": path, "frame": frame, "meta": image.meta}
        current_date = self.loaded["meta"].get("original")

        self.on_date_changed(prev_date, current_date)

        self._show_filename(path)
        self.statusbar_number.setText(f"{idx + 1}/{len(self.paths)}")
        self.statusbar_number_multi.setText(f"{frame + 1}/{self.loaded['meta']['n_frames']}")
        self.statusbar_filesize.setText(str(path.stat().st_size))
        self.statusbar_resolution.setText(f"{image.width}x{image.height}")
        self.statusbar_make.setText(image.meta.get("make"))
        self.statusbar_model.setText(image.meta.get("model"))
        self.statusbar_info.setText(self.make_cam_info_string(image.meta))
        self._show_sidecar_metadata(image.meta.get("sidecar-metadata"), image.meta.get("sidecar-warning"))

        if image.meta["c2pa"] is True:
            self.statusbar_c2pa.setText("C2PA valid")
            self.statusbar_c2pa.setStyleSheet("QLabel { color : green; }")
        elif image.meta["c2pa"] is False:
            self.statusbar_c2pa.setText("C2PA invalid")
            self.statusbar_c2pa.setStyleSheet("QLabel { color : red; }")
        else:
            self.statusbar_c2pa.setText(None)

        if image.meta["depth_images"]:
            self.button_view_depthmap.setEnabled(True)
        else:
            self.button_view_depthmap.setEnabled(False)

        self.button_file_saveas.setEnabled(True)

        try:
            self._gps()
        except ValueError:
            self.action_google_maps.setEnabled(False)
        else:
            self.action_google_maps.setEnabled(True)

        if self.loaded["meta"]["n_frames"] > 1:
            self.multi_menu.setEnabled(True)
        else:
            self.multi_menu.setEnabled(False)

        self.viewer.setPixmap(image.get_pixmap())
        self.displayed_path_changed.emit(path)
        self.busy_sub()

    @QtCore.Slot(Path, Exception)
    def on_pic_load_failed(self, path: Path, frame: int, e: Exception) -> None:
        try:
            idx = self.paths.index(path)
        except ValueError:
            self.busy_sub()
            return
        if isinstance(e, FileNotFoundError):
            self._remove_from_view(path)
        elif isinstance(e, CancelledError):
            pass
        else:
            self._view_clear(keep_selection=True)
            self.statusbar_number.setText(f"{idx + 1}/{len(self.paths)}")
            QtWidgets.QMessageBox.warning(
                self, "Loading picture failed", f"Loading <{path}> [frame={frame}] failed. {type(e).__name__}: {e}"
            )
        self.busy_sub()

    @QtCore.Slot(Path)
    def on_pic_load_skipped(self, path: Path, frame: int) -> None:
        self.busy_sub()

    @QtCore.Slot()
    def on_file_open(self) -> None:
        # fixme: how to open files and/or directories?
        name_filters = " ".join(f"*{ext}" for ext in self.extensions)
        dialog = QtWidgets.QFileDialog(self)
        dialog.setFileMode(QtWidgets.QFileDialog.ExistingFiles)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptOpen)
        dialog.setNameFilters([f"Image files ({name_filters})"])
        dialog.setViewMode(QtWidgets.QFileDialog.Detail)

        if dialog.exec_():
            paths = list(map(Path, dialog.selectedFiles()))
            self.load_pictures(paths)

        self.activateWindow()

    @QtCore.Slot()
    def on_file_rename(self) -> None:
        if self.loaded is None:
            return
        source = self.loaded["path"]
        name = source.name
        label = f'Rename <b style="white-space: pre-wrap">{escape(source.name)}</b>'

        def set_notice(dialog: QtWidgets.QInputDialog, notice: str) -> None:
            status = f"<br><b>{notice}</b>" if notice else ""
            dialog.setLabelText(f"{label}{status}<br><br>New filename")

        while True:
            dialog = QtWidgets.QInputDialog(self)
            dialog.setWindowTitle("Rename file")
            dialog.setTextValue(name)
            try:
                accepted = self._exec_file_dialog(dialog, source, partial(set_notice, dialog))
                name = dialog.textValue()
            finally:
                dialog.deleteLater()
            if accepted:
                target = source.parent / name
                rename_actions = [(source, target)]
                for sidecar in self._confirmed_sidecars(source, "rename"):
                    if sidecar.name.startswith(source.name + "."):
                        suffix = sidecar.name[len(source.name) :]
                        target_sidecar = target.with_name(target.name + suffix)
                    else:
                        target_sidecar = target.with_suffix(sidecar.suffix)
                    rename_actions.append((sidecar, target_sidecar))

                try:
                    _rename_files(rename_actions)
                except OSError as exc:
                    QtWidgets.QMessageBox.warning(self, "Renaming files failed", str(exc))
                else:
                    self.cache.evict(source)
                    self.cache.evict(target)
                    self.actions.append((Action.RENAME_FILES, rename_actions))
                    selected_renamed = self.path_idx >= 0 and self.paths[self.path_idx] == source
                    self.paths = [target if path == source else path for path in self.paths]

                    if self.loaded and self.loaded["path"] == source:
                        self.loaded["path"] = target
                        self._show_filename(target)
                        self.displayed_path_changed.emit(target)
                    if selected_renamed:
                        self.reload()
                    return
            else:
                break

    @QtCore.Slot()
    def on_file_saveas(self) -> None:
        pm = self.viewer.label.pm
        if not self.loaded or pm is None:
            QtWidgets.QMessageBox.warning(self, "Saving failed", "No image currently loaded")
            return

        mimetype_filters = (
            "application/octet-stream",
            "image/jpeg",
            "image/png",
            "image/bmp",
            "image/tiff",
            "image/gif",
            "image/webp",
        )

        dialog = QtWidgets.QFileDialog(self)
        dialog.setFileMode(QtWidgets.QFileDialog.AnyFile)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptSave)
        dialog.setViewMode(QtWidgets.QFileDialog.Detail)
        dialog.setDirectory(os.fspath(self.loaded["path"].parent))
        dialog.setMimeTypeFilters(mimetype_filters)

        if dialog.exec_():
            (save_path,) = dialog.selectedFiles()
            mimetype = dialog.selectedMimeTypeFilter()
            save_path = Path(save_path)
            img = pm.to_pillow()
            try:
                img.save(save_path)
                QtWidgets.QMessageBox.information(
                    self, "Save successful", f"Successfully saved {mimetype} to {save_path}"
                )
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Saving failed", f"Save {mimetype} to {save_path} failed: {e}")

    @QtCore.Slot()
    def on_view_rotate_cw(self) -> None:
        tr = QtGui.QTransform()
        tr.rotate(90)
        self.viewer.label.transform(tr, "rotate")

    @QtCore.Slot(bool)
    def on_view_original(self, checked: bool) -> None:
        self.cache.set_original(checked)
        self.reload()

    @QtCore.Slot()
    def on_view_rotate_ccw(self) -> None:
        tr = QtGui.QTransform()
        tr.rotate(-90)
        self.viewer.label.transform(tr, "rotate")

    @QtCore.Slot(bool)
    def on_view_fullscreen(self, checked: bool) -> None:
        if checked:
            self.showFullScreen()
            self.statusbar.hide()
            # self.menu.hide()  # hiding the menu also disables the shortcut...
        else:
            self.showNormal()
            self.activateWindow()
            self.showMaximized()

            self.statusbar.show()
            # self.menu.show()

    @QtCore.Slot()
    def on_view_depthmap(self) -> None:
        pm = self.viewer.label.pm
        if pm is not None:
            if pm.meta["depth_images"]:
                print(pm.meta["depth_images"][0].info)
                print(pm.meta["depth_images"][0].mode)
                pm.meta["depth_images"][0].to_pillow().show()
            else:
                # alert no depth map
                pass

    @QtCore.Slot(bool)
    def on_filter_auto_rotate(self, checked: bool) -> None:
        self.cache.auto_rotate = checked
        self.reload()

    @QtCore.Slot()
    def on_crop_bottom(self) -> None:
        pm = self.viewer.label.pm
        if self.loaded is not None and pm is not None:
            path = self.loaded["path"]
            format = pm.meta["format"]
            if format != "JPEG":
                QtWidgets.QMessageBox.warning(
                    self, "Cropping picture failed", f"Cropping <{path}> failed. {format} is not supported."
                )
                return

            try:
                crop_half_save(path, "bottom")
            except (ImperfectTransform, FileExistsError) as e:
                QtWidgets.QMessageBox.warning(
                    self, "Cropping picture failed", f"Cropping <{path}> failed. {type(e).__name__}: {e}"
                )

    @QtCore.Slot()
    def on_crop_top(self) -> None:
        pm = self.viewer.label.pm
        if self.loaded is not None and pm is not None:
            path = self.loaded["path"]
            format = pm.meta["format"]
            if format != "JPEG":
                QtWidgets.QMessageBox.warning(
                    self, "Cropping picture failed", f"Cropping <{path}> failed. {format} is not supported."
                )
                return

            try:
                crop_half_save(path, "top")
            except (ImperfectTransform, FileExistsError) as e:
                QtWidgets.QMessageBox.warning(
                    self, "Cropping picture failed", f"Cropping <{path}> failed. {type(e).__name__}: {e}"
                )

    @QtCore.Slot()
    def on_undo(self) -> None:
        if not self.actions:
            QtWidgets.QMessageBox.information(self, "Undo", "Nothing to undo!")
            return

        actionname, renames = self.actions[-1]
        source, target = renames[0]  # The image comes before its sidecars.
        if not self._confirm_file_action(target, f"Undo {actionname}?", f"Do you want to undo {actionname} {renames}?"):
            return

        assert actionname in (Action.MOVE_FILES, Action.RENAME_FILES), actionname
        try:
            _rename_files([(target, source) for source, target in renames])
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Undo failed", str(exc))
            return

        self.actions.pop()
        self.cache.evict(source)
        self.cache.evict(target)
        self.load_pictures([source])

    @QtCore.Slot()
    def on_multi_next(self) -> None:
        if self.loaded is None:
            return
        frame = self.loaded["frame"]
        n_frames = self.loaded["meta"]["n_frames"]
        if frame < n_frames - 1:
            self.busy_add()
            self.cache.load(self.paths[self.path_idx], frame + 1)

    @QtCore.Slot()
    def on_multi_prev(self) -> None:
        if self.loaded is None:
            return
        frame = self.loaded["frame"]
        if frame > 0:
            self.busy_add()
            self.cache.load(self.paths[self.path_idx], frame - 1)

    @QtCore.Slot()
    def on_explorer(self) -> None:
        if self.loaded is None:
            return

        path = os.fspath(self.loaded["path"])
        show_in_file_manager(path)

    @QtCore.Slot()
    def on_google_maps(self) -> None:
        try:
            _lat, _lon = self._gps()
        except ValueError:
            return

        lat = gps_dms_to_dd(_lat)
        lon = gps_dms_to_dd(_lon)
        url = f"https://www.google.com/maps?q={lat},{lon}"
        webbrowser.open(url)

    def _on_edit_rotate(self, target: str) -> None:
        pm = self.viewer.label.pm
        if self.loaded is not None and pm is not None:
            path = self.loaded["path"]
            format = pm.meta["format"]
            try:
                rotate_save(path, target, format)
            except (ImperfectTransform, FileExistsError, ValueError) as e:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Rotating/flipping picture failed",
                    f"Rotating/flipping <{path}> failed. {type(e).__name__}: {e}",
                )

    @QtCore.Slot()
    def on_edit_rotate_cw(self) -> None:
        self._on_edit_rotate("cw")

    @QtCore.Slot()
    def on_edit_rotate_180(self) -> None:
        self._on_edit_rotate("180")

    @QtCore.Slot()
    def on_edit_rotate_ccw(self) -> None:
        self._on_edit_rotate("ccw")

    @QtCore.Slot()
    def on_edit_rotate_hflip(self) -> None:
        self._on_edit_rotate("hflip")

    @QtCore.Slot()
    def on_edit_rotate_vflip(self) -> None:
        self._on_edit_rotate("vflip")

    def _on_edit_rotate_meta(self, target: str) -> None:
        pm = self.viewer.label.pm
        if self.loaded is not None and pm is not None:
            path = self.loaded["path"]
            format = pm.meta["format"]
            if format != "JPEG":
                QtWidgets.QMessageBox.warning(
                    self, "Rotating picture failed", f"Rotating <{path}> failed. {format} is not supported."
                )
                return

            try:
                rotate_save_meta(path, target)
            except FileExistsError as e:
                QtWidgets.QMessageBox.warning(
                    self, "Rotating picture failed", f"Rotating <{path}> failed. {type(e).__name__}: {e}"
                )

    @QtCore.Slot()
    def on_edit_rotate_cw_meta(self) -> None:
        self._on_edit_rotate_meta("cw")

    @QtCore.Slot()
    def on_edit_rotate_180_meta(self) -> None:
        self._on_edit_rotate_meta("180")

    @QtCore.Slot()
    def on_edit_rotate_ccw_meta(self) -> None:
        self._on_edit_rotate_meta("ccw")

    @QtCore.Slot()
    def on_edit_rotate_hflip_meta(self) -> None:
        self._on_edit_rotate_meta("hflip")

    @QtCore.Slot()
    def on_edit_rotate_vflip_meta(self) -> None:
        self._on_edit_rotate_meta("vflip")

    @QtCore.Slot(bool)
    def on_fit_to_window(self, checked: bool) -> None:
        self.viewer.fit_to_window = checked

    @QtCore.Slot(float)
    def on_scale_changed(self, scale: float) -> None:
        self.statusbar_scale.setText(f"{scale:.03f}")
        self.statusbar_transforms.setText("->".join(self.viewer.label.transforms))

    # qt event handlers

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key_Delete and event.modifiers() == QtCore.Qt.NoModifier:
            event.accept()
            self.delete_current()
        elif event.matches(QtGui.QKeySequence.Refresh):
            event.accept()
            self.refresh_folder()
        elif event.key() == QtCore.Qt.Key_Left and event.modifiers() == QtCore.Qt.NoModifier:
            self.load_prev()
            event.accept()
        elif event.key() == QtCore.Qt.Key_Right and event.modifiers() == QtCore.Qt.NoModifier:
            self.load_next()
            event.accept()
        elif event.key() == QtCore.Qt.Key_Home and event.modifiers() == QtCore.Qt.NoModifier:
            self.load_first()
            event.accept()
        elif event.key() == QtCore.Qt.Key_End and event.modifiers() == QtCore.Qt.NoModifier:
            self.load_last()
            event.accept()
        elif event.key() in self.user_events and event.modifiers() == QtCore.Qt.NoModifier:
            self.handle_user_event(event.key())
            event.accept()
        else:
            event.ignore()

    def close(self) -> None:
        logger.debug("Closing window and emptying cache")
        self.cache.close()
        super().close()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.wm.destroy(self)
        event.accept()


class PyServer(QtCore.QThread):
    name: str
    message_received = QtCore.Signal(dict)

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def run(self) -> None:
        with Listener(self.name, "AF_PIPE") as listener:
            logger.info("Pipe server `%s` started", self.name)
            while True:
                with listener.accept() as conn:
                    try:
                        msg = conn.recv()
                        logger.debug("Received message: %s", msg)
                    except EOFError:
                        logger.error("Receiving message failed: EOFError")
                        continue
                    except Exception:
                        logger.exception("Receiving message failed")
                        continue

                    if msg is None:
                        break

                    self.message_received.emit(msg)

    def stop(self) -> None:
        with Client(self.name, "AF_PIPE") as conn:
            conn.send(None)
