from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from picturetool.shared_gui import QImageWithBuffer
from picturetool.viewer_gui import PictureCache, PictureWindow, QtCore, QtGui, QtWidgets, gps_dms_to_dd


class ViewerGuiTest(TestCase):
    def test_delete_evicts_all_photo_frames(self):
        cache = PictureCache(size=10)
        self.addCleanup(cache.close)
        with TemporaryDirectory() as folder, patch(
            "picturetool.viewer_gui.read_qt_image", side_effect=lambda *_: object()
        ):
            source = Path(folder) / "photo.gif"
            source.touch()
            other = source.with_name("other.gif")
            cache.put(source)
            cache.put(source, frame=1)
            cache.put(other)
            previous = cache.get(source, 0, True, ())
            other_image = cache.get(other, 0, True, ())

            window = SimpleNamespace(
                loaded={"path": source, "idx": 0},
                delete_mode="move-to-subdir",
                deleted_subdir="deleted",
                confirm_move_sidecare=False,
                paths=[source, other],
                actions=[],
                cache=cache,
                _load_after_image_gone=Mock(),
                busy_sub=Mock(),
            )
            window.move_to_subdir = partial(PictureWindow.move_to_subdir, window)
            buttons = QtWidgets.QMessageBox.StandardButton
            with patch.object(QtWidgets.QMessageBox, "question", return_value=buttons.No):
                PictureWindow.delete_current(window)
            self.assertTrue(source.exists())
            self.assertEqual(cache.cache_info().currsize, 3)

            with patch.object(QtWidgets.QMessageBox, "question", return_value=buttons.Yes):
                PictureWindow.delete_current(window)
            self.assertFalse(source.exists())
            self.assertEqual(window.paths, [other])
            self.assertEqual(cache.cache_info().currsize, 1)
            self.assertIs(cache.get(other, 0, True, ()), other_image)

            PictureWindow.on_pic_loaded(window, source, 0, previous.result(timeout=5))
            PictureWindow.on_pic_load_failed(window, source, 1, FileNotFoundError())
            self.assertEqual(window.busy_sub.call_count, 2)

            (source.parent / "deleted" / source.name).rename(source)
            cache.put(source)
            self.assertIsNot(cache.get(source, 0, True, ()), previous)

    def test_load_started_before_delete_is_skipped_after_undo(self):
        app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
        path = Path("photo.jpg")
        image = QImageWithBuffer(QtGui.QImage(), QtCore.QByteArray(), {})

        for already_finished in (False, True):
            with self.subTest(already_finished=already_finished), ThreadPoolExecutor(max_workers=1) as worker:
                cache = PictureCache()
                self.addCleanup(cache.close)
                stale, restored = Future(), Future()
                events = []
                cache.pic_loaded.connect(lambda *args, events=events: events.append(("loaded", args)))
                cache.pic_load_failed.connect(lambda *args, events=events: events.append(("failed", args)))
                cache.pic_load_skipped.connect(lambda *args, events=events: events.append(("skipped", args)))

                with patch.object(cache.executor, "submit", side_effect=[stale, restored]):
                    cache.load(path)
                    if already_finished:
                        worker.submit(stale.set_exception, FileNotFoundError()).result(timeout=5)
                    cache.evict(path)
                    cache.load(path)
                    restored.set_result(image)
                    if not already_finished:
                        worker.submit(stale.set_exception, FileNotFoundError()).result(timeout=5)

                    app.processEvents()
                    self.assertEqual(events, [("loaded", (path, 0, image)), ("skipped", (path, 0))])

    def test_gps_hemispheres(self):
        for lat_ref, lon_ref, lat_sign, lon_sign in [("N", "E", 1, 1), ("S", "W", -1, -1)]:
            with self.subTest(lat_ref=lat_ref, lon_ref=lon_ref):
                meta = {
                    "gps-lat": (Fraction(0), Fraction(30), Fraction(0)),
                    "gps-lat-ref": lat_ref,
                    "gps-lon": (Fraction(151), Fraction(12), Fraction(0)),
                    "gps-lon-ref": lon_ref,
                }
                window = SimpleNamespace(loaded={"meta": meta})
                lat, lon = PictureWindow._gps(window)
                self.assertAlmostEqual(gps_dms_to_dd(lat), lat_sign * 0.5)
                self.assertAlmostEqual(gps_dms_to_dd(lon), lon_sign * 151.2)
