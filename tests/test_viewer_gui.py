import errno
import stat
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

from PIL import ImageOps

from picturetool.darktable import Sidecar, SidecarMetadata
from picturetool.shared_gui import QImageWithBuffer, read_qt_image
from picturetool.viewer_gui import (
    Action,
    PictureCache,
    PictureWindow,
    QtCore,
    QtGui,
    QtWidgets,
    _rename_files,
    gps_dms_to_dd,
)


class ViewerGuiTest(TestCase):
    def test_rename_and_undo_keep_sidecars_with_photo(self):
        source = Path("photo.jpg")
        target = Path("renamed.jpeg")
        other = Path("other.jpg")
        unrelated = {Path("photo.dop"), Path("other.on1"), Path("photo.json"), Path("photo.png.json")}
        original_files = {
            source,
            Path("photo.jpg.xmp"),
            Path("photo.jpg.json"),
            Path("photo.AAE"),
            Path("photo.acr"),
            Path("photo.on1"),
            Path("photo.jpg.pp3"),
            Path("photo.jpg.out.pp3"),
            Path("photo.jpg.dop"),
            *unrelated,
        }
        existing = original_files.copy()
        new_files = {
            target,
            Path("renamed.jpeg.xmp"),
            Path("renamed.jpeg.json"),
            Path("renamed.AAE"),
            Path("renamed.acr"),
            Path("renamed.on1"),
            Path("renamed.jpeg.pp3"),
            Path("renamed.jpeg.out.pp3"),
            Path("renamed.jpeg.dop"),
            *unrelated,
        }
        real_stat = Path.stat

        def file_stat(path, **kwargs):
            if path not in original_files and path not in new_files:
                return real_stat(path, **kwargs)
            if path not in existing:
                raise FileNotFoundError(errno.ENOENT, "No such file", path)
            return SimpleNamespace(st_mode=stat.S_IFREG, st_mtime_ns=1, st_size=1)

        def rename(path, new_path):
            existing.remove(path)
            existing.add(new_path)

        def load_pictures(paths):
            self.assertEqual(paths, [source])
            self.assertEqual(existing, original_files)

        window = SimpleNamespace(
            loaded={"path": source},
            confirm_move_sidecare=True,
            paths=[source, other, source],
            path_idx=2,
            actions=[],
            cache=Mock(),
            reload=Mock(),
            _show_filename=Mock(),
            _exec_file_dialog=Mock(return_value=QtWidgets.QDialog.Accepted),
            _confirm_file_action=Mock(return_value=True),
            displayed_path_changed=Mock(),
            load_pictures=Mock(side_effect=load_pictures),
        )
        window._confirmed_sidecars = partial(PictureWindow._confirmed_sidecars, window)
        with patch.object(Path, "stat", new=file_stat), patch.object(Path, "rename", new=rename), patch.object(
            QtWidgets, "QInputDialog"
        ) as dialog, patch.object(QtWidgets.QMessageBox, "warning") as warning:
            dialog.return_value.textValue.return_value = target.name
            PictureWindow.on_file_rename(window)
            self.assertEqual(existing, new_files)
            self.assertIn("photo.jpg.xmp", window._confirm_file_action.call_args.args[-1])
            self.assertEqual(window.loaded["path"], target)
            self.assertEqual(window.paths, [target, other, target])
            self.assertEqual(window.path_idx, 2)
            window._show_filename.assert_called_once_with(target)
            window.reload.assert_called_once()

            PictureWindow.on_undo(window)
            window.load_pictures.assert_called_once()
            self.assertEqual(existing, original_files)
            self.assertFalse(window.actions)
            warning.assert_not_called()

    def test_rename_keeps_navigation_started_before_the_dialog(self):
        source, target, next_image = Path("photo & family.jpg"), Path("renamed.jpg"), Path("next.jpg")

        def finish_dialog(window, picture_loaded, source_listed, _dialog, _path, set_notice):
            set_notice("")
            if picture_loaded:
                window.loaded = {"path": next_image}
            if not source_listed:
                window.paths = [next_image]
                window.path_idx = 0
            return QtWidgets.QDialog.Accepted

        for picture_loaded, source_listed in ((False, True), (True, True), (True, False)):
            with self.subTest(picture_loaded=picture_loaded, source_listed=source_listed):
                window = SimpleNamespace(
                    loaded={"path": source},
                    paths=[source, next_image],
                    path_idx=1,
                    actions=[],
                    cache=Mock(),
                    reload=Mock(),
                    _show_filename=Mock(),
                    _confirmed_sidecars=Mock(return_value=[]),
                    displayed_path_changed=Mock(),
                )
                window._exec_file_dialog = Mock(
                    side_effect=partial(finish_dialog, window, picture_loaded, source_listed)
                )

                with patch.object(QtWidgets, "QInputDialog") as dialog, patch(
                    "picturetool.viewer_gui._rename_files"
                ) as rename:
                    dialog.return_value.textValue.return_value = target.name
                    PictureWindow.on_file_rename(window)

                self.assertIn("photo &amp; family.jpg", dialog.return_value.setLabelText.call_args.args[0])
                rename.assert_called_once_with([(source, target)])
                self.assertEqual(window.actions, [(Action.RENAME_FILES, [(source, target)])])
                self.assertEqual(window.paths, [target, next_image] if source_listed else [next_image])
                self.assertEqual(window.loaded["path"], next_image if picture_loaded else target)
                if picture_loaded:
                    window._show_filename.assert_not_called()
                else:
                    window._show_filename.assert_called_once_with(target)
                window.reload.assert_not_called()

    def test_load_error_clears_current_file_and_keeps_navigation(self):
        displayed, broken, next_image = Path("photo.jpg"), Path("broken.jpg"), Path("next.jpg")
        renamed = Path("renamed.jpg")
        move = Mock()
        key = QtCore.Qt.Key_M
        window = Mock(
            loaded={"path": displayed},
            paths=[displayed, broken, next_image],
            path_idx=1,
            wm=SimpleNamespace(app_name="Picture Tool"),
            user_events={key: (move, ())},
            actions=[],
            _confirmed_sidecars=Mock(return_value=[]),
        )
        window._view_clear = partial(PictureWindow._view_clear, window)
        window._gps = partial(PictureWindow._gps, window)

        def fail_during_rename(*_args):
            PictureWindow.on_pic_load_failed(window, broken, 0, ValueError("Cannot decode"))
            return QtWidgets.QDialog.Accepted

        window._exec_file_dialog.side_effect = fail_during_rename

        with patch.object(QtWidgets.QMessageBox, "warning") as warning, patch.object(
            QtWidgets, "QInputDialog"
        ) as dialog, patch("picturetool.viewer_gui._rename_files") as rename, patch(
            "picturetool.viewer_gui.show_in_file_manager"
        ) as explorer, patch("webbrowser.open") as browser:
            dialog.return_value.textValue.return_value = renamed.name
            PictureWindow.on_file_rename(window)
            warning.assert_called_once()
            self.assertIsNone(window.loaded)
            self.assertEqual(window.paths, [renamed, broken, next_image])
            self.assertEqual(window.actions, [(Action.RENAME_FILES, [(displayed, renamed)])])
            self.assertEqual(window.path_idx, 1)
            window.reload.assert_not_called()
            window.viewer.clear.assert_called_once()
            window.setWindowTitle.assert_called_once_with("Picture Tool")
            window.statusbar_number.setText.assert_called_with("2/3")
            window.button_file_saveas.setEnabled.assert_called_once_with(False)

            dialog.reset_mock()
            PictureWindow.on_file_rename(window)
            PictureWindow.delete_current(window)
            PictureWindow.handle_user_event(window, key)
            PictureWindow.on_explorer(window)
            PictureWindow.on_google_maps(window)
            dialog.assert_not_called()
            rename.assert_called_once_with([(displayed, renamed)])
            window.move_to_subdir.assert_not_called()
            move.assert_not_called()
            explorer.assert_not_called()
            browser.assert_not_called()

        PictureWindow.refresh_folder(window)
        window.load_pictures.assert_called_once_with([broken])
        PictureWindow.load_next(window)
        window.cache.load.assert_called_once_with(next_image)
        self.assertEqual(window.path_idx, 2)

    def test_open_file_dialog_title_tracks_the_displayed_path(self):
        class DisplayedImage(QtCore.QObject):
            changed = QtCore.Signal(object)

        source, other = Path("original/photo.jpg"), Path("other/photo.jpg")
        displayed = DisplayedImage()
        window = SimpleNamespace(loaded={"path": source}, displayed_path_changed=displayed.changed)
        dialog = Mock()
        dialog.windowTitle.return_value = "Rename file"

        def exec_dialog():
            for path in (other, None, source):
                displayed.changed.emit(path)
            return QtWidgets.QDialog.Accepted

        dialog.exec_.side_effect = exec_dialog
        set_notice = Mock()
        self.assertEqual(
            PictureWindow._exec_file_dialog(window, dialog, source, set_notice), QtWidgets.QDialog.Accepted
        )
        displayed.changed.emit(other)
        notice = "File not currently displayed"
        self.assertEqual(set_notice.call_args_list, [call(""), call(notice), call(notice), call("")])
        hidden_title = "Rename file (file not currently displayed)"
        self.assertEqual(
            dialog.setWindowTitle.call_args_list,
            [call("Rename file"), call(hidden_title), call(hidden_title), call("Rename file")],
        )

    def test_rename_rolls_back_when_sidecar_target_exists(self):
        source, target = Path("photo.jpg"), Path("renamed.jpg")
        source_xmp, target_xmp = Path("photo.jpg.xmp"), Path("renamed.jpg.xmp")
        moves = [(source, target), (source_xmp, target_xmp)]

        with patch.object(Path, "exists", new=lambda path: path == target_xmp), patch.object(
            Path, "is_symlink", return_value=False
        ), patch.object(Path, "rename", autospec=True) as rename, self.assertRaises(FileExistsError):
            _rename_files(moves)

        self.assertEqual(rename.call_args_list, [call(source, target), call(target, source)])

    def test_original_skips_pending_edit_and_preserves_processed_cache(self):
        app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
        cache = PictureCache(size=10)
        self.addCleanup(cache.close)
        cache.process.append(ImageOps.grayscale)
        photo, xmp = Path("photo.jpg"), Path("photo.jpg.xmp")
        processed, original, updated, unedited = Future(), Future(), Future(), Future()
        image = QImageWithBuffer(QtGui.QImage(), QtCore.QByteArray(), {})
        events = []
        cache.pic_loaded.connect(lambda *_: events.append("loaded"))
        cache.pic_load_skipped.connect(lambda *_: events.append("skipped"))

        with patch("picturetool.viewer_gui.find_sidecar") as find_sidecar, patch.object(
            cache.executor, "submit", side_effect=[processed, original, updated, unedited]
        ) as submit:
            find_sidecar.return_value = Sidecar(xmp, 1, 500)
            cache.load(photo, 1)
            cache.set_original(True)
            cache.load(photo, 1)
            original.set_result(image)
            processed.set_result(image)
            app.processEvents()
            self.assertEqual(events, ["loaded", "skipped"])

            cache.set_original(False)
            cache.load(photo, 1)
            find_sidecar.return_value = Sidecar(xmp, 2, 500)
            cache.load(photo, 1)
            updated.set_result(image)
            app.processEvents()
            self.assertEqual(events, ["loaded", "skipped", "loaded", "loaded"])

            find_sidecar.return_value = None
            cache.process.clear()
            cache.put(photo, 1)
            unedited.set_result(image)
            self.assertIs(cache._get(photo, 1, ()), unedited)
            cache.set_original(True)
            self.assertIs(cache._get(photo, 1, ()), unedited)

        self.assertEqual(
            submit.call_args_list,
            [
                call(read_qt_image, photo, 1, True, (ImageOps.grayscale,), xmp, False, None),
                call(read_qt_image, photo, 1, True, (), xmp, True, None),
                call(read_qt_image, photo, 1, True, (ImageOps.grayscale,), xmp, False, None),
                call(read_qt_image, photo, 1, True, (), None, False, None),
            ],
        )

    def test_sidecar_metadata_in_status_bar_and_tooltip(self):
        window = SimpleNamespace(statusbar_sidecar=Mock())
        PictureWindow._show_sidecar_metadata(window, SidecarMetadata(4, ("Red",), ("A < B",)))
        window.statusbar_sidecar.setText.assert_called_once_with("4/5 stars · Red · 1 tag")
        window.statusbar_sidecar.setToolTip.assert_called_once_with("4/5 stars<br>Red<br>1 tag<br>A &lt; B")
        PictureWindow._show_sidecar_metadata(window, None, "Cannot apply crop to <scan>")
        window.statusbar_sidecar.setText.assert_called_with("Sidecar warning")
        window.statusbar_sidecar.setToolTip.assert_called_with("Cannot apply crop to &lt;scan&gt;")

    def test_delete_keeps_navigation_started_before_confirmation(self):
        source, other, following = Path("photo.jpg"), Path("other.jpg"), Path("following.jpg")
        moved = [(source, Path("deleted") / source)]

        def confirm(window, paths, path_idx, loaded, path, _title, text):
            self.assertEqual(path, source)
            self.assertIn(source.name, text)
            window.paths = paths
            window.path_idx = path_idx
            window.loaded = loaded
            return True

        cases = (
            ("loading", [source, other, following], 1, {"path": source}, [other, following], 0, None),
            (
                "displayed",
                [source, other, source, following],
                3,
                {"path": following, "frame": 2},
                [other, following],
                1,
                {"path": following, "frame": 2},
            ),
            ("failed", [source, other, following], 1, None, [other, following], 0, None),
            ("list replaced", [other], 0, {"path": other}, [other], 0, {"path": other}),
        )
        for status, paths, path_idx, loaded, remaining, selected, displayed in cases:
            with self.subTest(status=status):
                window = Mock(
                    loaded={"path": source},
                    paths=[source, other, following],
                    path_idx=0,
                    actions=[],
                    delete_mode="move-to-subdir",
                    deleted_subdir="deleted",
                    _confirmed_sidecars=Mock(return_value=[]),
                )
                window.move_to_subdir = partial(PictureWindow.move_to_subdir, window)
                window._remove_from_view = partial(PictureWindow._remove_from_view, window)
                window._view_clear = partial(PictureWindow._view_clear, window)

                window._confirm_file_action.side_effect = partial(confirm, window, paths, path_idx, loaded)
                with patch.object(Path, "mkdir"), patch("picturetool.viewer_gui._rename_files") as rename:
                    PictureWindow.delete_current(window)

                rename.assert_called_once_with(moved)
                self.assertEqual(window.actions, [(Action.MOVE_FILES, moved)])
                self.assertEqual(window.paths, remaining)
                self.assertEqual(window.path_idx, selected)
                self.assertEqual(window.loaded, displayed)
                window._load_after_image_gone.assert_not_called()
                window.cache.load.assert_not_called()
                window.cache.evict.assert_called_once_with(source)
                if status != "list replaced":
                    window.statusbar_number.setText.assert_called_with(f"{selected + 1}/{len(remaining)}")

    def test_delete_evicts_all_photo_frames(self):
        cache = PictureCache(size=10)
        self.addCleanup(cache.close)
        with TemporaryDirectory() as folder, patch(
            "picturetool.viewer_gui.read_qt_image", side_effect=lambda *_: object()
        ):
            source = Path(folder) / "photo.gif"
            source.touch()
            sidecars = [
                source.with_suffix(ext) for ext in (".gif.xmp", ".acr", ".on1", ".gif.pp3", ".gif.out.pp3", ".gif.dop")
            ]
            for sidecar in sidecars:
                sidecar.touch()
            other = source.with_name("other.gif")
            cache.put(source)
            cache.put(source, frame=1)
            cache.put(other)
            previous = cache._get(source, 0, ())
            other_image = cache._get(other, 0, ())

            window = SimpleNamespace(
                loaded={"path": source},
                path_idx=0,
                delete_mode="move-to-subdir",
                deleted_subdir="deleted",
                confirm_move_sidecare=False,
                paths=[source, other],
                actions=[],
                cache=cache,
                _view_clear=Mock(),
                _load_after_image_gone=Mock(),
                _confirm_file_action=Mock(return_value=False),
                busy_sub=Mock(),
                load_pictures=Mock(side_effect=lambda paths: cache.put(paths[0])),
            )
            window._confirmed_sidecars = partial(PictureWindow._confirmed_sidecars, window)
            window.move_to_subdir = partial(PictureWindow.move_to_subdir, window)
            window._remove_from_view = partial(PictureWindow._remove_from_view, window)
            PictureWindow.delete_current(window)
            self.assertTrue(source.exists())
            self.assertEqual(cache.cache_info().currsize, 3)

            window._confirm_file_action.return_value = True
            PictureWindow.delete_current(window)
            self.assertFalse(source.exists())
            for sidecar in sidecars:
                self.assertTrue((source.parent / "deleted" / sidecar.name).exists())
            self.assertEqual(window.paths, [other])
            window._view_clear.assert_called_once_with(keep_selection=True)
            window._load_after_image_gone.assert_called_once_with(0)
            self.assertEqual(cache.cache_info().currsize, 1)
            self.assertIs(cache._get(other, 0, ()), other_image)

            PictureWindow.on_pic_loaded(window, source, 0, previous.result(timeout=5))
            PictureWindow.on_pic_load_failed(window, source, 1, FileNotFoundError())
            self.assertEqual(window.busy_sub.call_count, 2)

            PictureWindow.on_undo(window)
            window.load_pictures.assert_called_once_with([source])
            self.assertTrue(source.exists())
            self.assertTrue(all(sidecar.exists() for sidecar in sidecars))
            self.assertFalse(window.actions)
            self.assertIsNot(cache._get(source, 0, ()), previous)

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
