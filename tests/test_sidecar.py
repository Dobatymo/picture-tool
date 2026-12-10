import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw
from skimage.exposure import equalize_adapthist, equalize_hist
from skimage.filters import threshold_otsu

from picturetool.darktable import sidecar_xml
from picturetool.filters import autocontrast, equalize_histogram, grayscale, invert, otsu_threshold, sauvola_threshold
from picturetool.shared_gui import read_qt_image
from picturetool.sidecar import FILTERS, read_json_sidecar
from picturetool.viewer_gui import PictureCache, PictureWindow, get_sidecars

WARP = {
    "name": "warp",
    "top_left": [145, 10],
    "top_right": [145, 80],
    "bottom_right": [15, 80],
    "bottom_left": [15, 10],
}


class SidecarTest(TestCase):
    def test_reordered_corners_warp_and_rotate_without_collapsing(self):
        with TemporaryDirectory() as folder:
            photo = Path(folder) / "photo.png"
            with Image.new("RGB", (160, 90), "white") as source:
                draw = ImageDraw.Draw(source)
                draw.rectangle((127, 12, 143, 27), fill="red")
                draw.rectangle((16, 62, 32, 78), fill="blue")
                source.save(photo)
            xmp = photo.with_name(photo.name + ".xmp")
            xmp.write_text(sidecar_xml([(15, 10), (145, 10), (145, 80), (15, 80)], 160, 90), encoding="utf-8")
            sidecar = photo.with_name(photo.name + ".json")
            sidecar.write_text(json.dumps({"name": "picture-tool-sidecar", "ops": [WARP]}), encoding="utf-8")

            cache = PictureCache(size=3)
            self.addCleanup(cache.close)
            cache.put(photo)
            warped = cache._get(photo, 0, ()).result(timeout=5)
            self.assertEqual((warped.width, warped.height), (70, 130))
            self.assertEqual(warped.meta["transforms"][0], "picture-tool-warp")
            self.assertEqual(warped.image.pixelColor(8, 8).getRgb()[:3], (255, 0, 0))
            self.assertEqual(warped.image.pixelColor(61, 121).getRgb()[:3], (0, 0, 255))
            self.assertCountEqual(get_sidecars(photo), [xmp, sidecar])

            cache.set_original(True)
            cache.put(photo)
            original = cache._get(photo, 0, ()).result(timeout=5)
            self.assertEqual((original.width, original.height), (160, 90))
            self.assertNotIn("picture-tool-warp", original.meta["transforms"])

            sidecar.write_text('{"name":"picture-tool-sidecar","ops":[{}]}', encoding="utf-8")
            cache.set_original(False)
            with self.assertLogs("picturetool.sidecar", level="WARNING"):
                cache.put(photo)
                from_xmp = cache._get(photo, 0, ()).result(timeout=5)
            self.assertEqual(from_xmp.meta["transforms"][0], "darktable-perspective")

            sidecar.write_text('{"name":"unrelated-photo-metadata","ops":[]}', encoding="utf-8")
            photo.with_suffix(".json").write_text('{"name":"picture-tool-sidecar","ops":[]}', encoding="utf-8")
            self.assertCountEqual(get_sidecars(photo), [xmp, sidecar])
            self.assertNotIn("picture-tool-warp", read_qt_image(photo, picture_sidecar=sidecar).meta["transforms"])

    def test_warp_preserves_uint16_samples(self):
        corners = {"top_left": [0, 0], "top_right": [4, 0], "bottom_right": [4, 4], "bottom_left": [0, 4]}
        with TemporaryDirectory() as folder:
            sidecar = Path(folder) / "scan.tif.json"
            sidecar.write_text(
                json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": "warp", **corners}]}), encoding="utf-8"
            )
            ((_, warp),) = read_json_sidecar(sidecar)
            for dtype in ("<u2", ">u2"):
                samples = np.tile(np.array([2000, 6000, 20000, 40000], dtype=dtype), (4, 1))
                with self.subTest(dtype=dtype), Image.fromarray(samples) as image, warp(image) as warped:
                    self.assertEqual(warped.mode, image.mode)
                    np.testing.assert_array_equal(np.asarray(warped), samples)

    def test_grayscale_and_autocontrast_preserve_high_bit_depth(self):
        samples = np.array([[2000, 2100, 2200, 2400]], dtype=np.uint16)
        np.testing.assert_array_equal(np.asarray(grayscale(Image.fromarray(samples))), samples)
        with TemporaryDirectory() as folder, Image.fromarray(samples) as image:
            photo = Path(folder) / "scan.tif"
            image.save(photo)
            with autocontrast(image) as stretched:
                self.assertEqual(stretched.mode, image.mode)
                np.testing.assert_array_equal(np.asarray(stretched), [[0, 16384, 32768, 65535]])

            names = ("grayscale", "autocontrast", "invert")
            sidecar = photo.with_name(photo.name + ".json")
            sidecar.write_text(
                json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": name} for name in names]}),
                encoding="utf-8",
            )
            window = SimpleNamespace(cache=SimpleNamespace(process=[]), reload=Mock())
            for func in (grayscale, autocontrast, invert):
                PictureWindow._toggle_filter(window, func, True)
            preview = read_qt_image(photo, process=window.cache.process)
            forced = read_qt_image(photo, picture_sidecar=sidecar, process=window.cache.process)
            self.assertEqual(tuple(forced.meta["transforms"][:3]), names)
            self.assertEqual(forced.meta["transforms"], preview.meta["transforms"])
            self.assertEqual(forced.image, preview.image)
            self.assertEqual([forced.image.pixelColor(x, 0).red() for x in range(4)], [255, 191, 127, 0])

    def test_filters_are_forced_in_order_with_darktable_geometry(self):
        with TemporaryDirectory() as folder:
            photo = Path(folder) / "photo.png"
            with Image.new("RGB", (16, 16), (80, 90, 100)) as source:
                ImageDraw.Draw(source).rectangle((0, 8, 15, 15), fill=(160, 170, 180))
                source.save(photo)

            xmp = photo.with_name(photo.name + ".xmp")
            xmp.write_text(sidecar_xml([(0, 0), (16, 0), (16, 16), (0, 16)], 16, 16), encoding="utf-8")
            sidecar = photo.with_name(photo.name + ".json")
            sidecar.write_text(
                json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": "grayscale"}, {"name": "autocontrast"}]}),
                encoding="utf-8",
            )
            processed = read_qt_image(photo, darktable_sidecar=xmp, picture_sidecar=sidecar)
            duplicate_toggles = read_qt_image(
                photo,
                darktable_sidecar=xmp,
                picture_sidecar=sidecar,
                process=(grayscale, autocontrast),
            )
            self.assertEqual(processed.meta["transforms"][:3], ["darktable-perspective", "grayscale", "autocontrast"])
            self.assertEqual(duplicate_toggles.meta["transforms"], processed.meta["transforms"])
            self.assertEqual(processed.image.pixelColor(4, 4).getRgb()[:3], (0, 0, 0))
            self.assertEqual(processed.image.pixelColor(4, 12).getRgb()[:3], (255, 255, 255))
            original = read_qt_image(photo, darktable_sidecar=xmp, picture_sidecar=sidecar, original=True)
            self.assertEqual(original.image.pixelColor(4, 4).getRgb()[:3], (80, 90, 100))

    def test_failed_sidecar_edit_does_not_disable_an_unapplied_viewer_filter(self):
        with TemporaryDirectory() as folder, Image.new("L", (8, 8), 50) as image:
            photo = Path(folder) / "scan.png"
            image.save(photo)
            sidecar = photo.with_name(photo.name + ".json")
            xmp = photo.with_name(photo.name + ".xmp")
            xmp.write_text(sidecar_xml([(0, 0), (8, 0), (8, 8), (0, 8)], 8, 8), encoding="utf-8")
            crop = {"name": "crop", "left": 0, "top": 0, "right": 9, "bottom": 8}
            negative = {"name": "invert"}
            for ops in ([crop, negative], [negative, crop]):
                sidecar.write_text(json.dumps({"name": "picture-tool-sidecar", "ops": ops}), encoding="utf-8")
                with self.subTest(ops=ops), self.assertLogs("picturetool.shared_gui", level="WARNING"):
                    result = read_qt_image(photo, darktable_sidecar=xmp, picture_sidecar=sidecar, process=(invert,))
                self.assertEqual(
                    result.meta["sidecar-warning"], "Could not apply crop. Crop rectangle must lie within the image"
                )
                self.assertEqual(result.meta["transforms"], ["invert"])
                self.assertEqual(result.image.pixelColor(0, 0).red(), 205)

    def test_autocontrast_preserves_alpha_and_continues_sidecar_processing(self):
        with TemporaryDirectory() as folder, Image.new("RGBA", (4, 1)) as image:
            photo = Path(folder) / "scan.png"
            image.putdata([(0, 0, 0, 0), (32, 64, 96, 127), (96, 160, 224, 220), (255, 255, 255, 0)])
            image.save(photo)
            sidecar = photo.with_name(photo.name + ".json")
            names = ("autocontrast", "invert")
            sidecar.write_text(
                json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": name} for name in names]}),
                encoding="utf-8",
            )
            forced = read_qt_image(photo, picture_sidecar=sidecar)
            preview = read_qt_image(photo, process=(autocontrast, invert))
            self.assertEqual(tuple(forced.meta["transforms"][:2]), names)
            self.assertEqual(forced.image, preview.image)
            self.assertEqual(forced.image.pixelColor(0, 0).alpha(), 0)
            self.assertEqual(forced.image.pixelColor(1, 0).getRgb(), (255, 255, 255, 127))
            self.assertEqual(forced.image.pixelColor(2, 0).getRgb(), (0, 0, 0, 220))
            self.assertEqual(forced.image.pixelColor(3, 0).alpha(), 0)

    def test_autocontrast_continues_sidecar_on_indexed_and_bilevel_pngs(self):
        with TemporaryDirectory() as folder:
            photo = Path(folder) / "scan.png"
            sidecar = photo.with_name(photo.name + ".json")
            sidecar.write_text(
                json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": "autocontrast"}, {"name": "invert"}]}),
                encoding="utf-8",
            )
            for mode in ("P", "1"):
                with self.subTest(mode=mode), Image.new(mode, (2, 1)) as image:
                    if mode == "P":
                        image.putpalette([32, 64, 96, 96, 160, 224])
                        image.putpixel((1, 0), 1)
                    else:
                        image.putpixel((1, 0), 255)
                    image.save(photo)
                    forced = read_qt_image(photo, picture_sidecar=sidecar)
                    viewer = read_qt_image(photo, process=(autocontrast, invert))
                    self.assertEqual(forced.image, viewer.image)
                    self.assertEqual(forced.meta["transforms"][:2], ["autocontrast", "invert"])
                    self.assertEqual(forced.image.pixelColor(0, 0).getRgb(), (255, 255, 255, 255))
                    self.assertEqual(forced.image.pixelColor(1, 0).getRgb(), (0, 0, 0, 255))

    def test_filter_only_sidecar_keeps_tiff_orientation_with_auto_rotate_off(self):
        with TemporaryDirectory() as folder, Image.new("L", (8, 6), 50) as image:
            photo = Path(folder) / "scan.tif"
            image.putpixel((0, 0), 200)
            exif = image.getexif()
            exif[274] = 6
            image.save(photo, exif=exif)
            sidecar = photo.with_name(photo.name + ".json")
            sidecar.write_text(
                json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": "invert"}]}), encoding="utf-8"
            )
            forced = read_qt_image(photo, picture_sidecar=sidecar, auto_rotate=False)
            viewer = read_qt_image(photo, process=(invert,), auto_rotate=False)
            original = read_qt_image(photo, picture_sidecar=sidecar, auto_rotate=False, original=True)
            self.assertEqual((forced.width, forced.height), (original.width, original.height))
            self.assertEqual((forced.width, forced.height), (6, 8))
            self.assertEqual(forced.image, viewer.image)
            self.assertEqual(forced.image.pixelColor(5, 0).red(), 55)

    def test_parameterless_filters_in_viewer_and_sidecar(self):
        with TemporaryDirectory() as folder:
            photo = Path(folder) / "photo.png"
            sidecar = photo.with_name(photo.name + ".json")
            with Image.new("RGB", (12, 4), (30, 60, 90)) as image:
                draw = ImageDraw.Draw(image)
                draw.rectangle((4, 0, 7, 3), fill=(125, 125, 125))
                draw.rectangle((8, 0, 11, 3), fill=(225, 225, 225))
                image.save(photo)

            cases = (
                ("invert", invert, (225, 195, 165), (30, 30, 30)),
                ("equalize_histogram", equalize_histogram, (85, 85, 85), (255, 255, 255)),
                ("otsu_threshold", otsu_threshold, (0, 0, 0), (255, 255, 255)),
            )
            for name, func, dark, light in cases:
                with self.subTest(name=name):
                    window = SimpleNamespace(cache=SimpleNamespace(process=[]), reload=Mock())
                    PictureWindow._toggle_filter(window, func, True)
                    self.assertEqual(window.cache.process, [func])
                    sidecar.write_text(
                        json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": name}]}), encoding="utf-8"
                    )
                    viewer = read_qt_image(photo, process=window.cache.process)
                    forced = read_qt_image(photo, picture_sidecar=sidecar, process=window.cache.process)
                    self.assertEqual(forced.image, viewer.image)
                    self.assertEqual(forced.meta["transforms"].count(name), 1)
                    self.assertEqual(forced.image.pixelColor(0, 0).getRgb()[:3], dark)
                    self.assertEqual(forced.image.pixelColor(11, 0).getRgb()[:3], light)
                    PictureWindow._toggle_filter(window, func, False)
                    self.assertEqual(window.cache.process, [])

    def test_equalize_histogram_caps_bins_for_wide_range_and_float_inputs(self):
        cases = (
            np.array([[0, 32768, 65535]], dtype=np.uint16),
            np.array([[-2_000_000_000, 0, 2_000_000_000]], dtype=np.int32),
            np.array([[0.0, 0.5, 1.0]], dtype=np.float32),
            np.arange(65537, dtype=np.int32).reshape(1, -1) * 100,
        )
        for samples in cases:
            with self.subTest(dtype=samples.dtype, size=samples.size):
                spy = patch("skimage.exposure.equalize_hist", wraps=equalize_hist)
                with spy as library, Image.fromarray(samples) as image, equalize_histogram(image) as result:
                    self.assertEqual(result.size, image.size)
                    self.assertEqual(result.getpixel((result.width - 1, 0)), 255)
                library.assert_called_once()
                expected_dtype = np.uint16 if samples.dtype == np.uint16 else np.float64
                self.assertEqual(library.call_args.args[0].dtype, expected_dtype)
                self.assertEqual(library.call_args.kwargs["nbins"], 65536)

    def test_otsu_uses_16_bit_histogram_budget(self):
        cases = (
            (np.array([[1000, 1002, 1005]], dtype=np.int32), 6),
            (np.array([[-2_000_000_000, 0, 2_000_000_000]], dtype=np.int32), 65536),
            (np.array([[0.0, 0.5, 1.0]], dtype=np.float32), 65536),
        )
        for samples, expected_bins in cases:
            with self.subTest(dtype=samples.dtype, expected_bins=expected_bins):
                spy = patch("skimage.filters.threshold_otsu", wraps=threshold_otsu)
                with spy as library, Image.fromarray(samples) as image, otsu_threshold(image) as result:
                    self.assertEqual(result.getextrema(), (0, 255))
                library.assert_called_once()
                counts, centers = library.call_args.kwargs["hist"]
                self.assertEqual(len(counts), expected_bins)
                self.assertEqual(len(centers), expected_bins)
                self.assertEqual(counts.sum(), samples.size)

    def test_invert_preserves_alpha_and_otsu_uses_high_bit_depth_samples(self):
        rgba = Image.new("RGBA", (1, 1), (10, 20, 30, 40))
        self.assertEqual(invert(rgba).getpixel((0, 0)), (245, 235, 225, 40))
        gray = Image.new("I;16", (2, 1))
        gray.putpixel((0, 0), 30000)
        gray.putpixel((1, 0), 50000)
        result = otsu_threshold(gray)
        self.assertEqual((result.getpixel((0, 0)), result.getpixel((1, 0))), (0, 255))

    def test_invert_keeps_high_bit_depth(self):
        cases = (
            (np.array([[0, 32768, 65535]], dtype=np.uint16), [[65535, 32767, 0]]),
            (np.array([[-2147483648, -1, 0, 2147483647]], dtype=np.int32), [[2147483647, 0, -1, -2147483648]]),
            (np.array([[-4.0, 0.0, 16.0]], dtype=np.float32), [[16.0, 12.0, -4.0]]),
        )
        for samples, expected in cases:
            with self.subTest(dtype=samples.dtype), Image.fromarray(samples) as image, invert(image) as result:
                self.assertEqual(result.mode, image.mode)
                self.assertEqual(np.asarray(result).dtype, samples.dtype)
                np.testing.assert_array_equal(np.asarray(result), expected)

    def test_inverted_high_bit_depth_is_visible_in_viewer(self):
        cases = (
            (np.array([[0, 32768, 65535]], dtype=np.uint16), [255, 127, 0]),
            (np.array([[100000, 125000, 150000]], dtype=np.int32), [255, 128, 0]),
            (np.array([[0.125, 0.5, 0.875]], dtype=np.float32), [255, 128, 0]),
        )
        with TemporaryDirectory() as folder, patch("picturetool.shared_gui.has_c2pa", False):
            photo = Path(folder) / "photo.tif"
            sidecar = photo.with_name(photo.name + ".json")
            sidecar.write_text(
                json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": "invert"}]}), encoding="utf-8"
            )
            for samples, expected in cases:
                with self.subTest(dtype=samples.dtype):
                    with Image.fromarray(samples) as image:
                        image.save(photo)
                    viewer = read_qt_image(photo, process=(invert,))
                    forced = read_qt_image(photo, picture_sidecar=sidecar)
                    self.assertEqual(forced.image, viewer.image)
                    self.assertEqual([forced.image.pixelColor(x, 0).red() for x in range(3)], expected)

    def test_scan_filters_without_arguments(self):
        with TemporaryDirectory() as folder:
            photo = Path(folder) / "photo.png"
            sidecar = photo.with_name(photo.name + ".json")
            with Image.new("RGBA", (96, 96), (220, 210, 193, 128)) as image:
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, 47, 95), fill=(180, 170, 153, 128))
                draw.rectangle((12, 24, 34, 28), fill=(20, 20, 20, 128))
                draw.rectangle((66, 24, 88, 28), fill=(20, 20, 20, 128))
                draw.point((90, 80), fill=(40, 40, 40, 128))
                image.save(photo)

            for name in ("despeckle", "local_contrast", "sauvola_threshold", "li_threshold"):
                with self.subTest(name=name):
                    sidecar.write_text(
                        json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": name}]}), encoding="utf-8"
                    )
                    native = read_qt_image(photo, process=(FILTERS[name],))
                    from_sidecar = read_qt_image(photo, picture_sidecar=sidecar)
                    self.assertEqual(from_sidecar.image, native.image)
                    self.assertEqual(from_sidecar.meta["transforms"][0], name)
                    if name.endswith("_threshold"):
                        self.assertEqual(from_sidecar.image.pixelColor(20, 26).red(), 0)
                        self.assertEqual(from_sidecar.image.pixelColor(80, 75).red(), 255)
                    elif name == "despeckle":
                        self.assertEqual(from_sidecar.image.pixelColor(90, 80).getRgb(), (220, 210, 193, 128))
                    else:
                        self.assertNotEqual(from_sidecar.image.pixelColor(80, 75).red(), 220)
                        self.assertEqual(from_sidecar.image.pixelColor(80, 75).alpha(), 128)

    def test_clahe_preserves_high_bit_depth_before_equalization(self):
        cases = (
            (np.array([[1000, 2000, 2001, 60000]], dtype=np.uint16), np.uint16),
            (np.array([[-2_000_000_000, 0, 100_000, 2_000_000_000]], dtype=np.int32), np.float64),
            (np.array([[0.0, 0.5, 0.50001, 1.0]], dtype=np.float32), np.float64),
        )
        for samples, dtype in cases:
            with self.subTest(dtype=samples.dtype):
                spy = patch("skimage.exposure.equalize_adapthist", wraps=equalize_adapthist)
                with spy as engine, Image.fromarray(samples) as image, FILTERS["local_contrast"](image) as result:
                    self.assertEqual(result.size, image.size)
                    self.assertEqual(result.mode, "L")
                engine.assert_called_once()
                values = engine.call_args.args[0]
                self.assertEqual(values.dtype, dtype)
                self.assertTrue(np.all(np.diff(values) > 0))
                self.assertEqual(engine.call_args.kwargs, {"kernel_size": (8, 8), "clip_limit": 0.01, "nbins": 256})

    def test_sauvola_preserves_contrast_for_signed_and_float_offsets(self):
        samples = np.full((64, 64), 400, dtype=np.int32)
        samples[12:50, 30:34] = 0
        with Image.fromarray(samples) as image:
            expected = np.asarray(sauvola_threshold(image))
        self.assertEqual(expected[32, 31], 0)
        self.assertEqual(expected[32, 20], 255)
        for shifted in (samples + 100_000, samples - 100_000, samples.astype(np.float32) + 100_000):
            with self.subTest(dtype=shifted.dtype), Image.fromarray(shifted) as image:
                np.testing.assert_array_equal(np.asarray(sauvola_threshold(image)), expected)

    def test_local_filters_handle_small_and_high_bit_depth_images(self):
        line = Image.new("I;16", (3, 1))
        line.putpixel((0, 0), 50000)
        line.putpixel((1, 0), 30000)
        line.putpixel((2, 0), 50000)
        self.assertEqual(FILTERS["despeckle"](line).getpixel((1, 0)), 50000)
        for name in ("local_contrast", "sauvola_threshold", "li_threshold"):
            with self.subTest(name=name):
                self.assertEqual(FILTERS[name](line).size, line.size)

    def test_rotation_crop_and_flips_use_the_current_image(self):
        with TemporaryDirectory() as folder:
            photo = Path(folder) / "photo.png"
            sidecar = photo.with_name(photo.name + ".json")
            xmp = photo.with_name(photo.name + ".xmp")
            with Image.new("RGB", (16, 12), "red") as image:
                draw = ImageDraw.Draw(image)
                draw.rectangle((8, 0, 15, 5), fill="blue")
                draw.rectangle((0, 6, 7, 11), fill="lime")
                draw.rectangle((8, 6, 15, 11), fill="white")
                image.save(photo)

            xmp.write_text(sidecar_xml([(0, 0), (16, 0), (16, 12), (0, 12)], 16, 12), encoding="utf-8")
            ops = [
                {"name": "rotate_right"},
                {"name": "crop", "left": 1, "top": 2, "right": 11, "bottom": 14},
                {"name": "flip_horizontal"},
                {"name": "flip_vertical"},
            ]
            sidecar.write_text(json.dumps({"name": "picture-tool-sidecar", "ops": ops}), encoding="utf-8")
            processed = read_qt_image(photo, darktable_sidecar=xmp, picture_sidecar=sidecar)
            self.assertEqual((processed.width, processed.height), (10, 12))
            self.assertEqual(processed.meta["transforms"][:4], [op["name"] for op in ops])
            self.assertEqual(processed.image.pixelColor(0, 0).getRgb()[:3], (0, 0, 255))
            self.assertEqual(processed.image.pixelColor(9, 0).getRgb()[:3], (255, 255, 255))
            self.assertEqual(processed.image.pixelColor(0, 11).getRgb()[:3], (255, 0, 0))
            self.assertEqual(processed.image.pixelColor(9, 11).getRgb()[:3], (0, 255, 0))

            original = read_qt_image(photo, darktable_sidecar=xmp, picture_sidecar=sidecar, original=True)
            self.assertEqual((original.width, original.height), (16, 12))
            for name, expected in (("rotate_left", (12, 16)), ("rotate_180", (16, 12))):
                with self.subTest(name=name):
                    sidecar.write_text(
                        json.dumps({"name": "picture-tool-sidecar", "ops": [{"name": name}]}), encoding="utf-8"
                    )
                    rotated = read_qt_image(photo, picture_sidecar=sidecar)
                    self.assertEqual((rotated.width, rotated.height), expected)
                    self.assertEqual(rotated.meta["transforms"][0], name)
                    corner = (0, 0, 255) if name == "rotate_left" else (255, 255, 255)
                    self.assertEqual(rotated.image.pixelColor(0, 0).getRgb()[:3], corner)

    def test_crop_rejects_empty_or_out_of_bounds_rectangles(self):
        with TemporaryDirectory() as folder:
            photo = Path(folder) / "photo.png"
            sidecar = photo.with_name(photo.name + ".json")
            document = {"name": "picture-tool-sidecar", "ops": []}
            with Image.new("L", (8, 4), 100) as image:
                image.save(photo)

            crop = {"name": "crop", "left": 2, "top": 0, "right": 2, "bottom": 4}
            document["ops"] = [crop]
            sidecar.write_text(json.dumps(document), encoding="utf-8")
            with self.assertLogs("picturetool.sidecar", level="WARNING"):
                self.assertIsNone(read_json_sidecar(sidecar))

            crop["right"] = 9
            sidecar.write_text(json.dumps(document), encoding="utf-8")
            with self.assertLogs("picturetool.shared_gui", level="WARNING"):
                processed = read_qt_image(photo, picture_sidecar=sidecar)
            self.assertEqual((processed.width, processed.height), (8, 4))

    def test_schema_and_geometry_reject_invalid_warps(self):
        with TemporaryDirectory() as folder:
            sidecar = Path(folder) / "photo.png.json"
            invalid = [
                {**WARP, "name": "rotate"},
                {"name": "autocontrast", "unknown": 20},
                {**WARP, "top_left": [145]},
                {**WARP, "top_left": [True, 10]},
                {**WARP, "top_left": [float("nan"), 10]},
                {**WARP, "top_left": WARP["bottom_right"]},
            ]
            for op in invalid:
                with self.subTest(op=op), self.assertLogs("picturetool.sidecar", level="WARNING"):
                    sidecar.write_text(json.dumps({"name": "picture-tool-sidecar", "ops": [op]}), encoding="utf-8")
                    self.assertIsNone(read_json_sidecar(sidecar))
