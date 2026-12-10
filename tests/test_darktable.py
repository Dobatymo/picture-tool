import base64
import struct
import zlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

from picturetool.darktable import SidecarData, SidecarMetadata, read_sidecar, sidecar_path, sidecar_xml
from picturetool.shared_gui import read_qt_image

PHOTO = Path("photo.jpg")
SIDECAR = Path("photo.jpg.xmp")
CLIPPING = struct.pack("<15f6i", 0, 0, 0, 1, 1, 0, 0, 0.2, 0.1, 0.8, 0.3, 0.7, 0.9, 0.3, 0.7, 3, 0, 1, 0, -1, -1)
CROP = struct.pack("<4f2i", 0.25, 0.25, 0.75, 0.75, -1, -1)
ROTATION = struct.pack("<8f2i4f836x", 30, 0, 0, 0, 28, 1, 100, 1, 0, 0, 0, 1, 0, 1)


def history(end, *items, order=None):
    saved_order = f' dt:iop_order_list="{order}"' if order is not None else ""
    return (
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:dt="http://darktable.sf.net/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:lr="http://ns.adobe.com/lightroom/1.0/">'
        f'<rdf:Description dt:history_end="{end}"{saved_order}><dt:history><rdf:Seq>{"".join(items)}'
        "</rdf:Seq></dt:history></rdf:Description></rdf:RDF>"
    ).encode()


def entry(operation, version, params, enabled=1, priority=0):
    return (
        f'<rdf:li><rdf:Description dt:operation="{operation}" dt:modversion="{version}" '
        f'dt:enabled="{enabled}" dt:params="{params}" dt:multi_priority="{priority}" /></rdf:li>'
    )


class DarktableSidecarTests(TestCase):
    def test_viewer_replays_perspective_before_filters_and_handles_exif_orientation(self):
        image = Image.new("RGB", (200, 100))
        ImageDraw.Draw(image).polygon([(40, 10), (160, 30), (140, 90), (60, 70)], fill="white")
        stored = image.transpose(Image.Transpose.ROTATE_90)
        exif = stored.getexif()
        exif[274] = 6
        photo = BytesIO()
        stored.save(photo, "JPEG", quality=98, exif=exif)
        xmp = history(1, entry("clipping", 5, CLIPPING.hex()))
        pillow_open = Image.open

        def open_photo(_path):
            return pillow_open(BytesIO(photo.getvalue()))

        # Keep file and C2PA access mocked. Pass the actual Pillow decoder to the viewer.
        with patch.object(Path, "open", side_effect=lambda _mode: BytesIO(xmp)), patch(
            "picturetool.shared_gui.has_c2pa", False
        ):
            edits = read_sidecar(SIDECAR).edits
            warped = edits[0][1](image)
            with patch("picturetool.shared_gui.Image.open", side_effect=open_photo):
                processed = read_qt_image(PHOTO, process=(ImageOps.grayscale,), darktable_sidecar=SIDECAR)
                unrotated = read_qt_image(PHOTO, auto_rotate=False, darktable_sidecar=SIDECAR)
                original = read_qt_image(PHOTO)

        mask = warped.convert("L").point(lambda value: 255 if value > 190 else 0)
        left, top, right, bottom = mask.getbbox()
        self.assertGreater(mask.histogram()[255] / ((right - left) * (bottom - top)), 0.95)
        self.assertEqual((processed.width, processed.height), warped.size)
        self.assertEqual((unrotated.width, unrotated.height), warped.size[::-1])
        self.assertEqual((original.width, original.height), image.size)
        self.assertEqual(processed.meta["transforms"][:3], ["rotate", "darktable-perspective", "grayscale"])

    def test_viewer_replays_perspective_on_a_rotated_tiff_opened_from_disk(self):
        with TemporaryDirectory() as folder, Image.new("L", (8, 6)) as image:
            photo = Path(folder) / "scan.tif"
            image.putpixel((0, 0), 200)
            exif = image.getexif()
            exif[274] = 6
            image.save(photo, exif=exif)
            xmp = sidecar_path(photo)
            xmp.write_text(sidecar_xml([(0, 0), (6, 0), (6, 8), (0, 8)], 6, 8), encoding="utf-8")
            with patch("picturetool.shared_gui.has_c2pa", False):
                processed = read_qt_image(photo, darktable_sidecar=xmp)
                original = read_qt_image(photo, darktable_sidecar=xmp, original=True)

            self.assertIn("darktable-perspective", processed.meta["transforms"])
            self.assertEqual((processed.width, processed.height), (6, 8))
            self.assertEqual((original.width, original.height), (6, 8))
            self.assertEqual(processed.image, original.image)
            self.assertEqual(processed.image.pixelColor(5, 0).red(), 200)

    def test_canvas_keeps_uint16_scan_tones(self):
        samples = [2000, 6000, 20000, 40000]
        with Image.new("I;16", (4, 1)) as image:
            for x, sample in enumerate(samples):
                image.putpixel((x, 0), sample)
            for color, border in ((3, 0), (4, 65535), (1, (255, 0, 0))):
                params = struct.pack("<4fi", 25, 25, 0, 0, color).hex()
                xmp = history(1, entry("enlargecanvas", 1, params))
                with self.subTest(color=color), patch.object(Path, "open", return_value=BytesIO(xmp)):
                    ((name, expand),) = read_sidecar(SIDECAR).edits
                    self.assertEqual(name, "darktable-canvas")
                    with expand(image) as result:
                        self.assertEqual(result.getpixel((0, 0)), border)
                        self.assertEqual(result.getpixel((5, 0)), border)
                        if color == 1:
                            self.assertEqual(result.mode, "RGB")
                            expected = [(value >> 8,) * 3 for value in samples]
                        else:
                            self.assertEqual(result.mode, "I;16")
                            expected = samples
                        self.assertEqual([result.getpixel((x, 0)) for x in range(1, 5)], expected)

    def test_crop_version_two_reads_the_legacy_parameters(self):
        params = struct.pack("<4f3i", 0.25, 0.25, 0.75, 0.75, -1, -1, 0)
        data = history(1, entry("crop", 2, params.hex()))
        with patch.object(Path, "open", return_value=BytesIO(data)):
            ((name, crop),) = read_sidecar(SIDECAR).edits
        self.assertEqual(name, "darktable-crop")
        self.assertEqual(crop(Image.new("L", (80, 40))).size, (40, 20))

    def test_replays_legacy_original_aspect_crop_using_source_geometry(self):
        square_bounds = (0.25, 0.25, 0.5, 0.75)
        rotated_bounds = (0.25, 0.25, 0.5, 0.375)
        cases = (
            (1, 1, square_bounds, False, (20, 10)),
            (1, 1, (0.25, 0.25, 0.375, 0.75), False, (10, 20)),
            (1, -1, square_bounds, True, (15, 20)),
            (6, 1, rotated_bounds, False, (5, 10)),
            (6, -1, rotated_bounds, False, (20, 10)),
        )
        for orientation, ratio_d, bounds, pad, size in cases:
            with self.subTest(
                orientation=orientation, ratio_d=ratio_d, bounds=bounds, pad=pad
            ), TemporaryDirectory() as folder:
                photo = Path(folder) / "scan.jpg"
                with Image.new("RGB", (80, 40), "red") as image:
                    exif = image.getexif()
                    exif[274] = orientation
                    image.save(photo, exif=exif)

                params = struct.pack("<4f3i", *bounds, 0, ratio_d, 0)
                operations = [entry("crop", 2, params.hex())]
                if pad:
                    canvas = struct.pack("<4fi", 50, 0, 0, 0, 3)
                    operations.insert(0, entry("enlargecanvas", 1, canvas.hex()))
                sidecar = sidecar_path(photo)
                sidecar.write_bytes(history(len(operations), *operations))
                with patch("picturetool.shared_gui.has_c2pa", False):
                    rendered = read_qt_image(photo, darktable_sidecar=sidecar)
                self.assertEqual(rendered.meta["transforms"][-1], "darktable-crop")
                self.assertEqual((rendered.width, rendered.height), size)

    def test_legacy_crop_matches_darktable_pixel_rounding(self):
        cases = ((60, 151, (151, 75)), (73, 151, (151, 75)), (73, 190, (190, 94)))
        for top, side, expected_size in cases:
            with self.subTest(top=top, side=side), TemporaryDirectory() as folder:
                photo = Path(folder) / "scan.png"
                with Image.new("L", (800, 400)) as image:
                    image.putpixel((100, top), 231)
                    image.save(photo)
                bounds = (100 / 800, top / 400, (100 + side) / 800, (top + side) / 400)
                params = struct.pack("<4f3i", *bounds, 0, 1, 0)
                sidecar = sidecar_path(photo)
                sidecar.write_bytes(history(1, entry("crop", 2, params.hex())))
                with patch("picturetool.shared_gui.has_c2pa", False):
                    rendered = read_qt_image(photo, darktable_sidecar=sidecar)
                self.assertEqual((rendered.width, rendered.height), expected_size)
                self.assertEqual(rendered.image.pixelColor(0, 0).red(), 231)

    def test_viewer_replays_custom_order_and_module_instances(self):
        data = history(
            4,
            entry("enlargecanvas", 1, struct.pack("<4fi", 50, 0, 0, 0, 3).hex()),
            entry("crop", 3, CROP.hex()),
            entry("enlargecanvas", 1, struct.pack("<4fi", 50, 0, 0, 0, 3).hex(), priority=1),
            entry("flip", 2, struct.pack("<i", 5).hex()),
            order="rawprepare,0,crop,0,enlargecanvas,1,flip,0,enlargecanvas,0,gamma,0",
        )
        with TemporaryDirectory() as folder, Image.new("RGB", (80, 40), "red") as image:
            photo = Path(folder) / "scan.png"
            image.save(photo)
            sidecar = sidecar_path(photo)
            sidecar.write_bytes(data)
            with patch("picturetool.shared_gui.has_c2pa", False):
                rendered = read_qt_image(photo, darktable_sidecar=sidecar)
            self.assertEqual(
                rendered.meta["transforms"],
                ["darktable-crop", "darktable-canvas", "darktable-orientation", "darktable-canvas"],
            )
            self.assertEqual((rendered.width, rendered.height), (30, 60))
            self.assertEqual(rendered.image.pixelColor(10, 10).red(), 0)
            self.assertEqual(rendered.image.pixelColor(10, 30).red(), 255)

    def test_history_end_and_latest_state_control_crop(self):
        compressed = "gz01" + base64.b64encode(zlib.compress(CROP)).decode()
        enabled = entry("crop", 3, compressed)
        disabled = entry("crop", 3, CROP.hex(), enabled=0)
        with patch.object(Path, "open", return_value=BytesIO(history(1, enabled, disabled))):
            ((name, crop),) = read_sidecar(SIDECAR).edits
        self.assertEqual(name, "darktable-crop")
        self.assertEqual(crop(Image.new("L", (80, 40))).size, (40, 20))

        with patch.object(Path, "open", return_value=BytesIO(history(2, enabled, disabled))):
            self.assertEqual(read_sidecar(SIDECAR).edits, ())

    def test_orientation_overrides_exif_before_canvas_and_crop(self):
        xmp = history(
            3,
            entry("crop", 3, CROP.hex()),
            entry("enlargecanvas", 1, struct.pack("<4fi", 50, 0, 0, 0, 2).hex()),
            entry("flip", 2, struct.pack("<i", 2).hex()),
        )
        available = ((PHOTO, "JPEG"), (PHOTO.with_suffix(".tif"), "TIFF"))
        pillow_open = Image.open
        for path, format in available:
            with self.subTest(format=format):
                image = Image.new("RGB", (80, 40), "red")
                exif = image.getexif()
                exif[274] = 6
                photo = BytesIO()
                image.save(photo, format, exif=exif)
                data = photo.getvalue()

                with patch.object(Path, "open", side_effect=lambda _mode: BytesIO(xmp)), patch(
                    "picturetool.shared_gui.has_c2pa", False
                ), patch(
                    "picturetool.shared_gui.Image.open", side_effect=lambda _, data=data: pillow_open(BytesIO(data))
                ):
                    processed = read_qt_image(path, darktable_sidecar=SIDECAR)
                    original = read_qt_image(
                        path, process=(ImageOps.grayscale,), darktable_sidecar=SIDECAR, original=True
                    )

                self.assertEqual((processed.width, processed.height), (60, 20))
                self.assertEqual((original.width, original.height), (40, 80))
                self.assertNotIn("grayscale", original.meta["transforms"])
                self.assertEqual(
                    processed.meta["transforms"][:3], ["darktable-orientation", "darktable-canvas", "darktable-crop"]
                )
                self.assertEqual(processed.image.pixelColor(0, 0).blue(), 255)
                self.assertGreater(processed.image.pixelColor(40, 0).red(), 200)

    def test_straighten_uses_saved_crop_on_rotated_canvas(self):
        in_image = Image.new("RGB", (80, 40), "white")
        with patch.object(Path, "open", return_value=BytesIO(history(1, entry("ashift", 5, ROTATION.hex())))):
            settings = read_sidecar(SIDECAR)
        self.assertEqual(settings.orientation_index, 1)
        ((name, edit),) = settings.edits
        self.assertEqual(name, "darktable-straighten")
        self.assertEqual(edit(in_image).size, (88, 74))

        cropped = bytearray(ROTATION)
        struct.pack_into("<4f", cropped, 40, 0.25, 0.75, 0.25, 0.75)
        with patch.object(Path, "open", return_value=BytesIO(history(1, entry("ashift", 5, cropped.hex())))):
            ((_, edit),) = read_sidecar(SIDECAR).edits
        self.assertEqual(edit(in_image).size, (44, 37))

        shifted = bytearray(ROTATION)
        struct.pack_into("<f", shifted, 4, 0.1)
        unsupported = history(2, entry("ashift", 5, shifted.hex()), entry("crop", 3, CROP.hex()))
        with patch.object(Path, "open", return_value=BytesIO(unsupported)), self.assertLogs("picturetool.darktable"):
            self.assertEqual(read_sidecar(SIDECAR), SidecarData())

    def test_ratings_labels_and_hierarchical_tags_survive_original_view(self):
        xmp = (
            history(1, entry("crop", 3, CROP.hex()))
            .replace(b"<rdf:Description dt:history_end", b'<rdf:Description xmp:Rating="-1" dt:history_end', 1)
            .replace(
                b"</dt:history>",
                b"</dt:history><dt:colorlabels><rdf:Seq><rdf:li>3</rdf:li><rdf:li>0</rdf:li></rdf:Seq></dt:colorlabels>"
                b"<dc:subject><rdf:Bag><rdf:li>city</rdf:li></rdf:Bag></dc:subject>"
                b"<lr:hierarchicalSubject><rdf:Bag><rdf:li>Places|City</rdf:li></rdf:Bag></lr:hierarchicalSubject>",
            )
        )
        with patch.object(Path, "open", return_value=BytesIO(xmp)):
            self.assertEqual(
                read_sidecar(SIDECAR, original=True),
                SidecarData(SidecarMetadata(-1, ("Blue", "Red"), ("Places|City",))),
            )

    def test_invalid_sidecars_fall_back_to_the_photo(self):
        for content in (
            b"<invalid",
            b'<!DOCTYPE x [<!ENTITY test "test">]><x>&test;</x>',
            b'<?xml version="1.0" encoding="unknown-xmp-encoding"?><x/>',
        ):
            with self.subTest(content=content), patch.object(
                Path, "open", return_value=BytesIO(content)
            ), self.assertLogs("picturetool.darktable", "WARNING"):
                self.assertEqual(read_sidecar(SIDECAR), SidecarData())
