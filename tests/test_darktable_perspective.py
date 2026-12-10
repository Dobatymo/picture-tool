import struct
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from picturetool.darktable import main, sidecar_path, sidecar_xml


class DarktablePerspectiveTests(unittest.TestCase):
    def test_sidecar_stores_normalized_corners_in_full_keystone_mode(self) -> None:
        xmp = sidecar_xml([(20, 20), (160, 10), (180, 90), (40, 80)], 200, 100)
        self.assertIn("<darktable:operation>clipping</darktable:operation>", xmp)
        hex_params = xmp.split("<darktable:params>")[1].split("</darktable:params>")[0]
        params = struct.unpack("<15f6i", bytes.fromhex(hex_params))

        for actual, expected in zip(params[7:15], (0.1, 0.2, 0.8, 0.1, 0.9, 0.9, 0.2, 0.8)):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(params[15:21], (3, 0, 1, 0, -1, -1))

    def test_cli_uses_displayed_dimensions_for_rotated_tiff(self) -> None:
        with TemporaryDirectory() as folder, Image.new("L", (4, 3)) as image:
            photo = Path(folder) / "scan.tif"
            exif = image.getexif()
            exif[274] = 6
            image.save(photo, exif=exif)
            args = ["darktable", str(photo), "0", "0", "3", "0", "3", "4", "0", "4"]

            with patch("sys.argv", args), patch("sys.stdout", new_callable=StringIO):
                main()

            expected = sidecar_xml([(0, 0), (3, 0), (3, 4), (0, 4)], 3, 4)
            self.assertEqual(sidecar_path(photo).read_text(encoding="utf-8"), expected)

    def test_rejects_crossed_and_out_of_bounds_corners(self) -> None:
        with self.assertRaisesRegex(ValueError, "convex quadrilateral"):
            sidecar_xml([(10, 10), (90, 10), (10, 90), (90, 90)], 100, 100)
        with self.assertRaisesRegex(ValueError, "within the displayed image"):
            sidecar_xml([(10, 10), (90, 10), (110, 90), (10, 90)], 100, 100)
