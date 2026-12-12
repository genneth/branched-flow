"""CPU-only checks for the wallpaper export path."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import OpenEXR
from PIL import Image

import convert_sdr


class TestWallpaper(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.master = Path(directory.name) / "flow.exr"
        density = np.arange(48, dtype=np.float32).reshape(6, 8)
        OpenEXR.File({}, {"Y": density}).write(str(self.master))

    def render(self, *args: str) -> np.ndarray:
        argv = ["convert_sdr.py", str(self.master), *args]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            convert_sdr.main()
        with Image.open(self.master.with_suffix(".png")) as image:
            self.assertTrue(image.info["icc_profile"])
            return np.array(image)

    def test_crop_preserves_full_frame_exposure(self) -> None:
        full = self.render()
        for turns in range(4):
            rotated = np.rot90(full, turns)
            h, w = rotated.shape[:2]
            for width, height in [(w, h), (w // 2, h), (w, h - 2), (1, 1)]:
                with self.subTest(turns=turns, size=(width, height)):
                    actual = self.render(
                        "--rotate", str(90 * turns), "--crop", str(width), str(height)
                    )
                    x, y = (w - width) // 2, (h - height) // 2
                    expected = rotated[y : y + height, x : x + width]
                    np.testing.assert_array_equal(actual, expected)

    def test_invalid_crops_are_rejected_before_writing(self) -> None:
        for width, height in [(0, 2), (2, -1), (7, 2), (2, 9)]:
            with self.subTest(size=(width, height)), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.render("--rotate", "90", "--crop", str(width), str(height))
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(self.master.with_suffix(".png").exists())

    def test_lagoon_rises_from_blue_to_teal_to_warm_white(self) -> None:
        pixels = self.render("--theme", "lagoon", "--percentile", "100").reshape(-1, 3)
        self.assertEqual(pixels[0].argmax(), 2)
        self.assertGreater(pixels[30, 1], pixels[30, 0])
        self.assertGreater(pixels[-1, 0], pixels[-1, 2])
        luminance = pixels @ [0.2126, 0.7152, 0.0722]
        self.assertTrue(np.all(np.diff(luminance) > 0))

    def test_dark_palettes_hold_black_through_low_densities(self) -> None:
        density = np.array([[0, 0.001, 0.006, 0.012, 0.43, 0.94, 1]], dtype=np.float32)
        for theme, middle, highlight in [
            ("cobalt", "78b2cf", "fb5937"),
            ("kintsugi", "5d7778", "ffe69c"),
            ("celadon", "369887", "ffcf89"),
        ]:
            for scale in (0.125, 1, 64):
                with self.subTest(theme=theme, scale=scale):
                    OpenEXR.File({}, {"Y": density * scale}).write(str(self.master))
                    pixels = self.render("--theme", theme, "--percentile", "100")[0]
                    np.testing.assert_array_equal(pixels[:4], 0)
                    expected = np.frombuffer(
                        bytes.fromhex(middle + highlight), dtype=np.uint8
                    )
                    np.testing.assert_allclose(
                        pixels[4:6], expected.reshape(2, 3), atol=1
                    )

    def test_palette_endpoints_at_reference_exposure(self) -> None:
        for theme, background, peak in [
            ("opal", "0a0921", "fff4c6"),
            ("porcelain", "efe5ce", "d83b16"),
            ("copper", "08131d", "fff3ce"),
            ("saffron", "0c191e", "fff7db"),
        ]:
            with self.subTest(theme=theme):
                rgb = self.render("--theme", theme, "--percentile", "100")
                expected = np.frombuffer(
                    bytes.fromhex(background + peak), dtype=np.uint8
                )
                np.testing.assert_allclose(
                    rgb.reshape(-1, 3)[[0, -1]], expected.reshape(2, 3), atol=1
                )
