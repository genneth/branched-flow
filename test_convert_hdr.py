"""Exercise the HDR command without an external AVIF encoder."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import OpenEXR


class TestHDRExport(unittest.TestCase):
    def test_missing_ffmpeg_keeps_jpeg_and_reports_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            density = np.linspace(0, 1, 4096, dtype=np.float32).reshape(64, 64)
            OpenEXR.File({}, {"Y": density}).write(str(root / "flow.exr"))
            existing = root / "temp_hdr_input.exr"
            existing.write_bytes(b"unrelated file")

            script = Path(__file__).resolve().with_name("convert_hdr.py")
            result = subprocess.run(
                [sys.executable, str(script), "flow.exr"],
                cwd=root,
                env={**os.environ, "PATH": directory},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn("ffmpeg", result.stderr)
            self.assertEqual(existing.read_bytes(), b"unrelated file")
            self.assertTrue((root / "flow.jpg").read_bytes().startswith(b"\xff\xd8"))
            self.assertFalse((root / "flow.avif").exists())
