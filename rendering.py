import numpy as np
import colour
import OpenEXR
import Imath
from PIL import Image
from typing import Optional
from conversion_utils import get_theme_xyz, robust_normalize, get_srgb_profile

class Renderer:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        # High precision accumulation buffer (float64)
        # We need float64 because the number of hits can vary by orders of magnitude (1 to 100,000+).
        # A simple uint8 or uint16 buffer would overflow or lose precision.
        self.accumulation_buffer: np.ndarray = np.zeros(
            (height, width), dtype=np.float64
        )

    def save_exr(self, file_path: str) -> None:
        """
        Saves the raw accumulation buffer to a single-channel 32-bit float EXR file.
        """
        data = self.accumulation_buffer.astype(np.float32)
        header = OpenEXR.Header(self.width, self.height)
        header["channels"] = {
            "Y": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
        }

        exr = OpenEXR.OutputFile(file_path, header)
        exr.writePixels({"Y": data.tobytes()})
        exr.close()

    def get_image(
        self,
        exposure: float = 1.0,
        color_map: Optional[str] = "fire",
        percentile: float = 98.0,
    ) -> Image.Image:
        """
        Convert accumulation buffer to an 8-bit RGB image.

        Tone Mapping Strategy:
        1. Robust Normalization: Instead of dividing by the absolute max (which is likely
           the source point and effectively infinite), we divide by a high percentile
           (e.g., 98.0%). This allows the source to saturate/clip while keeping the
           branches bright and visible.
        2. Color Mapping: Applies an aesthetic color gradient linearly based on density.
        """
        data = self.accumulation_buffer.copy() * exposure

        # 1. Robust Normalization
        # Use shared utility to normalize based on percentile
        data, _ = robust_normalize(data, percentile=percentile)

        # Clip to [0, 1] to handle the saturated source
        data = np.clip(data, 0, 1)

        # 2. Apply Color Map (Oklab -> XYZ -> sRGB)
        # Note: colour.XYZ_to_sRGB applies the sRGB CCTF (gamma encoding) by default.
        xyz = get_theme_xyz(data, color_map or "fire")
        rgb = colour.XYZ_to_sRGB(xyz)

        # Convert to 8-bit uint
        img_data = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        return Image.fromarray(img_data, mode="RGB")



