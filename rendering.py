import numpy as np
import colour
import OpenEXR
import Imath
from PIL import Image
from typing import Optional, Dict, List, Tuple



# Pre-defined aesthetic themes.
# Each theme is a list of tuples: (normalized_position, (L, a, b))
# Positions must be sorted 0.0 -> 1.0. 
# Colors are in Oklab space: L [0, 1], a/b usually [-0.4, 0.4].
THEMES: Dict[str, List[Tuple[float, Tuple[float, float, float]]]] = {
    "fire": [
        (0.0, (0.00000, 0.00000, 0.00000)),
        (0.33, (0.62793, 0.22489, 0.12580)),
        (0.66, (0.73113, 0.11259, 0.14814)),
        (1.0, (1.00000, 0.00000, -0.00011)),
    ],
    "ocean": [
        (0.0, (0.11106, -0.01223, -0.02379)),
        (0.3, (0.29255, -0.02062, -0.11810)),
        (0.6, (0.60312, -0.07483, -0.10001)),
        (1.0, (0.94719, -0.02081, -0.02425)),
    ],
    "viridis": [
        (0.0, (0.28536, 0.10164, -0.09106)),
        (0.25, (0.44643, -0.00570, -0.09883)),
        (0.5, (0.59309, -0.09192, -0.01973)),
        (0.75, (0.74689, -0.14084, 0.09934)),
        (1.0, (0.91807, -0.03883, 0.18182)),
    ],
    "viridis_prime": [
        (0.0, (0.1, 0.10164, -0.09106)),
        (0.25, (0.3, -0.00570, -0.09883)),
        (0.5, (0.5, -0.09192, -0.01973)),
        (0.75, (0.70, -0.14084, 0.09934)),
        (1.0, (0.91807, -0.03883, 0.18182)),
    ],
    "sunset": [
        (0.0, (0.16370, 0.05522, -0.06026)),
        (0.3, (0.39188, 0.16066, -0.01913)),
        (0.6, (0.69794, 0.15550, 0.12134)),
        (0.85, (0.89308, -0.00941, 0.15733)),
        (1.0, (0.99334, -0.00970, 0.03164)),
    ],
    "grayscale": [
        (0.0, (0.00000, 0.00000, 0.00000)),
        (1.0, (1.00000, 0.00000, -0.00011)),
    ],
}

def get_theme_xyz(data: np.ndarray, theme_name: str) -> np.ndarray:
    """
    Apply a color theme to the normalized data [0, 1] using Oklab interpolation.
    Returns an (H, W, 3) float array in CIE XYZ space.
    """
    stops = THEMES.get(theme_name, THEMES["fire"])

    # Separate positions and colors
    xp = np.array([stop[0] for stop in stops])
    oklab_stops = np.array([stop[1] for stop in stops])

    # Interpolate each channel in Oklab space
    flat_data = data.ravel()
    l_chan = np.interp(flat_data, xp, oklab_stops[:, 0])
    a_chan = np.interp(flat_data, xp, oklab_stops[:, 1])
    b_chan = np.interp(flat_data, xp, oklab_stops[:, 2])

    # Stack to create Oklab image (N, 3)
    oklab_flat = np.stack([l_chan, a_chan, b_chan], axis=-1)

    # Convert Oklab -> XYZ
    xyz_flat = colour.Oklab_to_XYZ(oklab_flat)
    
    return xyz_flat.reshape(data.shape + (3,))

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

    def accumulate(self, positions: np.ndarray, weight: float = 1.0) -> None:
        """
        Add particle positions to the density map.

        We use a "scatter" approach where particles contribute density to the nearest pixel.
        """
        # Discard out of bounds
        y = positions[:, 0]
        x = positions[:, 1]

        mask = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        valid_x = x[mask].astype(int)
        valid_y = y[mask].astype(int)

        # Unbuffered add to histogram
        # `np.add.at` is necessary here because standard indexing `buffer[y, x] += 1`
        # is not atomic for duplicates in the index array. If two particles hit the same pixel,
        # standard accumulation would only count one. `at` handles this correctly.
        np.add.at(self.accumulation_buffer, (valid_y, valid_x), weight)

    def _apply_theme(self, data: np.ndarray, theme_name: str) -> np.ndarray:
        """
        Apply a color theme to the normalized data [0, 1] using Oklab interpolation.
        Returns an (H, W, 3) float array in RGB.
        """
        # Get XYZ data
        xyz = get_theme_xyz(data, theme_name)

        # Convert back to sRGB (encoded)
        rgb = colour.XYZ_to_sRGB(xyz)

        return rgb

    def get_image(
        self,
        exposure: float = 1.0,
        gamma: float = 2.2,
        color_map: Optional[str] = "fire",
    ) -> Image.Image:
        """
        Convert accumulation buffer to an 8-bit RGB image.

        Tone Mapping Strategy:
        1. Robust Normalization: Instead of dividing by the absolute max (which is likely
           the source point and effectively infinite), we divide by a high percentile
           (e.g., 99.9%). This allows the source to saturate/clip while keeping the
           branches bright and visible.
        2. Gamma Correction: Maps linear intensity to perceptual brightness.
        3. Color Mapping: Applies an aesthetic color gradient.
        """
        data = self.accumulation_buffer.copy() * exposure

        # 1. Robust Normalization
        # Find the value below which 99.9% of the pixels fall (excluding empty space).
        # This prevents the super-bright source from suppressing the rest of the image.
        valid_pixels = data[data > 0]
        if valid_pixels.size > 0:
            # We use 99.9th percentile of *lit* pixels as the white point.
            max_val = np.percentile(valid_pixels, 99.9)
            if max_val > 0:
                data /= max_val

        # Clip to [0, 1] to handle the saturated source
        data = np.clip(data, 0, 1)

        # 2. Apply Gamma (Perceptual mapping)
        data = np.power(data, 1 / gamma)

        # 3. Apply Color Map
        rgb = self._apply_theme(data, color_map)

        # Convert to 8-bit uint
        img_data = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        return Image.fromarray(img_data, mode="RGB")
