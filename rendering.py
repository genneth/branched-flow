import numpy as np
from PIL import Image
from typing import Optional, Dict, List, Tuple


class Renderer:
    # Pre-defined aesthetic themes.
    # Each theme is a list of tuples: (normalized_position, (r, g, b))
    # Positions must be sorted 0.0 -> 1.0. Colors are 0.0 -> 1.0.
    THEMES: Dict[str, List[Tuple[float, Tuple[float, float, float]]]] = {
        "fire": [
            (0.0, (0.0, 0.0, 0.0)),  # Black
            (0.33, (1.0, 0.0, 0.0)),  # Red
            (0.66, (1.0, 0.5, 0.0)),  # Orange
            (1.0, (1.0, 1.0, 1.0)),  # White
        ],
        "ocean": [
            (0.0, (0.00, 0.02, 0.05)),  # Deep Abyssal Blue
            (0.3, (0.00, 0.15, 0.40)),  # Dark Blue
            (0.6, (0.00, 0.55, 0.75)),  # Cyan
            (1.0, (0.85, 0.95, 1.00)),  # White Caps
        ],
        "viridis_approx": [
            (0.0, (0.267, 0.004, 0.329)),  # Dark Purple
            (0.33, (0.229, 0.322, 0.545)),  # Blue
            (0.66, (0.127, 0.600, 0.500)),  # Green
            (1.0, (0.993, 0.906, 0.144)),  # Yellow
        ],
        "sunset": [
            (0.0, (0.10, 0.00, 0.15)),  # Deep Purple
            (0.3, (0.50, 0.00, 0.30)),  # Magenta
            (0.6, (1.00, 0.40, 0.20)),  # Coral/Orange
            (0.85, (1.00, 0.85, 0.30)),  # Gold
            (1.0, (1.00, 1.00, 0.90)),  # White/Yellow
        ],
        "grayscale": [
            (0.0, (0.0, 0.0, 0.0)),
            (1.0, (1.0, 1.0, 1.0)),
        ],
    }

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        # High precision accumulation buffer (float64)
        # We need float64 because the number of hits can vary by orders of magnitude (1 to 100,000+).
        # A simple uint8 or uint16 buffer would overflow or lose precision.
        self.accumulation_buffer: np.ndarray = np.zeros(
            (height, width), dtype=np.float64
        )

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
        Apply a color theme to the normalized data [0, 1].
        Returns an (H, W, 3) float array in RGB.
        """
        stops = self.THEMES.get(theme_name, self.THEMES["fire"])

        # Separate positions and colors
        xp = [stop[0] for stop in stops]
        fp_r = [stop[1][0] for stop in stops]
        fp_g = [stop[1][1] for stop in stops]
        fp_b = [stop[1][2] for stop in stops]

        # Interpolate each channel
        # np.interp works on flattened arrays, so we flatten, interpolate, then reshape
        flat_data = data.ravel()
        r = np.interp(flat_data, xp, fp_r)
        g = np.interp(flat_data, xp, fp_g)
        b = np.interp(flat_data, xp, fp_b)

        # Stack and reshape back to image
        rgb = np.stack([r, g, b], axis=-1)
        return rgb.reshape(data.shape + (3,))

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
