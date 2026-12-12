"""
Shared color-pipeline utilities for all output formats (SDR, HDR, UltraHDR).

Design rationale
----------------
Interpolate the palette in Oklab for visually even gradients. Convert via
CIE XYZ to sRGB for PNG, Display P3 for Ultra HDR JPEG or BT.2020 for AVIF.
The target brightness is relative to an SDR reference white of 100 nits.
"""

import numpy as np
import OpenEXR
import Imath
import colour


def _dark_palette(srgb_hex: str) -> list[tuple[float, tuple[float, float, float]]]:
    """Keep the first 1.2% of normalised density black, then interpolate in Oklab."""
    positions = (0.06, 0.14, 0.26, 0.43, 0.63, 0.80, 0.94, 1.0)
    black = (0.0, 0.0, 0.0)
    stops = [(0.0, black), (0.012, black)]
    for position, color in zip(positions, srgb_hex.split(), strict=True):
        rgb = np.frombuffer(bytes.fromhex(color), dtype=np.uint8) / 255
        lightness, a, b = colour.XYZ_to_Oklab(colour.sRGB_to_XYZ(rgb))
        stops.append((position, (lightness, a, b)))
    return stops


# Theme stops are (t, (L, a, b)) tuples in OkLab. ``t`` is a normalized
# intensity position [0, 1]; the pipeline linearly interpolates between stops.
THEMES = {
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
    "lagoon": [
        (0.0, (0.17153, -0.00072, -0.04463)),
        (0.18, (0.35160, -0.01408, -0.11646)),
        (0.38, (0.50964, -0.05819, -0.08603)),
        (0.60, (0.73236, -0.11810, -0.02540)),
        (0.82, (0.90003, -0.11344, 0.01629)),
        (1.0, (0.96230, -0.00044, 0.04872)),
    ],
    "opal": [
        (0.0, (0.15845, 0.00950, -0.04819)),
        (0.115, (0.35150, 0.03426, -0.13119)),
        (0.25, (0.51498, -0.03741, -0.09836)),
        (0.43, (0.75409, -0.11296, -0.03027)),
        (0.65, (0.89495, 0.04134, 0.04252)),
        (0.86, (0.72746, 0.13470, 0.10884)),
        (1.0, (0.96446, -0.00647, 0.05998)),
    ],
    "porcelain": [
        (0.0, (0.92374, 0.00153, 0.03223)),
        (0.115, (0.83357, -0.00736, -0.00235)),
        (0.25, (0.68727, -0.04656, -0.03019)),
        (0.43, (0.49597, -0.04498, -0.06377)),
        (0.65, (0.30882, -0.01774, -0.07288)),
        (0.86, (0.27138, 0.05690, -0.04162)),
        (1.0, (0.58507, 0.16544, 0.11068)),
    ],
    "cobalt": _dark_palette("061321 143962 296999 78b2cf d1e4e8 fff2da fb5937 ed321e"),
    "kintsugi": _dark_palette(
        "0c1116 1b2b36 24434b 5d7778 9b9690 f1aa57 ffe69c fff3e3"
    ),
    "celadon": _dark_palette("021713 063632 135e55 369887 7aceac c3f1c5 ffcf89 fff1c6"),
    "copper": [
        (0.0, (0.18173, -0.01031, -0.02423)),
        (0.115, (0.30320, -0.03624, -0.03044)),
        (0.25, (0.45792, -0.03716, -0.03080)),
        (0.43, (0.64767, 0.05290, 0.05592)),
        (0.65, (0.77032, 0.04511, 0.11242)),
        (0.86, (0.87309, 0.02953, 0.10022)),
        (1.0, (0.96425, -0.00188, 0.04958)),
    ],
    "saffron": [
        (0.0, (0.20389, -0.01487, -0.01459)),
        (0.115, (0.36054, -0.05089, -0.04040)),
        (0.25, (0.51602, -0.08395, -0.02224)),
        (0.43, (0.73152, -0.07998, 0.03154)),
        (0.65, (0.91899, -0.01756, 0.13054)),
        (0.86, (0.71234, 0.13811, 0.12464)),
        (1.0, (0.97510, -0.00250, 0.03732)),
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
    "aurora": [
        (0.0, (0.1, -0.0342, -0.0940)),
        (0.5, (0.6, -0.2954, -0.0521)),
        (1.0, (0.9, -0.3031, 0.2122)),
    ],
    "nebula": [
        (0.0, (0.05, 0.0250, -0.0433)),
        (0.5, (0.5, 0.2681, -0.2250)),
        (1.0, (0.85, 0.2462, -0.0434)),
    ],
    "solar": [
        (0.0, (0.1, 0.0470, 0.0171)),
        (0.5, (0.6, 0.2681, 0.2250)),
        (1.0, (0.95, 0.0261, 0.2989)),
    ],
    "cyber": [
        (0.0, (0.0, 0.0, 0.0)),
        (0.5, (0.5, 0.3031, -0.1750)),
        (1.0, (0.95, -0.0866, 0.0500)),
    ],
    "plasma": [
        (0.0, (0.15, 0.01736, -0.09848)),
        (0.4, (0.45, 0.28191, -0.10261)),
        (0.7, (0.75, 0.22981, 0.19284)),
        (1.0, (0.95, 0.00000, 0.20000)),
    ],
    "deepsea": [
        (0.0, (0.10, 0.01736, -0.09848)),
        (0.3, (0.30, -0.19151, -0.16070)),
        (0.6, (0.60, -0.32889, 0.11971)),
        (1.0, (0.90, -0.22498, 0.26812)),
    ],
    "grayscale": [
        (0.0, (0.00000, 0.00000, 0.00000)),
        (1.0, (1.00000, 0.00000, -0.00011)),
    ],
}


def get_srgb_profile() -> bytes | None:
    """
    Build an sRGB ICC profile blob for embedding in PNG/JPEG output.

    Without an embedded profile, viewers may misinterpret the image's colorspace
    (e.g. assume Display P3 on macOS), shifting hues and saturation.
    """
    try:
        from PIL import ImageCms

        profile = ImageCms.createProfile("sRGB")
        return ImageCms.ImageCmsProfile(profile).tobytes()
    except Exception as e:
        print(f"Warning: Could not generate sRGB profile: {e}")
        return None


def apply_scaling_and_theme(
    data: np.ndarray,
    target_nits: float,
    theme: str,
    percentile: float,
    target_cs: colour.RGB_Colourspace,
) -> np.ndarray:
    """
    Map raw simulation density to linear RGB in the target colorspace.

    Pipeline: percentile-normalize → OkLab theme interpolation → XYZ → RGB.

    Theme interpolation uses OkLab for perceptual uniformity, but HDR overshoot
    (pixels brighter than the theme's peak) is applied in linear XYZ to preserve
    chromaticity — a 2× overshoot means twice the physical luminance of the same
    color, not a perceptual lightness shift.

    Returns linear-light RGB; callers are responsible for applying the
    appropriate transfer function (sRGB OETF, PQ, etc.) for their output format.
    """
    # Percentile-based normalization makes the output resilient to extreme
    # outlier pixels (single-pixel caustic spikes) that would otherwise
    # compress the entire dynamic range into near-black.
    valid_pixels = data[data > 0]
    peak_val = np.percentile(valid_pixels, percentile) if valid_pixels.size > 0 else 1.0
    if peak_val <= 0:
        peak_val = 1.0
    norm_data = data / peak_val

    # Interpolate the theme gradient in OkLab (perceptually uniform), then
    # convert to XYZ as the colorspace-independent intermediate.
    lookup_index = np.clip(norm_data, 0, 1)
    stops = THEMES.get(theme or "grayscale", THEMES["fire"])
    xp = np.array([stop[0] for stop in stops])
    oklab_stops = np.array([stop[1] for stop in stops])

    flat_data = lookup_index.ravel()
    l_chan = np.interp(flat_data, xp, oklab_stops[:, 0])
    a_chan = np.interp(flat_data, xp, oklab_stops[:, 1])
    b_chan = np.interp(flat_data, xp, oklab_stops[:, 2])

    # --- Physically Motivated "Path to White" ---
    # As intensity exceeds 1.0 (overshoot), we gradually desaturate the color
    # toward neutral (a=0, b=0) in OkLab space. This mimics sensor saturation
    # and the human eye's perception of extremely bright light.
    # We use an exponential decay for the saturation factor based on the overshoot.
    overshoot = np.maximum(norm_data, 1.0)
    flat_overshoot = overshoot.ravel()

    # Lower values preserve more color in the brightest branches.
    desat_sigma = 0.6
    sat_factor = np.exp(-(flat_overshoot - 1.0) * desat_sigma)

    a_chan *= sat_factor
    b_chan *= sat_factor

    oklab_flat = np.stack([l_chan, a_chan, b_chan], axis=-1)
    xyz_flat = colour.Oklab_to_XYZ(oklab_flat)
    base_xyz = xyz_flat.reshape(lookup_index.shape + (3,))

    # Overshoot handling for HDR highlights (norm > 1.0). Scaling all three
    # XYZ channels equally preserves the (now potentially desaturated)
    # chromaticity while increasing physical luminance proportionally.
    xyz_data = base_xyz * overshoot[..., np.newaxis]

    # Express brightness in nits: 100 nits = SDR reference white.
    xyz_data *= target_nits / 100.0

    return np.dot(xyz_data, target_cs.matrix_XYZ_to_RGB.T)


def read_exr(file_path: str) -> np.ndarray:
    """
    Load a single-channel EXR into a float32 numpy array.

    Channel preference: Y (luminance from main.py's output) > R > first available.
    """
    if not OpenEXR.isOpenExrFile(file_path):
        raise ValueError(f"File {file_path} is not an EXR file.")

    exr_file = OpenEXR.InputFile(file_path)
    header = exr_file.header()
    dw = header["dataWindow"]
    width, height = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    channels = header["channels"].keys()
    channel_name = (
        "Y" if "Y" in channels else ("R" if "R" in channels else list(channels)[0])
    )

    # .copy() required — frombuffer returns a read-only view over the EXR bytes.
    str_data = exr_file.channel(channel_name, Imath.PixelType(Imath.PixelType.FLOAT))
    return np.frombuffer(str_data, dtype=np.float32).copy().reshape((height, width))
