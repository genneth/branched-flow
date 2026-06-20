"""
Shared color-pipeline utilities for all output formats (SDR, HDR, UltraHDR).

Design rationale
----------------
Color theming is done in OkLab because it is *perceptually uniform* — linear
interpolation between two OkLab stops produces visually even gradients without
the muddy midtones you get by interpolating in sRGB or even CIE Lab. The
interpolated OkLab values are converted to CIE XYZ (the hub colorspace), then
to the target RGB gamut (sRGB for SDR/UltraHDR, BT.2020 for AVIF HDR).

Brightness is expressed in nits so that SDR (100 nits) and HDR (≤1000+ nits)
share the same code path — only the ``target_nits`` parameter changes.
"""

import numpy as np
import OpenEXR
import Imath
import colour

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


def get_srgb_profile() -> bytes:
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
    
    # Desaturation strength: 0.5 means it turns white fairly quickly (standard filmic).
    # Lower values (e.g. 0.2) stay colorful longer; higher values (e.g. 1.0) snap to white.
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
