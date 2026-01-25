import numpy as np
import OpenEXR
import Imath
import colour

# Pre-defined aesthetic themes.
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
    "grayscale": [
        (0.0, (0.00000, 0.00000, 0.00000)),
        (1.0, (1.00000, 0.00000, -0.00011)),
    ],
}


def get_srgb_profile() -> bytes:
    """Returns the bytes of a standard sRGB ICC profile."""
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
    Pure Function: Scales raw density data to target brightness and applies color theme.
    Handles robust normalization, highlight overshoot, and colorspace conversion.
    """
    # 1. Robust Normalization (Inlined)
    valid_pixels = data[data > 0]
    peak_val = np.percentile(valid_pixels, percentile) if valid_pixels.size > 0 else 1.0
    if peak_val <= 0:
        peak_val = 1.0
    norm_data = data / peak_val

    # 2. Apply Theme (Inlined get_theme_xyz)
    lookup_index = np.clip(norm_data, 0, 1)
    stops = THEMES.get(theme or "grayscale", THEMES["fire"])
    xp = np.array([stop[0] for stop in stops])
    oklab_stops = np.array([stop[1] for stop in stops])

    flat_data = lookup_index.ravel()
    l_chan = np.interp(flat_data, xp, oklab_stops[:, 0])
    a_chan = np.interp(flat_data, xp, oklab_stops[:, 1])
    b_chan = np.interp(flat_data, xp, oklab_stops[:, 2])

    oklab_flat = np.stack([l_chan, a_chan, b_chan], axis=-1)
    xyz_flat = colour.Oklab_to_XYZ(oklab_flat)
    base_xyz = xyz_flat.reshape(lookup_index.shape + (3,))

    # 3. Linear scaling for highlights
    overshoot = np.maximum(norm_data, 1.0)
    xyz_data = base_xyz * overshoot[..., np.newaxis]

    # 4. Scale to target nits (100 nits = 1.0 in XYZ)
    xyz_data *= target_nits / 100.0

    # 5. Convert XYZ -> Target RGB (Linear)
    return np.dot(xyz_data, target_cs.matrix_XYZ_to_RGB.T)


def read_exr(file_path: str) -> np.ndarray:
    """Side effect: Reads a single-channel EXR file into a numpy array."""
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

    str_data = exr_file.channel(channel_name, Imath.PixelType(Imath.PixelType.FLOAT))
    return np.frombuffer(str_data, dtype=np.float32).copy().reshape((height, width))
