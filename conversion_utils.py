import numpy as np
import OpenEXR
import Imath
import colour
import os

# Pre-defined aesthetic themes.
# Each theme is a list of tuples: (normalized_position, (L, a, b))
# Positions must be sorted 0.0 -> 1.0. 
# Colors are in Oklab space: L [0, 1], a/b usually [-0.4, 0.4].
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
    """
    Returns the bytes of a standard sRGB ICC profile using Pillow's ImageCms.
    This is cross-platform and does not depend on system files.
    """
    try:
        from PIL import ImageCms
        profile = ImageCms.createProfile("sRGB")
        # Wrap the core profile in ImageCmsProfile to access tobytes()
        return ImageCms.ImageCmsProfile(profile).tobytes()
    except Exception as e:
        print(f"Warning: Could not generate sRGB profile: {e}")
        return None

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

def read_exr(file_path: str) -> np.ndarray:
    """Reads a single-channel EXR file and returns a float32 numpy array."""
    if not OpenEXR.isOpenExrFile(file_path):
        raise ValueError(f"File {file_path} is not an EXR file.")

    exr_file = OpenEXR.InputFile(file_path)
    header = exr_file.header()
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    # Check for Y channel or R channel
    channels = header['channels'].keys()
    if 'Y' in channels:
        channel_name = 'Y'
    elif 'R' in channels: 
        channel_name = 'R'
    else:
        channel_name = list(channels)[0]

    float_type = Imath.PixelType(Imath.PixelType.FLOAT)
    str_data = exr_file.channel(channel_name, float_type)
    
    return np.frombuffer(str_data, dtype=np.float32).copy().reshape((height, width))

def robust_normalize(data: np.ndarray, percentile: float = 98.0) -> tuple[np.ndarray, float]:
    """
    Normalizes data based on a high percentile to handle infinite singularities.
    Returns (normalized_data, peak_value).
    """
    valid_pixels = data[data > 0]
    if valid_pixels.size == 0:
        peak_val = 1.0
    else:
        peak_val = np.percentile(valid_pixels, percentile)
    
    # Avoid division by zero
    if peak_val <= 0:
        peak_val = 1.0
        
    return data / peak_val, peak_val

def load_and_scale(file_path, target_nits=203.0, percentile=98.0, theme: str = "grayscale", rotate: int = 0, target_cs: object = None):
    """
    Loads an EXR, robustly normalizes it, applies an aesthetic theme, and scales to target brightness.
    Returns Linear data in the requested color space (defaults to CIE XYZ).
    """
    # 1. Load
    data = read_exr(file_path)
    
    # Apply rotation if requested (k=1 is 90 deg counter-clockwise)
    if rotate > 0:
        k = rotate // 90
        print(f"Rotating image by {rotate} degrees (k={k})...")
        data = np.rot90(data, k=k)
    
    # 2. Normalize
    norm_data, peak_val = robust_normalize(data, percentile)
    print(f"{percentile}th percentile intensity: {peak_val:.4f}")
    
    # Unified Theme Logic
    if not theme:
        theme = "grayscale"

    print(f"Applying theme: {theme}")
    
    # 3. Theme Lookup (Linear mapping from density to theme position)
    lookup_index = np.clip(norm_data, 0, 1)
    base_xyz = get_theme_xyz(lookup_index, theme)
    
    # 4. Handle HDR Highlights (Luminance Scaling)
    # If the pixel was brighter than peak_val (norm_data > 1.0), 
    # we scale the XYZ linearly. This preserves chromaticity while increasing luminance (Y).
    overshoot = np.maximum(norm_data, 1.0)
    
    # Broadcast multiply: (H, W, 1) * (H, W, 3)
    xyz_data = base_xyz * overshoot[..., np.newaxis]
    
    # Scale to Target Nits
    # If the theme's "white" is Y=1.0, that corresponds to SDR white (100 nits).
    # We want peak to be target_nits.
    scale_factor = target_nits / 100.0
    xyz_data *= scale_factor
    
    # 5. Convert to Target Color Space (Linear)
    if target_cs is not None and target_cs != "XYZ":
        print(f"Converting XYZ -> {target_cs.name} (Linear)")
        # Perform matrix transformation only to keep data Linear.
        M = target_cs.matrix_XYZ_to_RGB
        out_data = np.dot(xyz_data, M.T)
    else:
        out_data = xyz_data
    
    print(f"Final Peak Brightness (Max Channel): {out_data.max():.2f}")
    
    return out_data

def save_temp_exr(data, file_path):
    # data is (Height, Width, 3) RGB
    height, width, channels = data.shape
    
    header = OpenEXR.Header(width, height)
    header["channels"] = {
        "R": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
        "G": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
        "B": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
    }
    
    # We must convert back to bytes
    r_data = data[:, :, 0].astype(np.float32).tobytes()
    g_data = data[:, :, 1].astype(np.float32).tobytes()
    b_data = data[:, :, 2].astype(np.float32).tobytes()
    
    exr = OpenEXR.OutputFile(file_path, header)
    exr.writePixels({"R": r_data, "G": g_data, "B": b_data})
    exr.close()
