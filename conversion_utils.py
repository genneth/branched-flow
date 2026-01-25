import numpy as np
import OpenEXR
import Imath
import colour
from rendering import get_theme_xyz

def load_and_scale(file_path, target_nits=203.0, percentile=90.0, theme: str = "grayscale", gamma: float = 1.0, rotate: int = 0):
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
    
    # Raw linear intensity data
    data = np.frombuffer(str_data, dtype=np.float32).copy().reshape((height, width))
    
    # Apply rotation if requested (k=1 is 90 deg counter-clockwise)
    if rotate > 0:
        k = rotate // 90
        print(f"Rotating image by {rotate} degrees (k={k})...")
        data = np.rot90(data, k=k)
    
    # Analyze percentile
    valid_pixels = data[data > 0]
    if valid_pixels.size == 0:
        peak_val = 1.0
    else:
        peak_val = np.percentile(valid_pixels, percentile)
    
    print(f"{percentile}th percentile intensity: {peak_val:.4f}")
    
    # Unified Theme Logic (treats "grayscale" as just another theme)
    if not theme:
        theme = "grayscale"

    print(f"Applying theme: {theme} (Gamma: {gamma})")
    
    # Normalize to 0..1 based on peak_val
    norm_data = data / peak_val
    
    # 1. Determine Color (Chrominance + Base Luminance)
    # We clip the index to 0..1 because the theme is only defined in that range.
    lookup_index = np.clip(norm_data, 0, 1)
    
    # Apply Gamma for perceptual distribution across the colormap
    if gamma != 1.0:
        perceptual_index = np.power(lookup_index, 1.0 / gamma)
    else:
        perceptual_index = lookup_index
    
    # Get Linear BT.2020 RGB [0..1] (roughly) for the base range
    # We use shared logic from rendering.py to get XYZ, then convert to BT.2020 here.
    base_xyz = get_theme_xyz(perceptual_index, theme)
    base_rgb = colour.XYZ_to_RGB(base_xyz, colour.RGB_COLOURSPACES['ITU-R BT.2020'])
    
    # 2. Handle HDR Highlights (Luminance Scaling)
    # If the pixel was brighter than peak_val (norm_data > 1.0), 
    # we scale the max theme color linearly. 
    # This preserves the chromaticity of the "hot" core but makes it brighter.
    overshoot = np.maximum(norm_data, 1.0)
    
    # Broadcast multiply: (H, W, 1) * (H, W, 3)
    rgb_data = base_rgb * overshoot[..., np.newaxis]
    
    # Now scale this to Target Nits.
    # If the theme's "white" is 1.0, that corresponds to SDR white (100 nits).
    # We want peak to be target_nits.
    scale_factor = target_nits / 100.0
    
    rgb_data *= scale_factor
    
    print(f"Final Peak Brightness: {rgb_data.max():.2f} nits")
    
    return rgb_data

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
    # Ensure data is float32
    r_data = data[:, :, 0].astype(np.float32).tobytes()
    g_data = data[:, :, 1].astype(np.float32).tobytes()
    b_data = data[:, :, 2].astype(np.float32).tobytes()
    
    exr = OpenEXR.OutputFile(file_path, header)
    exr.writePixels({"R": r_data, "G": g_data, "B": b_data})
    exr.close()
