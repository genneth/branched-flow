import argparse
import sys
import os
import subprocess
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

def convert_to_hdr(input_file, output_file, target_nits=203.0, theme="grayscale", gamma=1.0, rotate=0, percentile=90.0):
    # 1. Load and Scale in Python
    print(f"Processing (HDR) {input_file}...")
    try:
        scaled_data = load_and_scale(input_file, target_nits, theme=theme, gamma=gamma, rotate=rotate, percentile=percentile)
    except Exception as e:
        print(f"Error processing EXR: {e}")
        sys.exit(1)
        
    # 2. Save Temp File
    temp_file = "temp_hdr_input.exr"
    try:
        save_temp_exr(scaled_data, temp_file)
    except Exception as e:
        print(f"Error saving temp EXR: {e}")
        sys.exit(1)

    # 3. Construct FFmpeg Command
    # We are providing Linear BT.2020 RGB in the EXR.
    # zscale needs to know:
    # - pin=bt2020 (Input Primaries)
    # - tin=linear (Input Transfer)
    # - p=bt2020 (Output Primaries - same)
    # - t=smpte2084 (Output Transfer - PQ)
    
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-i", temp_file,
        "-vf", "format=gbrpf32le,zscale=pin=bt2020:p=bt2020:tin=linear:t=smpte2084,zscale=m=bt2020nc,format=yuv420p10le",
        "-c:v", "libsvtav1",
        "-pix_fmt", "yuv420p10le",
        "-still-picture", "1",
        "-preset", "8",
        "-crf", "10",
        "-svtav1-params", "avif=1",
        # Metadata Signaling
        "-color_primaries", "bt2020",
        "-color_trc", "smpte2084",
        "-colorspace", "bt2020nc",
        output_file
    ]
    
    print("Running FFmpeg...")
    # print(" ".join(ffmpeg_cmd))
    
    try:
        subprocess.run(ffmpeg_cmd, check=True)
        print(f"\nSuccess! Saved to {output_file}")
    except subprocess.CalledProcessError as e:
        print(f"\nFFmpeg failed with error code {e.returncode}")
    except FileNotFoundError:
        print("\nError: 'ffmpeg' command not found.")
    finally:
        # 4. Cleanup
        if os.path.exists(temp_file):
            os.remove(temp_file)
def convert_to_sdr(input_file, output_file, theme="grayscale", gamma=1.0, rotate=0, percentile=90.0):
    # 1. Load and Scale in Python
    # For SDR, we map the anchor percentile to 100 nits (1.0 in FFmpeg linear).
    print(f"Processing (SDR) {input_file}...")
    try:
        scaled_data = load_and_scale(input_file, target_nits=100.0, theme=theme, gamma=gamma, rotate=rotate, percentile=percentile)
    except Exception as e:
        print(f"Error processing EXR: {e}")
        sys.exit(1)
        
    # 2. Save Temp File
    temp_file = "temp_sdr_input.exr"
    try:
        save_temp_exr(scaled_data, temp_file)
    except Exception as e:
        print(f"Error saving temp EXR: {e}")
        sys.exit(1)

    # 3. Construct FFmpeg Command
    # Convert Linear BT.2020 -> sRGB PNG
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-i", temp_file,
        "-vf", "format=gbrpf32le,zscale=pin=bt2020:p=bt709:tin=linear:t=iec61966-2-1,format=rgb24",
        output_file
    ]
    
    print("Running FFmpeg...")
    try:
        subprocess.run(ffmpeg_cmd, check=True)
        print(f"\nSuccess! Saved to {output_file}")
    except subprocess.CalledProcessError as e:
        print(f"\nFFmpeg failed with error code {e.returncode}")
    except FileNotFoundError:
        print("\nError: 'ffmpeg' command not found.")
    finally:
        # 4. Cleanup
        if os.path.exists(temp_file):
            os.remove(temp_file)

def main():
    parser = argparse.ArgumentParser(description="Convert EXR to true HDR AVIF or SDR PNG using FFmpeg.")
    parser.add_argument("input", help="Input EXR file path")
    parser.add_argument("--output", "-o", help="Output file path")
    parser.add_argument("--sdr", action="store_true", help="Output SDR PNG instead of HDR AVIF.")
    parser.add_argument("--nits", type=float, default=203.0, help="Target brightness in nits for the specified percentile (HDR only, default: 203.0).")
    parser.add_argument("--theme", help="Color theme to apply (fire, ocean, viridis, sunset, grayscale).")
    parser.add_argument("--gamma", type=float, default=1.0, help="Gamma applied to index before theme lookup (default: 1.0 = Linear). Use 2.2 for more visible midtones.")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate image counter-clockwise by degrees.")
    parser.add_argument("--percentile", type=float, default=90.0, help="Percentile of intensity to map to the white point (default: 90.0).")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    output_path = args.output
    if not output_path:
        base, _ = os.path.splitext(args.input)
        output_path = base + (".png" if args.sdr else ".avif")
    
    if args.sdr:
        convert_to_sdr(args.input, output_path, args.theme or "grayscale", args.gamma, args.rotate, args.percentile)
    else:
        convert_to_hdr(args.input, output_path, args.nits, args.theme or "grayscale", args.gamma, args.rotate, args.percentile)

if __name__ == "__main__":
    main()
