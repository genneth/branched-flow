import argparse
import sys
import os
import subprocess
import numpy as np
import imagecodecs
import colour
from conversion_utils import load_and_scale, save_temp_exr

def convert_to_avif(input_file, output_file, target_nits=203.0, theme="grayscale", rotate=0, percentile=98.0):
    # 1. Load and Scale in Python
    # HDR Mode: Fixed Gamma 1.0 (Linear Physics)
    print(f"Processing (AVIF HDR) {input_file}...")
    try:
        scaled_data = load_and_scale(
            input_file, 
            target_nits, 
            theme=theme, 
            rotate=rotate, 
            percentile=percentile,
            target_cs=colour.RGB_COLOURSPACES['ITU-R BT.2020']
        )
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

    # 3. Define HDR Metadata for Signaling
    # BT.2020 Primaries
    primaries = "G(0.170,0.797)B(0.131,0.046)R(0.708,0.292)WP(0.3127,0.3290)"
    # Luminance: L(max, min). We match target_nits for max.
    luminance = f"L({target_nits},0.0001)" 
    mastering_display_str = f"{primaries}{luminance}"
    # Content Light Level: MaxCLL, MaxFALL (Approximate MaxFALL as 1/2 of MaxCLL for now)
    content_light_str = f"{int(target_nits)},{int(target_nits/2)}"

    svt_params = (
        "avif=1:"
        "enable-hdr=1:"
        f"mastering-display={mastering_display_str}:"
        f"content-light={content_light_str}:"
        "color-primaries=9:"
        "transfer-characteristics=16:"
        "matrix-coefficients=9"
    )

    # 4. Construct FFmpeg Command
    # We are providing Linear BT.2020 RGB in the EXR.
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-i", temp_file,
        "-vf", "format=gbrpf32le,zscale=pin=bt2020:p=bt2020:tin=linear:t=smpte2084,zscale=m=bt2020nc,format=yuv420p10le",
        "-c:v", "libsvtav1",
        "-pix_fmt", "yuv420p10le",
        "-still-picture", "1",
        "-preset", "8",
        "-crf", "10",
        "-svtav1-params", svt_params,
        # Container-level Metadata Signaling
        "-color_primaries", "bt2020",
        "-color_trc", "smpte2084",
        "-colorspace", "bt2020nc",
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

def convert_to_ultrahdr(input_file, output_file, target_nits=203.0, theme="fire", rotate=0, percentile=98.0):
    try:
        # 1. Generate HDR Version (Linear BT.2020, Scaled where 1.0 = 100 nits)
        print(f"Processing (Ultra HDR) {input_file}...")
        print(f"Target Peak Brightness: {target_nits} nits")
        
        hdr_data = load_and_scale(
            input_file, 
            target_nits=target_nits, 
            theme=theme, 
            rotate=rotate, 
            percentile=percentile,
            target_cs=colour.RGB_COLOURSPACES['ITU-R BT.2020']
        )
        
        # 2. Prepare Data for imagecodecs (RGBA float16)
        height, width, channels = hdr_data.shape
        rgba_data = np.zeros((height, width, 4), dtype=np.float16)
        
        # Copy RGB channels
        rgba_data[..., 0:3] = hdr_data.astype(np.float16)
        # Set Alpha to 1.0
        rgba_data[..., 3] = 1.0

        print(f"Encoding Ultra HDR (Size: {width}x{height})...")
        
        # 3. Encode using imagecodecs
        # We assume the input data where 1.0 = SDR White (100 nits).
        # We specify BT.2100 (BT.2020 primaries) and Linear Transfer.
        encoded_jpeg = imagecodecs.ultrahdr_encode(
            rgba_data,
            gamut=imagecodecs.ULTRAHDR.CG.BT_2100,
            transfer=imagecodecs.ULTRAHDR.CT.LINEAR
        )
        
        # 4. Save
        with open(output_file, "wb") as f:
            f.write(encoded_jpeg)
            
        print(f"\nSuccess! Ultra HDR JPEG saved to {output_file}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Convert EXR to HDR (generates both AVIF and UltraHDR JPEG).")
    parser.add_argument("input", help="Input EXR file path")
    parser.add_argument("--nits", type=float, default=203.0, help="Target brightness in nits for the specified percentile (default: 203.0).")
    parser.add_argument("--theme", default="fire", help="Color theme to apply.")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate image counter-clockwise by degrees.")
    parser.add_argument("--percentile", type=float, default=98.0, help="Percentile of intensity to map to the target nits (default: 98.0).")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    # Derive base output filename from input
    base_name, _ = os.path.splitext(args.input)
    
    output_avif = base_name + ".avif"
    output_jpg = base_name + ".jpg"

    print("=== Starting Dual Format HDR Conversion ===")
    
    # 1. Convert to AVIF
    convert_to_avif(args.input, output_avif, args.nits, args.theme, args.rotate, args.percentile)
    
    print("-" * 40)
    
    # 2. Convert to UltraHDR JPEG
    convert_to_ultrahdr(args.input, output_jpg, args.nits, args.theme, args.rotate, args.percentile)
    
    print("=== All Conversions Complete ===")

if __name__ == "__main__":
    main()
