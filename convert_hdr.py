import argparse
import sys
import os
import subprocess
from conversion_utils import load_and_scale, save_temp_exr

def convert_to_hdr(input_file, output_file, target_nits=203.0, theme="grayscale", rotate=0, percentile=98.0):
    # 1. Load and Scale in Python
    # HDR Mode: Fixed Gamma 1.0 (Linear Physics)
    print(f"Processing (HDR) {input_file}...")
    try:
        scaled_data = load_and_scale(input_file, target_nits, theme=theme, gamma=1.0, rotate=rotate, percentile=percentile)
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
    parser = argparse.ArgumentParser(description="Convert EXR to true HDR AVIF (PQ/BT.2020).")
    parser.add_argument("input", help="Input EXR file path")
    parser.add_argument("--output", "-o", help="Output AVIF file path")
    parser.add_argument("--nits", type=float, default=203.0, help="Target brightness in nits for the specified percentile (default: 203.0, typical Diffuse White).")
    parser.add_argument("--theme", default="fire", help="Color theme to apply (fire, ocean, viridis, sunset, grayscale).")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate image counter-clockwise by degrees.")
    parser.add_argument("--percentile", type=float, default=98.0, help="Percentile of intensity to map to the target nits (default: 98.0 for HDR).")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    output_path = args.output
    if not output_path:
        base, _ = os.path.splitext(args.input)
        output_path = base + ".avif"
    
    convert_to_hdr(args.input, output_path, args.nits, args.theme, args.rotate, args.percentile)

if __name__ == "__main__":
    main()