import argparse
import sys
import os
import numpy as np
import colour
from PIL import Image
from conversion_utils import load_and_scale

def convert_to_sdr(input_file, output_file, theme="grayscale", gamma=2.2, rotate=0, percentile=99.9):
    # 1. Load and Scale in Python
    # SDR Mode: Map anchor to 100 nits (1.0). Default Gamma 2.2.
    print(f"Processing (SDR) {input_file}...")
    try:
        # data is Linear BT.2020 RGB (H, W, 3)
        data = load_and_scale(input_file, target_nits=100.0, theme=theme, gamma=gamma, rotate=rotate, percentile=percentile)
    except Exception as e:
        print(f"Error processing EXR: {e}")
        sys.exit(1)

    print("Converting Color Space (BT.2020 -> sRGB)...")
    # Convert Linear BT.2020 -> Linear sRGB
    # We strictly use the color matrices here.
    srgb_linear = colour.RGB_to_RGB(
        data, 
        input_colourspace=colour.RGB_COLOURSPACES['ITU-R BT.2020'], 
        output_colourspace=colour.RGB_COLOURSPACES['sRGB']
    )
    
    # Clip to [0, 1] for SDR display
    srgb_linear = np.clip(srgb_linear, 0, 1)
    
    # Apply Gamma (Encoding)
    # Using simple power law to match the project's aesthetic controls
    if gamma != 1.0:
        print(f"Applying Gamma {gamma}...")
        img_data = np.power(srgb_linear, 1.0 / gamma)
    else:
        img_data = srgb_linear
    
    # Quantize to 8-bit
    img_uint8 = (img_data * 255).astype(np.uint8)
    
    print(f"Saving to {output_file}...")
    try:
        Image.fromarray(img_uint8).save(output_file)
        print("Done.")
    except Exception as e:
        print(f"Error saving image: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Convert EXR to SDR PNG (sRGB).")
    parser.add_argument("input", help="Input EXR file path")
    parser.add_argument("--output", "-o", help="Output PNG file path")
    parser.add_argument("--theme", default="fire", help="Color theme to apply (fire, ocean, viridis, sunset, grayscale).")
    parser.add_argument("--gamma", type=float, default=2.2, help="Gamma applied to index before theme lookup (default: 2.2).")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate image counter-clockwise by degrees.")
    parser.add_argument("--percentile", type=float, default=99.9, help="Percentile of intensity to map to the white point (default: 99.9 for SDR).")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    output_path = args.output
    if not output_path:
        base, _ = os.path.splitext(args.input)
        output_path = base + ".png"
    
    convert_to_sdr(args.input, output_path, args.theme, args.gamma, args.rotate, args.percentile)

if __name__ == "__main__":
    main()
