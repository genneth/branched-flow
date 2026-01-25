import argparse
import sys
import os
import numpy as np
import colour
from PIL import Image
from conversion_utils import load_and_scale, get_srgb_profile

def convert_to_sdr(input_file, output_file, theme="grayscale", rotate=0, percentile=98.0):
    # 1. Load and Scale in Python
    # SDR Mode: Map anchor to 100 nits (1.0).
    print(f"Processing (SDR) {input_file}...")
    try:
        # Request Linear sRGB directly
        data = load_and_scale(
            input_file, 
            target_nits=100.0, 
            theme=theme, 
            rotate=rotate, 
            percentile=percentile,
            target_cs=colour.RGB_COLOURSPACES['sRGB']
        )
    except Exception as e:
        print(f"Error processing EXR: {e}")
        sys.exit(1)

    # data is now Linear sRGB
    
    # Clip to [0, 1] for SDR display
    # (Any HDR highlights that exceed 100 nits/1.0 are clipped here)
    srgb_linear = np.clip(data, 0, 1)
    
    # Apply sRGB Encoding (CCTF)
    # This applies the standard transfer function (roughly gamma 2.2 but correct for sRGB)
    print("Applying sRGB Encoding...")
    img_data = colour.cctf_encoding(srgb_linear)
    
    # Quantize to 8-bit
    img_uint8 = (img_data * 255).astype(np.uint8)
    
    print(f"Saving to {output_file}...")
    try:
        # Embed sRGB ICC profile if available
        srgb_profile = get_srgb_profile()
        kwargs = {}
        if srgb_profile:
            print("Embedding sRGB ICC profile...")
            kwargs["icc_profile"] = srgb_profile
            
        Image.fromarray(img_uint8).save(output_file, **kwargs)
        print("Done.")
    except Exception as e:
        print(f"Error saving image: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Convert EXR to SDR PNG (sRGB).")
    parser.add_argument("input", help="Input EXR file path")
    parser.add_argument("--output", "-o", help="Output PNG file path")
    parser.add_argument("--theme", default="fire", help="Color theme to apply (fire, ocean, viridis, sunset, grayscale).")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate image counter-clockwise by degrees.")
    parser.add_argument("--percentile", type=float, default=98.0, help="Percentile of intensity to map to the white point (default: 98.0 for SDR).")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    output_path = args.output
    if not output_path:
        base, _ = os.path.splitext(args.input)
        output_path = base + ".png"
    
    convert_to_sdr(args.input, output_path, args.theme, args.rotate, args.percentile)

if __name__ == "__main__":
    main()