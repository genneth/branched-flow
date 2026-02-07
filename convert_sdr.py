"""
Convert a raw simulation EXR to an 8-bit sRGB PNG for standard displays.

This is the simplest output path: percentile-normalize, apply color theme,
encode with the sRGB OETF (gamma ≈ 2.2), quantize to 8-bit, and embed an
ICC profile so that color-managed viewers render it correctly.
"""

import argparse
import sys
import os
import numpy as np
import colour
from PIL import Image
from conversion_utils import apply_scaling_and_theme, get_srgb_profile, read_exr


def main():
    parser = argparse.ArgumentParser(description="Convert EXR to SDR PNG (sRGB).")
    parser.add_argument("input", help="Input EXR file path")
    parser.add_argument("--output", "-o", help="Output PNG file path")
    parser.add_argument(
        "--theme",
        default="fire",
        help="Color theme to apply (fire, ocean, viridis, sunset, grayscale).",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Rotate image counter-clockwise by degrees.",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=98.0,
        help="Percentile of intensity to map to the white point (default: 98.0 for SDR).",
    )

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    output_path = args.output
    if not output_path:
        base, _ = os.path.splitext(args.input)
        output_path = base + ".png"

    print(f"Loading {args.input}...")
    try:
        data = read_exr(args.input)
        if args.rotate > 0:
            data = np.rot90(data, args.rotate // 90)

        print("Applying theme and scaling...")
        # 100 nits = SDR reference white; anything above is clipped below.
        processed_data = apply_scaling_and_theme(
            data,
            target_nits=100.0,
            theme=args.theme,
            percentile=args.percentile,
            target_cs=colour.RGB_COLOURSPACES["sRGB"],
        )

        # Clamp highlights that exceed SDR range (HDR overshoot has nowhere to go).
        srgb_linear = np.clip(processed_data, 0, 1)

        # sRGB OETF: linear → perceptual (≈ gamma 2.2). Must happen *before*
        # quantization so that 8-bit steps are perceptually uniform.
        print("Applying sRGB Encoding...")
        img_data = colour.cctf_encoding(srgb_linear)
        img_uint8 = (img_data * 255).astype(np.uint8)

        print(f"Saving to {output_path}...")
        srgb_profile = get_srgb_profile()
        kwargs = {}
        if srgb_profile:
            kwargs["icc_profile"] = srgb_profile

        Image.fromarray(img_uint8).save(output_path, **kwargs)
        print("Done.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
