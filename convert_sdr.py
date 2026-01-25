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

    # --- Convert to SDR ---
    print(f"Loading {args.input}...")
    try:
        data = read_exr(args.input)
        if args.rotate > 0:
            data = np.rot90(data, args.rotate // 90)

        print("Applying theme and scaling...")
        # Apply scaling and theme (Pure)
        # SDR Mode: Map anchor to 100 nits (1.0).
        processed_data = apply_scaling_and_theme(
            data,
            target_nits=100.0,
            theme=args.theme,
            percentile=args.percentile,
            target_cs=colour.RGB_COLOURSPACES["sRGB"],
        )

        # Clip to [0, 1] for SDR display
        srgb_linear = np.clip(processed_data, 0, 1)

        # Apply sRGB Encoding (CCTF)
        print("Applying sRGB Encoding...")
        img_data = colour.cctf_encoding(srgb_linear)

        # Quantize to 8-bit
        img_uint8 = (img_data * 255).astype(np.uint8)

        print(f"Saving to {output_path}...")
        # Embed sRGB ICC profile if available
        srgb_profile = get_srgb_profile()
        kwargs = {}
        if srgb_profile:
            print("Embedding sRGB ICC profile...")
            kwargs["icc_profile"] = srgb_profile

        Image.fromarray(img_uint8).save(output_path, **kwargs)
        print("Done.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
