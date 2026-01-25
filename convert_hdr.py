import argparse
import sys
import os
import subprocess
import numpy as np
import imagecodecs
import colour
import OpenEXR
import Imath
from conversion_utils import apply_scaling_and_theme, read_exr


def main():
    parser = argparse.ArgumentParser(
        description="Convert EXR to HDR (generates both AVIF and UltraHDR JPEG)."
    )
    parser.add_argument("input", help="Input EXR file path")
    parser.add_argument(
        "--nits",
        type=float,
        default=203.0,
        help="Target brightness in nits for the specified percentile (default: 203.0).",
    )
    parser.add_argument("--theme", default="fire", help="Color theme to apply.")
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
        help="Percentile of intensity to map to the target nits (default: 98.0).",
    )

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    # Derive base output filename from input
    base_name, _ = os.path.splitext(args.input)
    output_avif = base_name + ".avif"
    output_jpg = base_name + ".jpg"

    print("=== Starting Dual Format HDR Conversion ===")

    # Load and Pre-process (Side Effect)
    print(f"Loading {args.input}...")
    try:
        data = read_exr(args.input)
        if args.rotate > 0:
            data = np.rot90(data, args.rotate // 90)
    except Exception as e:
        print(f"Error loading EXR: {e}")
        sys.exit(1)

    # --- 1. Convert to AVIF ---
    print("Processing (AVIF HDR)...")
    try:
        # Apply scaling and theme (Pure)
        scaled_data = apply_scaling_and_theme(
            data,
            args.nits,
            theme=args.theme,
            percentile=args.percentile,
            target_cs=colour.RGB_COLOURSPACES["ITU-R BT.2020"],
        )

        # Save Temp File (Side Effect)
        temp_file = "temp_hdr_input.exr"
        height, width, _ = scaled_data.shape
        header = OpenEXR.Header(width, height)
        header["channels"] = {
            "R": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
            "G": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
            "B": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
        }
        r_data = scaled_data[:, :, 0].astype(np.float32).tobytes()
        g_data = scaled_data[:, :, 1].astype(np.float32).tobytes()
        b_data = scaled_data[:, :, 2].astype(np.float32).tobytes()

        exr = OpenEXR.OutputFile(temp_file, header)
        exr.writePixels({"R": r_data, "G": g_data, "B": b_data})
        exr.close()

        # Define HDR Metadata
        primaries = "G(0.170,0.797)B(0.131,0.046)R(0.708,0.292)WP(0.3127,0.3290)"
        luminance = f"L({args.nits},0.0001)"
        mastering_display_str = f"{primaries}{luminance}"
        content_light_str = f"{int(args.nits)},{int(args.nits / 2)}"

        svt_params = (
            "avif=1:"
            "enable-hdr=1:"
            f"mastering-display={mastering_display_str}:"
            f"content-light={content_light_str}:"
            "color-primaries=9:"
            "transfer-characteristics=16:"
            "matrix-coefficients=9"
        )

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            temp_file,
            "-vf",
            "format=gbrpf32le,zscale=pin=bt2020:p=bt2020:tin=linear:t=smpte2084,zscale=m=bt2020nc,format=yuv420p10le",
            "-c:v",
            "libsvtav1",
            "-pix_fmt",
            "yuv420p10le",
            "-still-picture",
            "1",
            "-preset",
            "8",
            "-crf",
            "10",
            "-svtav1-params",
            svt_params,
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            output_avif,
        ]

        print("Running FFmpeg...")
        subprocess.run(ffmpeg_cmd, check=True)
        print(f"Success! Saved to {output_avif}")
    except Exception as e:
        print(f"Error converting to AVIF: {e}")
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    print("-" * 40)

    # --- 2. Convert to UltraHDR JPEG ---
    try:
        print("Processing (Ultra HDR)...")
        # Apply scaling and theme (Pure)
        hdr_data = apply_scaling_and_theme(
            data,
            target_nits=args.nits,
            theme=args.theme,
            percentile=args.percentile,
            target_cs=colour.RGB_COLOURSPACES["ITU-R BT.2020"],
        )

        height, width, _ = hdr_data.shape
        rgba_data = np.zeros((height, width, 4), dtype=np.float16)
        rgba_data[..., 0:3] = hdr_data.astype(np.float16)
        rgba_data[..., 3] = 1.0

        print("Encoding Ultra HDR...")
        encoded_jpeg = imagecodecs.ultrahdr_encode(
            rgba_data,
            gamut=imagecodecs.ULTRAHDR.CG.BT_2100,
            transfer=imagecodecs.ULTRAHDR.CT.LINEAR,
        )

        with open(output_jpg, "wb") as f:
            f.write(encoded_jpeg)
        print(f"Success! Ultra HDR JPEG saved to {output_jpg}")

    except Exception as e:
        print(f"Error converting to UltraHDR: {e}")

    print("=== All Conversions Complete ===")


if __name__ == "__main__":
    main()
