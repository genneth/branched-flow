"""
Convert a raw simulation EXR to HDR display formats (AVIF + UltraHDR JPEG).

Two formats are produced because HDR support is fragmented across platforms:

- **AVIF** uses BT.2020 primaries and PQ encoding. Requires FFmpeg with
  zscale and libsvtav1.
- **UltraHDR JPEG** (Display P3 gamut / linear transfer): Google's gain-map
  format for Android and recent Chrome builds. Falls back gracefully to an SDR
  JPEG on non-HDR viewers.

AVIF targets BT.2020 to take advantage of the wider gamut on HDR displays.
UltraHDR uses Display P3 because libultrahdr's internal tone mapper
unconditionally converts the SDR base image to Display P3 — feeding P3 input
makes that conversion an identity and avoids a subtle hue shift from the
BT.709→P3 matrix applied across the gain map boundary.
"""

import argparse
import sys
import os
import subprocess
import tempfile
import numpy as np
import imagecodecs
import colour
import OpenEXR
import Imath
from conversion_utils import apply_scaling_and_theme, read_exr, THEMES


def main() -> None:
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
    parser.add_argument(
        "--theme", default="fire", choices=list(THEMES), help="Color theme to apply."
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
        help="Percentile of intensity to map to the target nits (default: 98.0).",
    )

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    base_name, _ = os.path.splitext(args.input)
    output_avif = base_name + ".avif"
    output_jpg = base_name + ".jpg"

    failed = False
    print(f"Loading {args.input}...")
    try:
        data = read_exr(args.input)
        if args.rotate > 0:
            data = np.rot90(data, args.rotate // 90)
    except Exception as e:
        print(f"Error loading EXR: {e}")
        sys.exit(1)

    # --- AVIF (BT.2020 / PQ) ---
    print("Processing (AVIF HDR)...")
    try:
        scaled_data = apply_scaling_and_theme(
            data,
            args.nits,
            theme=args.theme,
            percentile=args.percentile,
            target_cs=colour.RGB_COLOURSPACES["ITU-R BT.2020"],
        )

        # FFmpeg reads from disk, so we write a temp EXR with the themed,
        # BT.2020 linear-light data for it to PQ-encode.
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

        # SMPTE ST 2086 mastering display metadata — BT.2020 primaries and
        # white point (D65). Players use this to tone-map when the display
        # can't reach the mastering peak.
        primaries = "G(0.170,0.797)B(0.131,0.046)R(0.708,0.292)WP(0.3127,0.3290)"
        luminance = f"L({args.nits},0.0001)"
        mastering_display_str = f"{primaries}{luminance}"
        # MaxCLL = peak nits; MaxFALL = average frame brightness, estimated at
        # half of peak since the image is mostly dark background with bright branches.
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

        # FFmpeg filter chain explanation:
        #   1. format=gbrpf32le       — interpret input as float32 planar RGB
        #   2. zscale tin=linear:t=smpte2084 — apply PQ (perceptual quantizer)
        #      transfer from linear light, staying in BT.2020 primaries
        #   3. zscale m=bt2020nc      — set YCbCr matrix for 4:2:0 chroma subsampling
        #   4. format=yuv420p10le     — 10-bit 4:2:0, the standard HDR container format
        ffmpeg_options = [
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
            "10",  # near-lossless; the image is already small (still picture)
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

        # Keep the intermediate alongside the output, with a unique name per run.
        with tempfile.NamedTemporaryFile(
            dir=os.path.dirname(output_avif) or ".",
            suffix=".exr",
            delete_on_close=False,
        ) as temp:
            temp.close()
            exr = OpenEXR.OutputFile(temp.name, header)
            try:
                exr.writePixels({"R": r_data, "G": g_data, "B": b_data})
            finally:
                exr.close()
            subprocess.run(
                ["ffmpeg", "-y", "-i", temp.name, *ffmpeg_options], check=True
            )
        print(f"Success! Saved to {output_avif}")
    except Exception as e:
        failed = True
        print(f"Error converting to AVIF: {e}", file=sys.stderr)

    print("-" * 40)

    # --- UltraHDR JPEG (Display P3 / linear, gain-map) ---
    try:
        print("Processing (Ultra HDR)...")
        # libultrahdr unconditionally converts the SDR base image to Display P3
        # internally (jpegr.cpp toneMap()). If we feed BT.709, it applies a
        # BT.709→P3 matrix, and the gain map is computed across that gamut
        # boundary — reconstruction in Chrome doesn't perfectly invert it,
        # causing a subtle hue shift. Providing P3 input makes the internal
        # gamut conversion an identity, eliminating the mismatch.
        hdr_data = apply_scaling_and_theme(
            data,
            target_nits=args.nits,
            theme=args.theme,
            percentile=args.percentile,
            target_cs=colour.RGB_COLOURSPACES["Display P3"],
        )

        # ultrahdr_encode expects RGBA float16 — the alpha channel is unused
        # but required by the API.
        height, width, _ = hdr_data.shape
        rgba_data = np.zeros((height, width, 4), dtype=np.float16)
        rgba_data[..., 0:3] = hdr_data.astype(np.float16)
        rgba_data[..., 3] = 1.0

        print("Encoding Ultra HDR...")
        encoded_jpeg = imagecodecs.ultrahdr_encode(
            rgba_data,
            gamut=imagecodecs.ULTRAHDR.CG.DISPLAY_P3,
            transfer=imagecodecs.ULTRAHDR.CT.LINEAR,
        )

        with open(output_jpg, "wb") as f:
            f.write(encoded_jpeg)
        print(f"Success! Ultra HDR JPEG saved to {output_jpg}")

    except Exception as e:
        failed = True
        print(f"Error converting to Ultra HDR JPEG: {e}", file=sys.stderr)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
