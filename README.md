# Branched Flow

A GPU particle simulation for making abstract art and wallpapers.

![One simulation in three palettes on pure black. From left to right, Cobalt, Kintsugi and Celadon.](examples/dark-palettes.jpg)

Particles travel through a smooth random landscape. Small deflections bring
neighbouring paths together, forming bright folds called *caustics*. Each pixel
records how long particles spent there. Save that density map once, then explore
different colours, exposures and crops without running the simulation again.
The [foldable wallpaper recipe](#make-a-wallpaper-for-a-folding-phone) reproduces
all three images above.

## Render your first image

Use Linux, [uv](https://docs.astral.sh/uv/) and a Turing or newer NVIDIA GPU
with a [CUDA 13 compatible driver](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html).
The Python environment includes the CUDA libraries.

```sh
uv sync --locked
uv run python main.py --output flow.png
uv run python convert_sdr.py flow.exr --theme sunset -o sunset.png
```

Open `flow.png` for a bright preview and `sunset.png` for the same paths in a
different palette. Keep `flow.exr` to make more versions. To skip the preview,
give `main.py` an output name ending in `.exr`.

![A narrow beam splitting into fine red and orange branches](examples/branched_flow.jpg)

## Make a wallpaper for a folding phone

![Porcelain wallpaper shown on the cover and inner displays of a Find N6](examples/find-n6.jpg)

One image can cover both screens. Use the widest display's width and the
tallest display's height. For the [OPPO Find N6](https://www.oppo.com/en/smartphones/series-find-n/find-n6/specs/)
that gives a 2248 × 2616 canvas. The simulation starts at the left edge, so
swap those dimensions and rotate the result a quarter turn. This puts the
source at the bottom and leaves room for the clock.

```sh
uv run python main.py --width 2616 --height 2248 --seed 5562 \
  --particles 1000000 --mean_angle 0.25 --angle_spread 0.65 --source_spread 0 \
  --corr_len 420 --caustic_fraction 0.66 --bias_x -0.00028 --bias_y -0.00008 \
  --friction 0.00012 --total_time 4500 --output porcelain.exr

uv run python convert_sdr.py porcelain.exr --rotate 90 --theme porcelain \
  --percentile 98.25 -o porcelain.png
```

### Try a black background

Reuse `porcelain.exr` to draw the same folds in blue and vermilion, gold or
jade. These palettes keep the faintest traces at pure black (`#000000`).
The PNGs below use the same dimensions as the cream version.

```sh
uv run python convert_sdr.py porcelain.exr --rotate 90 --theme cobalt \
  --percentile 98.25 -o cobalt.png
uv run python convert_sdr.py porcelain.exr --rotate 90 --theme kintsugi \
  --percentile 97.5 -o kintsugi.png
uv run python convert_sdr.py porcelain.exr --rotate 90 --theme celadon \
  --percentile 98.25 -o celadon.png
```

Set any of the PNGs as a static wallpaper and use the phone's wallpaper
colour picker to choose system accents. The clocks and controls above are mockups.

To preview each screen separately, add `--crop 1140 2616` for the cover or
`--crop 2248 2480` for the inner display. Give each PNG its own output name.
The exporter sets exposure from the full image before taking a centred crop,
so overlapping pixels have identical colours.

## Find a pattern you like

For a quick draft, replace `--particles 1000000` with `--particles 19000 --dt 0.9`.
Keep the resolution fixed while trying seeds. Changing the grid generates a
different landscape even with the same seed.

Once you like the composition, raise the particle count to smooth out noise
and return to `--dt 0.1` for finer integration. The simulation normalises by
particle count, so you can keep the same exposure. A larger time step can
shift fine branches. For a closer preview, vary only the particle count.

| Control | Effect |
| --- | --- |
| `--seed` | Chooses the random landscape and starting trajectories. |
| `--angle_spread` | Widens the fan of initial directions as it increases. |
| `--corr_len` | Smooths the landscape as it increases. |
| `--n_sources` | Places more emitters along the starting edge. |
| `--theme` | Changes the palette. Run `uv run python convert_sdr.py --help` to list all choices. |
| `--percentile` | Sets which density reaches the end of the palette. Lower values bring out faint paths. |

## Export formats

| Command | Output |
| --- | --- |
| `uv run python main.py --output flow.exr` | Single-channel, 32-bit OpenEXR density map |
| `uv run python convert_sdr.py flow.exr` | 8-bit sRGB PNG |
| `uv run python convert_hdr.py flow.exr` | Ultra HDR JPEG with a gain map and 10-bit PQ AVIF |

AVIF encoding requires FFmpeg with `zscale` and `libsvtav1`. The HDR command
attempts both formats, keeps successful exports and exits with a nonzero
status if either fails.

Run any script with `--help` for the full list of options. See
[Contributing](CONTRIBUTING.md) for the simulation, colour pipeline and tests.
