# Contributing to Branched Flow

Start with the [rendering guide](README.md#render-your-first-image). Use
`uv sync --locked` to reproduce the environment and keep render outputs out of
Git. The README images live in [examples](examples/).

## Check a change

Run the formatting, lint and export checks on the CPU.

```sh
uv run ruff format --check .
uv run ruff check .
uv run python -m unittest test_convert_sdr test_convert_hdr
```

For simulation changes, run the full suite on a CUDA GPU.

```sh
uv run python -m unittest
```

The GPU test compares two runs of the same kernel with identical inputs.
They must agree bit for bit on the test machine. This check covers the
density array, so encoder metadata cannot affect the result.

## Working on the simulation

Coordinates are measured in pixels. The origin is at the top left, with
positive x to the right and positive y down. Arrays use `[y, x]` order.
Speed is in pixels per unit time and bias is in pixels per unit time squared.

1. In [main.py](main.py), `generate_potential` filters seeded Gaussian noise
   in Fourier space. The CPU normalises the field and computes its gradient.
   The requested caustic distance sets the field strength through a scaling
   estimate. The seed, drag and bias also affect where the first fold appears.
2. The CUDA kernel interpolates the force at each particle, updates velocity
   and then advances position using semi-implicit Euler. Each launch runs up
   to 50 steps. Particles outside the grid still move under bias and drag,
   which lets them return to the frame.
3. Each in-frame step adds `dt` to a float64 accumulator. Dividing by the
   particle count gives mean residence time per pixel. The EXR stores this
   field in one float32 channel named `Y`. Keep it independent of the palette.

## Working on colour

Add palettes to `THEMES` in [conversion_utils.py](conversion_utils.py). All
three commands read their choices from that table. Use increasing positions
from 0 to 1 and Oklab coordinates for each colour. Check the result on a
density ramp and an existing EXR.

For the black backgrounds in Cobalt, Kintsugi and Celadon, `_dark_palette`
uses two black stops at 0 and 0.012. It converts eight sRGB hex colours
to Oklab for the remaining stops. This keeps every density up to 1.2% of
the reference density black, regardless of the number of particles.

The selected percentile of positive densities maps to the last stop.
Brighter pixels lose chroma gradually and gain luminance in linear light.
The PNG exporter uses sRGB, the Ultra HDR JPEG encoder takes Display P3,
and the AVIF encoder uses BT.2020 with PQ. The simulation preview scales
to 150 nits and the PNG exporter uses 100 nits.

Use Python type annotations for new functions, including CUDA kernels.
When changing the export path, check that rotation and cropping still
preserve the overlapping pixels of two views of the same master.
