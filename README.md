# Branched Flow

Simulating the beautiful physics of random focusing.

![Branched Flow Art](branched_flow.jpg)

Particles propagating through a weakly correlated random potential naturally focus into intense "caustics" or branches. This project uses GPU acceleration (Numba/CUDA) to simulate millions of trajectories and render the resulting density map in high resolution.

## Usage

```bash
uv run python main.py --help
```

## Environment Setup

The project targets Linux with an NVIDIA GPU. CUDA is provided per-project through
`uv` wheels (`numba-cuda` plus the NVIDIA CUDA runtime/`nvcc` wheels), so there is no
system CUDA toolkit to install and no `CUDA_HOME` to configure — Numba locates NVVM
inside the virtual environment automatically.

```bash
uv sync                       # build the virtual environment
uv run python main.py --help  # run the simulation
```

Requirements: an NVIDIA driver on the host (Pascal or newer — float64 atomics are used)
and `ffmpeg` built with `libsvtav1` if you want the AVIF output from `convert_hdr.py`.
