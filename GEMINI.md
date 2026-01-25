# Branched Flow Art

This project simulates the physical phenomenon of **branched flow** to create aesthetic, high-resolution generative art. Branched flow occurs when waves or particles propagate through a weakly correlated random medium, naturally focusing into intense "caustics" or branches.

## Unit System: "Native Pixel/Time"

To simplify the simulation and artistic control, we use a unit system tied directly to the output raster and continuous time:

*   **Length:** Pixels (px)
*   **Time:** Continuous Units ($t$)
*   **Velocity:** Pixels per Time Unit (px/t)
*   **Acceleration/Force:** Pixels per Time Unit Squared (px/t²)
*   **Simulation Step:** Adjustable $\Delta t$ (default 0.1)

Simulation parameters like `initial_speed` map directly to this system. The total simulation duration is controlled by `total_time`, and the number of integration steps is derived as `total_time / dt`.

## Architecture & Design Decisions

The application is structured to separate the physics generation and GPU-accelerated simulation from the artistic rendering pipeline.

### 1. Potential Generation (`main.py`)
*   **Method:** Gaussian Random Field (GRF) via Spectral Synthesis.
*   **Why:** Generating the field in the frequency domain (Fourier Transform) allows precise, direct control over the **Correlation Length**. This parameter is the "secret sauce" of branched flow. FFT is also significantly faster ($O(N \log N)$) than spatial convolution methods for large grids ($2560 \times 1440$). The logic is encapsulated in `generate_potential`.

### 2. GPU Simulation (`main.py`)
*   **Model:** Classical Hamiltonian Dynamics ($\dot{\vec{x}} = \vec{v}, \dot{\vec{v}} = -\nabla V$) with optional artistic forces.
*   **Technology:** **Numba CUDA**. The simulation runs entirely on the GPU, allowing millions of particles to be updated in parallel.
*   **Integrator:** Semi-implicit Euler (Velocity Verlet variant) implemented as a fused CUDA kernel (`simulation_kernel`).
*   **Optimization:**
    *   **Bilinear Interpolation:** Forces are interpolated from pre-calculated gradient grids directly in the CUDA kernel.
    *   **Fused Execution:** Multiple simulation steps and density accumulation are performed in a single kernel launch to minimize CPU-GPU synchronization overhead.
    *   **TDR Management:** The simulation is executed in "chunks" (e.g., 50 steps) to prevent Windows Timeout Detection and Recovery (TDR) from resetting the GPU driver during long-running tasks.

### 3. Unified Rendering Pipeline (`conversion_utils.py`)
*   **Technique:** High-dynamic-range (HDR) accumulation buffer.
*   **GPU Accumulation:** Particles deposit density into the pixel grid at each step using `cuda.atomic.add`. This avoids race conditions while maintaining high performance.
*   **Artistic Control:** The pure logic for color mapping and scaling is centralized in `apply_scaling_and_theme`. This ensures consistent visual results between the initial simulation preview and the post-processing scripts.
*   **Pipeline:** 
    1.  **Accumulate:** The amount deposited is proportional to $\Delta t$, ensuring total brightness is invariant to step size.
    2.  **Robust Normalization:** The image is normalized based on a high percentile (98%) of visible pixels to handle extreme dynamic range.
    3.  **Transfer Function (CCTF):** Maps the linear physical intensity to perceptual screen space using standard transfer functions (sRGB for SDR, PQ/ST.2084 for HDR).

### GPU Environment & Windows Constraints
*   **CUDA Toolkit:** The simulation requires the NVIDIA GPU Computing Toolkit.
*   **CUDA_HOME:** On Windows, Numba often fails to find the NVVM compiler unless `CUDA_HOME` is explicitly set.
*   **Local Config:** Use a `.env` file to set this locally:
    `CUDA_HOME="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6"`
    The project uses `python-dotenv` to load this automatically.
    *Note: Use forward slashes to avoid escape sequence issues (like `\v`).*
*   **CI/CD & Portability:** Avoid hardcoding this path in Python source files.

## High-Performance HDR Workflow

We employ a "Raw-First" workflow designed to separate the expensive physical simulation from the artistic tone-mapping and formatting. This allows for rapid iteration on the visual "look" without re-running the physics engine.

### Workflow Overview

1.  **Simulation (`main.py`):** Generates a 32-bit floating-point "Digital Negative" (`.exr`). This file preserves the full dynamic range of the simulation (often exceeding 10,000:1 contrast ratios).
2.  **Conversion (Post-Process):** A unified script converts this raw data into two complementary high-fidelity formats:
    *   **HDR AVIF:** True 10-bit HDR (Rec.2020 / PQ) for modern OLED displays.
    *   **UltraHDR JPEG:** A backward-compatible JPEG with an embedded Gain Map, viewable on standard screens as SDR and on supported displays as HDR.

### Tooling Strategy & Rationale

*   **OpenEXR:** The industry standard for High Dynamic Range imaging. It stores the linear physical intensity of the simulation without any transfer function (gamma) applied.
*   **Imagecodecs (UltraHDR):** We use the `imagecodecs` library to encode **UltraHDR (JPEG-R)** directly from Python. This embeds a gain map into a standard JPEG, allowing a single file to look correct on both SDR and HDR displays.
*   **FFmpeg (libsvtav1):** Used for creating the **AVIF** master. We feed linear floating-point data to FFmpeg, use `zscale` for precise colorspace transformation (Linear RGB -> BT.2020 PQ), and `libsvtav1` for high-efficiency, 10-bit AV1 encoding.
*   **Colour-Science:** Used for precise, perceptually uniform color mapping (Oklab/Okhsl) before encoding.

### Detailed Pipeline

#### 1. Generate Raw Simulation
Always start by generating the EXR master.
```sh
uv run python main.py --output branched_flow.exr
```

#### 2. Create HDR Wallpapers (Dual Format)
Run the conversion script to generate both **AVIF** and **UltraHDR JPEG** simultaneously.

*   **Script:** `convert_hdr.py`
*   **Command:**
```sh
uv run python convert_hdr.py branched_flow.exr
```
*   **Outputs:**
    *   `branched_flow.avif`: Pure HDR signal (requires HDR display).
    *   `branched_flow.jpg`: Hybrid UltraHDR (compatible with everything, enhanced on HDR).

#### 3. Create SDR Image (PNG)
Standard sRGB image for general compatibility.
*   **Script:** `convert_sdr.py`
*   **Process:**
    1.  Loads EXR (Linear).
    2.  Tone-maps to Linear sRGB using `apply_scaling_and_theme`.
    3.  Applies sRGB Transfer Function (CCTF) for display.
*   **Command:**
```sh
uv run python convert_sdr.py branched_flow.exr
```

## Development Standards

### Determinism & Verification
*   **Bit-Exact Reproducibility:** Given the same seed and parameters, the simulation must produce identical results.
*   **Verification:** Run the GPU determinism test to verify consistent output:
```sh
uv run python test_gpu_determinism.py
```

### Linting & Formatting
We use `ruff` for fast linter and formatting.

*   **Check code:** `uv run ruff check .`
*   **Format code:** `uv run ruff format .`

### Type Annotations
*   **Standard Python Hints:** Use standard Python type annotations (e.g., `def func(x: float) -> None:`) throughout the codebase for readability and static analysis.
*   **Numba Kernels:** Even though Numba's `@cuda.jit` compiler ignores these Python annotations for code generation, include them for documentation purposes. This helps developers understand the expected data types (e.g., `positions: np.ndarray`) without needing to decipher the kernel implementation.

## Operational Guide

*   **Runtime:** Use `uv run python main.py` to execute.
*   **Configuration:** Use CLI arguments for customization: `uv run python main.py --help`.
*   **Dependencies:** Managed via `uv` and `pyproject.toml`. Requires a CUDA-capable GPU and the CUDA Toolkit (recommended v12.6).
