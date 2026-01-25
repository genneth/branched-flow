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

The application is structured into modular components to separate the physics generation, GPU-accelerated simulation dynamics, and artistic rendering.

### 1. Potential Generation (`potential.py`)
*   **Method:** Gaussian Random Field (GRF) via Spectral Synthesis.
*   **Why:** Generating the field in the frequency domain (Fourier Transform) allows precise, direct control over the **Correlation Length**. This parameter is the "secret sauce" of branched flow. FFT is also significantly faster ($O(N \log N)$) than spatial convolution methods for large grids ($2560 \times 1440$).

### 2. GPU Simulation (`simulation.py`)
*   **Model:** Classical Hamiltonian Dynamics ($\\dot{\\vec{x}} = \\vec{v}, \\dot{\\vec{v}} = -\\nabla V$) with optional artistic forces.
*   **Technology:** **Numba CUDA**. The simulation runs entirely on the GPU, allowing millions of particles to be updated in parallel.
*   **Integrator:** Semi-implicit Euler (Velocity Verlet variant) implemented as a fused CUDA kernel.
*   **Optimization:**
    *   **Bilinear Interpolation:** Forces are interpolated from pre-calculated gradient grids directly in the CUDA kernel using a custom device function.
    *   **Fused Execution:** Multiple simulation steps and density accumulation are performed in a single kernel launch to minimize CPU-GPU synchronization overhead.
    *   **TDR Management:** The simulation is executed in "chunks" (e.g., 50 steps) to prevent Windows Timeout Detection and Recovery (TDR) from resetting the GPU driver during long-running tasks.

### 3. Rendering (`rendering.py`)
*   **Technique:** High-dynamic-range (HDR) accumulation buffer.
*   **GPU Accumulation:** Particles deposit density into the pixel grid at each step using `cuda.atomic.add`. This avoids race conditions while maintaining high performance.
*   **Pipeline:** 
    1.  **Accumulate:** The amount deposited is proportional to $\Delta t$, ensuring total brightness is invariant to step size.
    2.  **Robust Normalization:** The image is normalized based on a high percentile (99.9%) of visible pixels to handle extreme dynamic range.
    3.  **Gamma Correction:** Maps the linear physical intensity to perceptual screen space.

### GPU Environment & Windows Constraints
*   **CUDA Toolkit:** The simulation requires the NVIDIA GPU Computing Toolkit.
*   **CUDA_HOME:** On Windows, Numba often fails to find the NVVM compiler unless `CUDA_HOME` is explicitly set. 
*   **Local Config:** Use a `.env` file to set this locally:
    `CUDA_HOME="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6"`
    The project uses `python-dotenv` to load this automatically.
    *Note: Use forward slashes to avoid escape sequence issues (like `\v`).*
*   **CI/CD & Portability:** Avoid hardcoding this path in Python source files.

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
*   **Configuration:** 
    *   Use CLI arguments for common settings: `uv run python main.py --help`
    *   Key Arguments:
        *   `--particles`: Total particle count (default 100000).
        *   `--total_time`: Duration of simulation (default 3000.0).
        *   `--dt`: Integration time step (default 0.1).
        *   `--width`: Output width (default 2560).
        * `--height`: Output height (default 1440).
        * `--output`: Output image filename (default "branched_flow_gpu.png").
        * `--corr_len`: Correlation length (default 100.0).
        *   `--source_spread`: Particle source spread (default 0.000001).
        *   `--angle_spread`: Particle angular spread (default 0.05).
        *   `--friction`: Drag coefficient (default 0.00025).
        *   `--bias_x`: Directional bias X (default 0.0).
        *   `--bias_y`: Directional bias Y (default 0.00018).
        *   `--mean_angle`: Emission direction (default -0.3).
        *   `--seed`: Random seed for reproducibility (default 12345676578).
*   **Dependencies:** Managed via `uv` and `pyproject.toml`. Requires a CUDA-capable GPU and the CUDA Toolkit (recommended v12.6).

## Beta HDR Workflow

A high-dynamic-range (HDR) workflow is available for creating wallpapers that take full advantage of modern OLED displays (like Pixel 9a).

### Script: `convert_hdr.py`
Converts raw 32-bit float EXR simulations into:
1.  **HDR AVIF:** 10-bit PQ / Rec.2020 with unclipped highlights.
2.  **SDR PNG:** Standard sRGB for compatibility.

### Dependencies
*   **FFmpeg:** Must be installed and in your system PATH.
    *   **Required Libraries:** `libsvtav1` (for AVIF encoding) and `zscale` (for color space conversion).

### Usage
**Generate Simulation (EXR):**
```sh
uv run python main.py --width 1080 --height 2424 --output wallpaper.exr
```

**Convert to HDR (AVIF):**
```sh
uv run python convert_hdr.py wallpaper.exr --theme sunset --nits 203 --percentile 90 --rotate 90
```
*   `--nits`: Target brightness for the specified percentile (Diffuse White).
*   `--percentile`: Intensity level to anchor to the target nits (default 90.0). Highlights above this will be brighter.
*   `--rotate`: Rotate image (e.g., 90 for landscape -> portrait).

**Convert to SDR (PNG):**
```sh
uv run python convert_hdr.py wallpaper.exr --sdr --theme sunset --rotate 90
```

### Key Features
*   **Unclipped Highlights:** Preserves the extreme brightness of caustics for HDR displays.
*   **Oklab Themes:** Smooth, perceptually uniform color gradients.
*   **Unified Pipeline:** Handles both HDR and SDR from the same high-bit-depth source.