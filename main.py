import os
import time
import argparse
import csv
import math
from dataclasses import dataclass, field
from typing import Tuple, List

from dotenv import load_dotenv
import numpy as np
from numba import cuda
from scipy import fft
from tqdm import tqdm
import colour
import OpenEXR
import Imath
from PIL import Image

from conversion_utils import get_srgb_profile, apply_scaling_and_theme

# Must happen before any Numba import triggers CUDA initialization — on Windows,
# Numba cannot locate the CUDA toolkit without CUDA_HOME in the environment.
load_dotenv()


@cuda.jit
def simulation_kernel(
    positions,
    velocities,
    force_y_grid,
    force_x_grid,
    accumulation,
    dt: float,
    friction: float,
    bias_y: float,
    bias_x: float,
    n_steps: int,
    width: int,
    height: int,
) -> None:
    """
    Physics integration and density accumulation in a single kernel.

    Fused to avoid a device-sync + second kernel launch per chunk — the particle
    state (position/velocity) stays in registers between the force lookup, the
    Euler step, and the density deposit, cutting global-memory round-trips.
    """
    i = cuda.grid(1)

    if i < positions.shape[0]:
        # Pull into registers once; updated in-place across the inner loop
        # and written back to global memory only after all steps complete.
        y = positions[i, 0]
        x = positions[i, 1]
        vy = velocities[i, 0]
        vx = velocities[i, 1]

        for _ in range(n_steps):
            # Bilinear interpolation of the force field — necessary because
            # particles move on a continuous domain while forces live on a
            # discrete grid. Nearest-neighbor would create visible grid artifacts.
            fy = 0.0
            fx = 0.0

            if x >= 0 and x <= width - 1 and y >= 0 and y <= height - 1:
                x0 = int(math.floor(x))
                y0 = int(math.floor(y))
                x1 = x0 + 1
                y1 = y0 + 1

                if x1 >= width:
                    x1 = width - 1
                if y1 >= height:
                    y1 = height - 1

                wx = x - x0
                wy = y - y0

                v00_y = force_y_grid[y0, x0]
                v01_y = force_y_grid[y0, x1]
                v10_y = force_y_grid[y1, x0]
                v11_y = force_y_grid[y1, x1]
                top_y = v00_y * (1 - wx) + v01_y * wx
                bottom_y = v10_y * (1 - wx) + v11_y * wx
                fy = top_y * (1 - wy) + bottom_y * wy

                v00_x = force_x_grid[y0, x0]
                v01_x = force_x_grid[y0, x1]
                v10_x = force_x_grid[y1, x0]
                v11_x = force_x_grid[y1, x1]
                top_x = v00_x * (1 - wx) + v01_x * wx
                bottom_x = v10_x * (1 - wx) + v11_x * wx
                fx = top_x * (1 - wy) + bottom_x * wy

            fy += bias_y
            fx += bias_x

            # Semi-implicit Euler: update velocity first, then advance position
            # using the *new* velocity. More stable than explicit Euler for
            # conservative force fields — energy drift is much lower.
            vy += fy * dt
            vx += fx * dt

            # Linear drag (first-order approximation of exponential decay).
            # Keeps branches from filling the entire frame at long run times.
            if friction > 0:
                decay = 1.0 - friction * dt
                if decay < 0:
                    decay = 0
                vy *= decay
                vx *= decay

            y += vy * dt
            x += vx * dt

            # Weight by dt so the density integral is independent of time-step
            # choice — halving dt doubles the number of deposits but halves each.
            if x >= 0 and x < width and y >= 0 and y < height:
                ix = int(x)
                iy = int(y)
                cuda.atomic.add(accumulation, (iy, ix), dt)

        # Persist state for the next chunk's continuation
        positions[i, 0] = y
        positions[i, 1] = x
        velocities[i, 0] = vy
        velocities[i, 1] = vx


def generate_potential(
    width: int, height: int, correlation_length: float, seed: int
) -> np.ndarray:
    """
    Generate a Gaussian Random Field (GRF) as the scattering potential V(x,y).

    Branched flow requires a *weakly correlated* random potential — white noise
    would scatter particles instantly, while a smooth potential wouldn't scatter
    at all. The correlation length controls the spatial scale of the "bumps"
    that deflect particles and ultimately determines where caustics form.

    Method: white noise in frequency space is multiplied by a Gaussian low-pass
    filter whose width is set by ``correlation_length``, then inverse-FFT'd.
    The result is normalized to zero mean, unit variance so that
    ``potential_strength`` can independently control amplitude.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((height, width))
    noise_fft = fft.fft2(noise)

    y_freq = np.fft.fftfreq(height)[:, None]
    x_freq = np.fft.fftfreq(width)[None, :]

    # Gaussian envelope in frequency domain — attenuates modes with wavelength
    # shorter than correlation_length, producing spatially smooth randomness.
    k_sq = (x_freq * width) ** 2 + (y_freq * height) ** 2
    smoothing_kernel = np.exp(
        -k_sq * (correlation_length**2) / (2 * (max(width, height) ** 2))
    )

    shaped_noise_fft = noise_fft * smoothing_kernel
    potential = np.real(fft.ifft2(shaped_noise_fft))
    return (potential - np.mean(potential)) / np.std(potential)


@dataclass
class SourceConfig:
    """
    Particle emission geometry.

    Multiple point sources are spaced along the left edge using golden-ratio
    offsets (see ``main()``), giving maximally uniform coverage even for small
    ``n_sources``.
    """

    n_sources: int = 1
    source_spread_px: float = 0.000001  # near-zero ≈ point source
    angle_spread_rad: float = 0.05  # narrow cone keeps branches distinguishable
    mean_angle_rad: float = -0.3  # slight downward tilt for visual composition
    initial_speed: float = 1.0  # px / time-unit; sets kinetic energy scale


@dataclass
class SimulationConfig:
    """
    All tunables for a branched-flow simulation run.

    The most important creative lever is ``caustic_fraction`` — it controls
    *where* the first caustic (bright branch) appears as a fraction of image
    width. ``potential_strength`` is derived automatically so that theory and
    visual output stay in agreement when resolution or correlation length change.
    """

    width: int = 2560
    height: int = 1440

    total_particles: int = 100000
    total_time: float = 3000.0  # long enough for branches to fill the frame
    dt: float = 0.1  # stable for speeds ~1 px/step; halving doubles runtime

    corr_len_px: float = 100.0  # spatial "bump" scale of the random potential
    caustic_fraction: float = 0.33  # first caustic at ~1/3 of image width
    friction: float = 0.00025  # gentle drag to keep late-time density bounded
    bias_force: Tuple[float, float] = (0.00018, 0.0)  # (y, x) constant drift
    potential_seed: int = 12345676578

    source_config: SourceConfig = field(default_factory=SourceConfig)

    profile: bool = False

    @property
    def potential_strength(self) -> float:
        """
        Derive V0 from the universal scaling law for branched flow:

            d_c = 1.5 * lc * (E / V0)^(2/3)

        Solving for V0 lets us place the first caustic at exactly
        ``caustic_fraction * width`` pixels from the source, regardless of
        resolution or correlation length.
        """
        E = 0.5 * self.source_config.initial_speed**2
        d_c_target = self.width * self.caustic_fraction
        term = d_c_target / (1.5 * self.corr_len_px)
        return E / (term**1.5)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Branched Flow Simulation (GPU Accelerated)"
    )
    parser.add_argument("--width", type=int, default=2560, help="Output width")
    parser.add_argument("--height", type=int, default=1440, help="Output height")
    parser.add_argument(
        "--particles", type=int, default=100000, help="Total number of particles"
    )
    parser.add_argument(
        "--total_time", type=float, default=3000.0, help="Total simulation time"
    )
    parser.add_argument("--dt", type=float, default=0.1, help="Time step size")

    # Physics Controls
    parser.add_argument(
        "--corr_len",
        type=float,
        default=100.0,
        help="Correlation length (smoothness) in pixels",
    )
    parser.add_argument(
        "--caustic_fraction",
        type=float,
        default=0.33,
        help="Distance to first caustic as fraction of image width",
    )

    # Source Controls
    parser.add_argument(
        "--n_sources", type=int, default=1, help="Number of point sources"
    )
    parser.add_argument(
        "--source_spread", type=float, default=0.000001, help="Source width in pixels"
    )
    parser.add_argument(
        "--angle_spread", type=float, default=0.05, help="Angular spread in radians"
    )
    parser.add_argument(
        "--mean_angle", type=float, default=-0.3, help="Mean angle in radians"
    )
    parser.add_argument(
        "--initial_speed", type=float, default=1.0, help="Initial particle speed"
    )

    # Physics Tuning
    parser.add_argument(
        "--friction", type=float, default=0.00025, help="Velocity decay"
    )
    parser.add_argument("--bias_x", type=float, default=0.0, help="Bias acceleration X")
    parser.add_argument(
        "--bias_y", type=float, default=0.00018, help="Bias acceleration Y"
    )

    parser.add_argument("--seed", type=int, default=12345676578, help="Random seed")

    parser.add_argument(
        "--theme",
        type=str,
        default="fire",
        choices=["fire", "ocean", "viridis", "sunset", "grayscale"],
        help="Color theme for rendering",
    )

    parser.add_argument(
        "--percentile",
        type=float,
        default=98.0,
        help="Percentile for robust normalization (default: 98.0)",
    )

    parser.add_argument(
        "--profile", action="store_true", help="Enable performance logging"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="branched_flow.png",
        help="Output image filename",
    )

    args = parser.parse_args()

    source_conf = SourceConfig(
        n_sources=args.n_sources,
        source_spread_px=args.source_spread,
        angle_spread_rad=args.angle_spread,
        mean_angle_rad=args.mean_angle,
        initial_speed=args.initial_speed,
    )

    config = SimulationConfig(
        width=args.width,
        height=args.height,
        total_particles=args.particles,
        total_time=args.total_time,
        dt=args.dt,
        corr_len_px=args.corr_len,
        caustic_fraction=args.caustic_fraction,
        friction=args.friction,
        bias_force=(args.bias_y, args.bias_x),
        potential_seed=args.seed,
        source_config=source_conf,
        profile=args.profile,
    )

    # Sanity check: verify that the derived V0 reproduces the expected caustic
    # distance. If these two numbers diverge, the potential_strength property
    # has a bug or the user overrode something inconsistently.
    E = 0.5 * config.source_config.initial_speed**2
    V0 = config.potential_strength
    lc = config.corr_len_px
    d_c_theory = 1.5 * lc * (E / V0) ** (2 / 3)

    print("\n--- Universal Theory Check ---")
    print(f"Kinetic Energy (E):      {E:.4f}")
    print(f"Potential Strength (V0): {V0:.4f}")
    print(f"Correlation Length (lc): {lc:.1f} px")
    print(f"Theoretical d_c:         {d_c_theory:.1f} px")
    print(
        f"Target d_c ({config.caustic_fraction * 100:.1f}% width):  {config.width * config.caustic_fraction:.1f} px"
    )
    print("------------------------------\n")

    print("GPU Simulation Initializing...")
    print(
        f"Particles: {config.total_particles} | Resolution: {config.width}x{config.height}"
    )

    print("Generating potential...")
    pot_cpu = generate_potential(
        config.width, config.height, config.corr_len_px, seed=config.potential_seed
    )
    pot_cpu *= config.potential_strength

    # Force = −∇V, precomputed on the CPU grid and uploaded once.
    print("Computing gradients...")
    grad_y, grad_x = np.gradient(pot_cpu)
    force_y = -grad_y
    force_x = -grad_x

    # np.gradient can return Fortran-ordered slices; CUDA requires C-contiguous.
    force_y = np.ascontiguousarray(force_y)
    force_x = np.ascontiguousarray(force_x)

    print("Initializing particles...")
    rng = np.random.default_rng(config.potential_seed)

    # Place source centers along the left edge using golden-ratio spacing.
    # This quasi-random sequence avoids the clumping that uniform-random
    # placement would give for small n_sources, while still spreading
    # sources maximally even for n_sources=2 or 3.
    n_sources = config.source_config.n_sources
    source_spread = config.source_config.source_spread_px
    phi = (1 + np.sqrt(5)) / 2
    offsets = (0.5 + np.arange(n_sources) * (phi - 1)) % 1.0
    centers = offsets * config.height

    assigned_centers = centers[rng.integers(0, n_sources, config.total_particles)]
    init_y = assigned_centers + rng.normal(0, source_spread, config.total_particles)
    init_y = np.clip(init_y, 0, config.height - 1)
    init_x = np.zeros(config.total_particles)

    positions = np.stack([init_y, init_x], axis=1).astype(np.float64)

    angles = rng.normal(
        config.source_config.mean_angle_rad,
        config.source_config.angle_spread_rad,
        config.total_particles,
    )
    speed = config.source_config.initial_speed
    velocities = np.zeros_like(positions)
    velocities[:, 1] = speed * np.cos(angles)  # VX
    velocities[:, 0] = speed * np.sin(angles)  # VY

    print("Transferring to VRAM...")
    d_positions = cuda.to_device(positions)
    d_velocities = cuda.to_device(velocities)
    d_force_y = cuda.to_device(force_y)
    d_force_x = cuda.to_device(force_x)

    # float64 accumulation avoids catastrophic cancellation — millions of small
    # dt increments into the same pixel would lose precision in float32.
    # Requires Pascal+ (GTX 10-series or newer) for float64 atomic support.
    accumulation_host = np.zeros((config.height, config.width), dtype=np.float64)
    d_accumulation = cuda.to_device(accumulation_host)

    total_steps = int(config.total_time / config.dt)
    # Run in chunks of 50 steps per kernel launch. Each chunk completes in
    # well under 2 seconds, staying safely below the Windows TDR (Timeout
    # Detection & Recovery) limit that would otherwise kill long-running kernels.
    chunk_size = 50
    n_chunks = (total_steps + chunk_size - 1) // chunk_size

    threads_per_block = 128
    blocks_per_grid = (
        config.total_particles + threads_per_block - 1
    ) // threads_per_block

    print(f"Starting Simulation: {total_steps} steps in {n_chunks} chunks.")
    t0 = time.time()

    profile_data: List[dict] = []
    if config.profile:
        print("Performance logging enabled.")
        start_event = cuda.event()
        end_event = cuda.event()

    bias_y, bias_x = config.bias_force

    for i in tqdm(range(n_chunks), unit="chunk"):
        current_steps = min(chunk_size, total_steps - i * chunk_size)

        if config.profile:
            t_cpu_start = time.perf_counter()
            start_event.record()

        simulation_kernel[blocks_per_grid, threads_per_block](
            d_positions,
            d_velocities,
            d_force_y,
            d_force_x,
            d_accumulation,
            config.dt,
            config.friction,
            bias_y,
            bias_x,
            current_steps,
            config.width,
            config.height,
        )

        if config.profile:
            end_event.record()
            end_event.synchronize()
            t_cpu_end = time.perf_counter()
            gpu_ms = cuda.event_elapsed_time(start_event, end_event)
            cpu_ms = (t_cpu_end - t_cpu_start) * 1000
            overhead_ms = max(0.0, cpu_ms - gpu_ms)

            profile_data.append(
                {
                    "chunk": i,
                    "steps": current_steps,
                    "gpu_time_ms": gpu_ms,
                    "cpu_wall_ms": cpu_ms,
                    "overhead_ms": overhead_ms,
                }
            )
        else:
            # Explicit sync keeps the tqdm progress bar responsive and ensures
            # each chunk finishes before the next launch (avoids queue buildup).
            cuda.synchronize()

    elapsed = time.time() - t0
    print(f"Simulation completed in {elapsed:.2f}s")

    print("Downloading result...")
    d_accumulation.copy_to_host(accumulation_host)

    # Normalize by particle count so the density map converges to a
    # well-defined limit as particles → ∞. This makes the rendering
    # invariant under particle count and dt — both only affect noise level.
    accumulation_host /= config.total_particles

    print("Rendering...")
    output_path = args.output
    base, _ = os.path.splitext(output_path)
    exr_path = base + ".exr"

    # Always persist the raw float32 density as EXR — this is the archival
    # format that convert_hdr.py / convert_sdr.py re-process with different
    # themes or tonemapping without re-running the expensive GPU simulation.
    data_exr = accumulation_host.astype(np.float32)
    header = OpenEXR.Header(config.width, config.height)
    header["channels"] = {"Y": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))}
    exr = OpenEXR.OutputFile(exr_path, header)
    exr.writePixels({"Y": data_exr.tobytes()})
    exr.close()
    print(f"Saved raw simulation to {os.path.abspath(exr_path)}")

    if output_path.lower() != exr_path.lower():
        # 150 nits = 1.5× SDR white, giving a slightly "hot" preview that
        # better represents what the HDR output will look like on SDR screens.
        processed_data = apply_scaling_and_theme(
            accumulation_host,
            target_nits=150.0,
            theme=args.theme,
            percentile=args.percentile,
            target_cs=colour.RGB_COLOURSPACES["sRGB"],
        )

        srgb_linear = np.clip(processed_data, 0, 1)
        srgb_encoded = colour.cctf_encoding(srgb_linear)
        img_uint8 = (srgb_encoded * 255).astype(np.uint8)
        img = Image.fromarray(img_uint8, mode="RGB")

        srgb_profile = get_srgb_profile()
        kwargs = {}
        if srgb_profile:
            kwargs["icc_profile"] = srgb_profile

        img.save(output_path, **kwargs)
        print(f"Saved preview image to {os.path.abspath(output_path)}")

    if config.profile and profile_data:
        log_path = (
            f"profile_log_{os.path.splitext(os.path.basename(output_path))[0]}.csv"
        )
        keys = profile_data[0].keys()
        with open(log_path, "w", newline="") as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(profile_data)

        # Print summary
        avg_gpu = np.mean([d["gpu_time_ms"] for d in profile_data])
        avg_overhead = np.mean([d["overhead_ms"] for d in profile_data])
        print("\n--- Profiling Summary ---")
        print(f"Avg GPU Time per Chunk: {avg_gpu:.3f} ms")
        print(f"Avg Launch Overhead:    {avg_overhead:.3f} ms")
        print(f"Log saved to: {os.path.abspath(log_path)}")


if __name__ == "__main__":
    main()
