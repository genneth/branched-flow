import os
from dotenv import load_dotenv

# Load .env file (if present) to set CUDA_HOME on Windows before Numba initializes
load_dotenv()

# Note: On Windows, Numba needs CUDA_HOME to be set.
# We rely on 'python-dotenv' loading this from the .env file or the system environment.

import numpy as np
from numba import cuda
from potential import generate_potential
from simulation import simulation_kernel
from rendering import Renderer
from conversion_utils import get_srgb_profile
import time
import argparse
from dataclasses import dataclass, field
from typing import Tuple, List
from tqdm import tqdm
import csv


@dataclass
class SourceConfig:
    """Configuration for particle emission."""

    n_sources: int = 1
    source_spread_px: float = 0.000001
    angle_spread_rad: float = 0.05
    mean_angle_rad: float = -0.3  # 0.0 = Horizontal (Right)
    initial_speed: float = 1.0  # px / time


@dataclass
class SimulationConfig:
    """
    Configuration for the Branched Flow Simulation (GPU).
    """

    # Output Resolution
    width: int = 2560
    height: int = 1440

    # Simulation Parameters
    total_particles: int = 100000
    total_time: float = 3000.0
    dt: float = 0.1

    # Physics / Artistic Parameters
    corr_len_px: float = 100.0
    caustic_fraction: float = 0.33
    friction: float = 0.00025
    bias_force: Tuple[float, float] = (0.00018, 0.0)
    potential_seed: int = 12345676578

    # Emission Config
    source_config: SourceConfig = field(default_factory=SourceConfig)

    profile: bool = False

    @property
    def potential_strength(self) -> float:
        # Kinetic Energy E = 0.5 * v^2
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

    # Create Configuration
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

    # --- Universal Theory Check ---
    # The first caustic should appear at d_c = 1.5 * lc * (E / V0)^(2/3)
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

    # 1. Generate Potential (CPU)
    print("Generating potential...")
    # Note: potential.py now uses np.random.default_rng(seed) internally.
    pot_cpu = generate_potential(
        config.width, config.height, config.corr_len_px, seed=config.potential_seed
    )
    pot_cpu *= config.potential_strength

    # 2. Compute Force Fields (CPU) -> -Gradient
    print("Computing gradients...")
    grad_y, grad_x = np.gradient(pot_cpu)
    force_y = -grad_y
    force_x = -grad_x

    # Ensure C-contiguous for transfer
    force_y = np.ascontiguousarray(force_y)
    force_x = np.ascontiguousarray(force_x)

    # 3. Initialize Particles (CPU)
    print("Initializing particles...")

    # Use modern PCG64 Generator
    rng = np.random.default_rng(config.potential_seed)

    # Source Logic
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

    # Velocity
    angles = rng.normal(
        config.source_config.mean_angle_rad,
        config.source_config.angle_spread_rad,
        config.total_particles,
    )
    speed = config.source_config.initial_speed
    velocities = np.zeros_like(positions)
    velocities[:, 1] = speed * np.cos(angles)  # VX
    velocities[:, 0] = speed * np.sin(angles)  # VY

    # 4. Transfer to GPU
    print("Transferring to VRAM...")
    d_positions = cuda.to_device(positions)
    d_velocities = cuda.to_device(velocities)
    d_force_y = cuda.to_device(force_y)
    d_force_x = cuda.to_device(force_x)

    # Accumulation Buffer on GPU (float64 for atomic precision)
    # Note: cuda.atomic.add supports float64 on Pascal+ (GTX 10 series+).
    # Zero it out (device_array content is undefined)
    # Actually, let's use to_device with a zeroed array to be safe and simple
    accumulation_host = np.zeros((config.height, config.width), dtype=np.float64)
    d_accumulation = cuda.to_device(accumulation_host)

    # 5. Simulation Loop
    total_steps = int(config.total_time / config.dt)
    chunk_size = 50
    n_chunks = (total_steps + chunk_size - 1) // chunk_size

    threads_per_block = 128
    blocks_per_grid = (
        config.total_particles + threads_per_block - 1
    ) // threads_per_block

    print(f"Starting Simulation: {total_steps} steps in {n_chunks} chunks.")
    t0 = time.time()

    # Profiling Setup
    profile_data: List[dict] = []
    if config.profile:
        print("Performance logging enabled.")
        start_event = cuda.event()
        end_event = cuda.event()

    # Unpack bias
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

        # Implicit synchronization happens when we copy back,
        # but to keep the progress bar responsive and TDR happy, we sync here.
        if config.profile:
            end_event.record()
            end_event.synchronize()
            t_cpu_end = time.perf_counter()
            gpu_ms = cuda.event_elapsed_time(start_event, end_event)
            cpu_ms = (t_cpu_end - t_cpu_start) * 1000
            # Overhead is strictly CPU logic time + API call latency not covered by GPU exec
            # Ideally cpu_ms should be >= gpu_ms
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
            cuda.synchronize()

    elapsed = time.time() - t0
    print(f"Simulation completed in {elapsed:.2f}s")

    # 6. Copy Back
    print("Downloading result...")
    d_accumulation.copy_to_host(accumulation_host)

    # 7. Render
    print("Rendering...")
    renderer = Renderer(config.width, config.height)
    renderer.accumulation_buffer = accumulation_host

    output_path = args.output
    base, _ = os.path.splitext(output_path)
    exr_path = base + ".exr"
    
    # Always save raw data
    renderer.save_exr(exr_path)
    print(f"Saved raw simulation to {os.path.abspath(exr_path)}")

    # If the requested output format was not EXR, render the preview image too
    if output_path.lower() != exr_path.lower():
        img = renderer.get_image(exposure=1.5, color_map=args.theme, percentile=args.percentile)
        
        # Embed sRGB ICC profile if available
        srgb_profile = get_srgb_profile()
        kwargs = {}
        if srgb_profile:
            kwargs["icc_profile"] = srgb_profile
            
        img.save(output_path, **kwargs)
        print(f"Saved preview image to {os.path.abspath(output_path)}")

    # 8. Save Profile Data
    if config.profile and profile_data:
        log_path = f"profile_log_{os.path.splitext(os.path.basename(output_path))[0]}.csv"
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
