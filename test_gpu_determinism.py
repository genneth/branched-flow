"""
GPU determinism regression test.

Floating-point atomics on the GPU are not guaranteed to be associative across
runs — different thread scheduling can reorder additions and produce different
rounding. This test verifies that our specific kernel + hardware combination
produces *bit-identical* results across runs, which is critical for
reproducible renders (same seed → same image every time).
"""

from dotenv import load_dotenv

# Must precede Numba import — see main.py for rationale.
load_dotenv()

import numpy as np  # noqa: E402
import unittest  # noqa: E402
from numba import cuda  # noqa: E402


class TestGPUDeterminism(unittest.TestCase):
    def test_gpu_determinism(self):
        """Run the simulation twice with identical inputs; results must be bit-equal."""
        width = 256
        height = 256
        particles = 10000
        total_time = 10.0
        dt = 0.1

        # Duplicates the setup logic from main() rather than calling main()
        # directly, so the test stays isolated from CLI argument parsing.
        from main import generate_potential, simulation_kernel

        def run_sim():
            corr_len = 10.0
            seed = 12345

            pot = generate_potential(width, height, corr_len, seed=seed)
            pot *= 0.5

            gy, gx = np.gradient(pot)
            fy = np.ascontiguousarray(-gy)
            fx = np.ascontiguousarray(-gx)

            np.random.seed(seed)
            init_y = height / 2 + np.random.normal(0, 2.0, particles)
            init_y = np.clip(init_y, 0, height - 1)
            init_x = np.zeros(particles)
            pos = np.stack([init_y, init_x], axis=1).astype(np.float64)

            angles = np.random.normal(0, 0.5, particles)
            speed = 1.0
            vel = np.zeros_like(pos)
            vel[:, 1] = speed * np.cos(angles)
            vel[:, 0] = speed * np.sin(angles)

            d_pos = cuda.to_device(pos)
            d_vel = cuda.to_device(vel)
            d_fy = cuda.to_device(fy)
            d_fx = cuda.to_device(fx)
            d_accum = cuda.to_device(np.zeros((height, width), dtype=np.float64))

            steps = int(total_time / dt)
            chunk = 50
            chunks = (steps + chunk - 1) // chunk
            tpb = 128
            bpg = (particles + tpb - 1) // tpb

            for i in range(chunks):
                c_steps = min(chunk, steps - i * chunk)
                simulation_kernel[bpg, tpb](
                    d_pos,
                    d_vel,
                    d_fy,
                    d_fx,
                    d_accum,
                    dt,
                    0.0,
                    0.0,
                    0.0,
                    c_steps,
                    width,
                    height,
                )
                cuda.synchronize()

            res = d_accum.copy_to_host()
            return res

        print("Running Run 1...")
        res1 = run_sim()
        print("Running Run 2...")
        res2 = run_sim()

        is_identical = np.array_equal(res1, res2)
        print(f"Identity Check: {'PASS' if is_identical else 'FAIL'}")

        if not is_identical:
            diff = np.abs(res1 - res2)
            print(f"Max Diff: {np.max(diff)}")
            print(f"Mean Diff: {np.mean(diff)}")

        self.assertTrue(is_identical, "GPU Simulation is not deterministic!")


if __name__ == "__main__":
    unittest.main()
