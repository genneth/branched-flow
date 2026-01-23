import os

# Manually set CUDA_HOME to ensure Numba finds the toolkit (v12.6)
os.environ["CUDA_HOME"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"

import numpy as np
import unittest
from numba import cuda


class TestGPUDeterminism(unittest.TestCase):
    def test_gpu_determinism(self):
        """
        Verifies that running the GPU simulation twice with the same parameters
        produces identical results.
        """
        # Config
        width = 256
        height = 256
        particles = 10000
        total_time = 10.0
        dt = 0.1

        # Override argv to simulate CLI args is hard, so we just run the logic
        # that main() does, or we can import the logic if we refactor main.
        # But main() is monolithic. Let's refactor main slightly or just COPY the logic here.
        # Copying logic is safer for a test script to be self-contained.

        from main import generate_potential, simulation_kernel

        def run_sim():
            # Reproduce main() logic for setup
            corr_len = 10.0
            seed = 12345

            # 1. Potential
            pot = generate_potential(width, height, corr_len, seed=seed)
            # strength calculation simplified
            pot *= 0.5

            # 2. Gradients
            gy, gx = np.gradient(pot)
            fy = np.ascontiguousarray(-gy)
            fx = np.ascontiguousarray(-gx)

            # 3. Particles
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

            # 4. GPU
            d_pos = cuda.to_device(pos)
            d_vel = cuda.to_device(vel)
            d_fy = cuda.to_device(fy)
            d_fx = cuda.to_device(fx)
            d_accum = cuda.to_device(np.zeros((height, width), dtype=np.float64))

            # 5. Loop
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

        # Check identity
        is_identical = np.array_equal(res1, res2)
        print(f"Identity Check: {'PASS' if is_identical else 'FAIL'}")

        if not is_identical:
            diff = np.abs(res1 - res2)
            print(f"Max Diff: {np.max(diff)}")
            print(f"Mean Diff: {np.mean(diff)}")

        self.assertTrue(is_identical, "GPU Simulation is not deterministic!")


if __name__ == "__main__":
    unittest.main()
