from numba import cuda
import math


@cuda.jit(device=True)
def interpolate_bilinear(
    grid, y: float, x: float, height: int, width: int
) -> float:
    """
    Bilinear interpolation on a 2D grid.
    Returns 0.0 if out of bounds.

    Note: Type annotations are for documentation only and are ignored by Numba.
    """
    if x < 0 or x > width - 1 or y < 0 or y > height - 1:
        return 0.0

    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1

    # Check bounds for neighbors
    if x1 >= width:
        x1 = width - 1

    if y1 >= height:
        y1 = height - 1

    # Weights
    wx = x - x0
    wy = y - y0

    # Fetch values
    v00 = grid[y0, x0]
    v01 = grid[y0, x1]
    v10 = grid[y1, x0]
    v11 = grid[y1, x1]

    # Interpolate
    top = v00 * (1 - wx) + v01 * wx
    bottom = v10 * (1 - wx) + v11 * wx

    return top * (1 - wy) + bottom * wy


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
    Fused kernel for Physics Update + Accumulation.

    Note: Type annotations are for documentation only and are ignored by Numba.
    Array arguments are typically DeviceNdArray.

    positions: (N, 2) [y, x]
    velocities: (N, 2) [vy, vx]
    force_y_grid: (H, W)
    force_x_grid: (H, W)
    accumulation: (H, W)
    """
    i = cuda.grid(1)

    if i < positions.shape[0]:
        # Local registers for state
        y = positions[i, 0]
        x = positions[i, 1]
        vy = velocities[i, 0]
        vx = velocities[i, 1]

        for _ in range(n_steps):
            # 1. Calculate Forces
            # We interpolate the pre-calculated force fields
            fy = interpolate_bilinear(force_y_grid, y, x, height, width)
            fx = interpolate_bilinear(force_x_grid, y, x, height, width)

            # Apply Bias
            fy += bias_y
            fx += bias_x

            # 2. Update Velocity (Semi-Implicit Euler)
            vy += fy * dt
            vx += fx * dt

            # Apply Friction
            if friction > 0:
                decay = 1.0 - friction * dt
                # Clamp decay to avoid instability if dt is huge (unlikely)
                if decay < 0:
                    decay = 0
                vy *= decay
                vx *= decay

            # 3. Update Position
            y += vy * dt
            x += vx * dt

            # 4. Accumulate
            # Check bounds
            if x >= 0 and x < width and y >= 0 and y < height:
                # Cast to integer indices
                ix = int(x)
                iy = int(y)
                # Atomic Add
                cuda.atomic.add(accumulation, (iy, ix), dt)

        # Write back state to global memory
        positions[i, 0] = y
        positions[i, 1] = x
        velocities[i, 0] = vy
        velocities[i, 1] = vx