import numpy as np
from scipy import fft
from typing import Optional


def generate_potential(
    width: int, height: int, correlation_length: float, seed: Optional[int] = None
) -> np.ndarray:
    """
    Generates a Gaussian Random Field (GRF) to serve as the potential V(x,y).

    The GRF is constructed via spectral synthesis (Fourier method).
    This is preferred over spatial convolution because it allows O(N log N) generation
    and gives direct, mathematically precise control over the correlation length
    via the power spectrum.

    Args:
        width (int): Grid width.
        height (int): Grid height.
        correlation_length (float): The physical scale of the "bumps" in the potential.
                                    Branched flow requires this to be tunable relative to particle energy.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        np.ndarray: A 2D array of shape (height, width) representing the potential.
    """
    # Use the modern Generator API (PCG64) which is superior to legacy RandomState/Mersenne Twister
    # especially for seeding with lots of zeros.
    rng = np.random.default_rng(seed)

    # We start with white noise because it contains all spatial frequencies
    # with equal energy, providing a flat baseline for spectral filtering.
    noise = rng.standard_normal((height, width))
    noise_fft = fft.fft2(noise)

    # We construct a Gaussian filter in the frequency domain because the
    # Fourier transform of a Gaussian is also a Gaussian, allowing us to
    # achieve a target spatial correlation length with O(N log N) efficiency.
    y = np.fft.fftfreq(height)[:, None]
    x = np.fft.fftfreq(width)[None, :]

    # Wave vectors are scaled to grid dimensions to ensure the correlation
    # length parameter maps accurately to pixel units in the output raster.
    k_sq = (x * width) ** 2 + (y * height) ** 2
    smoothing_kernel = np.exp(
        -k_sq * (correlation_length**2) / (2 * (max(width, height) ** 2))
    )

    shaped_noise_fft = noise_fft * smoothing_kernel
    potential = np.real(fft.ifft2(shaped_noise_fft))

    # Standardizing the output ensures that physics parameters (like Potential Strength)
    # remain decoupled from the specific choice of correlation length.
    potential = (potential - np.mean(potential)) / np.std(potential)

    return potential
