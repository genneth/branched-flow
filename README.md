# Branched Flow

Simulating the beautiful physics of random focusing.

![Branched Flow Art](branched_flow.jpg)

Particles propagating through a weakly correlated random potential naturally focus into intense "caustics" or branches. This project uses GPU acceleration (Numba/CUDA) to simulate millions of trajectories and render the resulting density map in high resolution.

## Usage

```bash
uv run python main.py --help
```

## Environment Setup (Windows)

If you encounter `NvvmSupportError` related to missing CUDA libraries on Windows, you may need to explicitly set the `CUDA_HOME` environment variable to your CUDA Toolkit installation path.

The application uses `python-dotenv` to automatically load a `.env` file if present. You can create one in the project root:

```ini
# .env
# Use forward slashes or double backslashes to avoid escape sequence issues (e.g. \v)
CUDA_HOME="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6"
```
