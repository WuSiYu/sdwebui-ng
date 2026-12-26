"""sdwebui-ng: Modernized SDXL WebUI with Triton & CUDAGraph Engine."""

import os
from pathlib import Path

_CACHE_ROOT = Path(__file__).resolve().parent.parent / ".cache"
os.environ.setdefault("TRITON_CACHE_DIR", str(_CACHE_ROOT / "triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE_ROOT / "inductor"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

__version__ = "0.1.0"

