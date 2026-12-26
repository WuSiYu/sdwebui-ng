"""sdwebui-ng: Modernized SDXL WebUI with Triton & CUDAGraph Engine."""

import os
from pathlib import Path


def is_wsl_environment() -> bool:
    """Detects Windows Subsystem for Linux (WSL2 `/dev/dxg` WDDM GPU paravirtualization)."""
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    if Path("/dev/dxg").exists():
        return True
    try:
        rel = Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in rel or "wsl" in rel
    except OSError:
        return False


_CACHE_ROOT = Path(__file__).resolve().parent.parent / ".cache"
os.environ.setdefault("TRITON_CACHE_DIR", str(_CACHE_ROOT / "triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE_ROOT / "inductor"))

# PyTorch's `expandable_segments:True` uses CUDA Virtual Memory Management (`cuMemCreate` / `cuMemSetAccess`
# + RDMA VMM flags), which fails under WSL2's `/dev/dxg` WDDM bridge with `CUDA driver error: unknown error`.
if not is_wsl_environment():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
elif "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"].replace(
        "expandable_segments:True", "expandable_segments:False"
    )

__version__ = "0.2.0"

