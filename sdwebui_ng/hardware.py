"""Automatic NVIDIA GPU Capability & Memory Tier Profiler (`sm_75` Turing -> `sm_120` Blackwell).

Enables a single unified codebase to run at 100% hardware ceiling on RTX 5090 (Blackwell, 32GB, 96MB L2)
while automatically adapting precision, SRAM tile shapes, L2 pinning, FP8, CUDAGraph LRU capacity,
Tiled VAE thresholds, and CLIP CPU offloading across RTX 40-series, 30-series / RTX A4000, and 20-series (8GB+).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sysconfig
import torch

from sdwebui_ng import is_wsl_environment


def _probe_triton_toolchain() -> tuple[bool, str]:
    """Verifies both `triton` package and the C compiler + `Python.h` headers required by Triton's JIT launcher."""
    try:
        import triton  # noqa: F401
    except Exception as exc:
        return False, f"triton package unavailable ({exc})"

    if os.name == "nt":
        return True, ""

    missing: list[str] = []
    cc_env = os.environ.get("CC")
    has_cc = bool(
        (cc_env and (shutil.which(cc_env) or Path(cc_env).is_file()))
        or shutil.which("gcc")
        or shutil.which("clang")
    )
    if not has_cc:
        missing.append("C compiler (gcc/clang)")

    scheme = sysconfig.get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    inc_dir = sysconfig.get_paths(scheme=scheme).get("include", "")
    if not inc_dir or not (Path(inc_dir) / "Python.h").is_file():
        missing.append("Python.h headers (python3-dev)")

    if missing:
        return False, "missing " + " and ".join(missing)
    return True, ""


HAS_TRITON, TRITON_DISABLED_REASON = _probe_triton_toolchain()


@dataclass(frozen=True)
class GPUHardwareProfile:
    has_cuda: bool
    is_wsl: bool
    has_triton: bool
    triton_disabled_reason: str
    device_name: str
    arch_family: str
    cc_major: int
    cc_minor: int
    vram_total_gb: float
    l2_cache_mb: float
    sm_count: int

    # Compute & Precision Capabilities
    supports_bf16: bool
    supports_triton_ops: bool
    supports_vae_512_triton: bool
    supports_sage_int8: bool
    supports_fp8_linear: bool
    supports_mxfp8: bool
    supports_l2_persistence: bool

    # Memory & SM Occupancy Adaptations
    offload_clip_to_cpu: bool
    allow_cudagraph: bool
    allow_vae_cudagraph: bool
    max_cudagraph_px: int
    max_cached_graphs: int
    tiled_vae_threshold_px: int
    vae_tile_latent: int
    upscale_tile_size: int
    sage_compact_tiles: bool

    @property
    def cc_tag(self) -> str:
        return f"sm_{self.cc_major}{self.cc_minor}" if self.has_cuda else "cpu"


def _arch_family_name(major: int, minor: int) -> str:
    cc = (major, minor)
    if cc >= (10, 0):
        return "Blackwell"
    if cc >= (9, 0):
        return "Hopper"
    if cc == (8, 9):
        return "Ada"
    if cc >= (8, 0):
        return "Ampere"
    if cc == (7, 5):
        return "Turing"
    return f"CUDA {major}.{minor}"


def detect_hardware_profile(device_id: int = 0) -> GPUHardwareProfile:
    is_wsl = is_wsl_environment()
    if not torch.cuda.is_available():
        return GPUHardwareProfile(
            has_cuda=False,
            is_wsl=is_wsl,
            has_triton=False,
            triton_disabled_reason=TRITON_DISABLED_REASON,
            device_name="CPU",
            arch_family="CPU",
            cc_major=0,
            cc_minor=0,
            vram_total_gb=0.0,
            l2_cache_mb=0.0,
            sm_count=0,
            supports_bf16=False,
            supports_triton_ops=False,
            supports_vae_512_triton=False,
            supports_sage_int8=False,
            supports_fp8_linear=False,
            supports_mxfp8=False,
            supports_l2_persistence=False,
            offload_clip_to_cpu=False,
            allow_cudagraph=False,
            allow_vae_cudagraph=False,
            max_cudagraph_px=0,
            max_cached_graphs=0,
            tiled_vae_threshold_px=1024 * 1024,
            vae_tile_latent=64,
            upscale_tile_size=256,
            sage_compact_tiles=True,
        )

    props = torch.cuda.get_device_properties(device_id)
    major, minor = int(props.major), int(props.minor)
    cc = (major, minor)
    vram_gb = float(props.total_memory) / (1024.0**3)
    l2_mb = float(getattr(props, "L2_cache_size", 0)) / (1024.0**2)
    sm_count = int(getattr(props, "multi_processor_count", 0))

    # Feature Matrix:
    # - sm_75+ (Turing 20-series+): Fused elementwise/reduction Triton ops + NHWC + CUDAGraph
    # - sm_80+ (Ampere 30-series / A4000+): Native BF16 + Split-D 512 VAE Triton (<43KB SRAM) + SageAttention INT8 MMA
    # - sm_89+ (Ada 40-series / Hopper / Blackwell 50-series): Hardware FP8 Tensor Core (_scaled_mm)
    # - L2 >= 32MB (Ada 4070+ / Hopper / Blackwell): L2 Persistence Window Pinning without starving regular conv/GEMM L2
    supports_bf16 = cc >= (8, 0) and torch.cuda.is_bf16_supported()
    supports_triton_ops = HAS_TRITON and cc >= (7, 5)
    supports_vae_512_triton = HAS_TRITON and cc >= (8, 0)
    supports_sage_int8 = HAS_TRITON and cc >= (8, 0)
    supports_fp8_linear = cc >= (8, 9)
    supports_mxfp8 = HAS_TRITON and cc >= (10, 0) and hasattr(torch, "float8_e8m0fnu")
    supports_l2_persistence = cc >= (8, 0) and l2_mb >= 32.0

    # VRAM Tiers:
    # - >= 22GB (3090 / 4090 / A5000 / 5090): 10 CUDAGraph slots, 4.2MP full-frame VAE, 384px SR tile
    # - 11GB - 21GB (A4000 16G / 4060Ti 16G / 3060 12G / 4070 12G / 2080Ti 11G): 3-4 CUDAGraph slots, 2.36MP VAE
    # - < 10.8GB (3070 8G / 3080 10G / 4060 8G / 2070 8G): Auto CLIP CPU offload (saves 1.3GB VRAM), eager fused ops
    offload_clip = vram_gb < 10.8
    allow_cg = vram_gb >= 10.8
    allow_vae_cg = vram_gb >= 22.0
    if vram_gb >= 28.0:
        max_graphs = 10
        max_cg_px = 2560 * 2560
        tile_vae_px = 2048 * 2048
        vae_tile_lat = 128
        sr_tile = 384
    elif vram_gb >= 22.0:
        max_graphs = 8
        max_cg_px = 1600 * 2400
        tile_vae_px = 1600 * 2400
        vae_tile_lat = 128
        sr_tile = 384
    elif vram_gb >= 14.5:
        # 16GB GPUs (RTX A4000 / 4080 / 4060Ti 16G, especially under WSL2 WDDM where >16GB pages to system RAM!):
        # Keep CUDAGraph for base resolutions (<=1280x1536), run Hires Pass-2 via eager fused Triton (0 extra pool lock),
        # skip 3.9GB VAE CUDAGraph, and use 512px (64-latent) Tiled VAE above 1024x1536 (~420MB peak)!
        max_graphs = 3
        max_cg_px = 1280 * 1536
        tile_vae_px = 1024 * 1536
        vae_tile_lat = 64
        sr_tile = 256
    elif vram_gb >= 10.8:
        max_graphs = 2
        max_cg_px = 1024 * 1536
        tile_vae_px = 1024 * 1280
        vae_tile_lat = 64
        sr_tile = 256
    else:
        max_graphs = 0
        max_cg_px = 0
        tile_vae_px = 1024 * 1024
        vae_tile_lat = 64
        sr_tile = 256

    return GPUHardwareProfile(
        has_cuda=True,
        is_wsl=is_wsl,
        has_triton=HAS_TRITON,
        triton_disabled_reason=TRITON_DISABLED_REASON,
        device_name=str(props.name),
        arch_family=_arch_family_name(major, minor),
        cc_major=major,
        cc_minor=minor,
        vram_total_gb=round(vram_gb, 2),
        l2_cache_mb=round(l2_mb, 1),
        sm_count=sm_count,
        supports_bf16=supports_bf16,
        supports_triton_ops=supports_triton_ops,
        supports_vae_512_triton=supports_vae_512_triton,
        supports_sage_int8=supports_sage_int8,
        supports_fp8_linear=supports_fp8_linear,
        supports_mxfp8=supports_mxfp8,
        supports_l2_persistence=supports_l2_persistence,
        offload_clip_to_cpu=offload_clip,
        allow_cudagraph=allow_cg,
        allow_vae_cudagraph=allow_vae_cg,
        max_cudagraph_px=max_cg_px,
        max_cached_graphs=max_graphs,
        tiled_vae_threshold_px=tile_vae_px,
        vae_tile_latent=vae_tile_lat,
        upscale_tile_size=sr_tile,
        sage_compact_tiles=(0 < sm_count < 80),
    )


_CACHED_PROFILE: GPUHardwareProfile | None = None


def get_hardware_profile() -> GPUHardwareProfile:
    global _CACHED_PROFILE
    if _CACHED_PROFILE is None:
        _CACHED_PROFILE = detect_hardware_profile(0)
    return _CACHED_PROFILE
