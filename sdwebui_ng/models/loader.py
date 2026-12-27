"""Zero-Copy Fast SDXL Checkpoint & External VAE Loader.
Features:
1. Instantiates CLIP-L + OpenCLIP-bigG + 2.6B UNet + VAE on `torch.device("meta")` in <2ms (0 CPU RAM wasted!).
2. Streams tensors straight from `.safetensors` mmap onto RTX 5090 GPU, casting on-device and binding via `assign=True`.
3. Computes & caches A1111 `AutoV2` 10-char SHA256 short hash (e.g., `735cf3fefc` for `illustriousXL10_v10`).
4. Supports hot-swapping external `sdxl_vae.safetensors` vs built-in checkpoint VAE!
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import time
from typing import Iterator

from safetensors import safe_open
import torch

from sdwebui_ng.config import WORKSPACE_ROOT
from sdwebui_ng.models.clip_sdxl import SDXLClipLModel, SDXLDualConditioner, SDXLOpenCLIPBigGModel
from sdwebui_ng.models.unet_sdxl import SDXLUNetModel
from sdwebui_ng.models.vae_sdxl import SDXLAutoencoderKL


_HASH_CACHE_FILE = WORKSPACE_ROOT / ".cache" / "model_hashes.json"

_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
if hasattr(torch, "float8_e4m3fn"):
    _SAFETENSORS_DTYPE_MAP["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _SAFETENSORS_DTYPE_MAP["F8_E5M2"] = torch.float8_e5m2


class _PythonPreadSafetensors:
    """Zero-mmap, zero-RAM-spike streaming `.safetensors` reader using a reusable pinned DMA buffer."""

    def __init__(self, filepath: str, device: str = "cpu") -> None:
        self._fp = open(filepath, "rb", buffering=4 * 1024 * 1024)
        self._device = torch.device(device)
        hdr_len_bytes = self._fp.read(8)
        if len(hdr_len_bytes) < 8:
            self._fp.close()
            raise ValueError(f"Truncated safetensors file: {filepath}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        raw_meta = json.loads(self._fp.read(hdr_len).decode("utf-8"))
        self._data_base = 8 + hdr_len
        self._specs: dict[str, tuple[str, list[int], int, int]] = {}
        max_nbytes = 0
        for k, info in raw_meta.items():
            if k == "__metadata__":
                continue
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            self._specs[k] = (info["dtype"], info["shape"], s, e)
            if e - s > max_nbytes:
                max_nbytes = e - s

        self._staging_u8: torch.Tensor | None = None
        self._staging_mv: memoryview | None = None
        if max_nbytes > 0:
            cap = min(max_nbytes, 256 * 1024 * 1024)
            if self._device.type == "cuda":
                try:
                    self._staging_u8 = torch.empty((cap,), dtype=torch.uint8, device="cpu", pin_memory=True)
                except RuntimeError:
                    self._staging_u8 = torch.empty((cap,), dtype=torch.uint8, device="cpu")
            else:
                self._staging_u8 = torch.empty((cap,), dtype=torch.uint8, device="cpu")
            self._staging_mv = memoryview(self._staging_u8.numpy())

    def __enter__(self) -> _PythonPreadSafetensors:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._staging_mv = None
        self._staging_u8 = None
        self._fp.close()

    def keys(self) -> list[str]:
        return list(self._specs.keys())

    def offset_keys(self) -> list[str]:
        return [k for k, _ in sorted(self._specs.items(), key=lambda kv: kv[1][2])]

    def get_tensor(self, name: str) -> torch.Tensor:
        dt_str, shape, s, e = self._specs[name]
        dt = _SAFETENSORS_DTYPE_MAP[dt_str]
        nbytes = e - s
        if nbytes == 0:
            return torch.empty(shape, dtype=dt, device=self._device)

        target_pos = self._data_base + s
        if self._fp.tell() != target_pos:
            self._fp.seek(target_pos)

        if self._staging_u8 is not None and self._staging_mv is not None and nbytes <= len(self._staging_mv):
            mv = self._staging_mv[:nbytes]
            got = 0
            while got < nbytes:
                n = self._fp.readinto(mv[got:])
                if not n:
                    raise EOFError(f"Unexpected EOF reading tensor {name}")
                got += n
            cpu_view = self._staging_u8[:nbytes].view(dt).reshape(shape)
            if self._device.type == "cpu":
                return cpu_view.clone()
            out = torch.empty(shape, dtype=dt, device=self._device)
            out.copy_(cpu_view, non_blocking=False)
            return out

        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        while got < nbytes:
            n = self._fp.readinto(mv[got:])
            if not n:
                raise EOFError(f"Unexpected EOF reading tensor {name}")
            got += n
        cpu_t = torch.frombuffer(buf, dtype=dt).reshape(shape)
        if self._device.type == "cpu":
            return cpu_t.clone()
        return cpu_t.to(device=self._device)


def _acquire_safetensors_reader(path_str: str, device: str):
    # Tier 1: Fast zero-copy mmap -> target device
    ctx = None
    entered = False
    try:
        ctx = safe_open(path_str, framework="pt", device=device)
        handle = ctx.__enter__()
        entered = True
        if device != "cpu":
            ks = handle.offset_keys() if hasattr(handle, "offset_keys") else handle.keys()
            if ks:
                _ = handle.get_tensor(ks[0])
        return ctx, handle
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        raise
    except OSError:
        if entered and ctx is not None:
            ctx.__exit__(None, None, None)

    # Tier 2: safetensors >= 0.8.0 native Rust `pread` backend (tries target CUDA device, then CPU)
    candidates = [device, "cpu"] if device != "cpu" else ["cpu"]
    for target_dev in candidates:
        ctx = None
        entered = False
        try:
            ctx = safe_open(path_str, framework="pt", device=target_dev, backend="pread")
            handle = ctx.__enter__()
            entered = True
            if target_dev != "cpu":
                ks = handle.offset_keys() if hasattr(handle, "offset_keys") else handle.keys()
                if ks:
                    _ = handle.get_tensor(ks[0])
            return ctx, handle
        except (OSError, TypeError):
            if entered and ctx is not None:
                ctx.__exit__(None, None, None)
            continue

    # Tier 3: Pure-Python sequential buffered reader (works on every filesystem & safetensors version)
    py_ctx = _PythonPreadSafetensors(path_str, device=device)
    return py_ctx, py_ctx.__enter__()


@contextlib.contextmanager
def open_safetensors_compat(filepath: str | Path, device: str = "cpu") -> Iterator[object]:
    """Opens `.safetensors` lazily via `mmap` when supported, automatically falling back to
    non-mmap `pread` streaming when `mmap(2)` fails with `ENODEV` (`os error 19`, e.g. WSL2 `/mnt/*`
    9p DrvFs mounts, VirtioFS, SMB, or NFS) or when direct CUDA `safe_open` is unsupported.
    """
    ctx, handle = _acquire_safetensors_reader(str(filepath), device)
    try:
        yield handle
    finally:
        ctx.__exit__(None, None, None)


def compute_autov2_hash(filepath: Path) -> tuple[str, str]:
    """Returns (shorthash_10char, full_sha256) with instant mtime+size disk cache."""
    st = filepath.stat()
    cache_key = f"{filepath.resolve()}::{st.st_size}::{int(st.st_mtime)}"
    cache: dict[str, str] = {}
    if _HASH_CACHE_FILE.exists():
        try:
            cache = json.loads(_HASH_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    if cache_key in cache:
        full_h = cache[cache_key]
        return full_h[:10], full_h

    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while buf := f.read(16 * 1024 * 1024):
            h.update(buf)
    full_h = h.hexdigest()
    cache[cache_key] = full_h
    _HASH_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _HASH_CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return full_h[:10], full_h


@dataclass
class LoadedSDXLBundle:
    checkpoint_path: Path
    model_name: str
    shorthash: str
    full_hash: str
    vae_name: str
    vae_shorthash: str | None
    conditioner: SDXLDualConditioner
    unet: SDXLUNetModel
    vae: SDXLAutoencoderKL
    load_time_sec: float


def discover_sdxl_checkpoints(models_dir: str | Path) -> list[Path]:
    sd_dir = Path(models_dir) / "Stable-diffusion"
    if not sd_dir.is_dir():
        return []
    large: list[Path] = []
    all_files: list[Path] = []
    for p in sorted(sd_dir.rglob("*.safetensors")):
        # Prefer >=5GB full SDXL checkpoints when sharing a mixed SD1.5+SDXL folder; fall back to any .safetensors if pruned/FP8
        try:
            if not p.is_file():
                continue
            all_files.append(p)
            if p.stat().st_size >= 5_000_000_000:
                large.append(p)
        except OSError:
            continue
    return large if large else all_files


def discover_vaes(models_dir: str | Path) -> list[Path]:
    vae_dir = Path(models_dir) / "VAE"
    if not vae_dir.is_dir():
        return []
    res: list[Path] = []
    for ext in ("*.safetensors", "*.pt", "*.ckpt"):
        res.extend(p for p in sorted(vae_dir.rglob(ext)) if p.is_file())
    return res


def resolve_checkpoint_path(name_or_title: str, models_dir: str | Path) -> Path:
    clean = (name_or_title or "").split("[")[0].strip()
    candidates = discover_sdxl_checkpoints(models_dir)
    if clean:
        for p in candidates:
            if p.name == clean or p.stem == clean:
                return p
        # Fallback exact file path (must be a file, never the parent directory when clean == ""!)
        direct = Path(models_dir) / "Stable-diffusion" / clean
        if direct.is_file():
            return direct
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No SDXL .safetensors checkpoint found in {Path(models_dir) / 'Stable-diffusion'}")


@torch.inference_mode()
def load_sdxl_checkpoint_fast(
    checkpoint_path: str | Path,
    device: torch.device | str = "cuda",
    unet_dtype: torch.dtype = torch.float16,
    vae_dtype: torch.dtype = torch.bfloat16,
    external_vae_path: str | Path | None = None,
) -> LoadedSDXLBundle:
    """Zero-copy meta-skeleton + direct GPU safetensors streaming loader."""
    t0 = time.perf_counter()
    ckpt_path = Path(checkpoint_path)
    dev = torch.device(device)

    # 1. Construct entire 3.5B parameter graph on `meta` device in <2 ms (0 bytes RAM/VRAM!)
    with torch.device("meta"):
        clip_l = SDXLClipLModel()
        clip_g = SDXLOpenCLIPBigGModel()
        unet = SDXLUNetModel()
        vae = SDXLAutoencoderKL()

    sd_clip_l: dict[str, torch.Tensor] = {}
    sd_clip_g: dict[str, torch.Tensor] = {}
    sd_unet: dict[str, torch.Tensor] = {}
    sd_vae: dict[str, torch.Tensor] = {}

    p_l = "conditioner.embedders.0.transformer."
    p_g = "conditioner.embedders.1.model."
    p_u = "model.diffusion_model."
    p_v = "first_stage_model."

    dev_str = f"cuda:{dev.index or 0}" if dev.type == "cuda" else "cpu"

    # 2. Stream tensors sequentially from safetensors into GPU memory (mmap with automatic WSL2/9p pread fallback)!
    with open_safetensors_compat(ckpt_path, device=dev_str) as f:
        iter_keys = f.offset_keys() if hasattr(f, "offset_keys") else f.keys()
        for key in iter_keys:
            if key.startswith(p_u):
                sd_unet[key[len(p_u) :]] = f.get_tensor(key).to(device=dev, dtype=unet_dtype)
            elif key.startswith(p_g):
                sub = key[len(p_g) :]
                if sub != "logit_scale" and not sub.startswith("visual.") and sub != "attn_mask":
                    sd_clip_g[sub] = f.get_tensor(key).to(device=dev, dtype=unet_dtype)
            elif key.startswith(p_l):
                sub = key[len(p_l) :]
                if sub != "text_model.embeddings.position_ids":
                    sd_clip_l[sub] = f.get_tensor(key).to(device=dev, dtype=unet_dtype)
            elif key.startswith(p_v) and external_vae_path is None:
                sd_vae[key[len(p_v) :]] = f.get_tensor(key).to(device=dev, dtype=vae_dtype)

    vae_name = "None"
    vae_shorthash: str | None = None
    if external_vae_path is not None:
        ext_p = Path(external_vae_path)
        if ext_p.is_file():
            vae_name = ext_p.name
            vae_shorthash, _ = compute_autov2_hash(ext_p)
            if ext_p.suffix.lower() == ".safetensors":
                with open_safetensors_compat(ext_p, device=dev_str) as vf:
                    v_keys = vf.offset_keys() if hasattr(vf, "offset_keys") else vf.keys()
                    for k in v_keys:
                        clean_k = k[len(p_v) :] if k.startswith(p_v) else k
                        if not clean_k.startswith("loss."):
                            sd_vae[clean_k] = vf.get_tensor(k).to(device=dev, dtype=vae_dtype)
            else:
                raw_v = torch.load(str(ext_p), map_location=dev, weights_only=True)
                raw_sd = raw_v.get("state_dict", raw_v)
                for k, val in raw_sd.items():
                    clean_k = k[len(p_v) :] if k.startswith(p_v) else k
                    if not clean_k.startswith("loss."):
                        sd_vae[clean_k] = val.to(device=dev, dtype=vae_dtype)

    # 3. Materialize directly onto meta modules via `assign=True` (0 copy, 0 peak memory spike!)
    miss_l, unexp_l = clip_l.load_state_dict(sd_clip_l, strict=False, assign=True)
    clip_l.text_model.embeddings.position_ids = torch.arange(77, device=dev).expand((1, -1))
    miss_l = [k for k in miss_l if not k.endswith("position_ids")]
    if miss_l:
        raise RuntimeError(f"Missing CLIP-L keys: {miss_l[:5]} (unexpected: {unexp_l[:5]})")

    miss_g, unexp_g = clip_g.load_state_dict(sd_clip_g, strict=False, assign=True)
    if miss_g:
        raise RuntimeError(f"Missing OpenCLIP-bigG keys: {miss_g[:5]} (unexpected: {unexp_g[:5]})")

    miss_u, unexp_u = unet.load_state_dict(sd_unet, strict=False, assign=True)
    if miss_u:
        raise RuntimeError(f"Missing SDXL UNet keys: {miss_u[:5]} (unexpected: {unexp_u[:5]})")

    miss_v, unexp_v = vae.load_state_dict(sd_vae, strict=False, assign=True)
    if miss_v:
        raise RuntimeError(f"Missing SDXL VAE keys: {miss_v[:5]} (unexpected: {unexp_v[:5]})")

    # 4. Finalize NHWC layout & fuse Self-Attn W_qkv / Cross-Attn W_kv / VAE QKV!
    clip_l.eval()
    clip_g.eval()
    unet.finalize_for_inference(dtype=unet_dtype)
    vae.finalize_for_inference(dtype=vae_dtype)
    conditioner = SDXLDualConditioner(clip_l, clip_g)

    shorthash, full_hash = compute_autov2_hash(ckpt_path)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0

    return LoadedSDXLBundle(
        checkpoint_path=ckpt_path,
        model_name=ckpt_path.stem,
        shorthash=shorthash,
        full_hash=full_hash,
        vae_name=vae_name,
        vae_shorthash=vae_shorthash,
        conditioner=conditioner,
        unet=unet,
        vae=vae,
        load_time_sec=dt,
    )
