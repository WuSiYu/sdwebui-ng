"""A1111-Compatible Latent & Neural Super-Resolution Upscalers.
Supports SwinIR v2 (Swin2SR `SwinIR_4x.v2.pth`), SwinIR v1 (`SwinIR_4x.pth`), ESRGAN, RealESRGAN,
DAT, HAT, and ScuNET via `spandrel` + RTX 5090 2D Cosine-Feathered Tiled Execution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import spandrel
import torch
import torch.nn.functional as F
from tqdm import tqdm

from sdwebui_ng.config import GLOBAL_OPTS
from sdwebui_ng.hardware import get_hardware_profile
from sdwebui_ng.models.loader import open_safetensors_compat

# Exact A1111 shared.py latent_upscale_modes
LATENT_UPSCALE_MODES: dict[str, dict[str, object]] = {
    "Latent": {"mode": "bilinear", "antialias": False},
    "Latent (antialiased)": {"mode": "bilinear", "antialias": True},
    "Latent (bicubic)": {"mode": "bicubic", "antialias": False},
    "Latent (bicubic antialiased)": {"mode": "bicubic", "antialias": True},
    "Latent (nearest)": {"mode": "nearest", "antialias": False},
    "Latent (nearest-exact)": {"mode": "nearest-exact", "antialias": False},
}

BUILTIN_INTERP_UPSCALERS = ["Lanczos", "Bicubic", "Nearest"]
MODEL_SUBDIRS = ("SwinIR", "Swin2SR", "RealESRGAN", "ESRGAN", "DAT", "HAT", "ScuNET")
DEFAULT_PIXEL_UPSCALER = "SwinIR_4x.v2"

UPSCALER_ALIASES: dict[str, list[str]] = {
    "SwinIR_4x.v2": ["SwinIR_4x.v2.pth", "Swin2SR_RealWorldSR_X4_64_BSRGAN_PSNR.pth"],
    "SwinIR v2": ["SwinIR_4x.v2.pth", "Swin2SR_RealWorldSR_X4_64_BSRGAN_PSNR.pth"],
    "SwinIR 4x v2": ["SwinIR_4x.v2.pth"],
    "Swin2SR": ["SwinIR_4x.v2.pth"],
    "SwinIR_4x": ["SwinIR_4x.pth", "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth"],
    "SwinIR 4x": ["SwinIR_4x.pth", "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth"],
    "R-ESRGAN 4x+": ["RealESRGAN_x4plus.pth", "R-ESRGAN 4x+.pth"],
    "R-ESRGAN 4x+ Anime6B": ["RealESRGAN_x4plus_anime_6B.pth", "R-ESRGAN 4x+ Anime6B.pth"],
}

_SPANDREL_CACHE: dict[str, spandrel.ImageModelDescriptor[Any]] = {}
_FEATHER_CACHE: dict[tuple[int, int, int, str, torch.dtype], torch.Tensor] = {}


def is_latent_upscaler(name: str | None) -> bool:
    if not name:
        return True
    return name in LATENT_UPSCALE_MODES


def upscale_latent(
    samples: torch.Tensor,
    target_h_lat: int,
    target_w_lat: int,
    mode_name: str = "Latent",
) -> torch.Tensor:
    spec = LATENT_UPSCALE_MODES.get(mode_name, LATENT_UPSCALE_MODES["Latent"])
    mode = str(spec["mode"])
    antialias = bool(spec["antialias"])
    if mode in ("nearest", "nearest-exact"):
        return F.interpolate(samples, size=(target_h_lat, target_w_lat), mode=mode)
    return F.interpolate(samples, size=(target_h_lat, target_w_lat), mode=mode, antialias=antialias)


def discover_upscaler_files(models_dir: str | Path) -> dict[str, Path]:
    """Discovers all neural upscaler weights across SwinIR / ESRGAN / RealESRGAN / DAT / ScuNET."""
    mdir = Path(models_dir)
    found: dict[str, Path] = {}
    for sub in MODEL_SUBDIRS:
        d = mdir / sub
        if not d.is_dir():
            continue
        for ext in ("*.pth", "*.pt", "*.safetensors"):
            for p in sorted(d.glob(ext)):
                stem = p.stem
                if stem not in found:
                    found[stem] = p

    # Place SwinIR_4x.v2 first if available!
    ordered: dict[str, Path] = {}
    if DEFAULT_PIXEL_UPSCALER in found:
        ordered[DEFAULT_PIXEL_UPSCALER] = found[DEFAULT_PIXEL_UPSCALER]
    for k, v in found.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


def list_available_upscalers(models_dir: str | Path) -> list[str]:
    """Returns full list of Latent + Neural (SwinIR v2 first!) + Classical interpolation upscalers."""
    discovered = list(discover_upscaler_files(models_dir).keys())
    names: list[str] = list(LATENT_UPSCALE_MODES.keys())
    for u in discovered:
        if u not in names:
            names.append(u)
    for b in BUILTIN_INTERP_UPSCALERS:
        if b not in names:
            names.append(b)
    return names


def resolve_upscaler_path(upscaler_name: str, models_dir: Path) -> Path | None:
    discovered = discover_upscaler_files(models_dir)
    if upscaler_name in discovered:
        return discovered[upscaler_name]

    low_map = {k.lower(): v for k, v in discovered.items()}
    if upscaler_name.lower() in low_map:
        return low_map[upscaler_name.lower()]

    candidates = UPSCALER_ALIASES.get(
        upscaler_name,
        [f"{upscaler_name}.pth", f"{upscaler_name}.pt", f"{upscaler_name}.safetensors"],
    )
    for sub in MODEL_SUBDIRS:
        for fn in candidates:
            p = models_dir / sub / fn
            if p.is_file():
                return p
    return None


def _get_2d_feather_window(
    h: int,
    w: int,
    overlap: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (h, w, overlap, str(device), dtype)
    if key in _FEATHER_CACHE:
        return _FEATHER_CACHE[key]

    def _1d_ramp(length: int, ov: int) -> torch.Tensor:
        w1 = torch.ones(length, device=device, dtype=torch.float32)
        ramp = min(ov, length // 2)
        if ramp > 1:
            t = torch.linspace(0.0, torch.pi, ramp + 2, device=device, dtype=torch.float32)[1:-1]
            fade = 0.5 * (1.0 - torch.cos(t))
            w1[:ramp] = fade
            w1[-ramp:] = fade.flip(0)
        return w1

    wy = _1d_ramp(h, overlap)
    wx = _1d_ramp(w, overlap)
    win2d = (wy[:, None] * wx[None, :]).clamp_min(1e-4).to(dtype=dtype)[None, None, :, :]
    _FEATHER_CACHE[key] = win2d
    return win2d


def _load_spandrel_descriptor(weight_path: Path, device: torch.device) -> spandrel.ImageModelDescriptor[Any]:
    key = f"{weight_path.resolve()}:{device}"
    if key in _SPANDREL_CACHE:
        return _SPANDREL_CACHE[key]

    loader = spandrel.ModelLoader(device=device)
    try:
        desc = loader.load_from_file(str(weight_path))
    except OSError:
        if weight_path.suffix.lower() != ".safetensors":
            raise
        from spandrel.__helpers.canonicalize import canonicalize_state_dict

        sd: dict[str, torch.Tensor] = {}
        with open_safetensors_compat(weight_path, device=str(device)) as sf:
            iter_keys = sf.offset_keys() if hasattr(sf, "offset_keys") else sf.keys()
            for k in iter_keys:
                sd[k] = sf.get_tensor(k).to(device=device)
        desc = loader.load_from_state_dict(canonicalize_state_dict(sd))
    if not isinstance(desc, spandrel.ImageModelDescriptor):
        raise TypeError(f"Unsupported non-image spandrel model: {weight_path}")

    if device.type == "cuda" and desc.supports_half:
        desc.to(device=device, dtype=torch.float16)
    else:
        desc.to(device=device, dtype=torch.float32)

    desc.eval()
    _SPANDREL_CACHE[key] = desc
    return desc


def upscale_pil_neural(
    im: Image.Image,
    upscaler_name: str,
    models_dir: Path,
    tile_size: int | None = None,
    tile_overlap: int = 32,
) -> Image.Image | None:
    """Runs SwinIR v2 (Swin2SR) / SwinIR / ESRGAN / DAT with seamless 2D cosine-feathered tiling."""
    weight_path = resolve_upscaler_path(upscaler_name, models_dir)
    if weight_path is None:
        return None

    hw = get_hardware_profile()
    if tile_size is None:
        tile_size = hw.upscale_tile_size

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    desc = _load_spandrel_descriptor(weight_path, device)
    model_dtype = next(desc.model.parameters()).dtype
    scale = int(desc.scale)
    use_bf16_autocast = (
        device.type == "cuda"
        and model_dtype == torch.float32
        and hw.supports_bf16
    )

    rgb_np = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
    img_t = (
        torch.from_numpy(rgb_np)
        .to(device=device, dtype=model_dtype)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .div_(255.0)
    )

    _, c, h, w = img_t.shape

    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_bf16_autocast,
    ):
        # Small images fit in a single seamless pass without tiling
        if (h <= tile_size and w <= tile_size) or desc.tiling == spandrel.ModelTiling.DISCOURAGED:
            out_t = desc(img_t)
        else:
            eff_h = min(tile_size, h)
            eff_w = min(tile_size, w)
            stride_y = max(16, eff_h - tile_overlap)
            stride_x = max(16, eff_w - tile_overlap)

            y_starts = list(range(0, max(1, h - eff_h), stride_y))
            if not y_starts or y_starts[-1] != h - eff_h:
                y_starts.append(max(0, h - eff_h))

            x_starts = list(range(0, max(1, w - eff_w), stride_x))
            if not x_starts or x_starts[-1] != w - eff_w:
                x_starts.append(max(0, w - eff_w))

            out_acc = torch.zeros((1, c, h * scale, w * scale), device=device, dtype=torch.float32)
            w_acc = torch.zeros((1, 1, h * scale, w * scale), device=device, dtype=torch.float32)
            win = _get_2d_feather_window(
                eff_h * scale,
                eff_w * scale,
                tile_overlap * scale,
                device=device,
                dtype=torch.float32,
            )

            total_tiles = len(y_starts) * len(x_starts)
            pbar = tqdm(
                total=total_tiles,
                desc=f"Upscale ({weight_path.stem})",
                unit="tile",
                dynamic_ncols=True,
                disable=not GLOBAL_OPTS.show_tqdm or total_tiles <= 1,
            )
            try:
                for y0 in y_starts:
                    for x0 in x_starts:
                        patch = img_t[:, :, y0 : y0 + eff_h, x0 : x0 + eff_w]
                        up_patch = desc(patch).float()
                        oy0, oy1 = y0 * scale, (y0 + eff_h) * scale
                        ox0, ox1 = x0 * scale, (x0 + eff_w) * scale
                        # Edge tiles keep full weight=1.0 on outer image borders
                        cur_win = win
                        if (y0 == 0 or y0 + eff_h == h) or (x0 == 0 or x0 + eff_w == w):
                            cur_win = win.clone()
                            if y0 == 0:
                                cur_win[:, :, : tile_overlap * scale, :] = cur_win[
                                    :, :, tile_overlap * scale : tile_overlap * scale + 1, :
                                ]
                            if y0 + eff_h == h:
                                cur_win[:, :, -tile_overlap * scale :, :] = cur_win[
                                    :, :, -tile_overlap * scale - 1 : -tile_overlap * scale, :
                                ]
                            if x0 == 0:
                                cur_win[:, :, :, : tile_overlap * scale] = cur_win[
                                    :, :, :, tile_overlap * scale : tile_overlap * scale + 1
                                ]
                            if x0 + eff_w == w:
                                cur_win[:, :, :, -tile_overlap * scale :] = cur_win[
                                    :, :, :, -tile_overlap * scale - 1 : -tile_overlap * scale
                                ]
                        out_acc[:, :, oy0:oy1, ox0:ox1].add_(up_patch * cur_win)
                        w_acc[:, :, oy0:oy1, ox0:ox1].add_(cur_win)
                        pbar.update(1)
            finally:
                pbar.close()

            out_t = out_acc.div_(w_acc.clamp_min(1e-5))

        out_u8 = (
            out_t[0]
            .clamp(0.0, 1.0)
            .permute(1, 2, 0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
    return Image.fromarray(out_u8, mode="RGB")


def resize_pil_a1111(
    image: Image.Image,
    target_w: int,
    target_h: int,
    resize_mode: int = 0,
    upscaler_name: str = DEFAULT_PIXEL_UPSCALER,
    models_dir: str | Path | None = None,
) -> Image.Image:
    """
    Exact A1111 images.resize_image Modes:
      0 = Just resize
      1 = Crop and resize
      2 = Resize and fill
    """
    image = image.convert("RGB")

    def _do_resize(im: Image.Image, w: int, h: int) -> Image.Image:
        if im.width == w and im.height == h:
            return im
        if upscaler_name == "Nearest":
            return im.resize((w, h), resample=Image.Resampling.NEAREST)
        if upscaler_name == "Bicubic":
            return im.resize((w, h), resample=Image.Resampling.BICUBIC)
        if upscaler_name not in ("Lanczos", "None", "") and models_dir is not None:
            sr_im = upscale_pil_neural(im, upscaler_name, Path(models_dir))
            if sr_im is not None:
                if sr_im.width == w and sr_im.height == h:
                    return sr_im
                return sr_im.resize((w, h), resample=Image.Resampling.LANCZOS)
        return im.resize((w, h), resample=Image.Resampling.LANCZOS)

    if resize_mode == 0:
        return _do_resize(image, target_w, target_h)

    ratio = target_w / target_h
    src_ratio = image.width / image.height

    if resize_mode == 1:  # Crop and resize
        up_w = target_w if src_ratio < ratio else image.width * target_h // image.height
        up_h = target_h if src_ratio >= ratio else image.height * target_w // image.width
        resized = _do_resize(image, up_w, up_h)
        left = (up_w - target_w) // 2
        top = (up_h - target_h) // 2
        return resized.crop((left, top, left + target_w, top + target_h))

    # Mode 2: Resize and fill
    up_w = target_w if src_ratio > ratio else image.width * target_h // image.height
    up_h = target_h if src_ratio <= ratio else image.height * target_w // image.width
    resized = _do_resize(image, up_w, up_h)
    res = Image.new("RGB", (target_w, target_h))
    left = (target_w - up_w) // 2
    top = (target_h - up_h) // 2
    res.paste(resized, (left, top))
    if left > 0:
        res.paste(resized.crop((0, 0, 1, up_h)).resize((left, up_h)), (0, top))
        res.paste(
            resized.crop((up_w - 1, 0, up_w, up_h)).resize((target_w - left - up_w, up_h)),
            (left + up_w, top),
        )
    if top > 0:
        res.paste(resized.crop((0, 0, up_w, 1)).resize((up_w, top)), (left, 0))
        res.paste(
            resized.crop((0, up_h - 1, up_w, up_h)).resize((up_w, target_h - top - up_h)),
            (left, top + up_h),
        )
    return res
