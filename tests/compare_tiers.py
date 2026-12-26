"""Generates side-by-side full images & 100% 1:1 face/hand/detail crops across all engine tiers + ablations."""

from __future__ import annotations

import glob
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from sdwebui_ng.config import EngineOptions, LEGACY_WEBUI_ROOT, WORKSPACE_ROOT
from sdwebui_ng.engine import SDXLPipelineManager, parse_generation_parameters, read_png_parameters
from tests.benchmark_parity import compute_metrics, params_from_infotext


def high_freq_energy(im: Image.Image) -> float:
    """Measures Laplacian / gradient sharpness energy to detect any smoothing or quantization noise."""
    arr = np.asarray(im.convert("L"), dtype=np.float32)
    gx = np.abs(arr[:, 1:] - arr[:, :-1]).mean()
    gy = np.abs(arr[1:, :] - arr[:-1, :]).mean()
    return float(gx + gy)


def main() -> None:
    opts = EngineOptions(
        outputs_dir=str(WORKSPACE_ROOT / "outputs"),
        sd_vae="None",
        live_previews_enable=False,
    )
    pipe = SDXLPipelineManager(opts)
    bundle = pipe.ensure_loaded()

    pattern = str(LEGACY_WEBUI_ROOT / "outputs" / "txt2img-images" / "*" / "*.png")
    png_files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    target_path = None
    for fp in png_files:
        info = read_png_parameters(fp)
        if info and bundle.model_name in info:
            target_path = fp
            break
    if target_path is None and png_files:
        target_path = png_files[0]
    if target_path is None:
        raise FileNotFoundError("No reference PNG found for tier comparison.")

    old_im = Image.open(target_path).convert("RGB")
    p = params_from_infotext(parse_generation_parameters(read_png_parameters(target_path)))

    configs = [
        ("1. Exact-Fast (Default)", dict(attn="cudnn_sdpa", late_cfg=False, deepcache=False, fp8=False)),
        ("2. SageAttn-2 Only", dict(attn="sage_int8", late_cfg=False, deepcache=False, fp8=False)),
        ("3. Sage-Fast (Sage+LateCFG)", dict(attn="sage_int8", late_cfg=True, deepcache=False, fp8=False)),
        ("4. FP8 Linear Only", dict(attn="cudnn_sdpa", late_cfg=False, deepcache=False, fp8=True)),
        ("5. DeepCache Only", dict(attn="cudnn_sdpa", late_cfg=False, deepcache=True, fp8=False)),
        ("6. Blackwell-Turbo (All-On)", dict(attn="sage_int8", late_cfg=True, deepcache=True, fp8=True)),
    ]

    results: list[tuple[str, Image.Image, float]] = [("0. Legacy A1111 Original", old_im, 0.0)]
    exact_im: Image.Image | None = None

    print(f"Comparing tiers on {os.path.basename(target_path)} ({old_im.size}, seed={p.seed})...")
    print(f"  0. Legacy A1111 Original: sharpness={high_freq_energy(old_im):.3f}")

    for label, cfg in configs:
        opts.use_triton_kernels = True
        opts.use_cudagraph = True
        opts.use_vae_cudagraph = True
        opts.use_l2_persistence = True
        opts.attention_backend = str(cfg["attn"])
        opts.enable_late_cfg_cache = bool(cfg["late_cfg"])
        opts.enable_deepcache = bool(cfg["deepcache"])
        opts.enable_fp8_linear = bool(cfg["fp8"])

        _ = pipe.txt2img(p)  # warmup / graph capture
        t0 = time.perf_counter()
        res = pipe.txt2img(p)
        dt = time.perf_counter() - t0
        im = res.images[0]
        if exact_im is None:
            exact_im = im
        m_vs_exact = compute_metrics(exact_im, im)
        m_vs_old = compute_metrics(old_im, im)
        hf = high_freq_energy(im)
        print(
            f"  {label:<28} | time={dt:.2f}s | vs_Exact: PSNR={m_vs_exact['psnr_db']:.2f}dB "
            f"Struct8x={m_vs_exact['psnr_8x_struct_db']:.2f}dB MAE={m_vs_exact['mae_255']:.2f} r={m_vs_exact['pearson_r']:.5f} "
            f"| vs_OldA1111: r={m_vs_old['pearson_r']:.4f} | sharpness={hf:.3f}"
        )
        results.append((f"{label} [{dt:.2f}s]", im, dt))

    # Build 4-column main preset grid: Legacy A1111 | Exact-Fast | Sage-Fast | Blackwell-Turbo
    out_dir = WORKSPACE_ROOT / "outputs" / "parity_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    pick_indices = [0, 1, 3, 6]
    w, h = old_im.size
    scale_vis = 0.5  # 768x1152 per panel -> 3096x1200 4-panel overview
    pw, ph = int(w * scale_vis), int(h * scale_vis)
    grid = Image.new("RGB", (pw * 4 + 24, ph + 48), (20, 20, 24))
    draw = ImageDraw.Draw(grid)
    for col, idx in enumerate(pick_indices):
        lbl, im, _ = results[idx]
        x0 = col * (pw + 8)
        grid.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x0, 48))
        draw.text((x0 + 12, 16), lbl, fill=(240, 245, 255))
    full_grid_path = out_dir / "tier_4way_overview.png"
    grid.save(full_grid_path, format="PNG", compress_level=1)

    # Build 100% 1:1 native-pixel zoom crops (Face/Eyes + Hand/Ornament + Wings/Shading) across ALL 7 variants!
    # For 1536x2304 portrait: face is around (420..960, 320..860), hand/cuff around (60..600, 420..960), torso/outfit (420..960, 860..1400)
    crop_boxes = [
        ("Face & Eyes (1:1 512x512)", (360, 360, 872, 872)),
        ("Hand & Hair Detail (1:1 512x512)", (40, 420, 552, 932)),
        ("Outfit & Wing Shading (1:1 512x512)", (440, 920, 952, 1432)),
    ]
    cw, ch = 512, 512
    ncols = len(results)
    nrows = len(crop_boxes)
    crop_canvas = Image.new("RGB", (ncols * (cw + 6), nrows * (ch + 40) + 10), (18, 18, 22))
    cdraw = ImageDraw.Draw(crop_canvas)
    for r_i, (r_title, box) in enumerate(crop_boxes):
        y0 = r_i * (ch + 40)
        for c_i, (lbl, im, _) in enumerate(results):
            x0 = c_i * (cw + 6)
            crop_im = im.crop(box)
            crop_canvas.paste(crop_im, (x0, y0 + 34))
            cdraw.text((x0 + 8, y0 + 10), f"{lbl} | {r_title.split('(')[0].strip()}", fill=(220, 240, 255))
    crops_path = out_dir / "tier_1to1_detail_crops.png"
    crop_canvas.save(crops_path, format="PNG", compress_level=1)
    print(f"\nSaved overview: {full_grid_path}")
    print(f"Saved 1:1 crops: {crops_path}")


if __name__ == "__main__":
    main()
