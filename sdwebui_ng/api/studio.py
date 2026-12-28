"""High-Speed Studio API (`/api/studio/*`) for the React + Tailwind Antigravity Frontend.
Provides zero-base64 file URLs, disk-cached WebP thumbnails, instant A1111 infotext/PNG parsing,
45k+ image gallery browsing, RTX 5090 engine preset switching, and <2ms live TAESD preview polling.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel
import torch

from sdwebui_ng.config import WORKSPACE_ROOT, detect_engine_preset_id
from sdwebui_ng.hardware import get_hardware_profile
from sdwebui_ng.engine import (
    Img2ImgParams,
    SAMPLER_SPECS,
    SCHEDULER_NAMES,
    SDXLPipelineManager,
    Txt2ImgParams,
    get_pipeline,
    has_generation_parameters,
    parse_generation_parameters,
    read_png_parameters,
)
from sdwebui_ng.engine.queue import StudioQueueManager
from sdwebui_ng.models import list_available_upscalers
from sdwebui_ng.ui.image_browser import BROWSER_SOURCES, ImageBrowserIndex

THUMB_CACHE_DIR = WORKSPACE_ROOT / ".cache" / "thumbs"

def _build_preset_specs(hw=None) -> list[dict[str, str]]:
    hw = hw or get_hardware_profile()
    if hw.supports_mxfp8:
        fast_plus_label = "+ INT8 & Hires MXFP8, Fast+"
        turbo_plus_label = "Full MXFP8 + Max DC, Turbo+"
    elif hw.supports_fp8_linear:
        fast_plus_label = "+ INT8 & Hires FP8, Fast+"
        turbo_plus_label = "Full FP8 + Max DC, Turbo+"
    elif hw.supports_sage_int8:
        fast_plus_label = "+ INT8 Attn & LateCFG, Fast+"
        turbo_plus_label = "+ Max DeepCache, Turbo+"
    else:
        fast_plus_label = "+ LateCFG Cache, Fast+"
        turbo_plus_label = "+ Max DeepCache, Turbo+"

    return [
        {
            "id": "fast",
            "label": "Triton + CUDAGraph, Fast",
            "subtitle": "Default full-precision · Fused kernels & static CUDAGraph",
        },
        {
            "id": "fast_plus",
            "label": fast_plus_label,
            "subtitle": "Zero-skip flagship · INT8 attention, interleaved LateCFG + final true CFG, and Hires MXFP8/FP8",
        },
        {
            "id": "turbo",
            "label": "+ Mid DeepCache, Turbo",
            "subtitle": "Composition-locked fast tier · FP16 base framing + coherent mid-window DeepCache + final true CFG",
        },
        {
            "id": "turbo_plus",
            "label": turbo_plus_label,
            "subtitle": "Maximum speed batch draft · Full-pass MXFP8/FP8 & wide-window DeepCache",
        },
        {
            "id": "slow",
            "label": "Eager, Slow",
            "subtitle": "Unfused native baseline · Pure PyTorch op-by-op execution",
        },
    ]


_detect_preset_id = detect_engine_preset_id


def _detect_rng_preset_id(opts) -> str:
    """Strict 6-field parity check for Sampling & RNG profile (`cross_gpu` / `a1111_legacy` / `custom`)."""
    sig = (
        str(opts.randn_source).upper(),
        str(opts.emphasis),
        int(opts.eta_noise_seed_delta),
        bool(opts.pad_cond_uncond),
        bool(opts.sgm_noise_multiplier),
        bool(opts.sdxl_clip_l_skip),
    )
    if sig == ("NV", "Original", 0, False, False, False):
        return "cross_gpu"
    if sig == ("GPU", "Original", 0, False, False, False):
        return "a1111_legacy"
    return "custom"


def _decode_data_url(b64_str: str) -> Image.Image:
    if "," in b64_str and b64_str.lstrip().startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw))


def _encode_png_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_jpeg_preview(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _file_url(p: Path | str) -> str:
    pt = Path(p)
    return f"/api/studio/file/{quote(pt.name)}?path={quote(str(pt), safe='')}"


def _thumb_url(p: Path | str, w: int = 420) -> str:
    return f"/api/studio/thumb?path={quote(str(p), safe='')}&w={w}"


class StudioTxt2ImgRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 25
    sampler_name: str = "DPM++ 2M"
    scheduler: str = "Automatic"
    cfg_scale: float = 8.0
    cfg_rescale: float = 0.0
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0.0
    width: int = 1024
    height: int = 1536
    batch_count: int = 1
    batch_size: int = 1
    clip_skip: int = 2
    enable_hr: bool = False
    hr_scale: float = 1.5
    hr_upscaler: str = "Latent"
    hr_second_pass_steps: int = 0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    denoising_strength: float = 0.8


class StudioImg2ImgRequest(BaseModel):
    mode: str = "img2img"  # "img2img" | "inpaint" | "inpaint_sketch"
    init_image: str | None = None  # data URL or null if init_path given
    init_path: str | None = None
    mask_image: str | None = None  # data URL or null
    sketch_image: str | None = None  # RGBA colored paint stroke overlay data URL
    sketch_alpha: float = 0.85
    sketch_inpaint_only: bool = True
    mask_blur: float = 4.0
    inpaint_mask_invert: bool = False
    inpainting_fill: int = 1  # 0=fill, 1=original, 2=latent noise, 3=latent nothing
    inpaint_full_res: bool = False  # True = Only masked, False = Whole picture
    inpaint_full_res_padding: int = 64
    inpaint_region_cache: bool = True
    resize_mode: int = 0  # 0=Just resize, 1=Crop and resize, 2=Resize and fill
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 20
    sampler_name: str = "DPM++ 2M"
    scheduler: str = "Karras"
    cfg_scale: float = 7.0
    cfg_rescale: float = 0.0
    denoising_strength: float = 0.75
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0.0
    width: int = 1024
    height: int = 1536
    batch_count: int = 1
    batch_size: int = 1
    clip_skip: int = 2


class StudioUpscaleRequest(BaseModel):
    image: str | None = None
    image_path: str | None = None
    scale_by: float = 2.0
    upscaler_1: str = "SwinIR_4x.v2"
    upscaler_2: str = "None"
    upscaler_2_visibility: float = 0.0


class ParseTextRequest(BaseModel):
    text: str


class InspectPngRequest(BaseModel):
    image: str


class PresetSwitchRequest(BaseModel):
    preset_id: str


class GalleryActionRequest(BaseModel):
    path: str
    also_delete_favorite: bool = False


class StudioQueueEnqueueRequest(BaseModel):
    mode: str = "txt2img"  # "txt2img" | "img2img"
    txt2img: StudioTxt2ImgRequest | None = None
    img2img: StudioImg2ImgRequest | None = None


class StudioQueueCancelRequest(BaseModel):
    task_id: int | None = None
    clear_all: bool = False


def build_studio_router(pipe: SDXLPipelineManager | None = None) -> APIRouter:
    router = APIRouter(prefix="/api/studio", tags=["Antigravity Studio UI"])
    THUMB_CACHE_DIR.mkdir(mode=0o755, parents=True, exist_ok=True)
    _browser_holder: dict[str, ImageBrowserIndex] = {}

    def _pipe() -> SDXLPipelineManager:
        return pipe or get_pipeline()

    def _browser() -> ImageBrowserIndex:
        pm = _pipe()
        if "inst" not in _browser_holder:
            _browser_holder["inst"] = ImageBrowserIndex(pm.opts)
        return _browser_holder["inst"]

    def _format_generation_items(res: Any, fallback_seed: int) -> list[dict[str, Any]]:
        ib = _browser()
        items: list[dict[str, Any]] = []
        for idx, im in enumerate(res.images):
            sp = res.saved_paths[idx] if idx < len(res.saved_paths) else None
            seed_v = res.seeds[idx] if idx < len(res.seeds) else fallback_seed
            info_v = res.infotexts[idx] if idx < len(res.infotexts) else ""
            if sp and Path(sp).exists():
                url = _file_url(sp)
                t_url = _thumb_url(sp, 360)
                p_str = str(sp)
                fname = Path(sp).name
                fav = ib.is_favorite(sp)
            else:
                url = _encode_png_data_url(im)
                t_url = url
                p_str = ""
                fname = f"seed-{seed_v}.png"
                fav = False
            items.append(
                {
                    "url": url,
                    "thumb_url": t_url,
                    "path": p_str,
                    "filename": fname,
                    "seed": seed_v,
                    "infotext": info_v,
                    "width": im.width,
                    "height": im.height,
                    "is_favorite": fav,
                }
            )
        return items

    _queue = StudioQueueManager(_pipe, _format_generation_items)

    def _validate_image_path(raw_path: str) -> Path:
        pm = _pipe()
        try:
            target = Path(raw_path).resolve()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid path: {exc}") from exc

        allowed_roots = [
            Path(pm.opts.outputs_dir).resolve(),
            Path(pm.opts.legacy_outputs_dir).resolve(),
        ]
        if not any(target == root or root in target.parents for root in allowed_roots):
            raise HTTPException(status_code=403, detail="Access denied outside output directories")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Image file not found")
        return target

    def _resolve_valid_checkpoints(pm: SDXLPipelineManager) -> tuple[list[str], str]:
        """Returns discovered checkpoints and heals stale/missing sd_model_checkpoint values."""
        ckpts = list(pm.list_checkpoints())
        cur = (pm.opts.sd_model_checkpoint or "").strip()
        if pm.bundle is not None and pm.bundle.checkpoint_path.is_file():
            bname = pm.bundle.checkpoint_path.name
            if bname not in ckpts:
                ckpts.insert(0, bname)
            return ckpts, bname
        if cur and cur in ckpts:
            return ckpts, cur
        if cur and Path(cur).is_file():
            cname = Path(cur).name
            if cname not in ckpts:
                ckpts.insert(0, cname)
            return ckpts, cname
        healed = ckpts[0] if ckpts else ""
        pm.opts.sd_model_checkpoint = healed
        return ckpts, healed

    def _status_payload() -> dict[str, Any]:
        pm = _pipe()
        opts = pm.opts
        hw = get_hardware_profile()
        gpu_avail = hw.has_cuda
        gpu_name = hw.device_name
        vram_alloc = (torch.cuda.memory_allocated(0) / (1024**3)) if gpu_avail else 0.0
        vram_total = hw.vram_total_gb
        b = pm.bundle
        flags: list[str] = []
        if hw.has_cuda:
            flags.append(hw.cc_tag)
        if opts.use_triton_kernels and hw.supports_triton_ops:
            flags.append("Triton")
        if opts.use_cudagraph and hw.allow_cudagraph:
            flags.append("CUDAGraph")
        if opts.use_l2_persistence and hw.supports_l2_persistence:
            flags.append(f"L2-{int(hw.l2_cache_mb)}MB")
        if opts.attention_backend == "sage_int8" and hw.supports_sage_int8:
            flags.append("SageINT8")
        else:
            flags.append("SDPA")
        fm = opts.fp8_linear_mode
        dm = opts.deepcache_mode
        if opts.enable_late_cfg_cache:
            flags.append("LateCFG")
        if dm == "aggressive":
            flags.append("DC-Max")
        elif dm == "balanced":
            flags.append("DC-Mid")
        if fm != "off" and hw.supports_fp8_linear:
            fp8_tag = "MXFP8" if hw.supports_mxfp8 else "FP8"
            flags.append(f"{fp8_tag}-HR" if fm == "hires_only" else fp8_tag)
        if hw.offload_clip_to_cpu:
            flags.append("CLIP-Offload")
        eff_pred = pm.resolve_prediction_mode()
        if eff_pred == "v_pred_ztsnr":
            flags.append("v-pred+ZTSNR")
        elif eff_pred == "v_pred":
            flags.append("v-pred")
        _ckpt_list, active_ckpt = _resolve_valid_checkpoints(pm)
        return {
            "gpu_name": gpu_name,
            "vram_allocated_gb": round(vram_alloc, 2),
            "vram_total_gb": round(vram_total, 1),
            "model_name": b.model_name if b else (Path(active_ckpt).stem if active_ckpt else "No Checkpoint"),
            "checkpoint": b.checkpoint_path.name if b else active_ckpt,
            "shorthash": b.shorthash if b else "",
            "vae": opts.sd_vae,
            "vae_shorthash": (b.vae_shorthash or "") if b else "",
            "loaded": b is not None,
            "prediction_type": eff_pred,
            "detected_prediction_type": b.detected_prediction_type if b else "eps",
            "preset_id": _detect_preset_id(opts, hw),
            "rng_preset_id": _detect_rng_preset_id(opts),
            "engine_flags": flags,
            "supports_fp8_linear": hw.supports_fp8_linear,
            "supports_mxfp8": hw.supports_mxfp8,
            "supports_sage_int8": hw.supports_sage_int8,
        }

    @router.get("/bootstrap")
    def studio_bootstrap() -> dict[str, Any]:
        pm = _pipe()
        opts = pm.opts
        pm.refresh_lora_dirs()
        upscalers = list_available_upscalers(opts.model_search_dirs())
        checkpoints, _ = _resolve_valid_checkpoints(pm)
        vaes = pm.list_vaes()
        has_legacy = Path(opts.legacy_outputs_dir).is_dir()
        sources = (
            BROWSER_SOURCES
            if has_legacy
            else [s for s in BROWSER_SOURCES if not s.startswith("Legacy ")]
        )
        return {
            "status": _status_payload(),
            "presets": _build_preset_specs(),
            "checkpoints": checkpoints,
            "vaes": vaes,
            "loras": sorted(pm.lora_manager.available_loras.keys()),
            "samplers": [s.name for s in SAMPLER_SPECS],
            "schedulers": list(SCHEDULER_NAMES),
            "upscalers": upscalers,
            "pixel_upscalers": [u for u in upscalers if not u.startswith("Latent")],
            "browser_sources": sources,
            "options": opts.to_dict(),
            "queue": _queue.snapshot(include_latest_by_mode=True),
        }

    @router.get("/status")
    def studio_status() -> dict[str, Any]:
        return _status_payload()

    @router.get("/progress")
    async def studio_progress(
        since: int = Query(0, ge=0),
        skip_preview: bool = Query(False),
        after_task: int | None = Query(None),
    ) -> dict[str, Any]:
        st = _pipe().state
        ib = _browser()
        q_snap = _queue.snapshot(after_task=after_task)
        has_queue_work = (q_snap["active_task"] is not None) or (q_snap["queued_count"] > 0)
        if not st.busy:
            return {
                "busy": has_queue_work,
                "job_id": st.job_id,
                "progress": 0.0,
                "sampling_step": st.sampling_step,
                "sampling_steps": st.sampling_steps,
                "job": st.job_name,
                "stop_after_current": False,
                "interrupted": st.interrupted,
                "preview_url": None,
                "completed_images": 0,
                "total_images": 0,
                "new_items": [],
                "queue": q_snap,
            }

        job_id = st.job_id
        entries = list(st.stream_entries)
        ready_entries = []
        for ent in entries:
            if ent.future is not None:
                if not ent.future.done():
                    break
                if ent.future.exception() is not None:
                    break
            ready_entries.append(ent)

        ready_count = len(ready_entries)
        new_items: list[dict[str, Any]] = []
        for ent in ready_entries[min(since, ready_count) : ready_count]:
            if ent.out_path is not None and ent.out_path.is_file():
                url = _file_url(ent.out_path)
                t_url = _thumb_url(ent.out_path, 360)
                p_str = str(ent.out_path)
                fname = ent.out_path.name
                fav = ib.is_favorite(ent.out_path)
            else:
                url = _encode_png_data_url(ent.image)
                t_url = url
                p_str = ""
                fname = f"seed-{ent.seed}.png"
                fav = False
            new_items.append(
                {
                    "url": url,
                    "thumb_url": t_url,
                    "path": p_str,
                    "filename": fname,
                    "seed": ent.seed,
                    "infotext": ent.infotext,
                    "width": ent.width,
                    "height": ent.height,
                    "is_favorite": fav,
                }
            )

        preview_url = None
        if not skip_preview and st.current_image is not None:
            try:
                preview_url = _encode_jpeg_preview(st.current_image)
            except Exception:
                preview_url = None

        return {
            "busy": True,
            "job_id": job_id,
            "progress": round(st.progress_ratio(), 4),
            "sampling_step": st.sampling_step,
            "sampling_steps": st.sampling_steps,
            "job": st.job_name,
            "stop_after_current": st.stop_after_current,
            "interrupted": st.interrupted,
            "preview_url": preview_url,
            "completed_images": ready_count,
            "total_images": st.total_images,
            "new_items": new_items,
            "queue": q_snap,
        }

    @router.post("/interrupt")
    async def studio_interrupt() -> dict[str, Any]:
        mode = _pipe().request_stop()
        st = _pipe().state
        return {
            "status": mode,
            "stop_after_current": st.stop_after_current,
            "interrupted": st.interrupted,
        }

    @router.post("/refresh")
    def studio_refresh() -> dict[str, Any]:
        pm = _pipe()
        pm.refresh_lora_dirs()
        ckpts, _ = _resolve_valid_checkpoints(pm)
        return {
            "checkpoints": ckpts,
            "vaes": pm.list_vaes(),
            "loras": sorted(pm.lora_manager.available_loras.keys()),
            "status": _status_payload(),
            "options": pm.opts.to_dict(),
        }

    @router.post("/preset")
    def studio_set_preset(req: PresetSwitchRequest) -> dict[str, Any]:
        pm = _pipe()
        opts = pm.opts
        pid = req.preset_id
        hw = get_hardware_profile()
        if pid == "fast":
            opts.update_from_dict(
                {
                    "use_triton_kernels": True,
                    "use_cudagraph": True,
                    "use_vae_cudagraph": True,
                    "use_l2_persistence": True,
                    "attention_backend": "cudnn_sdpa",
                    "enable_late_cfg_cache": False,
                    "fp8_linear_mode": "off",
                    "deepcache_mode": "off",
                }
            )
        elif pid == "fast_plus":
            opts.update_from_dict(
                {
                    "use_triton_kernels": True,
                    "use_cudagraph": True,
                    "use_vae_cudagraph": True,
                    "use_l2_persistence": True,
                    "attention_backend": "sage_int8",
                    "enable_late_cfg_cache": True,
                    "late_cfg_start_ratio": 0.44,
                    "fp8_linear_mode": "hires_only" if hw.supports_fp8_linear else "off",
                    "deepcache_mode": "off",
                }
            )
        elif pid == "turbo":
            opts.update_from_dict(
                {
                    "use_triton_kernels": True,
                    "use_cudagraph": True,
                    "use_vae_cudagraph": True,
                    "use_l2_persistence": True,
                    "attention_backend": "sage_int8",
                    "enable_late_cfg_cache": True,
                    "late_cfg_start_ratio": 0.44,
                    "fp8_linear_mode": "hires_only" if hw.supports_fp8_linear else "off",
                    "deepcache_mode": "balanced",
                }
            )
        elif pid == "turbo_plus":
            opts.update_from_dict(
                {
                    "use_triton_kernels": True,
                    "use_cudagraph": True,
                    "use_vae_cudagraph": True,
                    "use_l2_persistence": True,
                    "attention_backend": "sage_int8",
                    "enable_late_cfg_cache": True,
                    "late_cfg_start_ratio": 0.44,
                    "fp8_linear_mode": "full" if hw.supports_fp8_linear else "off",
                    "deepcache_mode": "aggressive",
                }
            )
        elif pid == "slow":
            opts.update_from_dict(
                {
                    "use_triton_kernels": False,
                    "use_cudagraph": False,
                    "use_vae_cudagraph": False,
                    "use_l2_persistence": False,
                    "attention_backend": "cudnn_sdpa",
                    "enable_late_cfg_cache": False,
                    "fp8_linear_mode": "off",
                    "deepcache_mode": "off",
                }
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unknown preset_id: {pid}")
        opts.save()
        if not opts.use_cudagraph and not pm.state.busy:
            if pm.runner is not None:
                pm.runner.clear_graphs()
            if pm.bundle is not None:
                pm.bundle.vae._decode_graphs.clear()
            if pm.device.type == "cuda":
                torch.cuda.empty_cache()
        return {"status": _status_payload(), "options": opts.to_dict()}

    @router.post("/options")
    def studio_update_options(updates: dict[str, Any]) -> dict[str, Any]:
        pm = _pipe()
        opts = pm.opts
        old_ckpt = opts.sd_model_checkpoint
        old_vae = opts.sd_vae
        old_vp = opts.vae_precision
        opts.update_from_dict(updates)
        opts.save()
        ckpt_changed = opts.sd_model_checkpoint != old_ckpt and bool(opts.sd_model_checkpoint)
        vae_changed = opts.sd_vae != old_vae or opts.vae_precision != old_vp
        if ckpt_changed or (vae_changed and (pm.bundle is not None or bool(pm.list_checkpoints()))):
            pm.ensure_loaded(opts.sd_model_checkpoint)
        return {"status": _status_payload(), "options": opts.to_dict()}

    def _build_txt2img_params(req: StudioTxt2ImgRequest) -> Txt2ImgParams:
        return Txt2ImgParams(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            steps=max(1, int(req.steps)),
            sampler_name=req.sampler_name,
            scheduler=req.scheduler,
            cfg_scale=float(req.cfg_scale),
            cfg_rescale=float(req.cfg_rescale),
            seed=int(req.seed),
            subseed=int(req.subseed),
            subseed_strength=float(req.subseed_strength),
            width=int(req.width),
            height=int(req.height),
            batch_count=max(1, min(512, int(req.batch_count))),
            batch_size=max(1, min(8, int(req.batch_size))),
            clip_skip=int(req.clip_skip),
            enable_hr=bool(req.enable_hr),
            hr_scale=float(req.hr_scale),
            hr_upscaler=req.hr_upscaler,
            hr_second_pass_steps=int(req.hr_second_pass_steps),
            hr_resize_x=int(req.hr_resize_x),
            hr_resize_y=int(req.hr_resize_y),
            denoising_strength=float(req.denoising_strength),
            save_images=True,
        )

    def _build_img2img_params(req: StudioImg2ImgRequest) -> Img2ImgParams:
        init_im: Image.Image | None = None
        if req.init_image:
            init_im = _decode_data_url(req.init_image)
        elif req.init_path:
            vp = _validate_image_path(req.init_path)
            init_im = Image.open(vp).convert("RGB")
        if init_im is None:
            raise HTTPException(status_code=400, detail="Input source image is required.")

        mask_im = _decode_data_url(req.mask_image) if (req.mode == "inpaint" and req.mask_image) else None
        sketch_im = (
            _decode_data_url(req.sketch_image)
            if (req.mode == "inpaint_sketch" and req.sketch_image)
            else None
        )
        return Img2ImgParams(
            init_image=init_im,
            mask_image=mask_im,
            sketch_image=sketch_im,
            sketch_alpha=float(req.sketch_alpha),
            sketch_inpaint_only=bool(req.sketch_inpaint_only),
            mask_blur=float(req.mask_blur),
            inpaint_mask_invert=bool(req.inpaint_mask_invert),
            inpainting_fill=int(req.inpainting_fill),
            inpaint_full_res=bool(req.inpaint_full_res),
            inpaint_full_res_padding=int(req.inpaint_full_res_padding),
            inpaint_region_cache=bool(req.inpaint_region_cache),
            resize_mode=int(req.resize_mode),
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            steps=max(1, int(req.steps)),
            sampler_name=req.sampler_name,
            scheduler=req.scheduler,
            cfg_scale=float(req.cfg_scale),
            cfg_rescale=float(req.cfg_rescale),
            denoising_strength=float(req.denoising_strength),
            seed=int(req.seed),
            subseed=int(req.subseed),
            subseed_strength=float(req.subseed_strength),
            width=int(req.width),
            height=int(req.height),
            batch_count=max(1, min(512, int(req.batch_count))),
            batch_size=max(1, min(8, int(req.batch_size))),
            clip_skip=int(req.clip_skip),
            save_images=True,
        )

    @router.post("/queue/enqueue")
    def studio_queue_enqueue(req: StudioQueueEnqueueRequest) -> dict[str, Any]:
        if req.mode == "txt2img":
            if req.txt2img is None:
                raise HTTPException(status_code=400, detail="txt2img payload required")
            p = _build_txt2img_params(req.txt2img)
            raw_p = " ".join(req.txt2img.prompt.strip().split())
            summary = (raw_p[:42] + "…") if len(raw_p) > 42 else (raw_p or "txt2img")
            return _queue.enqueue("txt2img", p, summary)
        if req.mode == "img2img":
            if req.img2img is None:
                raise HTTPException(status_code=400, detail="img2img payload required")
            p_i = _build_img2img_params(req.img2img)
            raw_p = " ".join(req.img2img.prompt.strip().split())
            tag = (
                "Inpaint"
                if req.img2img.mode in ("inpaint", "inpaint_sketch")
                else "img2img"
            )
            summary = (raw_p[:38] + "…") if len(raw_p) > 38 else (raw_p or tag)
            return _queue.enqueue("img2img", p_i, summary)
        raise HTTPException(status_code=400, detail=f"Unsupported queue mode: {req.mode}")

    @router.post("/queue/cancel")
    def studio_queue_cancel(req: StudioQueueCancelRequest) -> dict[str, Any]:
        return _queue.cancel(task_id=req.task_id, clear_all=req.clear_all)

    @router.post("/txt2img")
    def studio_txt2img(req: StudioTxt2ImgRequest) -> dict[str, Any]:
        pm = _pipe()
        p = _build_txt2img_params(req)
        res = pm.txt2img(p)
        items = _format_generation_items(res, req.seed)
        done_steps = pm.state.sampling_step or pm.state.sampling_steps or int(req.steps)
        return {
            "items": items,
            "elapsed_sec": round(res.elapsed_sec, 3),
            "done_steps": done_steps,
            "timings_ms": {k: round(v, 1) for k, v in res.timings_ms.items()},
            "status": _status_payload(),
        }

    @router.post("/img2img")
    def studio_img2img(req: StudioImg2ImgRequest) -> dict[str, Any]:
        pm = _pipe()
        p = _build_img2img_params(req)
        res = pm.img2img(p)
        items = _format_generation_items(res, req.seed)
        return {
            "items": items,
            "elapsed_sec": round(res.elapsed_sec, 3),
            "timings_ms": {k: round(v, 1) for k, v in res.timings_ms.items()},
            "status": _status_payload(),
        }

    @router.post("/upscale")
    def studio_upscale(req: StudioUpscaleRequest) -> dict[str, Any]:
        pm = _pipe()
        im: Image.Image | None = None
        if req.image:
            im = _decode_data_url(req.image)
        elif req.image_path:
            vp = _validate_image_path(req.image_path)
            im = Image.open(vp)
        if im is None:
            raise HTTPException(status_code=400, detail="Input image is required for upscaling.")

        out, sp = pm.upscale_extras(
            im,
            upscaler_1=req.upscaler_1,
            upscaler_2=req.upscaler_2,
            upscaler_2_visibility=float(req.upscaler_2_visibility),
            scale_by=float(req.scale_by),
            save_image=True,
        )
        url = _file_url(sp) if (sp and sp.exists()) else _encode_png_data_url(out)
        return {
            "url": url,
            "path": str(sp) if sp else "",
            "filename": sp.name if sp else "upscaled.png",
            "src_width": im.width,
            "src_height": im.height,
            "width": out.width,
            "height": out.height,
        }

    @router.post("/parse-params")
    def studio_parse_params(req: ParseTextRequest) -> dict[str, Any]:
        has_p = has_generation_parameters(req.text)
        parsed = parse_generation_parameters(req.text) if has_p else {}
        return {"found": has_p, "parsed": parsed}

    def _extract_infotext_any(fp: Path) -> str:
        ib = _browser()
        if fp.suffix.lower() == ".png":
            return ib.get_infotext_cached(fp)
        try:
            with Image.open(fp) as im:
                return read_png_parameters(im)
        except Exception:
            return ""

    def _find_latest_disk_infotext(mode: str | None = None) -> tuple[str, str]:
        pm = _pipe()
        exts = (".png", ".webp", ".jpg", ".jpeg")
        if mode == "txt2img":
            subdirs: tuple[str, ...] = ("txt2img-images",)
        elif mode == "img2img":
            subdirs = ("img2img-images",)
        else:
            subdirs = ("txt2img-images", "img2img-images")

        # 1. Check new outputs directory first
        new_root = Path(pm.opts.outputs_dir)
        new_candidates: list[tuple[int, Path]] = []
        for sub in subdirs:
            d = new_root / sub
            if not d.is_dir():
                continue
            for root, _dirs, files in os.walk(d):
                rp = Path(root)
                for fn in files:
                    if fn.lower().endswith(exts):
                        fp = rp / fn
                        try:
                            new_candidates.append((fp.stat().st_mtime_ns, fp))
                        except OSError:
                            continue
        new_candidates.sort(key=lambda x: x[0], reverse=True)
        for _mt, fp in new_candidates[:20]:
            info = _extract_infotext_any(fp).strip()
            if info:
                return info, fp.name

        # 2. Fallback to legacy A1111 outputs (scan newest date subdirectories first so 45k+ images take <1ms)
        old_root = Path(pm.opts.legacy_outputs_dir)
        old_dirs: list[tuple[str, int, Path]] = []
        old_top_files: list[tuple[int, Path]] = []
        for sub in subdirs:
            d = old_root / sub
            if not d.is_dir():
                continue
            try:
                with os.scandir(d) as it:
                    for entry in it:
                        try:
                            st = entry.stat()
                        except OSError:
                            continue
                        if entry.is_dir():
                            old_dirs.append((entry.name, st.st_mtime_ns, Path(entry.path)))
                        elif entry.is_file() and entry.name.lower().endswith(exts):
                            old_top_files.append((st.st_mtime_ns, Path(entry.path)))
            except OSError:
                continue

        old_dirs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_legacy: tuple[int, str, str] | None = None

        for _dname, _dmt, dpath in old_dirs[:6]:
            sub_files: list[tuple[int, Path]] = []
            for root, _dirs, files in os.walk(dpath):
                rp = Path(root)
                for fn in files:
                    if fn.lower().endswith(exts):
                        fp = rp / fn
                        try:
                            sub_files.append((fp.stat().st_mtime_ns, fp))
                        except OSError:
                            continue
            sub_files.sort(key=lambda x: x[0], reverse=True)
            for mt, fp in sub_files[:10]:
                info = _extract_infotext_any(fp).strip()
                if info:
                    if best_legacy is None or mt > best_legacy[0]:
                        best_legacy = (mt, info, fp.name)
                    break

        old_top_files.sort(key=lambda x: x[0], reverse=True)
        for mt, fp in old_top_files[:10]:
            if best_legacy is not None and mt <= best_legacy[0]:
                break
            info = _extract_infotext_any(fp).strip()
            if info:
                best_legacy = (mt, info, fp.name)
                break

        if best_legacy is not None:
            return best_legacy[1], best_legacy[2]
        return "", ""

    @router.get("/last-params")
    def studio_last_params(mode: str = Query("all")) -> dict[str, Any]:
        pm = _pipe()
        clean_mode = mode if mode in ("txt2img", "img2img") else None
        if clean_mode is not None:
            cached = pm.last_infotext_by_mode.get(clean_mode)
            raw_info = cached[0].strip() if cached else ""
            filename = cached[1] if cached else ""
            if not raw_info:
                raw_info, filename = _find_latest_disk_infotext(clean_mode)
                if raw_info:
                    pm.last_infotext_by_mode[clean_mode] = (raw_info, filename)
        else:
            raw_info = pm.last_infotext.strip()
            filename = pm.last_image_name
            if not raw_info:
                raw_info, filename = _find_latest_disk_infotext(None)
                if raw_info:
                    pm.last_infotext = raw_info
                    pm.last_image_name = filename
        if not raw_info:
            return {"found": False, "filename": "", "raw_infotext": "", "parsed": {}}

        parsed = parse_generation_parameters(raw_info)
        for seed_key in ("Seed", "Variation seed", "Variation seed strength"):
            parsed.pop(seed_key, None)
        return {
            "found": bool(parsed),
            "filename": filename,
            "raw_infotext": raw_info,
            "parsed": parsed,
        }

    @router.post("/inspect-png")
    def studio_inspect_png(req: InspectPngRequest) -> dict[str, Any]:
        im = _decode_data_url(req.image)
        raw_info = read_png_parameters(im)
        parsed = parse_generation_parameters(raw_info) if raw_info else {}
        return {
            "found": bool(raw_info),
            "raw_infotext": raw_info,
            "parsed": parsed,
            "width": im.width,
            "height": im.height,
        }

    @router.get("/gallery")
    def studio_gallery(
        source: str = Query("New: txt2img"),
        q: str = Query(""),
        sort: str = Query("Newest First"),
        page: int = Query(1, ge=1),
        per_page: int = Query(48, ge=6, le=300),
    ) -> dict[str, Any]:
        ib = _browser()
        _gal_items, paths, summary, cur_page, total_pages = ib.query_page(
            source=source,
            search_query=q,
            sort_by=sort,
            page=page,
            per_page=per_page,
        )
        items: list[dict[str, Any]] = []
        for fp_str in paths:
            fp = Path(fp_str)
            info = ib.get_infotext_cached(fp)
            parsed = parse_generation_parameters(info) if info else {}
            try:
                size_kb = round(fp.stat().st_size / 1024.0, 1)
            except OSError:
                size_kb = 0.0
            items.append(
                {
                    "path": fp_str,
                    "filename": fp.name,
                    "url": _file_url(fp),
                    "thumb_url": _thumb_url(fp, 400),
                    "size_kb": size_kb,
                    "infotext": info,
                    "parsed": parsed,
                    "is_favorite": ib.is_favorite(fp),
                }
            )
        return {
            "items": items,
            "summary": summary,
            "page": cur_page,
            "total_pages": total_pages,
            "source": source,
        }

    @router.post("/gallery/favorite")
    def studio_gallery_favorite(req: GalleryActionRequest) -> dict[str, Any]:
        vp = _validate_image_path(req.path)
        favorited, msg = _browser().toggle_favorite(str(vp))
        return {
            "favorited": favorited,
            "filename": vp.name,
            "message": msg,
        }

    @router.post("/gallery/delete")
    def studio_gallery_delete(req: GalleryActionRequest) -> dict[str, str]:
        vp = _validate_image_path(req.path)
        msg = _browser().delete_image(str(vp), also_delete_favorite=req.also_delete_favorite)
        return {"message": msg}

    @router.get("/file")
    @router.get("/file/{_filename}")
    def studio_serve_file(
        path: str = Query(...),
        _filename: str | None = None,
        download: bool = Query(False),
    ) -> FileResponse:
        target = _validate_image_path(path)
        disp_type = "attachment" if download else "inline"
        safe_name = target.name.replace('"', "")
        return FileResponse(
            target,
            headers={
                "Cache-Control": "public, max-age=86400",
                "Content-Disposition": f'{disp_type}; filename="{safe_name}"',
            },
        )

    @router.get("/thumb")
    def studio_serve_thumb(
        path: str = Query(...),
        w: int = Query(400, ge=120, le=1024),
    ) -> FileResponse:
        target = _validate_image_path(path)
        st = target.stat()
        cache_key = hashlib.sha1(f"{target}:{st.st_mtime_ns}:{w}".encode("utf-8")).hexdigest()
        thumb_path = THUMB_CACHE_DIR / f"{cache_key}.webp"
        if not thumb_path.exists():
            with Image.open(target) as im:
                rgb = im.convert("RGB")
                if rgb.width > w:
                    new_h = max(1, int(round(rgb.height * (w / rgb.width))))
                    rgb = rgb.resize((w, new_h), resample=Image.Resampling.BILINEAR)
                rgb.save(thumb_path, format="WEBP", quality=82, method=0)
        return FileResponse(
            thumb_path,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=604800, immutable"},
        )

    return router


def mount_studio_api(app: FastAPI, pipe: SDXLPipelineManager | None = None) -> None:
    app.include_router(build_studio_router(pipe))
