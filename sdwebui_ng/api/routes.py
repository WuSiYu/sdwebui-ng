"""1:1 A1111-Compatible REST API (`/sdapi/v1/*`) built on FastAPI & Pydantic v2."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException
from PIL import Image, PngImagePlugin
from pydantic import BaseModel, Field

from sdwebui_ng.engine import (
    Img2ImgParams,
    SAMPLER_SPECS,
    SCHEDULER_NAMES,
    SDXLPipelineManager,
    Txt2ImgParams,
     get_pipeline,
    parse_generation_parameters,
    read_png_parameters,
)
from sdwebui_ng.models import list_available_upscalers


def encode_pil_to_base64(image: Image.Image, infotext: str | None = None) -> str:
    buf = io.BytesIO()
    pnginfo = PngImagePlugin.PngInfo()
    info_str = infotext or image.info.get("parameters", "")
    if info_str:
        pnginfo.add_text("parameters", str(info_str))
    image.save(buf, format="PNG", pnginfo=pnginfo, compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_base64_to_pil(b64_str: str) -> Image.Image:
    if "," in b64_str and b64_str.lstrip().startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw))


class Txt2ImgRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 25
    sampler_name: str | None = None
    sampler_index: str | None = None
    scheduler: str = "Automatic"
    cfg_scale: float = 8.0
    cfg_rescale: float = 0.0
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0.0
    seed_resize_from_h: int = 0
    seed_resize_from_w: int = 0
    width: int = 1024
    height: int = 1536
    n_iter: int = 1
    batch_size: int = 1
    enable_hr: bool = False
    hr_scale: float = 1.5
    hr_upscaler: str = "Latent"
    hr_second_pass_steps: int = 0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    denoising_strength: float = 0.8
    override_settings: dict[str, Any] = Field(default_factory=dict)
    save_images: bool = False
    send_images: bool = True


class Img2ImgRequest(BaseModel):
    init_images: list[str]
    mask: str | None = None
    mask_blur: float = 4.0
    inpainting_mask_invert: int = 0
    inpainting_fill: int = 1
    inpaint_full_res: bool = False
    inpaint_full_res_padding: int = 64
    resize_mode: int = 0
    denoising_strength: float = 0.75
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 20
    sampler_name: str | None = None
    sampler_index: str | None = None
    scheduler: str = "Automatic"
    cfg_scale: float = 7.0
    cfg_rescale: float = 0.0
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0.0
    width: int = 1024
    height: int = 1536
    n_iter: int = 1
    batch_size: int = 1
    override_settings: dict[str, Any] = Field(default_factory=dict)
    save_images: bool = False
    send_images: bool = True


class ExtraSingleImageRequest(BaseModel):
    image: str
    upscaling_resize: float = 2.0
    upscaler_1: str = "SwinIR_4x.v2"
    upscaler_2: str = "None"
    extras_upscaler_2_visibility: float = 0.0


class PNGInfoRequest(BaseModel):
    image: str


def build_api_router(pipe: SDXLPipelineManager | None = None) -> APIRouter:
    router = APIRouter(prefix="/sdapi/v1", tags=["A1111-Compatible API"])

    def _pipe() -> SDXLPipelineManager:
        return pipe or get_pipeline()

    @router.post("/txt2img")
    def api_txt2img(req: Txt2ImgRequest) -> dict[str, Any]:
        pm = _pipe()
        sampler = req.sampler_name or req.sampler_index or "DPM++ 2M"
        clip_skip = req.override_settings.get("CLIP_stop_at_last_layers")
        rng_override = req.override_settings.get("randn_source")
        if "sd_model_checkpoint" in req.override_settings:
            pm.ensure_loaded(str(req.override_settings["sd_model_checkpoint"]))

        p = Txt2ImgParams(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            steps=req.steps,
            sampler_name=sampler,
            scheduler=req.scheduler,
            cfg_scale=req.cfg_scale,
            cfg_rescale=req.cfg_rescale,
            seed=req.seed,
            subseed=req.subseed,
            subseed_strength=req.subseed_strength,
            seed_resize_from_h=req.seed_resize_from_h,
            seed_resize_from_w=req.seed_resize_from_w,
            width=req.width,
            height=req.height,
            batch_count=req.n_iter,
            batch_size=req.batch_size,
            clip_skip=int(clip_skip) if clip_skip is not None else None,
            enable_hr=req.enable_hr,
            hr_scale=req.hr_scale,
            hr_upscaler=req.hr_upscaler,
            hr_second_pass_steps=req.hr_second_pass_steps,
            hr_resize_x=req.hr_resize_x,
            hr_resize_y=req.hr_resize_y,
            denoising_strength=req.denoising_strength,
            randn_source=str(rng_override) if rng_override is not None else None,
            save_images=req.save_images,
        )
        res = pm.txt2img(p)
        b64_imgs = [encode_pil_to_base64(im, info) for im, info in zip(res.images, res.infotexts)] if req.send_images else []
        bundle = pm.bundle
        info_payload = {
            "prompt": req.prompt,
            "all_prompts": [req.prompt] * len(res.seeds),
            "negative_prompt": req.negative_prompt,
            "all_negative_prompts": [req.negative_prompt] * len(res.seeds),
            "seed": res.seeds[0] if res.seeds else req.seed,
            "all_seeds": res.seeds,
            "steps": req.steps,
            "sampler_name": sampler,
            "scheduler": req.scheduler,
            "cfg_scale": req.cfg_scale,
            "width": req.width,
            "height": req.height,
            "sd_model_name": bundle.model_name if bundle else "",
            "sd_model_hash": bundle.shorthash if bundle else "",
            "infotexts": res.infotexts,
            "timings_ms": res.timings_ms,
        }
        return {
            "images": b64_imgs,
            "parameters": req.model_dump(),
            "info": json.dumps(info_payload, ensure_ascii=False),
        }

    @router.post("/img2img")
    def api_img2img(req: Img2ImgRequest) -> dict[str, Any]:
        if not req.init_images:
            raise HTTPException(status_code=400, detail="init_images cannot be empty")
        pm = _pipe()
        sampler = req.sampler_name or req.sampler_index or "DPM++ 2M"
        clip_skip = req.override_settings.get("CLIP_stop_at_last_layers")
        rng_override = req.override_settings.get("randn_source")
        if "sd_model_checkpoint" in req.override_settings:
            pm.ensure_loaded(str(req.override_settings["sd_model_checkpoint"]))

        init_pil = decode_base64_to_pil(req.init_images[0])
        mask_pil = decode_base64_to_pil(req.mask) if req.mask else None

        p = Img2ImgParams(
            init_image=init_pil,
            mask_image=mask_pil,
            mask_blur=req.mask_blur,
            inpaint_mask_invert=bool(req.inpainting_mask_invert),
            inpainting_fill=req.inpainting_fill,
            inpaint_full_res=bool(req.inpaint_full_res),
            inpaint_full_res_padding=req.inpaint_full_res_padding,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            steps=req.steps,
            sampler_name=sampler,
            scheduler=req.scheduler,
            cfg_scale=req.cfg_scale,
            cfg_rescale=req.cfg_rescale,
            denoising_strength=req.denoising_strength,
            seed=req.seed,
            subseed=req.subseed,
            subseed_strength=req.subseed_strength,
            width=req.width,
            height=req.height,
            resize_mode=req.resize_mode,
            batch_count=req.n_iter,
            batch_size=req.batch_size,
            clip_skip=int(clip_skip) if clip_skip is not None else None,
            randn_source=str(rng_override) if rng_override is not None else None,
            save_images=req.save_images,
        )
        res = pm.img2img(p)
        b64_imgs = [encode_pil_to_base64(im, info) for im, info in zip(res.images, res.infotexts)] if req.send_images else []
        bundle = pm.bundle
        info_payload = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "seed": res.seeds[0] if res.seeds else req.seed,
            "all_seeds": res.seeds,
            "sd_model_name": bundle.model_name if bundle else "",
            "sd_model_hash": bundle.shorthash if bundle else "",
            "infotexts": res.infotexts,
            "timings_ms": res.timings_ms,
        }
        return {
            "images": b64_imgs,
            "parameters": req.model_dump(exclude={"init_images", "mask"}),
            "info": json.dumps(info_payload, ensure_ascii=False),
        }

    @router.post("/extra-single-image")
    def api_extra_single_image(req: ExtraSingleImageRequest) -> dict[str, Any]:
        pm = _pipe()
        im = decode_base64_to_pil(req.image)
        out, _ = pm.upscale_extras(
            im,
            upscaler_1=req.upscaler_1,
            upscaler_2=req.upscaler_2,
            upscaler_2_visibility=req.extras_upscaler_2_visibility,
            scale_by=req.upscaling_resize,
            save_image=False,
        )
        return {
            "image": encode_pil_to_base64(out),
            "html_info": f"<p>Upscaled {im.width}x{im.height} -> {out.width}x{out.height} ({req.upscaler_1})</p>",
        }

    @router.post("/png-info")
    def api_png_info(req: PNGInfoRequest) -> dict[str, Any]:
        im = decode_base64_to_pil(req.image)
        info = read_png_parameters(im)
        parsed = parse_generation_parameters(info) if info else {}
        return {
            "info": info,
            "items": {"parameters": info} if info else {},
            "parameters": parsed,
        }

    @router.get("/progress")
    def api_progress(skip_current_image: bool = False) -> dict[str, Any]:
        st = _pipe().state
        ratio = st.progress_ratio()
        cur_b64 = None
        if not skip_current_image and st.busy and st.current_image is not None:
            cur_b64 = encode_pil_to_base64(st.current_image)
        return {
            "progress": ratio,
            "eta_relative": 0.0,
            "state": {
                "skipped": st.skipped,
                "interrupted": st.interrupted,
                "job": st.job_name,
                "job_count": 1 if st.busy else 0,
                "sampling_step": st.sampling_step,
                "sampling_steps": st.sampling_steps,
            },
            "current_image": cur_b64,
        }

    @router.post("/interrupt")
    def api_interrupt() -> dict[str, str]:
        _pipe().interrupt()
        return {"status": "interrupted"}

    @router.get("/sd-models")
    def api_sd_models() -> list[dict[str, Any]]:
        pm = _pipe()
        from sdwebui_ng.models import compute_autov2_hash, discover_sdxl_checkpoints

        res = []
        for p in discover_sdxl_checkpoints(pm.opts.model_search_dirs()):
            sh, fh = compute_autov2_hash(p)
            res.append(
                {
                    "title": f"{p.name} [{sh}]",
                    "model_name": p.stem,
                    "hash": sh,
                    "sha256": fh,
                    "filename": str(p),
                }
            )
        return res

    @router.post("/refresh-checkpoints")
    def api_refresh_checkpoints() -> dict[str, Any]:
        return {"models": _pipe().list_checkpoints()}

    @router.get("/sd-vae")
    def api_sd_vae() -> list[dict[str, str]]:
        from sdwebui_ng.models import discover_vaes

        return [{"model_name": p.name, "filename": str(p)} for p in discover_vaes(_pipe().opts.model_search_dirs())]

    @router.get("/loras")
    def api_loras() -> list[dict[str, str]]:
        pm = _pipe()
        pm.refresh_lora_dirs()
        return [{"name": k, "alias": k, "path": str(v)} for k, v in pm.lora_manager.available_loras.items()]

    @router.post("/refresh-loras")
    def api_refresh_loras() -> dict[str, Any]:
        pm = _pipe()
        pm.refresh_lora_dirs()
        return {"count": len(pm.lora_manager.available_loras)}

    @router.get("/samplers")
    def api_samplers() -> list[dict[str, Any]]:
        return [{"name": s.name, "aliases": list(s.aliases), "options": {}} for s in SAMPLER_SPECS]

    @router.get("/schedulers")
    def api_schedulers() -> list[dict[str, str]]:
        return [{"name": s.lower().replace(" ", "_"), "label": s} for s in SCHEDULER_NAMES]

    @router.get("/upscalers")
    def api_upscalers() -> list[dict[str, str]]:
        return [{"name": u, "model_name": u} for u in list_available_upscalers(_pipe().opts.model_search_dirs())]

    @router.get("/options")
    def api_get_options() -> dict[str, Any]:
        return _pipe().opts.to_dict()

    @router.post("/options")
    def api_set_options(updates: dict[str, Any]) -> dict[str, Any]:
        pm = _pipe()
        old_ckpt = pm.opts.sd_model_checkpoint
        old_vae = pm.opts.sd_vae
        old_vp = pm.opts.vae_precision
        pm.opts.update_from_dict(updates)
        pm.opts.save()
        ckpt_changed = pm.opts.sd_model_checkpoint != old_ckpt and bool(pm.opts.sd_model_checkpoint)
        vae_changed = pm.opts.sd_vae != old_vae or pm.opts.vae_precision != old_vp
        if ckpt_changed or (vae_changed and (pm.bundle is not None or bool(pm.list_checkpoints()))):
            pm.ensure_loaded(pm.opts.sd_model_checkpoint)
        return pm.opts.to_dict()

    return router


def mount_sdapi(app: FastAPI, pipe: SDXLPipelineManager | None = None) -> None:
    app.include_router(build_api_router(pipe))
