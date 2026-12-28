"""End-to-End High-Speed SDXL Generation Pipeline (`txt2img`, `Hires.fix`, `img2img`, `Extras`).
Includes:
- Exact A1111 math parity + shared-pool CUDAGraph execution
- Triton GPU RGB uint8 postprocessing + Pinned-Memory Async Copy Stream
- Multi-threaded background PNG + Infotext disk saver (Double-Buffered I/O!)
- Thread-safe generation progress & live side-stream preview state for WebUI and `/sdapi/v1/progress`!
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import datetime
import hashlib
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter
import torch
from tqdm import tqdm

from sdwebui_ng.config import EngineOptions, GLOBAL_OPTS, format_engine_version_tag
from sdwebui_ng.hardware import get_hardware_profile
from sdwebui_ng.engine.cudagraph_runner import CUDAGraphUNetRunner, PreparedTrajectoryDenoiser
from sdwebui_ng.engine.infotext import format_infotext, save_image_fast_with_pnginfo
from sdwebui_ng.engine.prompt_parser import get_prompt_schedules, parse_prompt_attention, strip_prompt_comments
from sdwebui_ng.engine.rng import ImageRNG, resolve_seed
from sdwebui_ng.engine.samplers import get_sampler_spec, run_sampler_loop, setup_img2img_steps
from sdwebui_ng.engine.schedulers import DiscreteEpsSchedule, build_partial_sigmas, build_sigmas
from sdwebui_ng.kernels import fused_vae_to_uint8_rgb
from sdwebui_ng.models import (
    FastLatentPreviewer,
    LoRAManager,
    LoadedSDXLBundle,
    discover_sdxl_checkpoints,
    discover_vaes,
    extract_loras_from_prompt,
    is_latent_upscaler,
    load_sdxl_checkpoint_fast,
    resize_pil_a1111,
    resolve_checkpoint_path,
    upscale_latent,
)


@dataclass
class StreamedImageEntry:
    future: Future | None
    out_path: Path | None
    image: Image.Image
    seed: int
    infotext: str
    width: int
    height: int


@dataclass
class GenerationState:
    busy: bool = False
    stop_after_current: bool = False
    interrupted: bool = False
    skipped: bool = False
    job_id: int = 0
    job_name: str = ""
    sampling_step: int = 0
    sampling_steps: int = 0
    total_images: int = 0
    current_image: Image.Image | None = None
    started_at: float = 0.0
    stream_entries: list[StreamedImageEntry] = field(default_factory=list)

    def progress_ratio(self) -> float:
        if not self.busy or self.sampling_steps <= 0:
            return 0.0
        return min(1.0, max(0.0, float(self.sampling_step) / float(self.sampling_steps)))


@dataclass
class Txt2ImgParams:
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
    seed_resize_from_h: int = 0
    seed_resize_from_w: int = 0
    width: int = 1024
    height: int = 1536
    batch_count: int = 1  # n_iter
    batch_size: int = 1
    clip_skip: int | None = None
    enable_hr: bool = False
    hr_scale: float = 1.5
    hr_upscaler: str = "Latent"
    hr_second_pass_steps: int = 0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    denoising_strength: float = 0.8
    randn_source: str | None = None
    save_images: bool = True


@dataclass
class Img2ImgParams:
    init_image: Image.Image | None = None
    mask_image: Image.Image | None = None
    sketch_image: Image.Image | None = None  # RGBA colored paint stroke layer for Inpaint Sketch / Sketch
    sketch_alpha: float = 0.85  # Paint layer opacity blended into init_image (1.0 = solid paint)
    sketch_inpaint_only: bool = True  # True = Inpaint Sketch (auto-mask painted strokes), False = whole-image Sketch
    mask_blur: float = 4.0
    inpaint_mask_invert: bool = False
    inpainting_fill: int = 1  # 0=fill, 1=original, 2=latent noise, 3=latent nothing
    inpaint_full_res: bool = False  # True = "Only masked", False = "Whole picture"
    inpaint_full_res_padding: int = 64
    inpaint_region_cache: bool = True  # Dual-rate background KV cache for fast Whole-picture inpainting
    overlay_inpaint: bool = True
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
    resize_mode: int = 0  # 0=Just resize, 1=Crop and resize, 2=Resize and fill
    batch_count: int = 1
    batch_size: int = 1
    clip_skip: int | None = None
    randn_source: str | None = None
    save_images: bool = True


@dataclass
class GenerationResult:
    images: list[Image.Image]
    infotexts: list[str]
    seeds: list[int]
    saved_paths: list[Path] = field(default_factory=list)
    elapsed_sec: float = 0.0
    timings_ms: dict[str, float] = field(default_factory=dict)


class InterruptedGenerationError(Exception):
    pass


class SDXLPipelineManager:
    def __init__(self, opts: EngineOptions | None = None) -> None:
        self.opts = opts or GLOBAL_OPTS
        self.hw = get_hardware_profile()
        self.device = torch.device("cuda" if self.hw.has_cuda else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
        self.lock = threading.Lock()
        self.state = GenerationState()

        self.bundle: LoadedSDXLBundle | None = None
        self.runner: CUDAGraphUNetRunner | None = None
        self.schedule = DiscreteEpsSchedule(device=self.device)
        self._schedule_variants: dict[tuple[str, bool], DiscreteEpsSchedule] = {
            ("eps", False): self.schedule,
        }
        self.previewer = FastLatentPreviewer(self.device)
        self.lora_manager = LoRAManager(self.opts.lora_search_dirs(), self.opts.embedding_search_dirs())

        self._copy_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self._io_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sdwebui-io")
        self._vae_encode_cache: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._file_counter = 0
        self.last_infotext: str = ""
        self.last_image_name: str = ""
        self.last_infotext_by_mode: dict[str, tuple[str, str]] = {}

    def interrupt(self) -> None:
        self.state.stop_after_current = True
        self.state.interrupted = True

    def request_stop(self) -> str:
        """Two-stage stop matching classic workflow:
        1st click -> finish current image cleanly, then stop batch (`stop_after_current`).
        2nd click -> abort current image immediately (`interrupted`).
        """
        if not self.state.busy:
            return "idle"
        if not self.state.stop_after_current and not self.state.interrupted:
            self.state.stop_after_current = True
            return "stop_after_current"
        self.state.interrupted = True
        return "interrupted"

    def refresh_lora_dirs(self) -> None:
        self.lora_manager.refresh(self.opts.lora_search_dirs(), self.opts.embedding_search_dirs())

    def list_checkpoints(self) -> list[str]:
        return [p.name for p in discover_sdxl_checkpoints(self.opts.model_search_dirs())]

    def list_vaes(self) -> list[str]:
        return ["Automatic", "None"] + [p.name for p in discover_vaes(self.opts.model_search_dirs())]

    def _resolve_external_vae(self) -> Path | None:
        choice = self.opts.sd_vae
        if choice in ("None", ""):
            return None
        vaes = discover_vaes(self.opts.model_search_dirs())
        if choice == "Automatic":
            # Note: in user's legacy config.json `"sd_vae": "None"` (uses checkpoint built-in VAE);
            # if "Automatic", only pick a sidecar `<model>.vae.safetensors` if present, else built-in!
            return None
        for p in vaes:
            if p.name == choice or p.stem == choice:
                return p
        return None

    def _eff_triton(self) -> bool:
        return bool(self.opts.use_triton_kernels and self.hw.supports_triton_ops)

    def _eff_cudagraph(self, b_img: int = 1, h_lat: int = 128, w_lat: int = 128) -> bool:
        if not (self.opts.use_cudagraph and self.hw.allow_cudagraph):
            return False
        total_px = int(b_img) * (int(h_lat) * 8) * (int(w_lat) * 8)
        return total_px <= int(self.hw.max_cudagraph_px)

    def _eff_vae_cudagraph(self) -> bool:
        return bool(self.opts.use_vae_cudagraph and self.opts.use_cudagraph and self.hw.allow_vae_cudagraph)

    def _eff_l2(self) -> bool:
        return bool(self.opts.use_l2_persistence and self.hw.supports_l2_persistence)

    def _eff_fp8_mode(self) -> str:
        if not self.hw.supports_fp8_linear:
            return "off"
        return self.opts.fp8_linear_mode if self.opts.fp8_linear_mode in ("hires_only", "full") else "off"

    def _eff_dc_mode(self) -> str:
        return self.opts.deepcache_mode if self.opts.deepcache_mode in ("balanced", "aggressive") else "off"

    def _version_tag(self) -> str:
        return format_engine_version_tag(self.opts, self.hw)

    def resolve_prediction_mode(self) -> str:
        """Returns effective prediction mode (`'eps'` | `'v_pred_ztsnr'` | `'v_pred'`)."""
        cfg_mode = str(self.opts.model_prediction_type or "auto")
        if cfg_mode in ("eps", "v_pred_ztsnr", "v_pred"):
            return cfg_mode
        if self.bundle is not None and self.bundle.detected_prediction_type in ("eps", "v_pred_ztsnr", "v_pred"):
            return self.bundle.detected_prediction_type
        return "eps"

    def _active_schedule(self) -> DiscreteEpsSchedule:
        mode = self.resolve_prediction_mode()
        pred = "v_pred" if mode.startswith("v_pred") else "eps"
        ztsnr = mode == "v_pred_ztsnr"
        key = (pred, ztsnr)
        if key not in self._schedule_variants:
            self._schedule_variants[key] = DiscreteEpsSchedule(
                device=self.device,
                prediction_type=pred,
                ztsnr=ztsnr,
            )
        return self._schedule_variants[key]

    def _eff_attn_backend(self) -> str:
        if self.opts.attention_backend == "sage_int8" and not self.hw.supports_sage_int8:
            return "cudnn_sdpa"
        return self.opts.attention_backend

    def _eff_tile_px(self) -> int:
        return min(int(self.opts.tiled_vae_Threshold_px), int(self.hw.tiled_vae_threshold_px))

    def _eff_vae_tile_lat(self) -> int:
        return int(self.hw.vae_tile_latent)

    def _defrag_vram_if_constrained(self) -> None:
        """Releases unused cached blocks before large Hires/VAE transitions on <=20GB or non-expandable WSL2 GPUs."""
        if self.device.type == "cuda" and (self.hw.is_wsl or self.hw.vram_total_gb < 22.0):
            torch.cuda.empty_cache()

    def _prepare_conditioner_on_gpu(self) -> None:
        if self.bundle is None or self.device.type != "cuda":
            return
        cur_dev = next(self.bundle.conditioner.clip_l.parameters()).device
        if cur_dev != self.device:
            self.bundle.conditioner.move_to_device(self.device)
            self.lora_manager.refresh_param_views(
                self.bundle.unet, self.bundle.conditioner.clip_l, self.bundle.conditioner.clip_g
            )

    def _maybe_offload_conditioner_to_cpu(self) -> None:
        if self.bundle is None or not self.hw.offload_clip_to_cpu or self.device.type != "cuda":
            return
        self.bundle.conditioner.move_to_device("cpu")
        self.lora_manager.refresh_param_views(
            self.bundle.unet, self.bundle.conditioner.clip_l, self.bundle.conditioner.clip_g
        )
        torch.cuda.empty_cache()

    def ensure_loaded(self, checkpoint_name: str | None = None) -> LoadedSDXLBundle:
        want = checkpoint_name if checkpoint_name is not None else self.opts.sd_model_checkpoint
        ckpt_path = resolve_checkpoint_path(want, self.opts.model_search_dirs())
        want_bf16 = self.opts.vae_precision != "fp32" and self.hw.supports_bf16
        vae_dtype = torch.bfloat16 if want_bf16 else torch.float32
        ext_vae = self._resolve_external_vae()
        want_vae_name = ext_vae.name if ext_vae is not None else "None"

        if (
            self.bundle is not None
            and self.bundle.checkpoint_path.resolve() == ckpt_path.resolve()
            and self.bundle.vae_name == want_vae_name
            and self.bundle.vae.decoder.conv_in.weight.dtype == vae_dtype
        ):
            return self.bundle

        # Free previous bundle & CUDAGraph pools cleanly before streaming new 6.9GB weights
        if self.runner is not None:
            self.runner.clear_graphs()
        if self.bundle is not None:
            self.bundle.vae._decode_graphs.clear()
        self._vae_encode_cache.clear()
        self.bundle = None
        self.runner = None
        if self.device.type == "cuda":
            import gc
            gc.collect()
            torch.cuda.empty_cache()

        bundle = load_sdxl_checkpoint_fast(
            ckpt_path,
            device=self.device,
            unet_dtype=torch.float16,
            vae_dtype=vae_dtype,
            external_vae_path=ext_vae,
        )
        self.bundle = bundle
        self.opts.sd_model_checkpoint = ckpt_path.name
        self.runner = CUDAGraphUNetRunner(bundle.unet, max_cached_graphs=max(1, self.hw.max_cached_graphs))
        self.refresh_lora_dirs()
        self.lora_manager.bind_models(bundle.unet, bundle.conditioner.clip_l, bundle.conditioner.clip_g)
        return bundle

    def _encode_scheduled_conditionings(
        self,
        raw_prompt: str,
        base_steps: int,
        width: int,
        height: int,
        clip_skip: int,
        is_negative: bool = False,
        hires_steps: int | None = None,
    ) -> list[tuple[int, dict[str, torch.Tensor]]]:
        assert self.bundle is not None
        cleaned = strip_prompt_comments(raw_prompt, enabled=self.opts.enable_prompt_comments)
        sched = get_prompt_schedules([cleaned], base_steps=base_steps, hires_steps=hires_steps)[0]

        unique_strs = list(dict.fromkeys(s for _, s in sched))
        enable_emp = self.opts.emphasis != "None"
        parsed_list = [parse_prompt_attention(s, enable_emphasis=enable_emp) for s in unique_strs]

        conds_batch = self.bundle.conditioner.encode_prompts(
            parsed_prompts=parsed_list,
            raw_texts=unique_strs,
            width=width,
            height=height,
            is_negative=is_negative,
            clip_skip=clip_skip,
            sdxl_clip_l_skip=self.opts.sdxl_clip_l_skip,
            crop_top=self.opts.sdxl_crop_top,
            crop_left=self.opts.sdxl_crop_left,
            emphasis_mode=self.opts.emphasis,
            comma_padding_backtrack=self.opts.comma_padding_backtrack,
        )
        str_to_cond = {
            s: {"crossattn": conds_batch["crossattn"][i : i + 1], "vector": conds_batch["vector"][i : i + 1]}
            for i, s in enumerate(unique_strs)
        }
        return [(end_step, str_to_cond[s]) for end_step, s in sched]

    def _decode_and_postprocess_async(
        self,
        latents: torch.Tensor,
        infotexts: list[str],
        seeds: list[int],
        subdir_name: str,
        save_to_disk: bool,
        pending_futures: list[tuple[Future, Path]],
        record_stream: bool = True,
    ) -> list[Image.Image]:
        """
        1. Runs BF16/FP32 VAE Decode (with CUDAGraph & Split-D 512d FlashAttention or Seamless Tiled VAE).
        2. Runs Triton GPU RGB uint8 postprocess (< 10 us, cuts PCIe payload 4x!).
        3. Async DMA transfers uint8 buffer to Pinned Host Memory on dedicated copy stream.
        4. Dispatches multi-threaded fast PNG + Infotext save to background CPU pool!
        """
        assert self.bundle is not None and self.runner is not None
        self._defrag_vram_if_constrained()
        decoded = self.bundle.vae.decode(
            latents,
            use_triton=self._eff_triton(),
            use_cudagraph=self._eff_vae_cudagraph(),
            enable_tiling=self.opts.enable_tiled_vae,
            tile_threshold_pixels=self._eff_tile_px(),
            tile_latent=self._eff_vae_tile_lat(),
            shared_graph_pool=self.runner.graph_pool,
        )

        if self._eff_triton() and decoded.is_cuda:
            u8_gpu = fused_vae_to_uint8_rgb(decoded)
        else:
            u8_gpu = ((decoded.permute(0, 2, 3, 1).float() * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).to(torch.uint8).contiguous()
        del decoded

        if self._copy_stream is not None and u8_gpu.is_cuda:
            main_stream = torch.cuda.current_stream(self.device)
            self._copy_stream.wait_stream(main_stream)
            pinned_cpu = torch.empty(u8_gpu.shape, dtype=torch.uint8, device="cpu", pin_memory=True)
            with torch.cuda.stream(self._copy_stream):
                pinned_cpu.copy_(u8_gpu, non_blocking=True)
            self._copy_stream.synchronize()
            np_imgs = pinned_cpu.numpy()
        else:
            np_imgs = u8_gpu.cpu().numpy()

        pil_images: list[Image.Image] = []
        date_dir = datetime.date.today().strftime("%Y-%m-%d")
        base_out = Path(self.opts.outputs_dir) / subdir_name
        target_dir = (base_out / date_dir) if self.opts.save_to_dirs else base_out

        for idx in range(np_imgs.shape[0]):
            im = Image.fromarray(np_imgs[idx], mode="RGB")
            info = infotexts[idx]
            if self.opts.enable_pnginfo:
                im.info["parameters"] = info
            pil_images.append(im)

            fut: Future | None = None
            out_path: Path | None = None
            if save_to_disk and self.opts.samples_save:
                self._file_counter += 1
                ts_ms = int(time.time() * 1000) % 100000
                fname = f"{self._file_counter:05d}-{ts_ms:05d}-{seeds[idx]}.{self.opts.samples_format}"
                out_path = target_dir / fname
                fut = self._io_pool.submit(
                    save_image_fast_with_pnginfo,
                    im,
                    out_path,
                    info if self.opts.enable_pnginfo else None,
                    self.opts.samples_format,
                )
                pending_futures.append((fut, out_path))

            if record_stream:
                if info:
                    self.last_infotext = info
                    img_name = out_path.name if out_path is not None else ""
                    if img_name:
                        self.last_image_name = img_name
                    mode_key = "txt2img" if subdir_name == "txt2img-images" else "img2img"
                    self.last_infotext_by_mode[mode_key] = (info, img_name)
                self.state.stream_entries.append(
                    StreamedImageEntry(
                        future=fut,
                        out_path=out_path,
                        image=im,
                        seed=seeds[idx],
                        infotext=info,
                        width=im.width,
                        height=im.height,
                    )
                )

        return pil_images

    def _calculate_hr_dimensions(self, p: Txt2ImgParams, base_w: int, base_h: int) -> tuple[int, int, int, int]:
        if p.hr_resize_x == 0 and p.hr_resize_y == 0:
            up_x = int(base_w * p.hr_scale)
            up_y = int(base_h * p.hr_scale)
            return up_x, up_y, 0, 0

        if p.hr_resize_y == 0:
            return p.hr_resize_x, p.hr_resize_x * base_h // base_w, 0, 0
        if p.hr_resize_x == 0:
            return p.hr_resize_y * base_w // base_h, p.hr_resize_y, 0, 0

        src_r = base_w / base_h
        dst_r = p.hr_resize_x / p.hr_resize_y
        if src_r < dst_r:
            up_x = p.hr_resize_x
            up_y = p.hr_resize_x * base_h // base_w
        else:
            up_x = p.hr_resize_y * base_w // base_h
            up_y = p.hr_resize_y
        trunc_x = (up_x - p.hr_resize_x) // 8
        trunc_y = (up_y - p.hr_resize_y) // 8
        return up_x, up_y, trunc_x, trunc_y

    @torch.inference_mode()
    def txt2img(self, p: Txt2ImgParams) -> GenerationResult:
        with self.lock:
            t_start = time.perf_counter()
            timings: dict[str, float] = {}
            n_iter_init = max(1, int(p.batch_count))
            b_size_init = max(1, int(p.batch_size))
            self.state.job_id += 1
            self.state.stream_entries = []
            self.state.total_images = n_iter_init * b_size_init
            self.state.current_image = None
            self.state.sampling_step = 0
            self.state.sampling_steps = 0
            self.state.stop_after_current = False
            self.state.interrupted = False
            self.state.job_name = "txt2img"
            self.state.started_at = t_start
            self.state.busy = True

            try:
                t0 = time.perf_counter()
                bundle = self.ensure_loaded()
                assert self.runner is not None
                timings["model_ensure_ms"] = (time.perf_counter() - t0) * 1000.0

                t_lora = time.perf_counter()
                self._prepare_conditioner_on_gpu()
                uncommented_prompt = strip_prompt_comments(p.prompt, enabled=self.opts.enable_prompt_comments)
                clean_prompt, loras = extract_loras_from_prompt(uncommented_prompt)
                lora_hashes = self.lora_manager.apply_loras(
                    loras,
                    on_te_changed=bundle.conditioner.clear_cache,
                    on_unet_changed=bundle.unet.clear_fp8_caches,
                )
                timings["lora_ms"] = (time.perf_counter() - t_lora) * 1000.0

                clip_skip = p.clip_skip if p.clip_skip is not None else self.opts.CLIP_stop_at_last_layers
                w_lat = max(8, p.width) // 8
                h_lat = max(8, p.height) // 8
                w_px, h_px = w_lat * 8, h_lat * 8

                spec = get_sampler_spec(p.sampler_name)
                active_sched = self._active_schedule()
                discard_penult = spec.discard_next_to_last_sigma or self.opts.always_discard_next_to_last_sigma
                sigmas, sched_label = build_sigmas(
                    p.steps,
                    p.scheduler,
                    spec.default_scheduler,
                    active_sched,
                    discard_next_to_last_sigma=discard_penult,
                )

                hr_steps_req = (p.hr_second_pass_steps or p.steps) if p.enable_hr else 0
                if p.enable_hr:
                    # Classic schedulers keep exact A1111 `setup_img2img_steps(fix_steps=True)` slicing;
                    # non-uniform `Align Your Steps` / `GITS` / `Beta` anchor `hr_sigmas[0]` to Karras-equivalent
                    # `sigma_start(ds)` and redistribute all `hr_steps_req` steps across `[sigma_start, sigma_min]`.
                    hr_sigmas, _, _ = build_partial_sigmas(
                        hr_steps_req,
                        p.denoising_strength,
                        fix_steps=True,
                        scheduler_name=p.scheduler,
                        default_scheduler_for_sampler=spec.default_scheduler,
                        schedule=active_sched,
                        discard_next_to_last_sigma=discard_penult,
                    )
                    total_steps_per_iter = p.steps + max(0, len(hr_sigmas) - 1)
                else:
                    hr_sigmas = torch.empty(0)
                    total_steps_per_iter = p.steps

                n_iter = max(1, int(p.batch_count))
                b_size = max(1, int(p.batch_size))
                self.state.sampling_steps = total_steps_per_iter * n_iter
                self.state.sampling_step = 0

                base_seed = resolve_seed(p.seed)
                base_subseed = resolve_seed(p.subseed) if p.subseed_strength != 0 else -1

                # Encode Pass-1 Conditioning
                t_clip = time.perf_counter()
                cond_sched = self._encode_scheduled_conditionings(
                    clean_prompt, p.steps, w_px, h_px, clip_skip, is_negative=False
                )
                uncond_sched = self._encode_scheduled_conditionings(
                    p.negative_prompt, p.steps, w_px, h_px, clip_skip, is_negative=True
                )

                if p.enable_hr:
                    hr_up_x, hr_up_y, trunc_x, trunc_y = self._calculate_hr_dimensions(p, w_px, h_px)
                    hr_w_lat = (hr_up_x // 8) - trunc_x
                    hr_h_lat = (hr_up_y // 8) - trunc_y
                    hr_w_px, hr_h_px = hr_w_lat * 8, hr_h_lat * 8
                    hr_cond_sched = self._encode_scheduled_conditionings(
                        clean_prompt,
                        p.steps,
                        hr_w_px,
                        hr_h_px,
                        clip_skip,
                        is_negative=False,
                        hires_steps=hr_steps_req,
                    )
                    hr_uncond_sched = self._encode_scheduled_conditionings(
                        p.negative_prompt,
                        p.steps,
                        hr_w_px,
                        hr_h_px,
                        clip_skip,
                        is_negative=True,
                        hires_steps=hr_steps_req,
                    )
                timings["clip_ms"] = (time.perf_counter() - t_clip) * 1000.0
                self._maybe_offload_conditioner_to_cpu()

                all_images: list[Image.Image] = []
                all_infotexts: list[str] = []
                all_seeds: list[int] = []
                pending_saves: list[tuple[Future, Path]] = []

                unet_ms_acc = 0.0
                vae_ms_acc = 0.0

                for it in range(n_iter):
                    if self.state.interrupted or self.state.stop_after_current:
                        break
                    iter_seeds = [base_seed + it * b_size + bi for bi in range(b_size)]
                    iter_subseeds = [base_subseed + it * b_size + bi for bi in range(b_size)] if base_subseed >= 0 else None
                    ensd = self.opts.eta_noise_seed_delta if spec.uses_ensd else 0
                    eff_rng_src = (p.randn_source or self.opts.randn_source or "NV").upper()

                    rng = ImageRNG(
                        (4, h_lat, w_lat),
                        iter_seeds,
                        device=self.device,
                        randn_source=eff_rng_src,
                        subseeds=iter_subseeds,
                        subseed_strength=p.subseed_strength,
                        seed_resize_from_h=p.seed_resize_from_h,
                        seed_resize_from_w=p.seed_resize_from_w,
                        eta_noise_seed_delta=ensd,
                    )
                    x = rng.next()
                    if self.opts.sgm_noise_multiplier or active_sched.ztsnr:
                        x = x * float(torch.sqrt(1.0 + sigmas[0] ** 2).item())
                    else:
                        x = x * float(sigmas[0].item())

                    def _expand_batch(sched_list):
                        if b_size == 1:
                            return sched_list
                        return [
                            (
                                es,
                                {
                                    "crossattn": d["crossattn"].repeat(b_size, 1, 1),
                                    "vector": d["vector"].repeat(b_size, 1),
                                },
                            )
                            for es, d in sched_list
                        ]

                    t_u0 = time.perf_counter()
                    fp8_mode = self._eff_fp8_mode()
                    dc_mode = self._eff_dc_mode()
                    # In `hires_only` (`Fast+` & `Turbo`), Pass-1 / non-Hires stays pure FP16 to lock 100% of framing;
                    # in `full` (`Turbo+`), Pass-1 also runs MXFP8/FP8 from step 0 (zero mid-pass precision jump).
                    pass1_fp8 = fp8_mode == "full"
                    pass1_dc = dc_mode != "off"
                    if dc_mode == "aggressive":
                        pass1_dc_int, pass1_dc_start, pass1_dc_end = 3, 0.36, 0.84
                        pass1_pre_cfg = False
                    elif dc_mode == "balanced":
                        pass1_dc_int = 3
                        pass1_dc_start = 0.44 if p.enable_hr else 0.36
                        pass1_dc_end = 0.72
                        pass1_pre_cfg = not p.enable_hr
                    else:
                        pass1_dc_int, pass1_dc_start, pass1_dc_end = 3, 0.36, 0.72
                        pass1_pre_cfg = False

                    traj1 = PreparedTrajectoryDenoiser(
                        runner=self.runner,
                        schedule=active_sched,
                        cond_sched=_expand_batch(cond_sched),
                        uncond_sched=_expand_batch(uncond_sched),
                        sigmas=sigmas,
                        b_img=b_size,
                        h_lat=h_lat,
                        w_lat=w_lat,
                        cfg_scale=p.cfg_scale,
                        cfg_rescale=p.cfg_rescale,
                        pad_cond_uncond=self.opts.pad_cond_uncond,
                        use_cudagraph=self._eff_cudagraph(b_size, h_lat, w_lat),
                        use_triton=self._eff_triton(),
                        use_l2_persistence=self._eff_l2(),
                        attn_backend=self._eff_attn_backend(),
                        enable_fp8=pass1_fp8,
                        fp8_start_ratio=0.0,
                        enable_late_cfg=self.opts.enable_late_cfg_cache,
                        late_cfg_start_ratio=self.opts.late_cfg_start_ratio,
                        enable_deepcache=pass1_dc,
                        deepcache_interval=pass1_dc_int,
                        deepcache_start_ratio=pass1_dc_start,
                        deepcache_end_ratio=pass1_dc_end,
                        pre_dc_cfg_reuse=pass1_pre_cfg,
                    )

                    step_base = it * total_steps_per_iter
                    pbar1 = tqdm(
                        total=max(0, len(sigmas) - 1),
                        desc=f"txt2img [{it+1}/{n_iter}]",
                        unit="step",
                        dynamic_ncols=True,
                        disable=not self.opts.show_tqdm,
                    )

                    def _cb1(step_i: int, _n_s: int, denoised: torch.Tensor) -> None:
                        if self.state.interrupted:
                            raise InterruptedGenerationError()
                        pbar1.update(1)
                        self.state.sampling_step = step_base + step_i + 1
                        if (
                            self.opts.live_previews_enable
                            and self.opts.show_progress_every_n_steps > 0
                            and (step_i + 1) % self.opts.show_progress_every_n_steps == 0
                        ):
                            self.state.current_image = self.previewer.decode_preview_pil(denoised)

                    try:
                        samples = run_sampler_loop(
                            sampler_name=p.sampler_name,
                            denoise_fn=traj1,
                            x=x,
                            sigmas=sigmas,
                            rng=rng,
                            seeds=iter_seeds,
                            eta_ancestral=self.opts.eta_ancestral,
                            s_churn=self.opts.s_churn,
                            s_tmin=self.opts.s_tmin,
                            s_tmax=self.opts.s_tmax,
                            s_noise=self.opts.s_noise,
                            callback=_cb1,
                        )
                    finally:
                        pbar1.close()

                    if p.enable_hr and not self.state.interrupted:
                        up_h_lat = hr_up_y // 8
                        up_w_lat = hr_up_x // 8
                        if is_latent_upscaler(p.hr_upscaler):
                            samples = upscale_latent(samples, up_h_lat, up_w_lat, p.hr_upscaler)
                        else:
                            # Pixel upscaler (Lanczos / Bicubic / ESRGAN): decode -> resize -> encode
                            dec_pass1 = bundle.vae.decode(
                                samples,
                                use_triton=self._eff_triton(),
                                use_cudagraph=self._eff_vae_cudagraph(),
                                enable_tiling=self.opts.enable_tiled_vae,
                                tile_threshold_pixels=self._eff_tile_px(),
                                tile_latent=self._eff_vae_tile_lat(),
                                shared_graph_pool=self.runner.graph_pool,
                            )
                            u8_p1 = fused_vae_to_uint8_rgb(dec_pass1).cpu().numpy()
                            del dec_pass1
                            up_tensors = []
                            for bi in range(b_size):
                                im_p1 = Image.fromarray(u8_p1[bi], mode="RGB")
                                im_up = resize_pil_a1111(
                                    im_p1,
                                    up_w_lat * 8,
                                    up_h_lat * 8,
                                    resize_mode=0,
                                    upscaler_name=p.hr_upscaler,
                                    models_dir=self.opts.model_search_dirs(),
                                )
                                t_up = torch.from_numpy(np.array(im_up)).to(device=self.device, dtype=torch.float32)
                                t_up = t_up.permute(2, 0, 1).div_(127.5).sub_(1.0)
                                up_tensors.append(t_up)
                            stacked_up = torch.stack(up_tensors)
                            del up_tensors
                            self._defrag_vram_if_constrained()
                            samples = bundle.vae.encode(
                                stacked_up,
                                use_triton=self._eff_triton(),
                                enable_tiling=self.opts.enable_tiled_vae,
                                tile_threshold_pixels=self._eff_tile_px(),
                                tile_latent=self._eff_vae_tile_lat(),
                            ).float()
                            del stacked_up
                            self._defrag_vram_if_constrained()

                        if trunc_y > 0 or trunc_x > 0:
                            samples = samples[
                                :,
                                :,
                                trunc_y // 2 : samples.shape[2] - (trunc_y + 1) // 2,
                                trunc_x // 2 : samples.shape[3] - (trunc_x + 1) // 2,
                            ]

                        # Exact A1111 Hires.fix RNG reset at target latent shape with SAME seeds!
                        hr_rng = ImageRNG(
                            (4, samples.shape[2], samples.shape[3]),
                            iter_seeds,
                            device=self.device,
                            randn_source=eff_rng_src,
                            subseeds=iter_subseeds,
                            subseed_strength=p.subseed_strength,
                            seed_resize_from_h=p.seed_resize_from_h,
                            seed_resize_from_w=p.seed_resize_from_w,
                            eta_noise_seed_delta=ensd,
                        )
                        hr_noise = hr_rng.next()
                        if len(hr_sigmas) > 1:
                            xi = samples + hr_noise * float(hr_sigmas[0].item())
                            hr_fp8 = fp8_mode in ("hires_only", "full")
                            hr_dc = dc_mode != "off"
                            if dc_mode == "aggressive":
                                hr_dc_int, hr_dc_start, hr_dc_end = 3, 0.24, 0.84
                                hr_pre_cfg = False
                            else:
                                hr_dc_int, hr_dc_start, hr_dc_end = 3, 0.36, 0.72
                                hr_pre_cfg = dc_mode == "balanced"
                            traj_hr = PreparedTrajectoryDenoiser(
                                runner=self.runner,
                                schedule=active_sched,
                                cond_sched=_expand_batch(hr_cond_sched),
                                uncond_sched=_expand_batch(hr_uncond_sched),
                                sigmas=hr_sigmas,
                                b_img=b_size,
                                h_lat=samples.shape[2],
                                w_lat=samples.shape[3],
                                cfg_scale=p.cfg_scale,
                                cfg_rescale=p.cfg_rescale,
                                pad_cond_uncond=self.opts.pad_cond_uncond,
                                use_cudagraph=self._eff_cudagraph(b_size, samples.shape[2], samples.shape[3]),
                                use_triton=self._eff_triton(),
                                use_l2_persistence=self._eff_l2(),
                                attn_backend=self._eff_attn_backend(),
                                enable_fp8=hr_fp8,
                                fp8_start_ratio=0.0,
                                enable_late_cfg=self.opts.enable_late_cfg_cache,
                                late_cfg_start_ratio=self.opts.late_cfg_start_ratio,
                                enable_deepcache=hr_dc,
                                deepcache_interval=hr_dc_int,
                                deepcache_start_ratio=hr_dc_start,
                                deepcache_end_ratio=hr_dc_end,
                                pre_dc_cfg_reuse=hr_pre_cfg,
                            )

                            pbar_hr = tqdm(
                                total=max(0, len(hr_sigmas) - 1),
                                desc=f"Hires.fix [{it+1}/{n_iter}]",
                                unit="step",
                                dynamic_ncols=True,
                                disable=not self.opts.show_tqdm,
                            )

                            def _cb_hr(step_i: int, _n_s: int, denoised: torch.Tensor) -> None:
                                if self.state.interrupted:
                                    raise InterruptedGenerationError()
                                pbar_hr.update(1)
                                self.state.sampling_step = step_base + p.steps + step_i + 1
                                if (
                                    self.opts.live_previews_enable
                                    and self.opts.show_progress_every_n_steps > 0
                                    and (step_i + 1) % self.opts.show_progress_every_n_steps == 0
                                ):
                                    self.state.current_image = self.previewer.decode_preview_pil(denoised)

                            try:
                                samples = run_sampler_loop(
                                    sampler_name=p.sampler_name,
                                    denoise_fn=traj_hr,
                                    x=xi,
                                    sigmas=hr_sigmas,
                                    rng=hr_rng,
                                    seeds=iter_seeds,
                                    eta_ancestral=self.opts.eta_ancestral,
                                    s_churn=self.opts.s_churn,
                                    s_tmin=self.opts.s_tmin,
                                    s_tmax=self.opts.s_tmax,
                                    s_noise=self.opts.s_noise,
                                    callback=_cb_hr,
                                )
                            finally:
                                pbar_hr.close()

                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    unet_ms_acc += (time.perf_counter() - t_u0) * 1000.0

                    iter_infos = [
                        format_infotext(
                            prompt=p.prompt,
                            negative_prompt=p.negative_prompt,
                            steps=p.steps,
                            sampler_name=spec.name,
                            scheduler_label=sched_label,
                            cfg_scale=p.cfg_scale,
                            cfg_rescale=p.cfg_rescale,
                            seed=s_val,
                            width=p.width,
                            height=p.height,
                            model_name=bundle.model_name,
                            model_hash=bundle.shorthash,
                            clip_skip=clip_skip,
                            denoising_strength=p.denoising_strength if p.enable_hr else None,
                            enable_hr=p.enable_hr,
                            hr_scale=p.hr_scale,
                            hr_upscaler=p.hr_upscaler,
                            hr_second_pass_steps=p.hr_second_pass_steps,
                            hr_resize_x=p.hr_resize_x,
                            hr_resize_y=p.hr_resize_y,
                            vae_name=bundle.vae_name,
                            vae_hash=bundle.vae_shorthash,
                            lora_hashes=lora_hashes,
                            rng_source=eff_rng_src,
                            version=self._version_tag(),
                        )
                        for s_val in iter_seeds
                    ]

                    t_v0 = time.perf_counter()
                    # GPU immediately loops to it+1 right after async DMA copy while background thread writes PNG!
                    imgs = self._decode_and_postprocess_async(
                        samples,
                        iter_infos,
                        iter_seeds,
                        subdir_name="txt2img-images",
                        save_to_disk=p.save_images,
                        pending_futures=pending_saves,
                    )
                    vae_ms_acc += (time.perf_counter() - t_v0) * 1000.0

                    all_images.extend(imgs)
                    all_infotexts.extend(iter_infos)
                    all_seeds.extend(iter_seeds)
                    if imgs:
                        self.state.current_image = imgs[-1]
                    if imgs:
                        self.state.current_image = imgs[-1]

                t_io0 = time.perf_counter()
                saved_paths = [path for fut, path in pending_saves if fut.result()]
                timings["unet_ms"] = unet_ms_acc
                timings["vae_and_dma_ms"] = vae_ms_acc
                timings["io_wait_ms"] = (time.perf_counter() - t_io0) * 1000.0
                elapsed = time.perf_counter() - t_start
                return GenerationResult(
                    images=all_images,
                    infotexts=all_infotexts,
                    seeds=all_seeds,
                    saved_paths=saved_paths,
                    elapsed_sec=elapsed,
                    timings_ms=timings,
                )
            except InterruptedGenerationError:
                saved_paths = [path for fut, path in pending_saves if fut.result()]
                timings["unet_ms"] = unet_ms_acc
                timings["vae_and_dma_ms"] = vae_ms_acc
                return GenerationResult(
                    images=all_images,
                    infotexts=all_infotexts,
                    seeds=all_seeds,
                    saved_paths=saved_paths,
                    elapsed_sec=time.perf_counter() - t_start,
                    timings_ms=timings,
                )
            finally:
                self.state.busy = False
                self.state.stop_after_current = False
                self.state.interrupted = False

    @staticmethod
    def _compute_only_masked_crop_box(
        mask_l: Image.Image,
        padding: int,
        target_w: int,
        target_h: int,
    ) -> tuple[int, int, int, int] | None:
        """Exact A1111-style `Only masked` crop box expanded by padding and matched to target aspect ratio."""
        arr = np.asarray(mask_l, dtype=np.uint8)
        ys, xs = np.where(arr > 4)
        if len(xs) == 0 or len(ys) == 0:
            return None
        img_w, img_h = mask_l.size
        x1 = max(0, int(xs.min()) - padding)
        y1 = max(0, int(ys.min()) - padding)
        x2 = min(img_w, int(xs.max()) + 1 + padding)
        y2 = min(img_h, int(ys.max()) + 1 + padding)

        box_w = max(8, x2 - x1)
        box_h = max(8, y2 - y1)
        target_ratio = float(target_w) / float(target_h)
        cur_ratio = float(box_w) / float(box_h)

        if cur_ratio < target_ratio:
            want_w = min(img_w, int(round(box_h * target_ratio)))
            cx = (x1 + x2) // 2
            x1 = max(0, min(img_w - want_w, cx - want_w // 2))
            x2 = x1 + want_w
        elif cur_ratio > target_ratio:
            want_h = min(img_h, int(round(box_w / target_ratio)))
            cy = (y1 + y2) // 2
            y1 = max(0, min(img_h - want_h, cy - want_h // 2))
            y2 = y1 + want_h

        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return (x1, y1, x2, y2)

    @staticmethod
    def _apply_masked_color_fill(rgb_pil: Image.Image, mask_l: Image.Image) -> Image.Image:
        """Smooth normalized Gaussian convolution fill diffusing surrounding unmasked colors into masked hole."""
        rgb = np.asarray(rgb_pil, dtype=np.float32)
        alpha = np.asarray(mask_l, dtype=np.float32)[:, :, None] / 255.0
        keep = 1.0 - alpha
        sigma = max(12.0, max(rgb.shape[0], rgb.shape[1]) / 18.0)
        weighted_rgb = rgb * keep
        num = np.stack([gaussian_filter(weighted_rgb[:, :, c], sigma=sigma) for c in range(3)], axis=-1)
        den = gaussian_filter(keep[:, :, 0], sigma=sigma)[:, :, None] + 1e-5
        filled = np.clip(num / den, 0.0, 255.0)
        out = rgb * keep + filled * alpha
        return Image.fromarray(out.astype(np.uint8), mode="RGB")

    @torch.inference_mode()
    def img2img(self, p: Img2ImgParams) -> GenerationResult:
        if p.init_image is None:
            raise ValueError("img2img requires an input image")

        with self.lock:
            t_start = time.perf_counter()
            timings: dict[str, float] = {}
            n_iter_init = max(1, int(p.batch_count))
            b_size_init = max(1, int(p.batch_size))
            has_mask = p.mask_image is not None or (p.sketch_image is not None and p.sketch_inpaint_only)
            self.state.job_id += 1
            self.state.stream_entries = []
            self.state.total_images = n_iter_init * b_size_init
            self.state.current_image = None
            self.state.sampling_step = 0
            self.state.sampling_steps = 0
            self.state.stop_after_current = False
            self.state.interrupted = False
            self.state.job_name = "inpaint" if has_mask else "img2img"
            self.state.started_at = t_start
            self.state.busy = True

            try:
                bundle = self.ensure_loaded()
                assert self.runner is not None

                self._prepare_conditioner_on_gpu()
                uncommented_prompt = strip_prompt_comments(p.prompt, enabled=self.opts.enable_prompt_comments)
                clean_prompt, loras = extract_loras_from_prompt(uncommented_prompt)
                lora_hashes = self.lora_manager.apply_loras(
                    loras,
                    on_te_changed=bundle.conditioner.clear_cache,
                    on_unet_changed=bundle.unet.clear_fp8_caches,
                )

                clip_skip = p.clip_skip if p.clip_skip is not None else self.opts.CLIP_stop_at_last_layers
                w_lat = max(8, p.width) // 8
                h_lat = max(8, p.height) // 8
                w_px, h_px = w_lat * 8, h_lat * 8

                clean_orig_rgb = p.init_image.convert("RGB")
                vae_orig_rgb = clean_orig_rgb
                eff_mask_pil = p.mask_image

                if p.sketch_image is not None:
                    sk_rgba = p.sketch_image.convert("RGBA")
                    if sk_rgba.size != clean_orig_rgb.size:
                        sk_rgba = sk_rgba.resize(clean_orig_rgb.size, resample=Image.Resampling.BILINEAR)
                    sk_np = np.asarray(sk_rgba, dtype=np.float32)
                    sk_a = sk_np[:, :, 3:4] / 255.0
                    if float(sk_a.max()) > 0.02:
                        blend_w = np.clip(float(p.sketch_alpha), 0.0, 1.0) * sk_a
                        base_np = np.asarray(clean_orig_rgb, dtype=np.float32)
                        painted_np = np.clip(base_np * (1.0 - blend_w) + sk_np[:, :, :3] * blend_w, 0.0, 255.0).astype(
                            np.uint8
                        )
                        vae_orig_rgb = Image.fromarray(painted_np, mode="RGB")
                        if p.sketch_inpaint_only and eff_mask_pil is None:
                            eff_mask_pil = Image.fromarray(((sk_np[:, :, 3] > 12).astype(np.uint8) * 255), mode="L")
                    elif p.sketch_inpaint_only and eff_mask_pil is None:
                        has_mask = False

                orig_rgb = clean_orig_rgb if (has_mask and p.sketch_inpaint_only) else vae_orig_rgb
                crop_box: tuple[int, int, int, int] | None = None
                full_blurred_mask: Image.Image | None = None
                work_mask_pil: Image.Image | None = None
                clean_work_rgb: Image.Image | None = None

                if has_mask and eff_mask_pil is not None:
                    raw_m = eff_mask_pil.convert("L")
                    if raw_m.size != clean_orig_rgb.size:
                        raw_m = raw_m.resize(clean_orig_rgb.size, resample=Image.Resampling.NEAREST)
                    if p.inpaint_mask_invert:
                        raw_m = Image.fromarray(255 - np.asarray(raw_m, dtype=np.uint8), mode="L")
                    full_blurred_mask = (
                        raw_m.filter(ImageFilter.GaussianBlur(radius=float(p.mask_blur)))
                        if p.mask_blur > 0
                        else raw_m
                    )
                    # Check if mask actually contains any painted white pixels
                    if np.asarray(full_blurred_mask, dtype=np.uint8).max() == 0:
                        has_mask = False
                        full_blurred_mask = None
                else:
                    has_mask = False

                if has_mask and full_blurred_mask is not None:
                    if p.inpaint_full_res:
                        crop_box = self._compute_only_masked_crop_box(
                            full_blurred_mask,
                            padding=max(0, int(p.inpaint_full_res_padding)),
                            target_w=w_px,
                            target_h=h_px,
                        )
                    if crop_box is not None:
                        work_src_rgb = vae_orig_rgb.crop(crop_box).resize((w_px, h_px), resample=Image.Resampling.LANCZOS)
                        work_mask_pil = full_blurred_mask.crop(crop_box).resize((w_px, h_px), resample=Image.Resampling.BILINEAR)
                    else:
                        work_src_rgb = resize_pil_a1111(
                            vae_orig_rgb,
                            w_px,
                            h_px,
                            resize_mode=p.resize_mode,
                            upscaler_name="Lanczos",
                            models_dir=self.opts.model_search_dirs(),
                        )
                        clean_work_rgb = (
                            work_src_rgb
                            if vae_orig_rgb is clean_orig_rgb
                            else resize_pil_a1111(
                                clean_orig_rgb,
                                w_px,
                                h_px,
                                resize_mode=p.resize_mode,
                                upscaler_name="Lanczos",
                                models_dir=self.opts.model_search_dirs(),
                            )
                        )
                        work_mask_pil = full_blurred_mask.resize((w_px, h_px), resample=Image.Resampling.BILINEAR)
                else:
                    work_src_rgb = resize_pil_a1111(
                        vae_orig_rgb,
                        w_px,
                        h_px,
                        resize_mode=p.resize_mode,
                        upscaler_name="Lanczos",
                        models_dir=self.opts.model_search_dirs(),
                    )

                # Apply A1111 `fill` (0) pre-VAE hole fill when requested
                vae_input_pil = (
                    self._apply_masked_color_fill(work_src_rgb, work_mask_pil)
                    if (has_mask and work_mask_pil is not None and p.inpainting_fill == 0)
                    else work_src_rgb
                )

                t_ve = time.perf_counter()
                img_digest = hashlib.blake2b(np.ascontiguousarray(vae_input_pil), digest_size=16).hexdigest()
                enc_cache_key = (
                    img_digest,
                    vae_input_pil.size,
                    bundle.vae_name,
                    str(bundle.vae.encoder.conv_in.weight.dtype),
                    self._eff_triton(),
                    bool(self.opts.enable_tiled_vae),
                )
                if enc_cache_key in self._vae_encode_cache:
                    self._vae_encode_cache.move_to_end(enc_cache_key)
                    init_latent = self._vae_encode_cache[enc_cache_key].to(device=self.device, dtype=torch.float32)
                else:
                    init_arr = torch.from_numpy(np.array(vae_input_pil)).to(device=self.device, dtype=torch.float32)
                    init_tensor = init_arr.permute(2, 0, 1).unsqueeze(0).div_(127.5).sub_(1.0)
                    encoded_fp16 = bundle.vae.encode(
                        init_tensor,
                        use_triton=self._eff_triton(),
                        enable_tiling=self.opts.enable_tiled_vae,
                        tile_threshold_pixels=self._eff_tile_px(),
                        tile_latent=self._eff_vae_tile_lat(),
                    )
                    del init_tensor, init_arr
                    if len(self._vae_encode_cache) >= 4:
                        self._vae_encode_cache.popitem(last=False)
                    self._vae_encode_cache[enc_cache_key] = encoded_fp16.detach().cpu()
                    init_latent = encoded_fp16.float()
                timings["vae_encode_ms"] = (time.perf_counter() - t_ve) * 1000.0

                # Exact A1111 `mask_round=True`: binary {0, 1} latent mask prevents multi-step fractional latent smearing,
                # while pixel-space `full_blurred_mask` provides smooth Gaussian feathering on final RGB composite!
                latent_keep_mask: torch.Tensor | None = None
                if has_mask and work_mask_pil is not None:
                    m_lat_pil = work_mask_pil.resize((w_lat, h_lat), resample=Image.Resampling.BILINEAR)
                    repaint_arr = torch.round(torch.from_numpy(np.array(m_lat_pil)).to(device=self.device, dtype=torch.float32) / 255.0)
                    latent_keep_mask = (1.0 - repaint_arr)[None, None, :, :]

                spec = get_sampler_spec(p.sampler_name)
                active_sched = self._active_schedule()
                discard_penult = spec.discard_next_to_last_sigma or self.opts.always_discard_next_to_last_sigma
                sigma_sched, sched_label, prompt_total_steps = build_partial_sigmas(
                    p.steps,
                    p.denoising_strength,
                    fix_steps=self.opts.img2img_fix_steps,
                    scheduler_name=p.scheduler,
                    default_scheduler_for_sampler=spec.default_scheduler,
                    schedule=active_sched,
                    discard_next_to_last_sigma=discard_penult,
                )
                eff_steps = max(0, len(sigma_sched) - 1)

                n_iter = max(1, int(p.batch_count))
                b_size = max(1, int(p.batch_size))
                self.state.sampling_steps = eff_steps * n_iter
                self.state.sampling_step = 0
                base_seed = resolve_seed(p.seed)
                base_subseed = resolve_seed(p.subseed) if p.subseed_strength != 0 else -1

                cond_sched = self._encode_scheduled_conditionings(
                    clean_prompt, max(1, prompt_total_steps), w_px, h_px, clip_skip, False
                )
                uncond_sched = self._encode_scheduled_conditionings(
                    p.negative_prompt, max(1, prompt_total_steps), w_px, h_px, clip_skip, True
                )
                self._maybe_offload_conditioner_to_cpu()

                all_images: list[Image.Image] = []
                all_infotexts: list[str] = []
                all_seeds: list[int] = []
                pending_saves: list[tuple[Future, Path]] = []

                date_dir = datetime.date.today().strftime("%Y-%m-%d")
                base_out = Path(self.opts.outputs_dir) / "img2img-images"
                target_dir = (base_out / date_dir) if self.opts.save_to_dirs else base_out

                for it in range(n_iter):
                    if self.state.interrupted or self.state.stop_after_current:
                        break
                    iter_seeds = [base_seed + it * b_size + bi for bi in range(b_size)]
                    iter_subseeds = [base_subseed + it * b_size + bi for bi in range(b_size)] if base_subseed >= 0 else None
                    ensd = self.opts.eta_noise_seed_delta if spec.uses_ensd else 0
                    eff_rng_src = (p.randn_source or self.opts.randn_source or "NV").upper()

                    rng = ImageRNG(
                        (4, h_lat, w_lat),
                        iter_seeds,
                        device=self.device,
                        randn_source=eff_rng_src,
                        subseeds=iter_subseeds,
                        subseed_strength=p.subseed_strength,
                        eta_noise_seed_delta=ensd,
                    )
                    noise = rng.next()
                    x0_orig_batch = init_latent.repeat(b_size, 1, 1, 1)
                    x0_work = x0_orig_batch

                    if latent_keep_mask is not None:
                        repaint_w = 1.0 - latent_keep_mask
                        if p.inpainting_fill == 2:  # latent noise
                            x0_work = x0_orig_batch * latent_keep_mask + rng.next() * repaint_w
                        elif p.inpainting_fill == 3:  # latent nothing
                            x0_work = x0_orig_batch * latent_keep_mask

                    if eff_steps == 0:
                        samples = x0_work
                    else:
                        xi = x0_work + noise * float(sigma_sched[0].item())
                        fp8_mode_i2i = self._eff_fp8_mode()
                        dc_mode_i2i = self._eff_dc_mode()
                        i2i_fp8 = (fp8_mode_i2i == "full") or (
                            fp8_mode_i2i == "hires_only" and w_px * h_px >= 2_000_000 and p.denoising_strength <= 0.90
                        )
                        i2i_dc = dc_mode_i2i != "off"
                        if dc_mode_i2i == "aggressive":
                            i2i_dc_int = 3
                            i2i_dc_start = 0.24 if p.denoising_strength <= 0.85 else 0.36
                            i2i_dc_end = 0.84
                            i2i_pre_cfg = False
                        else:
                            i2i_dc_int, i2i_dc_start, i2i_dc_end = 3, 0.36, 0.72
                            i2i_pre_cfg = dc_mode_i2i == "balanced"

                        traj = PreparedTrajectoryDenoiser(
                            runner=self.runner,
                            schedule=active_sched,
                            cond_sched=[
                                (
                                    es,
                                    {
                                        "crossattn": d["crossattn"].repeat(b_size, 1, 1),
                                        "vector": d["vector"].repeat(b_size, 1),
                                    },
                                )
                                for es, d in cond_sched
                            ]
                            if b_size > 1
                            else cond_sched,
                            uncond_sched=[
                                (
                                    es,
                                    {
                                        "crossattn": d["crossattn"].repeat(b_size, 1, 1),
                                        "vector": d["vector"].repeat(b_size, 1),
                                    },
                                )
                                for es, d in uncond_sched
                            ]
                            if b_size > 1
                            else uncond_sched,
                            sigmas=sigma_sched,
                            b_img=b_size,
                            h_lat=h_lat,
                            w_lat=w_lat,
                            cfg_scale=p.cfg_scale,
                            cfg_rescale=p.cfg_rescale,
                            pad_cond_uncond=self.opts.pad_cond_uncond,
                            use_cudagraph=self._eff_cudagraph(b_size, h_lat, w_lat),
                            use_triton=self._eff_triton(),
                            use_l2_persistence=self._eff_l2(),
                            attn_backend=self._eff_attn_backend(),
                            enable_fp8=i2i_fp8,
                            fp8_start_ratio=0.0,
                            enable_late_cfg=self.opts.enable_late_cfg_cache,
                            late_cfg_start_ratio=self.opts.late_cfg_start_ratio,
                            enable_deepcache=i2i_dc,
                            deepcache_interval=i2i_dc_int,
                            deepcache_start_ratio=i2i_dc_start,
                            deepcache_end_ratio=i2i_dc_end,
                            pre_dc_cfg_reuse=i2i_pre_cfg,
                            inpaint_keep_mask=latent_keep_mask if (has_mask and crop_box is None) else None,
                            enable_region_cache=bool(p.inpaint_region_cache and has_mask and crop_box is None),
                        )

                        def _denoise_wrapped(lat: torch.Tensor, sig_s: torch.Tensor, c_idx: int, s_idx: int) -> torch.Tensor:
                            den = traj(lat, sig_s, c_idx, s_idx)
                            if latent_keep_mask is not None:
                                den = den * (1.0 - latent_keep_mask) + x0_orig_batch * latent_keep_mask
                            return den

                        step_base = it * eff_steps
                        bar_title = "Inpaint" if has_mask else "img2img"
                        pbar_i2i = tqdm(
                            total=eff_steps,
                            desc=f"{bar_title} [{it+1}/{n_iter}]",
                            unit="step",
                            dynamic_ncols=True,
                            disable=not self.opts.show_tqdm,
                        )

                        def _cb(step_i: int, _n_s: int, denoised: torch.Tensor) -> None:
                            if self.state.interrupted:
                                raise InterruptedGenerationError()
                            pbar_i2i.update(1)
                            self.state.sampling_step = step_base + step_i + 1
                            if (
                                self.opts.live_previews_enable
                                and self.opts.show_progress_every_n_steps > 0
                                and (step_i + 1) % self.opts.show_progress_every_n_steps == 0
                            ):
                                self.state.current_image = self.previewer.decode_preview_pil(denoised)

                        try:
                            samples = run_sampler_loop(
                                sampler_name=p.sampler_name,
                                denoise_fn=_denoise_wrapped,
                                x=xi,
                                sigmas=sigma_sched,
                                rng=rng,
                                seeds=iter_seeds,
                                eta_ancestral=self.opts.eta_ancestral,
                                s_churn=self.opts.s_churn,
                                s_tmin=self.opts.s_tmin,
                                s_tmax=self.opts.s_tmax,
                                s_noise=self.opts.s_noise,
                                callback=_cb,
                            )
                        finally:
                            pbar_i2i.close()

                    out_w = orig_rgb.width if (has_mask and crop_box is not None) else p.width
                    out_h = orig_rgb.height if (has_mask and crop_box is not None) else p.height

                    iter_infos = [
                        format_infotext(
                            prompt=p.prompt,
                            negative_prompt=p.negative_prompt,
                            steps=p.steps,
                            sampler_name=spec.name,
                            scheduler_label=sched_label,
                            cfg_scale=p.cfg_scale,
                            cfg_rescale=p.cfg_rescale,
                            seed=s_val,
                            width=out_w,
                            height=out_h,
                            model_name=bundle.model_name,
                            model_hash=bundle.shorthash,
                            clip_skip=clip_skip,
                            denoising_strength=p.denoising_strength,
                            vae_name=bundle.vae_name,
                            vae_hash=bundle.vae_shorthash,
                            lora_hashes=lora_hashes,
                            rng_source=eff_rng_src,
                            version=self._version_tag(),
                        )
                        for s_val in iter_seeds
                    ]

                    need_pixel_overlay = has_mask and (crop_box is not None or p.overlay_inpaint)
                    sub_decode_px_box: tuple[int, int, int, int] | None = None
                    decode_latents = samples
                    if need_pixel_overlay and crop_box is None and work_mask_pil is not None:
                        ys_nz, xs_nz = np.nonzero(np.asarray(work_mask_pil, dtype=np.uint8) > 0)
                        if len(ys_nz) > 0:
                            vae_halo = 20  # 160px seamless conv receptive-field margin around blurred mask
                            lx1 = max(0, (int(xs_nz.min()) // 8 - vae_halo) & ~3)
                            ly1 = max(0, (int(ys_nz.min()) // 8 - vae_halo) & ~3)
                            lx2 = min(w_lat, ((int(xs_nz.max()) + 8) // 8 + vae_halo + 3) & ~3)
                            ly2 = min(h_lat, ((int(ys_nz.max()) + 8) // 8 + vae_halo + 3) & ~3)
                            if 0 < (ly2 - ly1) * (lx2 - lx1) <= int(0.72 * h_lat * w_lat):
                                decode_latents = samples[:, :, ly1:ly2, lx1:lx2].contiguous()
                                sub_decode_px_box = (lx1 * 8, ly1 * 8, lx2 * 8, ly2 * 8)

                    t_vd = time.perf_counter()
                    imgs = self._decode_and_postprocess_async(
                        decode_latents,
                        iter_infos,
                        iter_seeds,
                        subdir_name="img2img-images",
                        save_to_disk=(p.save_images and not need_pixel_overlay),
                        pending_futures=pending_saves,
                        record_stream=not need_pixel_overlay,
                    )
                    timings["vae_and_dma_ms"] = timings.get("vae_and_dma_ms", 0.0) + (time.perf_counter() - t_vd) * 1000.0

                    if need_pixel_overlay and full_blurred_mask is not None and work_mask_pil is not None:
                        composited_imgs: list[Image.Image] = []
                        for idx_im, dec_im in enumerate(imgs):
                            if crop_box is not None:
                                cx1, cy1, cx2, cy2 = crop_box
                                patch = dec_im.resize((cx2 - cx1, cy2 - cy1), resample=Image.Resampling.LANCZOS)
                                patch_mask = full_blurred_mask.crop(crop_box)
                                full_canvas = orig_rgb.copy()
                                full_canvas.paste(patch, (cx1, cy1), mask=patch_mask)
                                fin_im = full_canvas
                            elif sub_decode_px_box is not None:
                                px1, py1, px2, py2 = sub_decode_px_box
                                base_clean = (clean_work_rgb or work_src_rgb).copy()
                                base_clean.paste(dec_im, (px1, py1), mask=work_mask_pil.crop(sub_decode_px_box))
                                fin_im = base_clean
                            else:
                                fin_im = Image.composite(dec_im, clean_work_rgb or work_src_rgb, work_mask_pil)

                            info_s = iter_infos[idx_im]
                            if self.opts.enable_pnginfo:
                                fin_im.info["parameters"] = info_s
                            composited_imgs.append(fin_im)

                            fut_ov: Future | None = None
                            out_path_ov: Path | None = None
                            if p.save_images and self.opts.samples_save:
                                self._file_counter += 1
                                ts_ms = int(time.time() * 1000) % 100000
                                fname = f"{self._file_counter:05d}-{ts_ms:05d}-{iter_seeds[idx_im]}.{self.opts.samples_format}"
                                out_path_ov = target_dir / fname
                                fut_ov = self._io_pool.submit(
                                    save_image_fast_with_pnginfo,
                                    fin_im,
                                    out_path_ov,
                                    info_s if self.opts.enable_pnginfo else None,
                                    self.opts.samples_format,
                                )
                                pending_saves.append((fut_ov, out_path_ov))

                            if info_s:
                                self.last_infotext = info_s
                                ov_name = out_path_ov.name if out_path_ov is not None else ""
                                if ov_name:
                                    self.last_image_name = ov_name
                                self.last_infotext_by_mode["img2img"] = (info_s, ov_name)
                            self.state.stream_entries.append(
                                StreamedImageEntry(
                                    future=fut_ov,
                                    out_path=out_path_ov,
                                    image=fin_im,
                                    seed=iter_seeds[idx_im],
                                    infotext=info_s,
                                    width=fin_im.width,
                                    height=fin_im.height,
                                )
                            )
                        imgs = composited_imgs

                    all_images.extend(imgs)
                    all_infotexts.extend(iter_infos)
                    all_seeds.extend(iter_seeds)
                    if imgs:
                        self.state.current_image = imgs[-1]

                saved_paths = [path for fut, path in pending_saves if fut.result()]
                return GenerationResult(
                    images=all_images,
                    infotexts=all_infotexts,
                    seeds=all_seeds,
                    saved_paths=saved_paths,
                    elapsed_sec=time.perf_counter() - t_start,
                    timings_ms=timings,
                )
            except InterruptedGenerationError:
                saved_paths = [path for fut, path in pending_saves if fut.result()]
                return GenerationResult(
                    images=all_images,
                    infotexts=all_infotexts,
                    seeds=all_seeds,
                    saved_paths=saved_paths,
                    elapsed_sec=time.perf_counter() - t_start,
                    timings_ms=timings,
                )
            finally:
                self.state.busy = False
                self.state.stop_after_current = False
                self.state.interrupted = False

    def upscale_extras(
        self,
        image: Image.Image,
        upscaler_1: str = "SwinIR_4x.v2",
        upscaler_2: str = "None",
        upscaler_2_visibility: float = 0.0,
        scale_by: float = 2.0,
        save_image: bool = True,
    ) -> tuple[Image.Image, Path | None]:
        target_w = max(8, int(round(image.width * scale_by)))
        target_h = max(8, int(round(image.height * scale_by)))
        model_dirs = self.opts.model_search_dirs()
        out = resize_pil_a1111(image, target_w, target_h, resize_mode=0, upscaler_name=upscaler_1, models_dir=model_dirs)
        if upscaler_2 and upscaler_2 != "None" and upscaler_2_visibility > 0.0:
            out2 = resize_pil_a1111(image, target_w, target_h, resize_mode=0, upscaler_name=upscaler_2, models_dir=model_dirs)
            out = Image.blend(out, out2, alpha=min(1.0, max(0.0, float(upscaler_2_visibility))))

        info = image.info.get("parameters", "")
        saved_path: Path | None = None
        if save_image and self.opts.samples_save:
            date_dir = datetime.date.today().strftime("%Y-%m-%d")
            base_out = Path(self.opts.outputs_dir) / "extras-images"
            target_dir = (base_out / date_dir) if self.opts.save_to_dirs else base_out
            self._file_counter += 1
            saved_path = target_dir / f"{self._file_counter:05d}-extras.{self.opts.samples_format}"
            save_image_fast_with_pnginfo(out, saved_path, info or None, self.opts.samples_format)
        return out, saved_path


GLOBAL_PIPELINE: SDXLPipelineManager | None = None


def get_pipeline() -> SDXLPipelineManager:
    global GLOBAL_PIPELINE
    if GLOBAL_PIPELINE is None:
        GLOBAL_PIPELINE = SDXLPipelineManager(GLOBAL_OPTS)
    return GLOBAL_PIPELINE
