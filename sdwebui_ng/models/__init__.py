"""SDXL models, fast loader, LoRA hot-swapper, upscalers, and previewer."""

from .clip_sdxl import SDXLClipLModel, SDXLDualConditioner, SDXLOpenCLIPBigGModel
from .loader import (
    LoadedSDXLBundle,
    compute_autov2_hash,
    discover_sdxl_checkpoints,
    discover_vaes,
    load_sdxl_checkpoint_fast,
    resolve_checkpoint_path,
)
from .lora import LoRAManager, extract_loras_from_prompt
from .taesd import FastLatentPreviewer
from .unet_sdxl import SDXLUNetModel
from .upscaler import LATENT_UPSCALE_MODES, is_latent_upscaler, list_available_upscalers, resize_pil_a1111, upscale_latent
from .vae_sdxl import SDXL_VAE_SCALE_FACTOR, SDXLAutoencoderKL

__all__ = [
    "FastLatentPreviewer",
    "LATENT_UPSCALE_MODES",
    "LoRAManager",
    "LoadedSDXLBundle",
    "SDXLAutoencoderKL",
    "SDXLClipLModel",
    "SDXLDualConditioner",
    "SDXLOpenCLIPBigGModel",
    "SDXLUNetModel",
    "SDXL_VAE_SCALE_FACTOR",
    "compute_autov2_hash",
    "discover_sdxl_checkpoints",
    "discover_vaes",
    "extract_loras_from_prompt",
    "is_latent_upscaler",
    "list_available_upscalers",
    "load_sdxl_checkpoint_fast",
    "resize_pil_a1111",
    "upscale_latent",
]
