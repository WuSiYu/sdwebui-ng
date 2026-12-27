"""Export custom Triton fused kernels and CUDA L2 cache utilities."""

from .attention import sage_attention_int8, vae_flash_attention_512, zero_copy_sdpa
from .cuda_l2 import L2PersistenceManager, get_l2_manager
from .triton_ops import (
    eager_geglu,
    fused_add_layernorm,
    fused_cfg_denoised,
    fused_geglu,
    fused_layernorm,
    fused_nhwc_groupnorm_silu,
    fused_prepare_unet_input,
    fused_quantize_fp8,
    fused_quantize_mxfp8,
    fused_vae_to_uint8_rgb,
)

__all__ = [
    "L2PersistenceManager",
    "eager_geglu",
    "fused_add_layernorm",
    "fused_cfg_denoised",
    "fused_geglu",
    "fused_layernorm",
    "fused_nhwc_groupnorm_silu",
    "fused_prepare_unet_input",
    "fused_quantize_fp8",
    "fused_quantize_mxfp8",
    "fused_vae_to_uint8_rgb",
    "get_l2_manager",
    "sage_attention_int8",
    "vae_flash_attention_512",
    "zero_copy_sdpa",
]
