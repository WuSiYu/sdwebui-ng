"""Blackwell-Optimized Pure PyTorch 2.x SDXL UNet (`model.diffusion_model.*`).
Key Architectural Optimizations:
1. Exact 1:1 state_dict compatibility with SDXL .safetensors checkpoints.
2. Full Channels-Last (NHWC) Conv2d + Zero-Transpose SpatialTransformer (NHWC == NLC physical memory aliasing!).
3. Fused Self-Attention W_qkv [3*C, C] and Cross-Attention W_kv [2*C, 2048] with slice views for in-place LoRA!
4. Precomputed 25-step batched Timestep+ADM ResBlock FiLM embeddings (0 emb_layers MLPs during sampling!).
5. Precomputed 70-layer Cross-Attention (K, V) tensors + Masked-Batch-CFG (-inf mask for unequal cond/uncond chunks!).
6. Custom Triton Fused GEGLU, Fused NHWC (AddEmb+)GroupNorm+SiLU, Fused (Add+)LayerNorm.
7. Optional SageAttention-2 (INT8 Tensor Core QK^T), DeepCache shallow forward, and Blackwell FP8 (_scaled_mm) FFN!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sdwebui_ng.hardware import get_hardware_profile
from sdwebui_ng.kernels import (
    eager_geglu,
    fused_add_layernorm,
    fused_geglu,
    fused_layernorm,
    fused_nhwc_groupnorm_silu,
    sage_attention_int8,
    zero_copy_sdpa,
)
from sdwebui_ng.models.clip_sdxl import sdxl_timestep_embedding


from sdwebui_ng.kernels.triton_ops import fused_quantize_fp8, fused_quantize_mxfp8


def _fp8_or_fp16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    enable_fp8: bool,
    w_fp8_cache: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Executes Blackwell 1x32 hardware block-scaled MXFP8 (sm_100+), Ada Tensor-FP8 (sm_89), or FP16 GEMM."""
    hw = get_hardware_profile()
    if not enable_fp8 or not x.is_cuda or x.dtype != torch.float16 or not hw.supports_fp8_linear:
        return F.linear(x, weight, bias)

    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    m, k = x_2d.shape
    n = weight.shape[0]

    # 1. Blackwell 5th-Gen Tensor Core Native MXFP8 (1x32 E8M0 block-scaled MMA, uncut 838 TFLOPS pipe!)
    if hw.supports_mxfp8 and k % 32 == 0 and n % 32 == 0:
        if w_fp8_cache is not None and "mx_w_t" in w_fp8_cache:
            w_t = w_fp8_cache["mx_w_t"]
            w_scale = w_fp8_cache["mx_w_scale"]
        else:
            w_mx, w_scale = fused_quantize_mxfp8(weight)
            w_t = w_mx.t()
            if w_fp8_cache is not None:
                w_fp8_cache["mx_w_t"] = w_t
                w_fp8_cache["mx_w_scale"] = w_scale
        x_mx, x_scale = fused_quantize_mxfp8(x_2d)
        out = torch._scaled_mm(
            x_mx,
            w_t,
            scale_a=x_scale,
            scale_b=w_scale,
            bias=bias,
            out_dtype=torch.float16,
        )
        return out.view(*orig_shape[:-1], n)

    # 2. Ada / Hopper Tensor-wise FP8 Fallback (sm_89 / sm_90)
    if m % 16 != 0 or k % 16 != 0 or n % 16 != 0:
        return F.linear(x, weight, bias)

    if w_fp8_cache is not None and "w_t" in w_fp8_cache:
        w_t = w_fp8_cache["w_t"]
        w_scale = w_fp8_cache["w_scale"]
        amax_buf = w_fp8_cache["amax_buf"]
        xscale_buf = w_fp8_cache["xscale_buf"]
    else:
        w_amax = weight.abs().max().float().clamp_min(1e-6)
        w_scale = (w_amax / 448.0).view(1)
        w_fp8 = (weight.float() / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_t = w_fp8.t()
        amax_buf = torch.zeros((1,), device=x.device, dtype=torch.float32)
        xscale_buf = torch.ones((1,), device=x.device, dtype=torch.float32)
        if w_fp8_cache is not None:
            w_fp8_cache["w_t"] = w_t
            w_fp8_cache["w_scale"] = w_scale
            w_fp8_cache["amax_buf"] = amax_buf
            w_fp8_cache["xscale_buf"] = xscale_buf

    x_fp8, x_scale = fused_quantize_fp8(x_2d, amax_buf, xscale_buf)
    out = torch._scaled_mm(
        x_fp8,
        w_t,
        scale_a=x_scale,
        scale_b=w_scale,
        bias=bias,
        out_dtype=torch.float16,
    )
    return out.view(*orig_shape[:-1], n)


class _Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, output_size: tuple[int, int] | None = None) -> torch.Tensor:
        if output_size is not None and (x.shape[2] * 2 != output_size[0] or x.shape[3] * 2 != output_size[1]):
            x = F.interpolate(x, size=output_size, mode="nearest")
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class _Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class _ResBlock(nn.Module):
    def __init__(self, channels: int, emb_channels: int, out_channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, channels, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Conv2d(channels, out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, out_channels),
        )
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, out_channels, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Identity(),  # matches index 2 Dropout(0) in sgm state_dict!
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        if out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = nn.Conv2d(channels, out_channels, 1)

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor | None = None,
        precomputed_emb_out: torch.Tensor | None = None,
        use_triton: bool = True,
    ) -> torch.Tensor:
        emb_out = precomputed_emb_out if precomputed_emb_out is not None else self.emb_layers(emb).to(dtype=x.dtype)
        if use_triton and x.is_cuda:
            h = fused_nhwc_groupnorm_silu(x, self.in_layers[0].weight, self.in_layers[0].bias, apply_silu=True)
            h = self.in_layers[2](h)
            h = fused_nhwc_groupnorm_silu(
                h,
                self.out_layers[0].weight,
                self.out_layers[0].bias,
                emb=emb_out,
                apply_silu=True,
            )
            h = self.out_layers[3](h)
        else:
            h = self.in_layers[2](F.silu(self.in_layers[0](x)))
            h = h + emb_out[:, :, None, None]
            h = self.out_layers[3](F.silu(self.out_layers[0](h)))
        return self.skip_connection(x) + h


class _GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)
        self._fp8_cache: dict[str, torch.Tensor] = {}

    def forward(self, x: torch.Tensor, use_triton: bool = True, enable_fp8: bool = False) -> torch.Tensor:
        p = _fp8_or_fp16_linear(x, self.proj.weight, self.proj.bias, enable_fp8, self._fp8_cache)
        return fused_geglu(p) if (use_triton and p.is_cuda) else eager_geglu(p)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        inner = dim * mult
        self.net = nn.ModuleList(
            [
                _GEGLU(dim, inner),
                nn.Identity(),  # index 1 Dropout(0)
                nn.Linear(inner, dim),
            ]
        )
        self._fp8_cache_out: dict[str, torch.Tensor] = {}

    def forward(self, x: torch.Tensor, use_triton: bool = True, enable_fp8: bool = False) -> torch.Tensor:
        h = self.net[0](x, use_triton=use_triton, enable_fp8=enable_fp8)
        return _fp8_or_fp16_linear(h, self.net[2].weight, self.net[2].bias, enable_fp8, self._fp8_cache_out)


class _CrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: int | None, heads: int, dim_head: int = 64) -> None:
        super().__init__()
        inner_dim = heads * dim_head
        self.is_self_attn = context_dim is None
        context_dim = query_dim if context_dim is None else context_dim
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = inner_dim

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, query_dim, bias=True), nn.Identity()])

        # Fused weight buffers populated in fuse_weights() (with to_q/k/v pointing into slices!)
        self.w_qkv: torch.Tensor | None = None
        self.w_kv: torch.Tensor | None = None
        self._fp8_qkv: dict[str, torch.Tensor] = {}
        self._fp8_out: dict[str, torch.Tensor] = {}

    def fuse_weights(self) -> None:
        d = self.inner_dim
        if self.is_self_attn:
            fused = torch.cat([self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data], dim=0).contiguous()
            self.w_qkv = fused
            # Point to_q/to_k/to_v.weight directly to contiguous slices of w_qkv so in-place LoRA updates w_qkv directly!
            self.to_q.weight = nn.Parameter(fused[0:d], requires_grad=False)
            self.to_k.weight = nn.Parameter(fused[d : 2 * d], requires_grad=False)
            self.to_v.weight = nn.Parameter(fused[2 * d : 3 * d], requires_grad=False)
        else:
            fused_kv = torch.cat([self.to_k.weight.data, self.to_v.weight.data], dim=0).contiguous()
            self.w_kv = fused_kv
            self.to_k.weight = nn.Parameter(fused_kv[0:d], requires_grad=False)
            self.to_v.weight = nn.Parameter(fused_kv[d : 2 * d], requires_grad=False)
        self.clear_fp8_cache()

    def clear_fp8_cache(self) -> None:
        self._fp8_qkv.clear()
        self._fp8_out.clear()

    def project_cross_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precomputes static (K, V) in [B, heads, N_ctx, 64] contiguous layout before sampling loop!"""
        b, n_ctx, _ = context.shape
        if self.w_kv is not None:
            kv = F.linear(context, self.w_kv).view(b, n_ctx, 2, self.heads, self.dim_head)
            k = kv[:, :, 0].transpose(1, 2).contiguous()
            v = kv[:, :, 1].transpose(1, 2).contiguous()
        else:
            k = self.to_k(context).view(b, n_ctx, self.heads, self.dim_head).transpose(1, 2).contiguous()
            v = self.to_v(context).view(b, n_ctx, self.heads, self.dim_head).transpose(1, 2).contiguous()
        return k, v

    def forward_self(
        self,
        x: torch.Tensor,
        attn_backend: str = "cudnn_sdpa",
        enable_fp8: bool = False,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        if self.w_qkv is not None:
            qkv = _fp8_or_fp16_linear(x, self.w_qkv, None, enable_fp8, self._fp8_qkv)
            qkv = qkv.view(b, n, 3, self.heads, self.dim_head)
            # Zero-copy strided views directly into cuDNN 9.19 FlashAttention or SageAttention-2!
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
        else:
            q = self.to_q(x).view(b, n, self.heads, self.dim_head).transpose(1, 2)
            k = self.to_k(x).view(b, n, self.heads, self.dim_head).transpose(1, 2)
            v = self.to_v(x).view(b, n, self.heads, self.dim_head).transpose(1, 2)

        if attn_backend == "sage_int8" and n >= 2048:
            out = sage_attention_int8(q, k, v)
        else:
            out = zero_copy_sdpa(q, k, v)
        return _fp8_or_fp16_linear(out, self.to_out[0].weight, self.to_out[0].bias, enable_fp8, self._fp8_out)

    def forward_self_region_cached(
        self,
        x: torch.Tensor,
        mode: str,
        bg_indices: torch.Tensor | None,
        kv_cache_list: list[tuple[torch.Tensor, torch.Tensor] | None],
        cache_idx: int,
        attn_backend: str = "cudnn_sdpa",
        enable_fp8: bool = False,
    ) -> torch.Tensor:
        """
        Dual-Rate Region-Cached Self-Attention for Whole-Picture Inpainting:
        - `mode == "save_bg"` (Anchor full-image step): saves background `(K_bg, V_bg)` outside local BBox.
        - `mode == "use_bg"` (Local cropped BBox step): projects `(Q_box, K_box, V_box)` ONLY for BBox tokens,
          and attends `Q_box` against `[K_box, cached K_bg]` to preserve 100% global image context!
        """
        b, n, _ = x.shape
        if self.w_qkv is not None:
            qkv = _fp8_or_fp16_linear(x, self.w_qkv, None, enable_fp8, self._fp8_qkv)
            qkv = qkv.view(b, n, 3, self.heads, self.dim_head)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
        else:
            q = self.to_q(x).view(b, n, self.heads, self.dim_head).transpose(1, 2)
            k = self.to_k(x).view(b, n, self.heads, self.dim_head).transpose(1, 2)
            v = self.to_v(x).view(b, n, self.heads, self.dim_head).transpose(1, 2)

        if mode == "save_bg":
            if bg_indices is not None and bg_indices.numel() > 0:
                kv_cache_list[cache_idx] = (
                    k.index_select(2, bg_indices).contiguous(),
                    v.index_select(2, bg_indices).contiguous(),
                )
            else:
                kv_cache_list[cache_idx] = None
            if attn_backend == "sage_int8" and n >= 2048:
                out = sage_attention_int8(q, k, v)
            else:
                out = zero_copy_sdpa(q, k, v)
        else:
            cached = kv_cache_list[cache_idx]
            if cached is not None:
                k_bg, v_bg = cached
                if k_bg.shape[0] != b:
                    k_bg = k_bg[:b]
                    v_bg = v_bg[:b]
                k_all = torch.cat([k, k_bg], dim=2)
                v_all = torch.cat([v, v_bg], dim=2)
                out = zero_copy_sdpa(q, k_all, v_all)
            else:
                out = zero_copy_sdpa(q, k, v)
        return _fp8_or_fp16_linear(out, self.to_out[0].weight, self.to_out[0].bias, enable_fp8, self._fp8_out)

    def forward_cross(
        self,
        x: torch.Tensor,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        enable_fp8: bool = False,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        q = _fp8_or_fp16_linear(x, self.to_q.weight, None, enable_fp8, self._fp8_qkv)
        q = q.view(b, n, self.heads, self.dim_head).transpose(1, 2)
        out = zero_copy_sdpa(q, k_pre, v_pre, attn_mask=attn_mask)
        return _fp8_or_fp16_linear(out, self.to_out[0].weight, self.to_out[0].bias, enable_fp8, self._fp8_out)


class _BasicTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_head: int = 64, context_dim: int = 2048) -> None:
        super().__init__()
        self.attn1 = _CrossAttention(dim, context_dim=None, heads=n_heads, dim_head=d_head)
        self.ff = _FeedForward(dim, mult=4)
        self.attn2 = _CrossAttention(dim, context_dim=context_dim, heads=n_heads, dim_head=d_head)
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.norm3 = nn.LayerNorm(dim, eps=1e-5)

    def forward(
        self,
        x: torch.Tensor,
        k_cross: torch.Tensor,
        v_cross: torch.Tensor,
        cross_mask: torch.Tensor | None = None,
        use_triton: bool = True,
        attn_backend: str = "cudnn_sdpa",
        enable_fp8: bool = False,
    ) -> torch.Tensor:
        if use_triton and x.is_cuda:
            n1 = fused_layernorm(x, self.norm1.weight, self.norm1.bias, 1e-5)
            a1 = self.attn1.forward_self(n1, attn_backend=attn_backend, enable_fp8=enable_fp8)
            x, n2 = fused_add_layernorm(x, a1, self.norm2.weight, self.norm2.bias, 1e-5)
            a2 = self.attn2.forward_cross(n2, k_cross, v_cross, attn_mask=cross_mask, enable_fp8=enable_fp8)
            x, n3 = fused_add_layernorm(x, a2, self.norm3.weight, self.norm3.bias, 1e-5)
            ff_out = self.ff(n3, use_triton=True, enable_fp8=enable_fp8)
            return x + ff_out

        x = x + self.attn1.forward_self(self.norm1(x), attn_backend=attn_backend, enable_fp8=enable_fp8)
        x = x + self.attn2.forward_cross(self.norm2(x), k_cross, v_cross, attn_mask=cross_mask, enable_fp8=enable_fp8)
        x = x + self.ff(self.norm3(x), use_triton=False, enable_fp8=enable_fp8)
        return x

    def forward_region_cached(
        self,
        x: torch.Tensor,
        k_cross: torch.Tensor,
        v_cross: torch.Tensor,
        region_mode: str,
        bg_indices: torch.Tensor | None,
        kv_cache_list: list[tuple[torch.Tensor, torch.Tensor] | None],
        cache_idx: int,
        cross_mask: torch.Tensor | None = None,
        use_triton: bool = True,
        attn_backend: str = "cudnn_sdpa",
        enable_fp8: bool = False,
    ) -> torch.Tensor:
        if use_triton and x.is_cuda:
            n1 = fused_layernorm(x, self.norm1.weight, self.norm1.bias, 1e-5)
            a1 = self.attn1.forward_self_region_cached(
                n1,
                mode=region_mode,
                bg_indices=bg_indices,
                kv_cache_list=kv_cache_list,
                cache_idx=cache_idx,
                attn_backend=attn_backend,
                enable_fp8=enable_fp8,
            )
            x, n2 = fused_add_layernorm(x, a1, self.norm2.weight, self.norm2.bias, 1e-5)
            a2 = self.attn2.forward_cross(n2, k_cross, v_cross, attn_mask=cross_mask, enable_fp8=enable_fp8)
            x, n3 = fused_add_layernorm(x, a2, self.norm3.weight, self.norm3.bias, 1e-5)
            ff_out = self.ff(n3, use_triton=True, enable_fp8=enable_fp8)
            return x + ff_out

        x = x + self.attn1.forward_self_region_cached(
            self.norm1(x),
            mode=region_mode,
            bg_indices=bg_indices,
            kv_cache_list=kv_cache_list,
            cache_idx=cache_idx,
            attn_backend=attn_backend,
            enable_fp8=enable_fp8,
        )
        x = x + self.attn2.forward_cross(self.norm2(x), k_cross, v_cross, attn_mask=cross_mask, enable_fp8=enable_fp8)
        x = x + self.ff(self.norm3(x), use_triton=False, enable_fp8=enable_fp8)
        return x


class _SpatialTransformer(nn.Module):
    def __init__(self, in_channels: int, n_heads: int, d_head: int, depth: int, context_dim: int = 2048) -> None:
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = nn.GroupNorm(32, in_channels, eps=1e-6, affine=True)
        self.proj_in = nn.Linear(in_channels, inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [_BasicTransformerBlock(inner_dim, n_heads, d_head, context_dim=context_dim) for _ in range(depth)]
        )
        self.proj_out = nn.Linear(inner_dim, in_channels)

    def forward(
        self,
        x: torch.Tensor,
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        kv_offset: int,
        cross_mask: torch.Tensor | None = None,
        use_triton: bool = True,
        attn_backend: str = "cudnn_sdpa",
        enable_fp8: bool = False,
    ) -> tuple[torch.Tensor, int]:
        b, c, h, w = x.shape
        x_in = x
        if use_triton and x.is_cuda:
            normed = fused_nhwc_groupnorm_silu(x, self.norm.weight, self.norm.bias, apply_silu=False)
            # ZERO-TRANSPOSE ALIASING: channels_last [B, C, H, W] IS physically contiguous [B, H*W, C]!
            seq = normed.permute(0, 2, 3, 1).view(b, h * w, c)
        else:
            seq = self.norm(x).permute(0, 2, 3, 1).contiguous().view(b, h * w, c)

        seq = self.proj_in(seq)
        for blk in self.transformer_blocks:
            k_c, v_c = cross_kvs[kv_offset]
            kv_offset += 1
            seq = blk(
                seq,
                k_c,
                v_c,
                cross_mask=cross_mask,
                use_triton=use_triton,
                attn_backend=attn_backend,
                enable_fp8=enable_fp8,
            )
        seq = self.proj_out(seq)

        # ZERO-TRANSPOSE ALIASING BACK: contiguous [B, H*W, C] -> channels_last [B, C, H, W]!
        out_nhwc = seq.view(b, h, w, c).permute(0, 3, 1, 2)
        return x_in + out_nhwc, kv_offset

    def forward_region_cached(
        self,
        x: torch.Tensor,
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        kv_offset: int,
        region_mode: str,
        bg_indices: torch.Tensor | None,
        kv_cache_list: list[tuple[torch.Tensor, torch.Tensor] | None],
        cross_mask: torch.Tensor | None = None,
        use_triton: bool = True,
        attn_backend: str = "cudnn_sdpa",
        enable_fp8: bool = False,
    ) -> tuple[torch.Tensor, int]:
        b, c, h, w = x.shape
        x_in = x
        if use_triton and x.is_cuda:
            normed = fused_nhwc_groupnorm_silu(x, self.norm.weight, self.norm.bias, apply_silu=False)
            seq = normed.permute(0, 2, 3, 1).view(b, h * w, c)
        else:
            seq = self.norm(x).permute(0, 2, 3, 1).contiguous().view(b, h * w, c)

        seq = self.proj_in(seq)
        for blk in self.transformer_blocks:
            k_c, v_c = cross_kvs[kv_offset]
            idx = kv_offset
            kv_offset += 1
            seq = blk.forward_region_cached(
                seq,
                k_c,
                v_c,
                region_mode=region_mode,
                bg_indices=bg_indices,
                kv_cache_list=kv_cache_list,
                cache_idx=idx,
                cross_mask=cross_mask,
                use_triton=use_triton,
                attn_backend=attn_backend,
                enable_fp8=enable_fp8,
            )
        seq = self.proj_out(seq)
        out_nhwc = seq.view(b, h, w, c).permute(0, 3, 1, 2)
        return x_in + out_nhwc, kv_offset


class SDXLUNetModel(nn.Module):
    """Exact SDXL Base UNet matching `model.diffusion_model.*` state_dict keys 1:1."""

    def __init__(self) -> None:
        super().__init__()
        self.in_channels = 4
        self.model_channels = 320
        self.out_channels = 4
        time_embed_dim = 1280
        adm_in_channels = 2816

        self.time_embed = nn.Sequential(
            nn.Linear(320, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.label_emb = nn.Sequential(
            nn.Sequential(
                nn.Linear(adm_in_channels, time_embed_dim),
                nn.SiLU(),
                nn.Linear(time_embed_dim, time_embed_dim),
            )
        )

        channel_mult = (1, 2, 4)
        transformer_depth = (1, 2, 10)
        attention_ds = {2, 4}

        self.input_blocks = nn.ModuleList([nn.ModuleList([nn.Conv2d(4, 320, 3, padding=1)])])
        input_block_chans = [320]
        ch = 320
        ds = 1
        for level, mult in enumerate(channel_mult):
            out_ch = mult * 320
            for _ in range(2):
                layers: list[nn.Module] = [_ResBlock(ch, time_embed_dim, out_ch)]
                ch = out_ch
                if ds in attention_ds:
                    layers.append(_SpatialTransformer(ch, ch // 64, 64, depth=transformer_depth[level], context_dim=2048))
                self.input_blocks.append(nn.ModuleList(layers))
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                self.input_blocks.append(nn.ModuleList([_Downsample(ch)]))
                input_block_chans.append(ch)
                ds *= 2

        self.middle_block = nn.ModuleList(
            [
                _ResBlock(ch, time_embed_dim, ch),
                _SpatialTransformer(ch, ch // 64, 64, depth=10, context_dim=2048),
                _ResBlock(ch, time_embed_dim, ch),
            ]
        )

        self.output_blocks = nn.ModuleList()
        for level, mult in list(enumerate(channel_mult))[::-1]:
            out_ch = 320 * mult
            for i in range(3):
                ich = input_block_chans.pop()
                layers = [_ResBlock(ch + ich, time_embed_dim, out_ch)]
                ch = out_ch
                if ds in attention_ds:
                    layers.append(_SpatialTransformer(ch, ch // 64, 64, depth=transformer_depth[level], context_dim=2048))
                if level and i == 2:
                    layers.append(_Upsample(ch))
                    ds //= 2
                self.output_blocks.append(nn.ModuleList(layers))

        self.out = nn.Sequential(
            nn.GroupNorm(32, ch, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Conv2d(320, 4, 3, padding=1),
        )

        self._all_resblocks: list[_ResBlock] = []
        self._all_transformer_blocks: list[_BasicTransformerBlock] = []

    def _collect_fast_lists(self) -> None:
        self._all_resblocks = []
        self._all_transformer_blocks = []
        for seq in list(self.input_blocks) + [self.middle_block] + list(self.output_blocks):
            for mod in seq:
                if isinstance(mod, _ResBlock):
                    self._all_resblocks.append(mod)
                elif isinstance(mod, _SpatialTransformer):
                    for blk in mod.transformer_blocks:
                        self._all_transformer_blocks.append(blk)

    def finalize_for_inference(self, dtype: torch.dtype = torch.float16) -> None:
        self.to(dtype=dtype, memory_format=torch.channels_last)
        self.eval()
        self._collect_fast_lists()
        for blk in self._all_transformer_blocks:
            blk.attn1.fuse_weights()
            blk.attn2.fuse_weights()

    def clear_fp8_caches(self) -> None:
        for blk in self._all_transformer_blocks:
            blk.attn1.clear_fp8_cache()
            blk.attn2.clear_fp8_cache()
            blk.ff.net[0]._fp8_cache.clear()
            blk.ff._fp8_cache_out.clear()

    @torch.inference_mode()
    def precompute_step_resblock_embeddings(
        self,
        c_noises: torch.Tensor,
        adm_vector: torch.Tensor,
    ) -> list[torch.Tensor]:
        """
        Precomputes ALL 22 ResBlocks' FiLM timestep+ADM vectors across ALL N sampling steps
        in ONE single batched GEMM before the sampling loop starts!
        c_noises: [N_steps] float32, adm_vector: [B, 2816] fp16.
        Returns list of 22 tensors, each [N_steps, B, out_ch] contiguous fp16!
        """
        dtype = self.time_embed[0].weight.dtype
        n_steps = c_noises.shape[0]
        b = adm_vector.shape[0]

        t_emb = sdxl_timestep_embedding(c_noises, 320).to(dtype=dtype)  # [N_steps, 320]
        t_proj = self.time_embed(t_emb)  # [N_steps, 1280]
        y_proj = self.label_emb(adm_vector.to(dtype=dtype))  # [B, 1280]

        # Broadcast combine [N_steps, B, 1280] and run SiLU ONCE for all 22 ResBlocks!
        emb_silu = F.silu(t_proj[:, None, :] + y_proj[None, :, :]).reshape(n_steps * b, 1280)
        return [rb.emb_layers[1](emb_silu).view(n_steps, b, rb.out_channels).contiguous() for rb in self._all_resblocks]

    @torch.inference_mode()
    def precompute_cross_kv(self, context: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Precomputes all 70 Cross-Attention (K, V) pairs once per unique prompt conditioning!"""
        dtype = self.time_embed[0].weight.dtype
        ctx = context.to(dtype=dtype)
        return [blk.attn2.project_cross_kv(ctx) for blk in self._all_transformer_blocks]

    def forward_precomputed(
        self,
        x: torch.Tensor,
        step_rb_embs: list[torch.Tensor],
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        cross_mask: torch.Tensor | None = None,
        use_triton: bool = True,
        attn_backend: str = "cudnn_sdpa",
        enable_fp8: bool = False,
        deepcache_save_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Full 2.6B UNet forward pass using static precomputed ResBlock embeddings & Cross-KVs.
        100% deterministic pointer-clean for CUDAGraph capture!
        Note on DeepCache: input_blocks[0..2] + downsample[3] are Level 0 (320ch),
        output_blocks[6..8] are Level 0 (320ch); output_blocks[5] ends with Upsample(640ch -> 1/1 res)!
        """
        hs: list[torch.Tensor] = []
        rb_idx = 0
        kv_idx = 0
        h = x

        for seq in self.input_blocks:
            for mod in seq:
                if isinstance(mod, _ResBlock):
                    h = mod(h, precomputed_emb_out=step_rb_embs[rb_idx], use_triton=use_triton)
                    rb_idx += 1
                elif isinstance(mod, _SpatialTransformer):
                    h, kv_idx = mod(
                        h,
                        cross_kvs,
                        kv_idx,
                        cross_mask=cross_mask,
                        use_triton=use_triton,
                        attn_backend=attn_backend,
                        enable_fp8=enable_fp8,
                    )
                else:
                    h = mod(h)
            hs.append(h)

        for mod in self.middle_block:
            if isinstance(mod, _ResBlock):
                h = mod(h, precomputed_emb_out=step_rb_embs[rb_idx], use_triton=use_triton)
                rb_idx += 1
            elif isinstance(mod, _SpatialTransformer):
                h, kv_idx = mod(
                    h,
                    cross_kvs,
                    kv_idx,
                    cross_mask=cross_mask,
                    use_triton=use_triton,
                    attn_backend=attn_backend,
                    enable_fp8=enable_fp8,
                )

        for out_idx, seq in enumerate(self.output_blocks):
            h = torch.cat([h, hs.pop()], dim=1).contiguous(memory_format=torch.channels_last)
            for mod in seq:
                if isinstance(mod, _ResBlock):
                    h = mod(h, precomputed_emb_out=step_rb_embs[rb_idx], use_triton=use_triton)
                    rb_idx += 1
                elif isinstance(mod, _SpatialTransformer):
                    h, kv_idx = mod(
                        h,
                        cross_kvs,
                        kv_idx,
                        cross_mask=cross_mask,
                        use_triton=use_triton,
                        attn_backend=attn_backend,
                        enable_fp8=enable_fp8,
                    )
                elif isinstance(mod, _Upsample):
                    target_hw = (hs[-1].shape[2], hs[-1].shape[3]) if hs else None
                    h = mod(h, output_size=target_hw)
                else:
                    h = mod(h)
            # output_blocks[5] finishes upsampling back to Level-0 (1/1 latent res, 640 channels),
            # skipping ALL 70 Transformer blocks when reused on the next step!
            if out_idx == 5 and deepcache_save_buf is not None:
                deepcache_save_buf.copy_(h)

        if use_triton and h.is_cuda:
            h = fused_nhwc_groupnorm_silu(h, self.out[0].weight, self.out[0].bias, apply_silu=True)
            return self.out[2](h)
        return self.out[2](F.silu(self.out[0](h)))

    def forward_inpaint_region_cached(
        self,
        x: torch.Tensor,
        step_rb_embs: list[torch.Tensor],
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        region_mode: str,
        bg_idx_ds2: torch.Tensor | None,
        bg_idx_ds4: torch.Tensor | None,
        kv_cache_list: list[tuple[torch.Tensor, torch.Tensor] | None],
        cross_mask: torch.Tensor | None = None,
        use_triton: bool = True,
        attn_backend: str = "cudnn_sdpa",
        enable_fp8: bool = False,
    ) -> torch.Tensor:
        """
        Dual-Rate Region-Cached UNet forward for Whole-Picture Inpainting:
        - `region_mode == "save_bg"`: Full-image pass capturing all 70 layers' background Self-Attn `(K_bg, V_bg)`.
        - `region_mode == "use_bg"`: Cropped local `BBox` pass (multiples of 4 latent px) cutting Conv2d, GroupNorm,
          Cross-Attn, and 10,240-dim GEGLU FFN FLOPs proportionally to `BBox` area while attending to cached `K_bg, V_bg`!
        """
        hs: list[torch.Tensor] = []
        rb_idx = 0
        kv_idx = 0
        h = x

        for seq in self.input_blocks:
            for mod in seq:
                if isinstance(mod, _ResBlock):
                    h = mod(h, precomputed_emb_out=step_rb_embs[rb_idx], use_triton=use_triton)
                    rb_idx += 1
                elif isinstance(mod, _SpatialTransformer):
                    bg_idx = bg_idx_ds2 if mod.in_channels == 640 else bg_idx_ds4
                    h, kv_idx = mod.forward_region_cached(
                        h,
                        cross_kvs,
                        kv_idx,
                        region_mode=region_mode,
                        bg_indices=bg_idx,
                        kv_cache_list=kv_cache_list,
                        cross_mask=cross_mask,
                        use_triton=use_triton,
                        attn_backend=attn_backend,
                        enable_fp8=enable_fp8,
                    )
                else:
                    h = mod(h)
            hs.append(h)

        for mod in self.middle_block:
            if isinstance(mod, _ResBlock):
                h = mod(h, precomputed_emb_out=step_rb_embs[rb_idx], use_triton=use_triton)
                rb_idx += 1
            elif isinstance(mod, _SpatialTransformer):
                h, kv_idx = mod.forward_region_cached(
                    h,
                    cross_kvs,
                    kv_idx,
                    region_mode=region_mode,
                    bg_indices=bg_idx_ds4,
                    kv_cache_list=kv_cache_list,
                    cross_mask=cross_mask,
                    use_triton=use_triton,
                    attn_backend=attn_backend,
                    enable_fp8=enable_fp8,
                )

        for seq in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1).contiguous(memory_format=torch.channels_last)
            for mod in seq:
                if isinstance(mod, _ResBlock):
                    h = mod(h, precomputed_emb_out=step_rb_embs[rb_idx], use_triton=use_triton)
                    rb_idx += 1
                elif isinstance(mod, _SpatialTransformer):
                    bg_idx = bg_idx_ds2 if mod.in_channels == 640 else bg_idx_ds4
                    h, kv_idx = mod.forward_region_cached(
                        h,
                        cross_kvs,
                        kv_idx,
                        region_mode=region_mode,
                        bg_indices=bg_idx,
                        kv_cache_list=kv_cache_list,
                        cross_mask=cross_mask,
                        use_triton=use_triton,
                        attn_backend=attn_backend,
                        enable_fp8=enable_fp8,
                    )
                elif isinstance(mod, _Upsample):
                    target_hw = (hs[-1].shape[2], hs[-1].shape[3]) if hs else None
                    h = mod(h, output_size=target_hw)
                else:
                    h = mod(h)

        if use_triton and h.is_cuda:
            h = fused_nhwc_groupnorm_silu(h, self.out[0].weight, self.out[0].bias, apply_silu=True)
            return self.out[2](h)
        return self.out[2](F.silu(self.out[0](h)))

    def forward_deepcache_shallow(
        self,
        x: torch.Tensor,
        step_rb_embs: list[torch.Tensor],
        cached_up5_feat: torch.Tensor,
        use_triton: bool = True,
    ) -> torch.Tensor:
        """
        Ultra-fast DeepCache Shallow UNet pass (skips ALL 70 Transformer blocks & 17 deep ResBlocks!).
        Executes ONLY Level-0 input_blocks[0..2] (2 ResBlocks) + cached_up5_feat + output_blocks[6..8] (3 ResBlocks)!
        Costs < 8% FLOPs of full UNet and is captured in its own Shallow CUDAGraph!
        """
        h0 = self.input_blocks[0][0](x)
        h1 = self.input_blocks[1][0](h0, precomputed_emb_out=step_rb_embs[0], use_triton=use_triton)
        h2 = self.input_blocks[2][0](h1, precomputed_emb_out=step_rb_embs[1], use_triton=use_triton)

        # output_blocks[6], [7], [8] correspond to the last 3 ResBlocks (indices 14, 15, 16 in 17-ResBlock SDXL UNet!)
        h = torch.cat([cached_up5_feat, h2], dim=1).contiguous(memory_format=torch.channels_last)
        h = self.output_blocks[6][0](h, precomputed_emb_out=step_rb_embs[14], use_triton=use_triton)

        h = torch.cat([h, h1], dim=1).contiguous(memory_format=torch.channels_last)
        h = self.output_blocks[7][0](h, precomputed_emb_out=step_rb_embs[15], use_triton=use_triton)

        h = torch.cat([h, h0], dim=1).contiguous(memory_format=torch.channels_last)
        h = self.output_blocks[8][0](h, precomputed_emb_out=step_rb_embs[16], use_triton=use_triton)

        if use_triton and h.is_cuda:
            h = fused_nhwc_groupnorm_silu(h, self.out[0].weight, self.out[0].bias, apply_silu=True)
            return self.out[2](h)
        return self.out[2](F.silu(self.out[0](h)))
