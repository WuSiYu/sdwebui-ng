"""Custom Triton 3.x Fused Kernels for SDXL UNet, VAE, and Postprocessing on Blackwell."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sdwebui_ng.hardware import HAS_TRITON, get_hardware_profile

if HAS_TRITON:
    import triton
    import triton.language as tl
else:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

    class _DummyTriton:
        @staticmethod
        def jit(fn):
            return fn

    triton = _DummyTriton()  # type: ignore[assignment]
    tl = type("_DummyTL", (), {"constexpr": object})()  # type: ignore[assignment]


# ==============================================================================
# 1. Fused GEGLU: x, gate = proj.chunk(2, dim=-1); out = x * gelu(gate)
# Eliminates strided chunk views + 4 redundant HBM round-trips on 10240-dim FFN!
# ==============================================================================
@triton.jit
def _fused_geglu_kernel(
    inp_ptr,
    out_ptr,
    M,
    D,
    stride_in_m,
    stride_out_m,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < D

    row_in = inp_ptr + pid_m * stride_in_m
    x = tl.load(row_in + offs_d, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(row_in + D + offs_d, mask=mask, other=0.0).to(tl.float32)

    # Exact erf GELU matching F.gelu(gate, approximate='none')
    gelu_gate = 0.5 * gate * (1.0 + tl.math.erf(gate * 0.7071067811865476))
    out = x * gelu_gate

    row_out = out_ptr + pid_m * stride_out_m
    tl.store(row_out + offs_d, out.to(out_ptr.dtype.element_ty), mask=mask)


def fused_geglu(proj_out: torch.Tensor) -> torch.Tensor:
    if not HAS_TRITON or not proj_out.is_cuda or not get_hardware_profile().supports_triton_ops:
        return eager_geglu(proj_out)
    orig_shape = proj_out.shape
    two_d = orig_shape[-1]
    d = two_d // 2
    inp_2d = proj_out.reshape(-1, two_d)
    if not inp_2d.is_contiguous():
        inp_2d = inp_2d.contiguous()
    m = inp_2d.shape[0]
    out = torch.empty((m, d), device=proj_out.device, dtype=proj_out.dtype)
    block_d = 1024 if d >= 1024 else triton.next_power_of_2(d)
    num_warps = 8 if block_d >= 1024 else 4
    grid = (m, triton.cdiv(d, block_d))
    _fused_geglu_kernel[grid](
        inp_2d,
        out,
        m,
        d,
        inp_2d.stride(0),
        out.stride(0),
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out.view(*orig_shape[:-1], d)


# ==============================================================================
# 2. Fused (Residual Add +) LayerNorm across 210 Transformer LayerNorms/step
# ==============================================================================
@triton.jit
def _fused_add_layernorm_kernel(
    x_ptr,
    res_ptr,
    sum_out_ptr,
    norm_out_ptr,
    w_ptr,
    b_ptr,
    stride_m,
    C,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C

    row_offset = pid_m * stride_m
    x = tl.load(x_ptr + row_offset + offs_c, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + row_offset + offs_c, mask=mask, other=0.0).to(tl.float32)
        x = x + res
        tl.store(sum_out_ptr + row_offset + offs_c, x.to(sum_out_ptr.dtype.element_ty), mask=mask)

    mean = tl.sum(x, axis=0) / C
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / C
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + offs_c, mask=mask, other=0.0).to(tl.float32)
    normed = diff * rstd * w + b
    tl.store(norm_out_ptr + row_offset + offs_c, normed.to(norm_out_ptr.dtype.element_ty), mask=mask)


def fused_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda or not get_hardware_profile().supports_triton_ops:
        return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)
    orig_shape = x.shape
    c = orig_shape[-1]
    x_2d = x if x.is_contiguous() else x.contiguous()
    x_2d = x_2d.view(-1, c)
    m = x_2d.shape[0]
    norm_out = torch.empty_like(x_2d)
    block_c = triton.next_power_of_2(c)
    num_warps = 8 if block_c >= 1024 else 4
    _fused_add_layernorm_kernel[(m,)](
        x_2d,
        x_2d,
        x_2d,
        norm_out,
        weight,
        bias,
        x_2d.stride(0),
        c,
        eps,
        HAS_RESIDUAL=False,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return norm_out.view(orig_shape)


def fused_add_layernorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes sum_out = x + residual AND norm_out = LayerNorm(sum_out) in a single HBM pass."""
    if not HAS_TRITON or not x.is_cuda or not get_hardware_profile().supports_triton_ops:
        s = x + residual
        return s, F.layer_norm(s, (s.shape[-1],), weight, bias, eps)
    orig_shape = x.shape
    c = orig_shape[-1]
    x_2d = (x if x.is_contiguous() else x.contiguous()).view(-1, c)
    r_2d = (residual if residual.is_contiguous() else residual.contiguous()).view(-1, c)
    m = x_2d.shape[0]
    sum_out = torch.empty_like(x_2d)
    norm_out = torch.empty_like(x_2d)
    block_c = triton.next_power_of_2(c)
    num_warps = 8 if block_c >= 1024 else 4
    _fused_add_layernorm_kernel[(m,)](
        x_2d,
        r_2d,
        sum_out,
        norm_out,
        weight,
        bias,
        x_2d.stride(0),
        c,
        eps,
        HAS_RESIDUAL=True,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return sum_out.view(orig_shape), norm_out.view(orig_shape)


# ==============================================================================
# 3. 2-Stage Coalesced NHWC Fused (AddEmb +) GroupNorm(32) + SiLU
# Supports ANY spatial resolution (1K to 16M+ pixels) & ANY C divisible by 32,
# saturating all 170 SMs of RTX 5090 with 100% coalesced NHWC vector loads
# and deterministic non-atomic split-spatial FP32 reduction!
# ==============================================================================
@triton.jit
def _nhwc_gn_stats_kernel(
    x_ptr,
    emb_ptr,
    partial_sum_ptr,
    partial_sq_ptr,
    N_hw,
    C,
    C_PER_GROUP: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    SPLIT_HW: tl.constexpr,
    HAS_EMB: tl.constexpr,
    BLOCK_HW: tl.constexpr,
    BLOCK_CPF: tl.constexpr,  # next_power_of_2(C_PER_GROUP)
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_g = tl.program_id(2)

    chunk_hw = tl.cdiv(N_hw, SPLIT_HW)
    hw_start = pid_s * chunk_hw
    hw_end = tl.minimum(hw_start + chunk_hw, N_hw)

    offs_cg = tl.arange(0, BLOCK_CPF)
    mask_cg = offs_cg < C_PER_GROUP
    c_idx = pid_g * C_PER_GROUP + offs_cg

    emb_val = tl.zeros([BLOCK_CPF], dtype=tl.float32)
    if HAS_EMB:
        emb_val = tl.load(emb_ptr + pid_b * C + c_idx, mask=mask_cg, other=0.0).to(tl.float32)

    acc_sum = tl.zeros([BLOCK_HW, BLOCK_CPF], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK_HW, BLOCK_CPF], dtype=tl.float32)

    base_b = x_ptr + pid_b * N_hw * C
    offs_hw_base = tl.arange(0, BLOCK_HW)
    for hw0 in range(hw_start, hw_end, BLOCK_HW):
        offs_hw = hw0 + offs_hw_base
        mask = (offs_hw[:, None] < hw_end) & mask_cg[None, :]
        val = tl.load(base_b + offs_hw[:, None] * C + c_idx[None, :], mask=mask, other=0.0).to(tl.float32)
        if HAS_EMB:
            val = tl.where(mask, val + emb_val[None, :], 0.0)
        acc_sum += val
        acc_sq += val * val

    total_sum = tl.sum(tl.sum(acc_sum, axis=0), axis=0)
    total_sq = tl.sum(tl.sum(acc_sq, axis=0), axis=0)

    out_idx = (pid_b * SPLIT_HW + pid_s) * NUM_GROUPS + pid_g
    tl.store(partial_sum_ptr + out_idx, total_sum)
    tl.store(partial_sq_ptr + out_idx, total_sq)


@triton.jit
def _nhwc_gn_reduce_kernel(
    partial_sum_ptr,
    partial_sq_ptr,
    mean_ptr,
    rstd_ptr,
    inv_count,
    eps,
    NUM_GROUPS: tl.constexpr,
    SPLIT_HW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)

    offs_s = tl.arange(0, SPLIT_HW)
    idx = (pid_b * SPLIT_HW + offs_s) * NUM_GROUPS + pid_g
    s_sum = tl.sum(tl.load(partial_sum_ptr + idx), axis=0)
    s_sq = tl.sum(tl.load(partial_sq_ptr + idx), axis=0)

    mean = s_sum * inv_count
    var = tl.maximum(s_sq * inv_count - mean * mean, 0.0)
    rstd = tl.rsqrt(var + eps)

    bg_idx = pid_b * NUM_GROUPS + pid_g
    tl.store(mean_ptr + bg_idx, mean)
    tl.store(rstd_ptr + bg_idx, rstd)


@triton.jit
def _nhwc_gn_apply_kernel(
    x_ptr,
    emb_ptr,
    mean_ptr,
    rstd_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N_hw,
    C,
    C_PER_GROUP: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    HAS_EMB: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_hw = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_hw = offs_hw < N_hw
    mask_c = offs_c < C
    mask = mask_hw[:, None] & mask_c[None, :]

    g_idx = offs_c // C_PER_GROUP
    mean = tl.load(mean_ptr + pid_b * NUM_GROUPS + g_idx, mask=mask_c, other=0.0)
    rstd = tl.load(rstd_ptr + pid_b * NUM_GROUPS + g_idx, mask=mask_c, other=1.0)
    w = tl.load(w_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
    bias = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)

    scale = rstd * w
    shift = bias - mean * scale
    if HAS_EMB:
        emb = tl.load(emb_ptr + pid_b * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        shift = shift + emb * scale

    ptrs = pid_b * N_hw * C + offs_hw[:, None] * C + offs_c[None, :]
    val = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    y = val * scale[None, :] + shift[None, :]

    if APPLY_SILU:
        y = y * tl.sigmoid(y)

    tl.store(out_ptr + ptrs, y.to(out_ptr.dtype.element_ty), mask=mask)


def fused_nhwc_groupnorm_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    emb: torch.Tensor | None = None,
    num_groups: int = 32,
    eps: float = 1e-6,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Fused (x + emb) -> GroupNorm(num_groups) -> SiLU optimized for NHWC channels-last."""
    if not HAS_TRITON or not x.is_cuda or not get_hardware_profile().supports_triton_ops:
        h_in = x + emb.view(x.shape[0], x.shape[1], 1, 1) if emb is not None else x
        y = F.group_norm(h_in, num_groups, weight, bias, eps)
        return F.silu(y) if apply_silu else y
    b, c, h, w = x.shape
    n_hw = h * w

    # Ensure physical NHWC layout without copy if already channels_last
    if not x.is_contiguous(memory_format=torch.channels_last):
        x = x.contiguous(memory_format=torch.channels_last)

    # View physical NHWC memory directly as contiguous (B, H*W, C) - ZERO COPY!
    x_nhwc = x.permute(0, 2, 3, 1)
    assert x_nhwc.is_contiguous()

    out = torch.empty_like(x, memory_format=torch.channels_last)
    out_nhwc = out.permute(0, 2, 3, 1)

    c_per_group = c // num_groups
    block_cpf = triton.next_power_of_2(c_per_group)
    split_hw = 64 if n_hw >= 65536 else (16 if n_hw >= 4096 else 4)

    partial_sum = torch.empty((b, split_hw, num_groups), device=x.device, dtype=torch.float32)
    partial_sq = torch.empty((b, split_hw, num_groups), device=x.device, dtype=torch.float32)
    mean_buf = torch.empty((b, num_groups), device=x.device, dtype=torch.float32)
    rstd_buf = torch.empty((b, num_groups), device=x.device, dtype=torch.float32)

    has_emb = emb is not None
    if has_emb:
        emb_flat = emb.view(b, c)
        if not emb_flat.is_contiguous():
            emb_flat = emb_flat.contiguous()
    else:
        emb_flat = x_nhwc  # dummy pointer, unused

    stats_bhw = 64 if block_cpf <= 32 else 32
    _nhwc_gn_stats_kernel[(b, split_hw, num_groups)](
        x_nhwc,
        emb_flat,
        partial_sum,
        partial_sq,
        n_hw,
        c,
        C_PER_GROUP=c_per_group,
        NUM_GROUPS=num_groups,
        SPLIT_HW=split_hw,
        HAS_EMB=has_emb,
        BLOCK_HW=stats_bhw,
        BLOCK_CPF=block_cpf,
        num_warps=4,
    )

    inv_count = 1.0 / float(n_hw * c_per_group)
    _nhwc_gn_reduce_kernel[(b, num_groups)](
        partial_sum,
        partial_sq,
        mean_buf,
        rstd_buf,
        inv_count,
        eps,
        NUM_GROUPS=num_groups,
        SPLIT_HW=split_hw,
        num_warps=1,
    )

    block_c = min(256, triton.next_power_of_2(c))
    block_hw = 32 if block_c >= 256 else 64
    grid_apply = (triton.cdiv(n_hw, block_hw), triton.cdiv(c, block_c), b)
    _nhwc_gn_apply_kernel[grid_apply](
        x_nhwc,
        emb_flat,
        mean_buf,
        rstd_buf,
        weight,
        bias,
        out_nhwc,
        n_hw,
        c,
        C_PER_GROUP=c_per_group,
        NUM_GROUPS=num_groups,
        HAS_EMB=has_emb,
        APPLY_SILU=apply_silu,
        BLOCK_HW=block_hw,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


# ==============================================================================
# 4. Fused CFG + EpsScaling Kernels (Pre-UNet c_in duplicate & Post-UNet CFG)
# ==============================================================================
@triton.jit
def _fused_cin_dup_kernel(
    x_ptr,
    cin_ptr,
    out_ptr,
    numel_single,
    DUPLICATE_CFG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel_single

    c_in = tl.load(cin_ptr).to(tl.float32)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    scaled = (x * c_in).to(out_ptr.dtype.element_ty)

    tl.store(out_ptr + offs, scaled, mask=mask)
    if DUPLICATE_CFG:
        tl.store(out_ptr + numel_single + offs, scaled, mask=mask)


def fused_prepare_unet_input(
    x: torch.Tensor,
    c_in: torch.Tensor,
    out_buf: torch.Tensor,
    duplicate_cfg: bool = True,
) -> torch.Tensor:
    """Writes [x * c_in, x * c_in] (or [x * c_in]) directly into static CUDAGraph buffer."""
    if not x.is_contiguous():
        x = x.contiguous()
    if not HAS_TRITON or not x.is_cuda or not get_hardware_profile().supports_triton_ops:
        scaled = (x * c_in).to(dtype=out_buf.dtype)
        if duplicate_cfg:
            out_buf.copy_(torch.cat([scaled, scaled], dim=0))
        else:
            out_buf.copy_(scaled)
        return out_buf
    numel = x.numel()
    block = 1024
    _fused_cin_dup_kernel[(triton.cdiv(numel, block),)](
        x,
        c_in,
        out_buf,
        numel,
        DUPLICATE_CFG=duplicate_cfg,
        BLOCK=block,
        num_warps=4,
    )
    return out_buf


@triton.jit
def _fused_cfg_denoised_kernel(
    eps_ptr,
    x_ptr,
    cout_ptr,
    cskip_ptr,
    cfg_ptr,
    delta_ptr,
    out_ptr,
    cond_out_ptr,
    numel_single,
    MODE: tl.constexpr,  # 0: standard B=2, 1: B=2 + write delta, 2: B=1 reuse delta
    HAS_CSKIP: tl.constexpr,
    WRITE_COND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel_single

    c_out = tl.load(cout_ptr).to(tl.float32)
    c_skip = tl.load(cskip_ptr).to(tl.float32) if HAS_CSKIP else 1.0
    cfg = tl.load(cfg_ptr).to(tl.float32)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cond = tl.load(eps_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    if MODE == 2:
        delta = tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        eps = cond + (cfg - 1.0) * delta
    else:
        uncond = tl.load(eps_ptr + numel_single + offs, mask=mask, other=0.0).to(tl.float32)
        delta = cond - uncond
        if MODE == 1:
            tl.store(delta_ptr + offs, delta.to(delta_ptr.dtype.element_ty), mask=mask)
        eps = uncond + cfg * delta

    x_base = x * c_skip
    denoised = x_base + eps * c_out
    tl.store(out_ptr + offs, denoised.to(out_ptr.dtype.element_ty), mask=mask)
    if WRITE_COND:
        cond_den = x_base + cond * c_out
        tl.store(cond_out_ptr + offs, cond_den.to(cond_out_ptr.dtype.element_ty), mask=mask)


def fused_cfg_denoised(
    eps_out: torch.Tensor,
    x: torch.Tensor,
    c_out: torch.Tensor,
    cfg_scale_tensor: torch.Tensor,
    out_buf: torch.Tensor | None = None,
    delta_buf: torch.Tensor | None = None,
    mode: int = 0,
    c_skip: torch.Tensor | None = None,
    cfg_rescale_tensor: torch.Tensor | None = None,
    cond_out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Fuses CFG combination + `eps` / `v_pred` scaling `denoised = x * c_skip + eps * c_out` in one pass,
    plus optional CUDAGraph-safe `RescaleCFG` (`cond_out_buf` + `cfg_rescale_tensor`).
    """
    if not eps_out.is_contiguous():
        eps_out = eps_out.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    if out_buf is None:
        out_buf = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    elif not out_buf.is_contiguous():
        raise ValueError("fused_cfg_denoised requires NCHW contiguous out_buf")
    if delta_buf is None:
        delta_buf = out_buf
    elif not delta_buf.is_contiguous():
        raise ValueError("fused_cfg_denoised requires NCHW contiguous delta_buf")
    want_rescale = cfg_rescale_tensor is not None
    if want_rescale and cond_out_buf is None:
        cond_out_buf = torch.empty(out_buf.shape, device=out_buf.device, dtype=out_buf.dtype)

    if not HAS_TRITON or not x.is_cuda or not get_hardware_profile().supports_triton_ops:
        cfg = cfg_scale_tensor.float()
        cs = c_skip.float() if c_skip is not None else 1.0
        co = c_out.float()
        if mode == 2:
            cond_f = eps_out.float()
            eps = cond_f + (cfg - 1.0) * delta_buf.float()
        else:
            cond_f, uncond_f = eps_out.float().chunk(2, dim=0)
            delta = cond_f - uncond_f
            if mode == 1:
                delta_buf.copy_(delta.to(delta_buf.dtype))
            eps = uncond_f + cfg * delta
        x_base = x.float() * cs
        den_f = x_base + eps * co
        if want_rescale and cfg_rescale_tensor is not None:
            cond_den = x_base + cond_f * co
            ro_pos = cond_den.std(dim=(1, 2, 3), keepdim=True)
            ro_cfg = den_f.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
            mult = cfg_rescale_tensor.float()
            den_f = den_f * (mult * (ro_pos / ro_cfg) + (1.0 - mult))
        out_buf.copy_(den_f.to(out_buf.dtype))
        return out_buf

    numel = x.numel()
    block = 1024
    _fused_cfg_denoised_kernel[(triton.cdiv(numel, block),)](
        eps_out,
        x,
        c_out,
        c_skip if c_skip is not None else c_out,
        cfg_scale_tensor,
        delta_buf,
        out_buf,
        cond_out_buf if cond_out_buf is not None else out_buf,
        numel,
        MODE=mode,
        HAS_CSKIP=(c_skip is not None),
        WRITE_COND=(want_rescale and cond_out_buf is not None),
        BLOCK=block,
        num_warps=4,
    )
    if want_rescale and cfg_rescale_tensor is not None and cond_out_buf is not None:
        ro_pos = cond_out_buf.std(dim=(1, 2, 3), keepdim=True)
        ro_cfg = out_buf.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
        out_buf.mul_(cfg_rescale_tensor * (ro_pos / ro_cfg) + (1.0 - cfg_rescale_tensor))
    return out_buf


# ==============================================================================
# 5. Fused GPU Postprocess: VAE output [-1, 1] -> Contiguous RGB uint8 [B, H, W, 3]
# Eliminates 4x PCIe float32 transfer and CPU NumPy clamp/cast/transpose overhead!
# ==============================================================================
@triton.jit
def _vae_to_uint8_nhwc_kernel(
    inp_ptr,
    out_ptr,
    total_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elems

    val = tl.load(inp_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    val = tl.minimum(tl.maximum(val * 0.5 + 0.5, 0.0), 1.0) * 255.0
    u8 = val.to(tl.uint8)
    tl.store(out_ptr + offs, u8, mask=mask)


def fused_vae_to_uint8_rgb(images: torch.Tensor) -> torch.Tensor:
    """Converts [B, 3, H, W] VAE tensor in [-1, 1] to contiguous [B, H, W, 3] uint8 on GPU."""
    if not HAS_TRITON or not images.is_cuda or not get_hardware_profile().supports_triton_ops:
        return (
            (images.permute(0, 2, 3, 1).float() * 0.5 + 0.5)
            .clamp(0.0, 1.0)
            .mul(255.0)
            .to(torch.uint8)
            .contiguous()
        )
    b, c, h, w = images.shape
    if images.is_contiguous(memory_format=torch.channels_last):
        nhwc = images.permute(0, 2, 3, 1)
    else:
        nhwc = images.permute(0, 2, 3, 1).contiguous()
    out = torch.empty((b, h, w, c), device=images.device, dtype=torch.uint8)
    total = nhwc.numel()
    block = 2048
    _vae_to_uint8_nhwc_kernel[(triton.cdiv(total, block),)](
        nhwc,
        out,
        total,
        BLOCK=block,
        num_warps=4,
    )
    return out


# Reference fallbacks when use_triton_kernels=False
def eager_geglu(proj_out: torch.Tensor) -> torch.Tensor:
    x, gate = proj_out.chunk(2, dim=-1)
    return x * F.gelu(gate)


# ==============================================================================
# 6. Fused Triton FP8 (float8_e4m3fn) Dynamic Tensor Quantization for Blackwell
# Eliminates huge FP32 upcast & 4 HBM passes before `torch._scaled_mm`!
# ==============================================================================
@triton.jit
def _fp8_absmax_kernel(x_ptr, amax_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.abs(tl.load(x_ptr + offs, mask=offs < N, other=0.0).to(tl.float32))
    m = tl.max(v, axis=0)
    tl.atomic_max(amax_ptr, m)


@triton.jit
def _fp8_quant_cast_kernel(x_ptr, amax_ptr, scale_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    amax = tl.maximum(tl.load(amax_ptr), 1e-6)
    if pid == 0:
        tl.store(scale_ptr, amax / 448.0)
    inv_s = 448.0 / amax
    v = tl.load(x_ptr + offs, mask=offs < N, other=0.0).to(tl.float32) * inv_s
    v = tl.minimum(tl.maximum(v, -448.0), 448.0)
    tl.store(out_ptr + offs, v.to(out_ptr.dtype.element_ty), mask=offs < N)


def fused_quantize_fp8(
    x_2d: torch.Tensor,
    amax_buf: torch.Tensor,
    scale_buf: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    if not HAS_TRITON or not x_2d.is_cuda or not get_hardware_profile().supports_triton_ops:
        amax = x_2d.abs().max().float().clamp_min(1e-6)
        scale_buf.copy_((amax / 448.0).view_as(scale_buf))
        q = (x_2d.float() * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q, scale_buf
    if out_fp8 is None or out_fp8.shape != x_2d.shape:
        out_fp8 = torch.empty(x_2d.shape, device=x_2d.device, dtype=torch.float8_e4m3fn)
    n = x_2d.numel()
    amax_buf.zero_()
    _fp8_absmax_kernel[(triton.cdiv(n, 4096),)](x_2d, amax_buf, n, BLOCK=4096, num_warps=8)
    _fp8_quant_cast_kernel[(triton.cdiv(n, 2048),)](x_2d, amax_buf, scale_buf, out_fp8, n, BLOCK=2048, num_warps=4)
    return out_fp8, scale_buf


# ==============================================================================
# 7. Single-Pass Triton Blackwell Hardware MXFP8 (1x32 E8M0 Block-Scaled) Quantizer
# Quantizes FP16 [M, K] -> float8_e4m3fn [M, K] + cuBLASLt 128x4 swizzled E8M0 scales
# in ONE HBM pass with zero atomics, zero memsets, and full CUDAGraph compatibility!
# ==============================================================================
@triton.jit
def _fused_quantize_mxfp8_swizzled_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    M,
    K,
    n_col_blocks,
    BLOCK_M: tl.constexpr,
    NUM_K_BLOCKS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_kb = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    c_base = pid_kb * NUM_K_BLOCKS
    offs_kb = tl.arange(0, NUM_K_BLOCKS)
    c_idx = c_base + offs_kb
    offs_32 = tl.arange(0, 32)

    k_offs = c_idx[:, None] * 32 + offs_32[None, :]
    mask_k = k_offs < K
    ptrs = x_ptr + offs_m[:, None, None] * K + k_offs[None, :, :]
    full_mask = mask_m[:, None, None] & mask_k[None, :, :]

    val = tl.load(ptrs, mask=full_mask, other=0.0).to(tl.float32)
    min_norm = tl.full([1], 1.17549435e-38, dtype=tl.float32)
    inv_448 = tl.full([1], 1.0 / 448.0, dtype=tl.float32)
    c127 = tl.full([1], 127.0, dtype=tl.float32)
    cn127 = tl.full([1], -127.0, dtype=tl.float32)
    c448 = tl.full([1], 448.0, dtype=tl.float32)
    cn448 = tl.full([1], -448.0, dtype=tl.float32)

    amax = tl.maximum(tl.max(tl.abs(val), axis=2), min_norm[:, None])
    exp_f = tl.math.ceil(tl.math.log2(amax * inv_448[:, None]))
    exp_f = tl.minimum(tl.maximum(exp_f, cn127[:, None]), c127[:, None])
    inv_scale = tl.math.exp2(-exp_f)

    scaled = (val * inv_scale[:, :, None]).to(tl.float32)
    q_val = tl.minimum(tl.maximum(scaled, cn448[:, None, None]), c448[:, None, None]).to(tl.float32).to(tl.float8e4nv)
    tl.store(q_ptr + offs_m[:, None, None] * K + k_offs[None, :, :], q_val, mask=full_mask)

    # Write ALL 128x4 padded block entries directly so s_u8 requires no prior zero-memset!
    mask_sc = mask_m[:, None] & (c_idx[None, :] < (K // 32))
    scale_u8 = tl.where(mask_sc, (exp_f.to(tl.int32) + 127).to(tl.uint8), 0)
    rb = offs_m // 128
    r_mod32 = offs_m & 31
    r_q = (offs_m >> 5) & 3
    cb = c_idx // 4
    c_mod4 = c_idx & 3
    swiz_off = (
        ((rb[:, None] * n_col_blocks + cb[None, :]) * 32 + r_mod32[:, None]) * 16
        + r_q[:, None] * 4
        + c_mod4[None, :]
    )
    tl.store(scale_ptr + swiz_off, scale_u8)


def fused_quantize_mxfp8(
    x_2d: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_scale_u8: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes contiguous 2D `[M, K]` (`K % 32 == 0`) to MXFP8 `(float8_e4m3fn, swizzled float8_e8m0fnu)`."""
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    n_k32 = k // 32
    n_row_blocks = (m + 127) // 128
    n_col_blocks = (n_k32 + 3) // 4
    need_sc_elems = n_row_blocks * n_col_blocks * 512

    if out_fp8 is None or out_fp8.shape != (m, k):
        out_fp8 = torch.empty((m, k), device=x_2d.device, dtype=torch.float8_e4m3fn)
    if out_scale_u8 is None or out_scale_u8.numel() != need_sc_elems:
        out_scale_u8 = torch.empty((need_sc_elems,), device=x_2d.device, dtype=torch.uint8)

    # Launch over full padded (n_row_blocks * 128, n_col_blocks * 4) so padding bytes are zeroed in-kernel!
    block_m = 32
    num_kb = 4
    grid = (n_row_blocks * (128 // block_m), n_col_blocks)
    _fused_quantize_mxfp8_swizzled_kernel[grid](
        x_2d,
        out_fp8,
        out_scale_u8,
        m,
        k,
        n_col_blocks,
        BLOCK_M=block_m,
        NUM_K_BLOCKS=num_kb,
        num_warps=4,
    )
    return out_fp8, out_scale_u8.view(torch.float8_e8m0fnu)

