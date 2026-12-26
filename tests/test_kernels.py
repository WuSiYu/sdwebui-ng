"""Unit tests & RTX 5090 microbenchmarks for all custom Triton kernels + L2 pinning + CUDAGraph capture."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from sdwebui_ng.kernels import (
    eager_geglu,
    fused_add_layernorm,
    fused_cfg_denoised,
    fused_geglu,
    fused_layernorm,
    fused_nhwc_groupnorm_silu,
    fused_prepare_unet_input,
    fused_vae_to_uint8_rgb,
    get_l2_manager,
    sage_attention_int8,
    vae_flash_attention_512,
    zero_copy_sdpa,
)


def bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def run_all_tests() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    print("=== Testing RTX 5090 L2 Cache Persistence Pinning ===")
    l2 = get_l2_manager()
    buf = torch.empty((16 * 1024 * 1024,), device=device, dtype=torch.float16)
    pinned = l2.pin_buffer_on_stream(buf)
    print(
        f"  L2 supported={l2.supported}, max_persisting={l2.max_persisting_bytes / 1e6:.1f} MB, "
        f"reserved={l2.reserved_bytes / 1e6:.1f} MB, pin_ok={pinned}"
    )
    assert l2.supported and pinned, "L2 cache persistence pinning failed on RTX 5090!"
    l2.reset_stream_window()

    print("\n=== 1. Testing Fused GEGLU (Hires Stage-1 [2, 13824, 5120] & Stage-2 [2, 3456, 10240]) ===")
    for shape in [(2, 13824, 5120), (2, 3456, 10240)]:
        inp = torch.randn(shape, device=device, dtype=torch.float16)
        ref_fp32 = eager_geglu(inp.float()).half()
        out = fused_geglu(inp)
        max_err = (ref_fp32 - out).abs().max().item()
        mean_err = (ref_fp32 - out).abs().mean().item()
        t_ref = bench_ms(lambda: eager_geglu(inp))
        t_tri = bench_ms(lambda: fused_geglu(inp))
        print(f"  shape={shape}: max_err={max_err:.2e} mean_err={mean_err:.2e}, eager={t_ref*1000:.1f} us -> triton={t_tri*1000:.1f} us ({t_ref/t_tri:.2f}x)")
        torch.testing.assert_close(out, ref_fp32, rtol=2e-3, atol=2e-3)

    print("\n=== 2. Testing Fused (Add +) LayerNorm ([2, 13824, 640] & [2, 3456, 1280]) ===")
    for shape in [(2, 13824, 640), (2, 3456, 1280)]:
        c = shape[-1]
        x = torch.randn(shape, device=device, dtype=torch.float16)
        res = torch.randn(shape, device=device, dtype=torch.float16)
        w = torch.randn(c, device=device, dtype=torch.float16)
        b = torch.randn(c, device=device, dtype=torch.float16)

        ref_sum = x + res
        ref_ln = F.layer_norm(ref_sum, (c,), w, b, 1e-5)
        tri_sum, tri_ln = fused_add_layernorm(x, res, w, b, 1e-5)
        ln_only = fused_layernorm(ref_sum, w, b, 1e-5)

        err_sum = (ref_sum - tri_sum).abs().max().item()
        err_ln = (ref_ln - tri_ln).abs().max().item()
        err_only = (ref_ln - ln_only).abs().max().item()
        t_ref = bench_ms(lambda: F.layer_norm(x + res, (c,), w, b, 1e-5))
        t_tri = bench_ms(lambda: fused_add_layernorm(x, res, w, b, 1e-5))
        print(f"  shape={shape}: err_ln={err_ln:.2e}, eager={t_ref*1000:.1f} us -> triton={t_tri*1000:.1f} us ({t_ref/t_tri:.2f}x)")
        torch.testing.assert_close(tri_sum, ref_sum, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(tri_ln, ref_ln, rtol=5e-3, atol=5e-3)
        torch.testing.assert_close(ln_only, ref_ln, rtol=5e-3, atol=5e-3)

    print("\n=== 3. Testing NHWC Fused (AddEmb +) GroupNorm(32) + SiLU (UNet + Huge 1536x2304 VAE) ===")
    for b_sz, c, h, w_px, has_emb, dtype in [
        (2, 320, 192, 128, True, torch.float16),
        (2, 1920, 96, 64, False, torch.float16),
        (1, 256, 1152, 768, False, torch.bfloat16),
        (1, 128, 2304, 1536, False, torch.bfloat16),
    ]:
        x = torch.randn((b_sz, c, h, w_px), device=device, dtype=dtype).contiguous(memory_format=torch.channels_last)
        weight = torch.randn(c, device=device, dtype=dtype)
        bias = torch.randn(c, device=device, dtype=dtype)
        emb = torch.randn((b_sz, c), device=device, dtype=dtype) if has_emb else None

        def ref_fn():
            t = x + emb[:, :, None, None] if emb is not None else x
            return F.silu(F.group_norm(t, 32, weight, bias, 1e-6))

        ref = ref_fn()
        out = fused_nhwc_groupnorm_silu(x, weight, bias, emb=emb, num_groups=32, eps=1e-6, apply_silu=True)
        assert out.is_contiguous(memory_format=torch.channels_last)
        max_err = (ref - out).abs().max().item()
        mean_err = (ref - out).abs().mean().item()
        t_ref = bench_ms(ref_fn)
        t_tri = bench_ms(lambda: fused_nhwc_groupnorm_silu(x, weight, bias, emb=emb, num_groups=32, eps=1e-6, apply_silu=True))
        print(
            f"  ({b_sz},{c},{h},{w_px}) {dtype} emb={has_emb}: max_err={max_err:.2e} mean_err={mean_err:.2e}, "
            f"eager={t_ref*1000:.1f} us -> triton={t_tri*1000:.1f} us ({t_ref/t_tri:.2f}x)"
        )
        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(out, ref, rtol=tol, atol=tol)

    print("\n=== 4. Testing VAE Split-D FlashAttention (head_dim=512, L=12288 & L=55296 Hires 1536x2304!) ===")
    # Small L=4096 exact comparison first
    q_s = torch.randn((1, 4096, 512), device=device, dtype=torch.bfloat16)
    k_s = torch.randn((1, 4096, 512), device=device, dtype=torch.bfloat16)
    v_s = torch.randn((1, 4096, 512), device=device, dtype=torch.bfloat16)
    ref_s = F.scaled_dot_product_attention(q_s.unsqueeze(1), k_s.unsqueeze(1), v_s.unsqueeze(1)).squeeze(1)
    tri_s = vae_flash_attention_512(q_s, k_s, v_s)
    err_vae = (ref_s - tri_s).abs().max().item()
    print(f"  L=4096 head_dim=512 max_err vs SDPA math={err_vae:.2e}")
    torch.testing.assert_close(tri_s, ref_s, rtol=2e-2, atol=2e-2)

    # Full Hires 1536x2304 VAE resolution: 192 * 288 = 55,296 tokens!
    q_big = torch.randn((1, 55296, 512), device=device, dtype=torch.bfloat16)
    k_big = torch.randn((1, 55296, 512), device=device, dtype=torch.bfloat16)
    v_big = torch.randn((1, 55296, 512), device=device, dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    t_tri_vae = bench_ms(lambda: vae_flash_attention_512(q_big, k_big, v_big), warmup=3, iters=10)
    mem_extra_mb = (torch.cuda.max_memory_allocated() - mem_before) / (1024 * 1024)
    t_ref_vae = bench_ms(
        lambda: F.scaled_dot_product_attention(q_big.unsqueeze(1), k_big.unsqueeze(1), v_big.unsqueeze(1)),
        warmup=1,
        iters=3,
    )
    print(
        f"  L=55296 (1536x2304 VAE!) head_dim=512: PyTorch SDPA={t_ref_vae:.2f} ms -> "
        f"Triton Split-D={t_tri_vae:.2f} ms ({t_ref_vae/t_tri_vae:.2f}x faster!), extra_VRAM={mem_extra_mb:.1f} MB (vs 12230 MB math!)"
    )

    print("\n=== 5. Testing SageAttention-2 INT8 vs cuDNN 9.19 SDPA (L=13824, 10 heads x 64) ===")
    qkv = torch.randn((2, 13824, 3, 10, 64), device=device, dtype=torch.float16)
    q_a = qkv[:, :, 0].transpose(1, 2)
    k_a = qkv[:, :, 1].transpose(1, 2) + 3.5  # inject realistic channel outlier offset!
    v_a = qkv[:, :, 2].transpose(1, 2)
    ref_attn = zero_copy_sdpa(q_a, k_a, v_a)
    sage_attn = sage_attention_int8(q_a, k_a, v_a)
    cos_sim = F.cosine_similarity(ref_attn.flatten().float(), sage_attn.flatten().float(), dim=0).item()
    t_sdpa = bench_ms(lambda: zero_copy_sdpa(q_a, k_a, v_a))
    t_sage = bench_ms(lambda: sage_attention_int8(q_a, k_a, v_a))
    print(
        f"  L=13824 (1536x2304 Stage-1): cosine_sim={cos_sim:.6f}, "
        f"cuDNN SDPA={t_sdpa*1000:.1f} us, SageAttn-INT8={t_sage*1000:.1f} us ({t_sdpa/t_sage:.2f}x)"
    )
    assert cos_sim > 0.999

    print("\n=== 6. Testing CFG + Postprocess + Full CUDAGraph Capture of All Triton Kernels ===")
    x_lat = torch.randn((1, 4, 192, 128), device=device, dtype=torch.float16)
    c_in = torch.tensor([0.5], device=device, dtype=torch.float32)
    c_out = torch.tensor([-1.2], device=device, dtype=torch.float32)
    cfg_t = torch.tensor([8.0], device=device, dtype=torch.float32)
    unet_in_buf = torch.empty((2, 4, 192, 128), device=device, dtype=torch.float16)
    eps_fake = torch.randn((2, 4, 192, 128), device=device, dtype=torch.float16)
    denoised_buf = torch.empty_like(x_lat)
    delta_buf = torch.empty_like(x_lat)

    # Test CUDAGraph capture over Triton kernels!
    g = torch.cuda.CUDAGraph()
    for _ in range(3):
        fused_prepare_unet_input(x_lat, c_in, unet_in_buf, duplicate_cfg=True)
        fused_cfg_denoised(eps_fake, x_lat, c_out, cfg_t, out_buf=denoised_buf, delta_buf=delta_buf, mode=1)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        fused_prepare_unet_input(x_lat, c_in, unet_in_buf, duplicate_cfg=True)
        fused_cfg_denoised(eps_fake, x_lat, c_out, cfg_t, out_buf=denoised_buf, delta_buf=delta_buf, mode=1)
    g.replay()
    torch.cuda.synchronize()

    ref_den = (x_lat.float() + (eps_fake[1].float() + 8.0 * (eps_fake[0].float() - eps_fake[1].float())) * (-1.2)).half()
    torch.testing.assert_close(denoised_buf, ref_den, rtol=2e-3, atol=2e-3)

    # Also test Late-CFG mode=2 equivalence!
    den_mode2 = fused_cfg_denoised(eps_fake[:1], x_lat, c_out, cfg_t, delta_buf=delta_buf, mode=2)
    torch.testing.assert_close(den_mode2, denoised_buf, rtol=2e-3, atol=2e-3)

    vae_img = torch.randn((1, 3, 2304, 1536), device=device, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    u8_rgb = fused_vae_to_uint8_rgb(vae_img)
    assert u8_rgb.shape == (1, 2304, 1536, 3) and u8_rgb.dtype == torch.uint8
    t_u8 = bench_ms(lambda: fused_vae_to_uint8_rgb(vae_img))
    print(f"  CUDAGraph capture & replay OK! 1536x2304 RGB uint8 GPU postprocess={t_u8*1000:.1f} us")
    print("\nALL TRITON KERNEL TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
