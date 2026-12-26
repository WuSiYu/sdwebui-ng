"""Unit tests for A1111 prompt scheduling, emphasis parsing, sigma schedules, RNG, and PNG infotext."""

from __future__ import annotations

import torch

from sdwebui_ng.engine.infotext import format_infotext, parse_generation_parameters
from sdwebui_ng.engine.prompt_parser import get_prompt_schedules, parse_prompt_attention, strip_prompt_comments
from sdwebui_ng.engine.rng import ImageRNG
from sdwebui_ng.engine.samplers import get_sampler_spec, setup_img2img_steps
from sdwebui_ng.engine.schedulers import DiscreteEpsSchedule, build_sigmas


def run_math_tests() -> None:
    print("=== 1. Testing Exact A1111 Lark Schedule & Edge-Case Parity ===")
    alt_prompt = (
        "masterpiece, best quality, 1girl, (narrow waist:1.1) , ((bat wings)), "
        "[WANKE|free_style |[ningen_mame]|ciloranko], (warfarin:0.1)"
    )
    sched = get_prompt_schedules([alt_prompt], base_steps=25)[0]
    assert len(sched) == 25, f"Expected 25 step entries for 4-way alternation, got {len(sched)}"
    assert "WANKE" in sched[0][1]
    assert "free_style " in sched[1][1]
    assert "[ningen_mame]" in sched[2][1]
    assert "ciloranko" in sched[3][1]
    assert "WANKE" in sched[4][1]
    print("  Step 1..4 alternation verified:", [s[1].split(", ")[5] for s in sched[:4]])

    # Also verify exact A1111 LarkError fallback parity when unescaped `:` is inside `[...|...]`
    colon_alt_prompt = "masterpiece, [artist:WANKE|artist:free_style |[artist:ningen_mame]|ciloranko]"
    colon_sched = get_prompt_schedules([colon_alt_prompt], base_steps=25)[0]
    assert colon_sched == [(25, colon_alt_prompt)]
    print("  Exact A1111 Lark colon-in-alternate fallback parity verified!")

    # Verify nested square bracket `[ningen_mame]` gets 1/1.1 de-emphasis in parse_prompt_attention!
    parsed_s3 = parse_prompt_attention(sched[2][1])
    nm_weight = [w for t, w in parsed_s3 if "ningen_mame" in t][0]
    assert abs(nm_weight - (1.0 / 1.1)) < 1e-6, f"Expected 1/1.1 weight, got {nm_weight}"
    bw_weight = [w for t, w in parsed_s3 if "bat wings" in t][0]
    assert abs(bw_weight - 1.21) < 1e-6
    print(f"  Attention weights verified: ((bat wings))={bw_weight:.4f}, [ningen_mame]={nm_weight:.4f}")

    print("\n=== 2. Testing Comment Stripping & BREAK ===")
    c_text = strip_prompt_comments("1girl, # ignore me\n\\#hash_tag, BREAK solo")
    parsed_brk = parse_prompt_attention(c_text)
    assert any(t == "BREAK" and w == -1 for t, w in parsed_brk)
    assert any("#hash_tag" in t for t, w in parsed_brk)
    print("  Comment & BREAK parsing OK!")

    print("\n=== 3. Testing LegacyDDPM Discrete Schedule & Karras Sigmas ===")
    disc = DiscreteEpsSchedule(device="cuda")
    print(f"  sigma_min={disc.sigma_min:.6f}, sigma_max={disc.sigma_max:.6f}")
    assert abs(disc.sigma_min - 0.0291675) < 1e-4
    assert abs(disc.sigma_max - 14.61464) < 1e-3

    sp = get_sampler_spec("DPM++ 2M")
    sigmas, label = build_sigmas(25, "Automatic", sp.default_scheduler, disc)
    assert label == "Karras" and len(sigmas) == 26 and sigmas[-1].item() == 0.0
    t_frac = disc.sigma_to_t(sigmas[:-1].cuda())
    print(f"  DPM++ 2M Automatic -> {label}, sigmas[0]={sigmas[0]:.4f} (t={t_frac[0]:.2f}), sigmas[-2]={sigmas[-2]:.5f} (t={t_frac[-1]:.2f})")

    full_steps, t_enc = setup_img2img_steps(25, 0.8, fix_steps=False)
    sig_hr = sigmas[full_steps - t_enc - 1 :]
    assert full_steps == 25 and t_enc == 20 and len(sig_hr) == 22  # 21 transitions!
    print(f"  Hires/img2img steps=25, denoise=0.8 -> t_enc={t_enc}, transitions={len(sig_hr)-1}, sigma_start={sig_hr[0]:.4f}")

    print("\n=== 4. Testing Bidirectional A1111 Infotext Parsing ===")
    raw_info = (
        "masterpiece, 1girl\n"
        "Negative prompt: lowres, bad hands\n"
        "Steps: 25, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 8, Seed: 1835760395, "
        "Size: 1024x1536, Model hash: 735cf3fefc, Model: illustriousXL10_v10, Denoising strength: 0.8, "
        "Clip skip: 2, Hires upscale: 1.5, Hires upscaler: Latent, Version: v1.10.1"
    )
    d = parse_generation_parameters(raw_info)
    assert d["Seed"] == 1835760395 and d["Size-1"] == 1024 and d["Size-2"] == 1536
    assert d["Hires upscale"] == 1.5 and d["Hires upscaler"] == "Latent" and d["Denoising strength"] == 0.8
    reformatted = format_infotext(
        d["Prompt"],
        d["Negative prompt"],
        d["Steps"],
        d["Sampler"],
        d["Schedule type"],
        d["CFG scale"],
        d["Seed"],
        d["Size-1"],
        d["Size-2"],
        d["Model"],
        d["Model hash"],
        clip_skip=d["Clip skip"],
        denoising_strength=d["Denoising strength"],
        enable_hr=True,
        hr_scale=d["Hires upscale"],
        hr_upscaler=d["Hires upscaler"],
    )
    d2 = parse_generation_parameters(reformatted)
    assert d2["Seed"] == d["Seed"] and d2["Hires upscaler"] == "Latent"

    print("\n=== 5. Testing GPU & NV Philox RNG Determinism ===")
    rng1 = ImageRNG((4, 192, 128), [1835760395], device=torch.device("cuda"), randn_source="GPU")
    rng2 = ImageRNG((4, 192, 128), [1835760395], device=torch.device("cuda"), randn_source="GPU")
    assert torch.equal(rng1.next(), rng2.next())
    rng_nv = ImageRNG((3, 4, 4), [0], device=torch.device("cuda"), randn_source="NV")
    nv_t = rng_nv.next()
    assert abs(nv_t[0, 0, 0, 0].item() - (-0.92466259)) < 1e-5
    print("  GPU & NV Philox RNG verified!")
    print("\nALL A1111 MATH & PARSER TESTS PASSED!")


if __name__ == "__main__":
    run_math_tests()
