"""Unit tests for GITS scheduler, Sigma-Matched Hires/img2img sub-schedules,
3rd-order UniPC (bh2) predictor-corrector ODE solver, low-step cache window adaptation,
and infotext alias round-tripping.
"""

from __future__ import annotations

import torch

from sdwebui_ng.engine.cudagraph_runner import _build_trajectory_step_kinds
from sdwebui_ng.engine.infotext import format_infotext, parse_generation_parameters
from sdwebui_ng.engine.rng import ImageRNG
from sdwebui_ng.engine.samplers import get_sampler_spec, run_sampler_loop, setup_img2img_steps
from sdwebui_ng.engine.schedulers import (
    SCHEDULER_NAMES,
    DiscreteEpsSchedule,
    build_partial_sigmas,
    build_sigmas,
    karras_equiv_sigma_start,
)
from sdwebui_ng.kernels.triton_ops import fused_cfg_denoised
from sdwebui_ng.models.loader import detect_checkpoint_prediction_type


def test_gits_and_all_schedulers_monotonic() -> None:
    sched = DiscreteEpsSchedule(device="cpu")
    assert "GITS" in SCHEDULER_NAMES
    assert "Align Your Steps" in SCHEDULER_NAMES

    for name in SCHEDULER_NAMES:
        for steps in (2, 4, 8, 10, 12, 14, 15, 20, 21, 25, 40):
            sigmas, label = build_sigmas(steps, name, "Karras", sched)
            if name != "DDIM":
                assert len(sigmas) == steps + 1, f"{name} steps={steps} len={len(sigmas)}"
            if name == "KL Optimal":
                assert abs(float(sigmas[-1].item()) - sched.sigma_min) < 1e-4
            else:
                assert float(sigmas[-1].item()) == 0.0
            diffs = sigmas[:-1] - sigmas[1:]
            assert torch.all(diffs > 0), f"{name} steps={steps} non-monotonic: {sigmas}"
            if name == "GITS":
                assert label == "GITS"


def test_partial_sigmas_classic_parity_and_nonuniform_sigma_match() -> None:
    sched = DiscreteEpsSchedule(device="cpu")

    # 1. Classic schedulers (`Karras`, `Uniform`, `Exponential`) MUST stay 100% bit-identical to A1111 index-slicing!
    for classic in ("Karras", "Uniform", "Exponential"):
        for fix_s in (True, False):
            for steps, ds in ((25, 0.8), (12, 0.8), (20, 0.55)):
                full_s, t_enc = setup_img2img_steps(steps, ds, fix_steps=fix_s)
                ref_all, ref_lbl = build_sigmas(full_s, classic, "Karras", sched)
                ref_sliced = ref_all[full_s - t_enc - 1 :]

                got_sig, got_lbl, got_tot = build_partial_sigmas(
                    steps, ds, fix_steps=fix_s, scheduler_name=classic, default_scheduler_for_sampler="Karras", schedule=sched
                )
                assert got_lbl == ref_lbl
                assert got_tot == full_s
                assert torch.equal(got_sig, ref_sliced)

    # 2. Non-uniform step-optimized schedulers (`Align Your Steps`, `GITS`, `Beta`) anchor `sigmas[0]` to Karras sigma_start!
    for opt_sched in ("Align Your Steps", "GITS", "Beta"):
        for ds in (0.5, 0.7, 0.8):
            target_s0 = karras_equiv_sigma_start(ds, sched.sigma_min, sched.sigma_max, rho=7.0)
            hr_sig, lbl, prompt_tot = build_partial_sigmas(
                12, ds, fix_steps=True, scheduler_name=opt_sched, default_scheduler_for_sampler="Karras", schedule=sched
            )
            assert lbl == opt_sched
            assert len(hr_sig) == 13  # exact 12 steps + 0.0
            assert prompt_tot == 12
            assert abs(float(hr_sig[0].item()) - target_s0) < 1e-3
            assert float(hr_sig[-1].item()) == 0.0
            assert torch.all((hr_sig[:-1] - hr_sig[1:]) > 0)


def test_unipc_bh2_accuracy_and_edge_cases() -> None:
    sched = DiscreteEpsSchedule(device="cpu")
    spec = get_sampler_spec("uni_pc_bh2")
    assert spec.name == "UniPC"

    # 1. Exact fixed-point on constant x0 ODE across step counts, batch sizes, and KL Optimal (non-zero terminal sigma)
    for sched_name in ("GITS", "Align Your Steps", "KL Optimal"):
        for steps in (1, 2, 3, 12, 14):
            sigs, _ = build_sigmas(steps, sched_name, None, sched)
            x0_true = torch.full((2, 4, 8, 8), 1.75)
            # For VE ODE `dx/dlambda = x - x0`, if x(s0) = x0_true and denoised == x0_true, x(s) = ((s + 1 - s/s0)...)
            # Wait: for constant x0_true starting from x_init = (1 + s0)*x0_true, VE exact solution is x(s) = x0_true + (s/s0)*(x_init - x0_true)!
            x_init = x0_true + float(sigs[0].item()) * 0.5
            expected_end = x0_true + float(sigs[-1].item()) * 0.5
            rng = ImageRNG((4, 8, 8), [42, 43], device="cpu", randn_source="CPU")
            seen_steps: list[int] = []
            out = run_sampler_loop(
                "UniPC",
                denoise_fn=lambda x, s, c, i: x0_true,
                x=x_init.clone(),
                sigmas=sigs,
                rng=rng,
                seeds=[42, 43],
                callback=lambda i, n, _d: seen_steps.append(i),
            )
            assert seen_steps == list(range(steps))
            assert float((out - expected_end).abs().max().item()) < 1e-5

    # 2. State-dependent curved nonlinear ODE `x0(x, lambda) = 0.35 * tanh(x) + cos(0.6 * lambda)`:
    # At 12 GITS steps, 3rd-order UniPC (bh2) with UniC corrector must beat 1st-order Euler and 2nd-order DPM++ 2M!
    def curved_fn(x: torch.Tensor, s: torch.Tensor, _c: int, _i: int) -> torch.Tensor:
        lam = -s.float().log()
        return 0.35 * torch.tanh(x) + torch.cos(0.6 * lam).expand_as(x)

    x_init = torch.full((1, 1, 2, 2), 10.0)
    fine_sigs = torch.cat([torch.linspace(sched.sigma_max, sched.sigma_min, 500), torch.zeros(1)])
    rng_dummy = ImageRNG((1, 2, 2), [1], device="cpu", randn_source="CPU")
    ref = run_sampler_loop("DPM++ 2M", curved_fn, x_init.clone(), fine_sigs, rng_dummy, [1])

    sigs_12, _ = build_sigmas(12, "GITS", None, sched)
    out_euler = run_sampler_loop("Euler", curved_fn, x_init.clone(), sigs_12, rng_dummy, [1])
    out_2m = run_sampler_loop("DPM++ 2M", curved_fn, x_init.clone(), sigs_12, rng_dummy, [1])
    out_unipc = run_sampler_loop("UniPC", curved_fn, x_init.clone(), sigs_12, rng_dummy, [1])

    err_euler = float((out_euler - ref).abs().max().item())
    err_2m = float((out_2m - ref).abs().max().item())
    err_unipc = float((out_unipc - ref).abs().max().item())
    assert err_unipc < err_2m < err_euler, f"Expected UniPC ({err_unipc}) < 2M ({err_2m}) < Euler ({err_euler})"


def test_low_step_cache_adaptation_and_infotext_aliases() -> None:
    # Low-step (12 & 14 steps) Late-CFG & DeepCache invariants
    for n in (8, 10, 12, 14, 16, 25):
        kinds_fp = _build_trajectory_step_kinds(n, True, 0.44, False, 3, 0.36, 0.72, False)
        assert len(kinds_fp) == n
        assert kinds_fp[-1] == "full"
        if 12 <= n <= 16:
            # First half (>=50%) must stay full B=2 CFG at low step counts
            assert all(k == "full" for k in kinds_fp[: int(round(n * 0.54))])
            assert kinds_fp[-2] == "full"

        kinds_tb = _build_trajectory_step_kinds(n, True, 0.44, True, 3, 0.36, 0.72, True)
        assert len(kinds_tb) == n
        assert kinds_tb[-1] == "full"
        if n <= 16:
            # Never 2 consecutive `shallow_deep` skips when n <= 16 (`dc_int` clamped to 2 -> 1:1)
            for idx in range(len(kinds_tb) - 1):
                assert not (kinds_tb[idx] == "shallow_deep" and kinds_tb[idx + 1] == "shallow_deep")

    # Infotext formatting & alias parsing
    txt = format_infotext(
        prompt="1girl, solo",
        negative_prompt="lowres",
        steps=14,
        sampler_name="UniPC",
        scheduler_label="GITS",
        cfg_scale=7.0,
        seed=12345,
        width=1024,
        height=1536,
        model_name="illustriousXL10_v10",
        model_hash="735cf3fefc",
        denoising_strength=0.8,
        enable_hr=True,
        hr_scale=1.5,
        hr_upscaler="Latent",
        hr_second_pass_steps=12,
    )
    parsed = parse_generation_parameters(txt)
    assert parsed["Steps"] == 14
    assert parsed["Hires steps"] == 12
    assert parsed["Sampler"] == "UniPC"
    assert parsed["Schedule type"] == "GITS"

    p_alias = parse_generation_parameters("1girl\nSteps: 14, Sampler: uni_pc_bh2, Schedule type: AYS, CFG scale: 7")
    assert p_alias["Sampler"] == "UniPC"
    assert p_alias["Schedule type"] == "Align Your Steps"


def test_v_pred_ztsnr_and_cfg_rescale() -> None:
    # 1. Checkpoint prediction-type auto-detection
    assert detect_checkpoint_prediction_type(["model.diffusion_model.out.2.weight"], None, "illustriousXL10_v10") == "eps"
    assert detect_checkpoint_prediction_type(["v_pred", "ztsnr"], None, "illustriousXL20_v20") == "v_pred_ztsnr"
    assert detect_checkpoint_prediction_type(["v_pred"], None, "custom_sdxl_v") == "v_pred"
    assert (
        detect_checkpoint_prediction_type([], {"modelspec.prediction_type": "v_prediction"}, "IllustriousXL_v20")
        == "v_pred_ztsnr"
    )
    assert detect_checkpoint_prediction_type([], None, "noobaiXL_vpred10") == "v_pred_ztsnr"

    # 2. ZTSNR DiscreteEpsSchedule & `v_pred` scalings (`c_skip, c_out, c_in`)
    z_sched = DiscreteEpsSchedule(device="cpu", prediction_type="v_pred", ztsnr=True)
    assert z_sched.prediction_type == "v_pred" and z_sched.ztsnr is True
    assert abs(z_sched.sigma_min - 0.0291675) < 1e-4
    assert 4500.0 < z_sched.sigma_max < 4530.0

    s_val = torch.tensor([2.0], dtype=torch.float32)
    c_skip, c_out, c_in = z_sched.get_full_scalings(s_val)
    assert abs(float(c_skip.item()) - 0.2) < 1e-6  # 1 / (2^2 + 1) = 0.2
    assert abs(float(c_out.item()) - (-2.0 / (5.0**0.5))) < 1e-6
    assert abs(float(c_in.item()) - (1.0 / (5.0**0.5))) < 1e-6

    # All schedulers under ZTSNR must start at ~4518.8 on full range, stay strictly monotonic,
    # and NOT waste half of Karras steps above sigma=50!
    for name in ("Karras", "Normal", "SGM Uniform", "Align Your Steps", "GITS", "Beta"):
        z_sigs, _ = build_sigmas(20, name, "Karras", z_sched)
        assert float(z_sigs[0].item()) > 4500.0, f"{name} z_sigs[0]={z_sigs[0]}"
        assert float(z_sigs[2].item()) < 60.0, f"{name} wasted steps in pure noise: {z_sigs[:6]}"
        assert torch.all((z_sigs[:-1] - z_sigs[1:]) > 0)

        hr_z, _, _ = build_partial_sigmas(12, 0.7, True, name, "Karras", z_sched)
        assert 2.5 < float(hr_z[0].item()) < 8.0, f"{name} ZTSNR Hires start out of range: {hr_z[0]}"

    # 3. `fused_cfg_denoised` v-pred `c_skip` & ComfyUI-identical `CFG Rescale` parity (CPU & CUDA Triton)
    torch.manual_seed(7)
    x = torch.randn(2, 4, 16, 16)
    v_out = torch.randn(4, 4, 16, 16)
    cond_v, uncond_v = v_out.chunk(2, dim=0)
    cfg_t = torch.tensor([6.5], dtype=torch.float32)
    resc_t = torch.tensor([0.7], dtype=torch.float32)

    v_cfg = uncond_v + 6.5 * (cond_v - uncond_v)
    x_pos = x * c_skip + cond_v * c_out
    x_cfg = x * c_skip + v_cfg * c_out
    ro_pos = x_pos.std(dim=(1, 2, 3), keepdim=True)
    ro_cfg = x_cfg.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    expected = 0.7 * (x_cfg * (ro_pos / ro_cfg)) + 0.3 * x_cfg

    delta_cpu = torch.zeros_like(x)
    got_cpu = fused_cfg_denoised(
        v_out, x, c_out, cfg_t, delta_buf=delta_cpu, mode=1, c_skip=c_skip, cfg_rescale_tensor=resc_t
    )
    assert float((got_cpu - expected).abs().max().item()) < 1e-5
    # Verify B=1 Late-CFG (`mode=2`) with `c_skip` + `CFG Rescale` gives the exact same result!
    got_cpu_b1 = fused_cfg_denoised(
        cond_v, x, c_out, cfg_t, delta_buf=delta_cpu, mode=2, c_skip=c_skip, cfg_rescale_tensor=resc_t
    )
    assert float((got_cpu_b1 - expected).abs().max().item()) < 1e-5

    # 4. Infotext `CFG rescale` formatting & parsing
    info_str = format_infotext(
        prompt="1girl",
        negative_prompt="bad",
        steps=20,
        sampler_name="DPM++ 2M",
        scheduler_label="Normal",
        cfg_scale=6.0,
        cfg_rescale=0.65,
        seed=99,
        width=1024,
        height=1536,
        model_name="illustriousXL20_vpred",
        model_hash="abcdef1234",
    )
    assert "CFG rescale: 0.65" in info_str
    parsed_info = parse_generation_parameters(info_str)
    assert abs(parsed_info["CFG rescale"] - 0.65) < 1e-6


if __name__ == "__main__":
    test_gits_and_all_schedulers_monotonic()
    test_partial_sigmas_classic_parity_and_nonuniform_sigma_match()
    test_unipc_bh2_accuracy_and_edge_cases()
    test_low_step_cache_adaptation_and_infotext_aliases()
    test_v_pred_ztsnr_and_cfg_rescale()
    print("All GITS, Sigma-Matched Hires, UniPC-bh2, v-pred/ZTSNR, and CFG Rescale tests PASSED!")
