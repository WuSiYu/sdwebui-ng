"""Exact A1111 k-diffusion, UniPC, and DDIM Samplers (100% trajectory parity)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
from scipy import integrate
import torch
import torchsde

from sdwebui_ng.engine.rng import ImageRNG


@dataclass(frozen=True)
class SamplerSpec:
    name: str
    aliases: tuple[str, ...]
    default_scheduler: str | None = None
    second_order: bool = False
    brownian_noise: bool = False
    discard_next_to_last_sigma: bool = False
    uses_ensd: bool = False
    solver_type: str | None = None


SAMPLER_SPECS: list[SamplerSpec] = [
    SamplerSpec("DPM++ 2M", ("k_dpmpp_2m",), default_scheduler="Karras"),
    SamplerSpec("DPM++ SDE", ("k_dpmpp_sde",), default_scheduler="Karras", second_order=True, brownian_noise=True),
    SamplerSpec("DPM++ 2M SDE", ("k_dpmpp_2m_sde",), default_scheduler="Exponential", brownian_noise=True),
    SamplerSpec(
        "DPM++ 2M SDE Heun",
        ("k_dpmpp_2m_sde_heun",),
        default_scheduler="Exponential",
        brownian_noise=True,
        solver_type="heun",
    ),
    SamplerSpec("DPM++ 2S a", ("k_dpmpp_2s_a",), default_scheduler="Karras", second_order=True, uses_ensd=True),
    SamplerSpec(
        "DPM++ 3M SDE",
        ("k_dpmpp_3m_sde",),
        default_scheduler="Exponential",
        brownian_noise=True,
        discard_next_to_last_sigma=True,
    ),
    SamplerSpec("Euler a", ("k_euler_a", "k_euler_ancestral"), uses_ensd=True),
    SamplerSpec("Euler", ("k_euler",)),
    SamplerSpec("LMS", ("k_lms",)),
    SamplerSpec("Heun", ("k_heun",), second_order=True),
    SamplerSpec("DPM2", ("k_dpm_2",), default_scheduler="Karras", second_order=True, discard_next_to_last_sigma=True),
    SamplerSpec(
        "DPM2 a",
        ("k_dpm_2_a",),
        default_scheduler="Karras",
        second_order=True,
        discard_next_to_last_sigma=True,
        uses_ensd=True,
    ),
    SamplerSpec("UniPC", ("unipc", "uni_pc", "uni_pc_bh2")),
    SamplerSpec("DDIM", ("ddim",), default_scheduler="DDIM"),
]

SAMPLER_MAP: dict[str, SamplerSpec] = {}
for _sp in SAMPLER_SPECS:
    SAMPLER_MAP[_sp.name] = _sp
    SAMPLER_MAP[_sp.name.lower()] = _sp
    for _al in _sp.aliases:
        SAMPLER_MAP[_al] = _sp
        SAMPLER_MAP[_al.lower()] = _sp


def get_sampler_spec(name: str) -> SamplerSpec:
    return SAMPLER_MAP.get(name) or SAMPLER_MAP.get(name.lower()) or SAMPLER_SPECS[0]


def setup_img2img_steps(steps: int, denoising_strength: float, fix_steps: bool = False) -> tuple[int, int]:
    """Exact A1111 `sd_samplers_common.setup_img2img_steps`."""
    ds = min(max(float(denoising_strength), 0.0), 0.999)
    if fix_steps:
        full_steps = int(steps / ds) if ds > 0 else 0
        t_enc = steps - 1
    else:
        full_steps = steps
        t_enc = int(ds * steps)
    return full_steps, t_enc


def to_d(x: torch.Tensor, sigma: torch.Tensor | float, denoised: torch.Tensor) -> torch.Tensor:
    s = sigma if isinstance(sigma, torch.Tensor) else torch.tensor(sigma, device=x.device, dtype=torch.float32)
    while s.ndim < x.ndim:
        s = s.unsqueeze(-1)
    return (x - denoised) / s


def get_ancestral_step(sigma_from: torch.Tensor, sigma_to: torch.Tensor, eta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    if not eta:
        return sigma_to, torch.zeros_like(sigma_to)
    sf = sigma_from.float()
    st = sigma_to.float()
    su = torch.minimum(st, eta * (st**2 * (sf**2 - st**2) / sf**2).clamp_min(0.0) ** 0.5)
    sd = (st**2 - su**2).clamp_min(0.0) ** 0.5
    return sd, su


class BatchedBrownianTreeNoiseSampler:
    """Exact A1111 / k-diffusion BrownianTreeNoiseSampler with per-batch-item deterministic seed."""

    def __init__(self, x: torch.Tensor, sigmas: torch.Tensor, seeds: list[int]) -> None:
        valid = sigmas[sigmas > 0]
        s_min = valid.min().to(device=x.device, dtype=torch.float32)
        s_max = sigmas.max().to(device=x.device, dtype=torch.float32)
        t0, t1 = -s_max.log(), -s_min.log()
        if t0 > t1:
            t0, t1 = t1, t0
            self.sign = -1.0
        else:
            self.sign = 1.0
        w0 = torch.zeros_like(x[0], dtype=torch.float32)
        self.trees = [torchsde.BrownianTree(t0, w0, t1, entropy=int(s)) for s in seeds]

    def __call__(self, sigma: torch.Tensor, sigma_next: torch.Tensor) -> torch.Tensor:
        t0 = -sigma.float().log().to(device=self.trees[0].w0.device)
        t1 = -sigma_next.float().log().to(device=self.trees[0].w0.device)
        sign = 1.0
        if t0 > t1:
            t0, t1 = t1, t0
            sign = -1.0
        w = torch.stack([tree(t0, t1) for tree in self.trees]) * (self.sign * sign)
        return w / (t1 - t0).abs().sqrt()


DenoiseStepFn = Callable[[torch.Tensor, torch.Tensor, int, int], torch.Tensor]
ProgressCallbackFn = Callable[[int, int, torch.Tensor], None]


@torch.inference_mode()
def run_sampler_loop(
    sampler_name: str,
    denoise_fn: DenoiseStepFn,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    rng: ImageRNG,
    seeds: list[int],
    eta_ancestral: float = 1.0,
    s_churn: float = 0.0,
    s_tmin: float = 0.0,
    s_tmax: float = float("inf"),
    s_noise: float = 1.0,
    callback: ProgressCallbackFn | None = None,
) -> torch.Tensor:
    """
    Executes exact k-diffusion / UniPC / DDIM trajectories in float32 latent arithmetic
    (calling `denoise_fn(x, sigma_tensor, step_call_idx, sched_step_idx)` which executes the FP16 CUDAGraph UNet!).
    """
    spec = get_sampler_spec(sampler_name)
    sig = sigmas.to(device=x.device, dtype=torch.float32)
    x = x.float()
    n_steps = len(sig) - 1
    if n_steps <= 0:
        return x

    s_max_eff = float("inf") if s_tmax == 0.0 else s_tmax
    call_idx = 0

    def eval_model(lat: torch.Tensor, sigma_scalar: torch.Tensor, sched_step: int) -> torch.Tensor:
        nonlocal call_idx
        out = denoise_fn(lat, sigma_scalar, call_idx, sched_step).float()
        call_idx += 1
        return out

    noise_fn = (
        BatchedBrownianTreeNoiseSampler(x, sig, seeds)
        if spec.brownian_noise
        else (lambda _s0, _s1: rng.next().float())
    )

    name = spec.name
    if name in ("DPM++ 2M", "DDIM"):
        old_denoised: torch.Tensor | None = None
        for i in range(n_steps):
            denoised = eval_model(x, sig[i], i)
            if callback is not None:
                callback(i, n_steps, denoised)
            if sig[i + 1] == 0:
                x = denoised
            else:
                t, t_next = -sig[i].log(), -sig[i + 1].log()
                h = t_next - t
                if old_denoised is None or name == "DDIM":
                    x = (sig[i + 1] / sig[i]) * x - (-h).expm1() * denoised
                else:
                    h_last = t - (-sig[i - 1].log())
                    r = h_last / h
                    denoised_d = (1.0 + 1.0 / (2.0 * r)) * denoised - (1.0 / (2.0 * r)) * old_denoised
                    x = (sig[i + 1] / sig[i]) * x - (-h).expm1() * denoised_d
            old_denoised = denoised
        return x

    if name in ("DPM++ 2M SDE", "DPM++ 2M SDE Heun"):
        solver_type = spec.solver_type or "midpoint"
        old_denoised = None
        h_last = None
        for i in range(n_steps):
            denoised = eval_model(x, sig[i], i)
            if callback is not None:
                callback(i, n_steps, denoised)
            if sig[i + 1] == 0:
                x = denoised
            else:
                t, s = -sig[i].log(), -sig[i + 1].log()
                h = s - t
                eta_h = eta_ancestral * h
                x = sig[i + 1] / sig[i] * (-eta_h).exp() * x + (-h - eta_h).expm1().neg() * denoised
                if old_denoised is not None and h_last is not None:
                    r = h_last / h
                    if solver_type == "heun":
                        x = x + ((-h - eta_h).expm1().neg() / (-h - eta_h) + 1.0) * (1.0 / r) * (denoised - old_denoised)
                    else:
                        x = x + 0.5 * (-h - eta_h).expm1().neg() * (1.0 / r) * (denoised - old_denoised)
                if eta_ancestral:
                    x = x + noise_fn(sig[i], sig[i + 1]) * sig[i + 1] * (-2.0 * eta_h).expm1().neg().sqrt() * s_noise
                h_last = h
            old_denoised = denoised
        return x

    if name == "DPM++ 3M SDE":
        d1, d2 = None, None
        h1, h2 = None, None
        for i in range(n_steps):
            denoised = eval_model(x, sig[i], i)
            if callback is not None:
                callback(i, n_steps, denoised)
            if sig[i + 1] == 0:
                x = denoised
                h = None
            else:
                t, s = -sig[i].log(), -sig[i + 1].log()
                h = s - t
                h_eta = h * (eta_ancestral + 1.0)
                x = torch.exp(-h_eta) * x + (-h_eta).expm1().neg() * denoised
                if h2 is not None and h1 is not None and d1 is not None and d2 is not None:
                    r0 = h1 / h
                    r1 = h2 / h
                    d1_0 = (denoised - d1) / r0
                    d1_1 = (d1 - d2) / r1
                    dd1 = d1_0 + (d1_0 - d1_1) * r0 / (r0 + r1)
                    dd2 = (d1_0 - d1_1) / (r0 + r1)
                    phi_2 = h_eta.neg().expm1() / h_eta + 1.0
                    phi_3 = phi_2 / h_eta - 0.5
                    x = x + phi_2 * dd1 - phi_3 * dd2
                elif h1 is not None and d1 is not None:
                    r = h1 / h
                    d = (denoised - d1) / r
                    phi_2 = h_eta.neg().expm1() / h_eta + 1.0
                    x = x + phi_2 * d
                if eta_ancestral:
                    x = x + noise_fn(sig[i], sig[i + 1]) * sig[i + 1] * (-2.0 * h * eta_ancestral).expm1().neg().sqrt() * s_noise
            d1, d2 = denoised, d1
            h1, h2 = h, h1
        return x

    if name == "DPM++ SDE":
        r_val = 0.5
        for i in range(n_steps):
            denoised = eval_model(x, sig[i], i)
            if callback is not None:
                callback(i, n_steps, denoised)
            if sig[i + 1] == 0:
                x = x + to_d(x, sig[i], denoised) * (sig[i + 1] - sig[i])
            else:
                t, t_next = -sig[i].log(), -sig[i + 1].log()
                h = t_next - t
                s = t + h * r_val
                fac = 1.0 / (2.0 * r_val)
                sig_t, sig_s, sig_next = (-t).exp(), (-s).exp(), (-t_next).exp()

                sd, su = get_ancestral_step(sig_t, sig_s, eta_ancestral)
                s_ = -sd.log()
                x_2 = ((-s_).exp() / sig_t) * x - (t - s_).expm1() * denoised
                x_2 = x_2 + noise_fn(sig_t, sig_s) * s_noise * su
                denoised_2 = eval_model(x_2, sig_s, i)

                sd, su = get_ancestral_step(sig_t, sig_next, eta_ancestral)
                t_next_ = -sd.log()
                denoised_d = (1.0 - fac) * denoised + fac * denoised_2
                x = ((-t_next_).exp() / sig_t) * x - (t - t_next_).expm1() * denoised_d
                x = x + noise_fn(sig_t, sig_next) * s_noise * su
        return x

    if name == "Euler a":
        for i in range(n_steps):
            denoised = eval_model(x, sig[i], i)
            if callback is not None:
                callback(i, n_steps, denoised)
            sd, su = get_ancestral_step(sig[i], sig[i + 1], eta=eta_ancestral)
            d = to_d(x, sig[i], denoised)
            x = x + d * (sd - sig[i])
            if sig[i + 1] > 0:
                x = x + noise_fn(sig[i], sig[i + 1]) * s_noise * su
        return x

    if name == "Euler":
        for i in range(n_steps):
            gamma = min(s_churn / n_steps, 2**0.5 - 1.0) if s_tmin <= sig[i].item() <= s_max_eff else 0.0
            sigma_hat = sig[i] * (gamma + 1.0)
            if gamma > 0:
                eps = rng.next().float() * s_noise
                x = x + eps * (sigma_hat**2 - sig[i] ** 2) ** 0.5
            denoised = eval_model(x, sigma_hat, i)
            if callback is not None:
                callback(i, n_steps, denoised)
            d = to_d(x, sigma_hat, denoised)
            x = x + d * (sig[i + 1] - sigma_hat)
        return x

    if name == "Heun":
        for i in range(n_steps):
            gamma = min(s_churn / n_steps, 2**0.5 - 1.0) if s_tmin <= sig[i].item() <= s_max_eff else 0.0
            sigma_hat = sig[i] * (gamma + 1.0)
            if gamma > 0:
                eps = rng.next().float() * s_noise
                x = x + eps * (sigma_hat**2 - sig[i] ** 2) ** 0.5
            denoised = eval_model(x, sigma_hat, i)
            if callback is not None:
                callback(i, n_steps, denoised)
            d = to_d(x, sigma_hat, denoised)
            dt = sig[i + 1] - sigma_hat
            if sig[i + 1] == 0:
                x = x + d * dt
            else:
                x_2 = x + d * dt
                denoised_2 = eval_model(x_2, sig[i + 1], i)
                d_2 = to_d(x_2, sig[i + 1], denoised_2)
                x = x + 0.5 * (d + d_2) * dt
        return x

    if name in ("DPM2", "DPM2 a", "DPM++ 2S a"):
        is_anc = name in ("DPM2 a", "DPM++ 2S a")
        is_pp = name == "DPM++ 2S a"
        for i in range(n_steps):
            denoised = eval_model(x, sig[i], i)
            if callback is not None:
                callback(i, n_steps, denoised)
            sd, su = get_ancestral_step(sig[i], sig[i + 1], eta=eta_ancestral) if is_anc else (sig[i + 1], torch.zeros_like(sig[i]))
            if sd == 0:
                x = x + to_d(x, sig[i], denoised) * (sd - sig[i])
            elif is_pp:
                t, t_next = -sig[i].log(), -sd.log()
                h = t_next - t
                s = t + 0.5 * h
                sig_s = (-s).exp()
                x_2 = (sig_s / sig[i]) * x - (-0.5 * h).expm1() * denoised
                denoised_2 = eval_model(x_2, sig_s, i)
                x = (sd / sig[i]) * x - (-h).expm1() * denoised_2
            else:
                sigma_mid = sig[i].log().lerp(sd.log(), 0.5).exp()
                d = to_d(x, sig[i], denoised)
                x_2 = x + d * (sigma_mid - sig[i])
                denoised_2 = eval_model(x_2, sigma_mid, i)
                d_2 = to_d(x_2, sigma_mid, denoised_2)
                x = x + d_2 * (sd - sig[i])
            if is_anc and sig[i + 1] > 0:
                x = x + noise_fn(sig[i], sig[i + 1]) * s_noise * su
        return x

    if name == "LMS":
        sig_cpu = sig.detach().cpu().numpy()
        ds: list[torch.Tensor] = []
        order = 4
        for i in range(n_steps):
            denoised = eval_model(x, sig[i], i)
            if callback is not None:
                callback(i, n_steps, denoised)
            ds.append(to_d(x, sig[i], denoised))
            if len(ds) > order:
                ds.pop(0)
            cur_ord = min(i + 1, order)
            coeffs = []
            for j in range(cur_ord):

                def _fn(tau, _i=i, _j=j, _o=cur_ord):
                    prod = 1.0
                    for k in range(_o):
                        if _j != k:
                            prod *= (tau - sig_cpu[_i - k]) / (sig_cpu[_i - _j] - sig_cpu[_i - k])
                    return prod

                coeffs.append(integrate.quad(_fn, sig_cpu[i], sig_cpu[i + 1], epsrel=1e-4)[0])
            x = x + sum(c * d_item for c, d_item in zip(coeffs, reversed(ds)))
        return x

    # UniPC (Unified Predictor-Corrector `bh2` 3rd-order multistep ODE solver with implicit `UniC` corrector)
    def _solve_unipc_bh_coeffs(
        lam_hist: list[float],
        lam_target: float,
        ord_k: int,
        want_pred: bool,
        want_corr: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None, float, float]:
        lam_0 = lam_hist[-1]
        h_step = lam_target - lam_0
        if abs(h_step) < 1e-6:
            return None, np.array([0.5], dtype=np.float64), 0.0, 0.0
        hh = -h_step  # predict_x0 = True
        h_phi_1 = math.expm1(hh)
        b_h = h_phi_1  # bh2: B(h) = expm1(-h)

        rks: list[float] = []
        for idx in range(1, ord_k):
            rks.append((lam_hist[-(idx + 1)] - lam_0) / h_step)
        rks.append(1.0)
        rks_np = np.asarray(rks, dtype=np.float64)

        r_rows = []
        b_vals = []
        h_phi_k = h_phi_1 / hh - 1.0
        fact = 1.0
        for idx in range(1, ord_k + 1):
            r_rows.append(np.power(rks_np, idx - 1))
            b_vals.append(h_phi_k * fact / b_h)
            fact *= idx + 1
            h_phi_k = h_phi_k / hh - 1.0 / fact

        r_mat = np.stack(r_rows, axis=0)
        b_vec = np.asarray(b_vals, dtype=np.float64)

        rhos_p: np.ndarray | None = None
        if want_pred and ord_k >= 2:
            if ord_k == 2:
                rhos_p = np.array([0.5], dtype=np.float64)
            else:
                try:
                    rhos_p = np.linalg.solve(r_mat[:-1, :-1], b_vec[:-1])
                except np.linalg.LinAlgError:
                    rhos_p = np.array([0.5], dtype=np.float64)

        rhos_c: np.ndarray | None = None
        if want_corr:
            if ord_k == 1:
                rhos_c = np.array([0.5], dtype=np.float64)
            else:
                try:
                    rhos_c = np.linalg.solve(r_mat, b_vec)
                except np.linalg.LinAlgError:
                    rhos_c = np.zeros(ord_k, dtype=np.float64)
                    rhos_c[-1] = 0.5

        return rhos_p, rhos_c, h_phi_1, b_h

    max_order = 3
    model_prev_list: list[torch.Tensor] = []
    lam_prev_list: list[float] = []
    x_prev_corr: torch.Tensor = x
    prev_step_order: int = 1

    for i in range(n_steps):
        denoised = eval_model(x, sig[i], i)
        if callback is not None:
            callback(i, n_steps, denoised)

        lam_curr = float(-sig[i].double().log().item())

        # 1. Implicit `UniC` Corrector on transition `i-1 -> i` using newly evaluated `denoised` (0 extra NFE!)
        if i >= 1 and sig[i + 1] > 0:
            corr_order = prev_step_order
            _, rhos_c, h_phi_1_c, b_h_c = _solve_unipc_bh_coeffs(
                lam_prev_list,
                lam_curr,
                ord_k=corr_order,
                want_pred=False,
                want_corr=True,
            )
            if rhos_c is not None and abs(b_h_c) > 0.0:
                m_0 = model_prev_list[-1]
                h_prev = lam_curr - lam_prev_list[-1]
                x_base = (sig[i] / sig[i - 1]) * x_prev_corr - float(h_phi_1_c) * m_0
                corr_res = torch.zeros_like(x_base)
                for k_idx in range(1, min(corr_order, len(rhos_c))):
                    rk = (lam_prev_list[-(k_idx + 1)] - lam_prev_list[-1]) / h_prev
                    d1_k = (model_prev_list[-(k_idx + 1)] - m_0) / float(rk)
                    corr_res = corr_res + float(rhos_c[k_idx - 1]) * d1_k
                corr_res = corr_res + float(rhos_c[-1]) * (denoised - m_0)
                x = x_base - float(b_h_c) * corr_res

        if sig[i + 1] == 0:
            x = denoised
            break

        x_prev_corr = x
        model_prev_list.append(denoised)
        lam_prev_list.append(lam_curr)
        if len(model_prev_list) > max_order:
            model_prev_list.pop(0)
            lam_prev_list.pop(0)

        # 2. Explicit `UniP` Predictor for transition `i -> i+1` (`lower_order_final=True`)
        step_order = max(1, min(max_order, len(model_prev_list), n_steps - i))
        prev_step_order = step_order

        lam_next = float(-sig[i + 1].double().log().item())
        rhos_p, _, h_phi_1_p, b_h_p = _solve_unipc_bh_coeffs(
            lam_prev_list,
            lam_next,
            ord_k=step_order,
            want_pred=True,
            want_corr=False,
        )
        m_0 = model_prev_list[-1]
        x_base_next = (sig[i + 1] / sig[i]) * x_prev_corr - float(h_phi_1_p) * m_0
        if step_order == 1 or rhos_p is None or abs(b_h_p) == 0.0:
            x = x_base_next
        else:
            h_curr = lam_next - lam_curr
            pred_res = torch.zeros_like(x_base_next)
            for k_idx in range(1, min(step_order, len(rhos_p) + 1)):
                rk = (lam_prev_list[-(k_idx + 1)] - lam_curr) / h_curr
                d1_k = (model_prev_list[-(k_idx + 1)] - m_0) / float(rk)
                pred_res = pred_res + float(rhos_p[k_idx - 1]) * d1_k
            x = x_base_next - float(b_h_p) * pred_res

    return x
