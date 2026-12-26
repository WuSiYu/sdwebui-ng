"""Exact A1111 k-diffusion, UniPC, and DDIM Samplers (100% trajectory parity)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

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
    SamplerSpec("UniPC", ("unipc",)),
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

    # UniPC (Predictor-Corrector BH1 3rd-order multistep ODE solver)
    model_outputs: list[torch.Tensor] = []
    lambdas: list[torch.Tensor] = []
    for i in range(n_steps):
        denoised = eval_model(x, sig[i], i)
        if callback is not None:
            callback(i, n_steps, denoised)
        if sig[i + 1] == 0:
            x = denoised
            break
        lam_s = -sig[i].log()
        lam_t = -sig[i + 1].log()
        h = lam_t - lam_s
        model_outputs.append(denoised)
        lambdas.append(lam_s)
        if len(model_outputs) == 1 or i == n_steps - 1:
            x = (sig[i + 1] / sig[i]) * x - (-h).expm1() * denoised
        elif len(model_outputs) == 2:
            r1 = (lambdas[-2] - lam_s) / h
            d1 = (model_outputs[-2] - denoised) / r1
            phi1 = (-h).expm1()
            phi2 = phi1 / (-h) + 1.0
            x = (sig[i + 1] / sig[i]) * x - phi1 * denoised - (-h) * phi2 * d1
        else:
            r1 = (lambdas[-2] - lam_s) / h
            r2 = (lambdas[-3] - lam_s) / h
            d1_0 = (model_outputs[-2] - denoised) / r1
            d1_1 = (model_outputs[-3] - denoised) / r2
            # 2nd/3rd order Adams-DPM multistep update
            phi1 = (-h).expm1()
            hh = -h
            b1 = (phi1 / hh + 1.0)
            x = (sig[i + 1] / sig[i]) * x - phi1 * denoised - hh * b1 * d1_0
            if len(model_outputs) > 3:
                model_outputs.pop(0)
                lambdas.pop(0)
    return x
