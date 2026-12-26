"""Exact A1111 / CompVis / k-diffusion Discrete Schedule (`alphas_cumprod`) & All Sigma Schedulers."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats
import torch


class DiscreteEpsSchedule:
    """
    Exact match to `sgm.modules.diffusionmodules.discretizer.LegacyDDPMDiscretization`
    + `k_diffusion.external.CompVisDenoiser`.
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        linear_start: float = 0.00085,
        linear_end: float = 0.0120,
        quantize: bool = False,
        device: str | torch.device = "cuda",
    ) -> None:
        self.num_timesteps = num_timesteps
        self.quantize = quantize
        betas = (
            torch.linspace(linear_start**0.5, linear_end**0.5, num_timesteps, dtype=torch.float64) ** 2
        ).numpy()
        alphas = 1.0 - betas
        alphas_cumprod_np = np.cumprod(alphas, axis=0)
        self.alphas_cumprod = torch.tensor(alphas_cumprod_np, dtype=torch.float32, device=device)
        self.sigmas = ((1.0 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5
        self.log_sigmas = self.sigmas.log()

    @property
    def sigma_min(self) -> float:
        return float(self.sigmas[0].item())

    @property
    def sigma_max(self) -> float:
        return float(self.sigmas[-1].item())

    def sigma_to_t(self, sigma: torch.Tensor, quantize: bool | None = None) -> torch.Tensor:
        q = self.quantize if quantize is None else quantize
        sigma_d = sigma.to(device=self.log_sigmas.device, dtype=torch.float32)
        log_sigma = sigma_d.log()
        dists = log_sigma - self.log_sigmas[:, None]
        if q:
            return dists.abs().argmin(dim=0).view(sigma.shape)
        low_idx = dists.ge(0).cumsum(dim=0).argmax(dim=0).clamp(max=self.log_sigmas.shape[0] - 2)
        high_idx = low_idx + 1
        low = self.log_sigmas[low_idx]
        high = self.log_sigmas[high_idx]
        w = ((low - log_sigma) / (low - high)).clamp(0.0, 1.0)
        t = (1.0 - w) * low_idx + w * high_idx
        return t.view(sigma.shape)

    def t_to_sigma(self, t: torch.Tensor) -> torch.Tensor:
        t_f = t.to(device=self.log_sigmas.device, dtype=torch.float32)
        low_idx = t_f.floor().long().clamp(0, self.num_timesteps - 1)
        high_idx = t_f.ceil().long().clamp(0, self.num_timesteps - 1)
        w = t_f.frac()
        log_sigma = (1.0 - w) * self.log_sigmas[low_idx] + w * self.log_sigmas[high_idx]
        return log_sigma.exp()

    def get_scalings(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (c_out, c_in) in float32 matching `DiscreteEpsDDPMDenoiser`."""
        s = sigma.float()
        c_out = -s
        c_in = 1.0 / (s**2 + 1.0) ** 0.5
        return c_out, c_in

    def get_uniform_sigmas(self, n: int) -> torch.Tensor:
        t_max = len(self.sigmas) - 1
        t = torch.linspace(t_max, 0, n, device=self.sigmas.device, dtype=torch.float32)
        s = self.t_to_sigma(t)
        return torch.cat([s, s.new_zeros([1])]).cpu()


SCHEDULER_NAMES = [
    "Automatic",
    "Uniform",
    "Karras",
    "Exponential",
    "Polyexponential",
    "SGM Uniform",
    "KL Optimal",
    "Align Your Steps",
    "Simple",
    "Normal",
    "DDIM",
    "Beta",
]


def append_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, x.new_zeros([1])])


def get_sigmas_karras(n: int, sigma_min: float, sigma_max: float, rho: float = 7.0) -> torch.Tensor:
    ramp = torch.linspace(0, 1, n, dtype=torch.float32)
    min_inv_rho = sigma_min ** (1.0 / rho)
    max_inv_rho = sigma_max ** (1.0 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return append_zero(sigmas)


def get_sigmas_exponential(n: int, sigma_min: float, sigma_max: float) -> torch.Tensor:
    sigmas = torch.linspace(math.log(sigma_max), math.log(sigma_min), n, dtype=torch.float32).exp()
    return append_zero(sigmas)


def get_sigmas_polyexponential(n: int, sigma_min: float, sigma_max: float, rho: float = 1.0) -> torch.Tensor:
    ramp = torch.linspace(1, 0, n, dtype=torch.float32) ** rho
    sigmas = torch.exp(ramp * (math.log(sigma_max) - math.log(sigma_min)) + math.log(sigma_min))
    return append_zero(sigmas)


def build_sigmas(
    steps: int,
    scheduler_name: str,
    default_scheduler_for_sampler: str | None,
    schedule: DiscreteEpsSchedule,
    discard_next_to_last_sigma: bool = False,
    beta_alpha: float = 0.6,
    beta_beta: float = 0.6,
) -> tuple[torch.Tensor, str]:
    """
    Exact A1111 `KDiffusionSampler.get_sigmas` returning `(sigmas_cpu_fp32, resolved_scheduler_label)`.
    """
    n = steps + (1 if discard_next_to_last_sigma else 0)
    resolved = scheduler_name or "Automatic"
    if resolved.lower() == "automatic":
        resolved = default_scheduler_for_sampler or "Uniform"

    key = resolved.lower().strip()
    s_min, s_max = schedule.sigma_min, schedule.sigma_max

    if key == "karras":
        sigmas = get_sigmas_karras(n, s_min, s_max, rho=7.0)
        label = "Karras"
    elif key == "exponential":
        sigmas = get_sigmas_exponential(n, s_min, s_max)
        label = "Exponential"
    elif key == "polyexponential":
        sigmas = get_sigmas_polyexponential(n, s_min, s_max, rho=1.0)
        label = "Polyexponential"
    elif key in ("sgm_uniform", "sgm uniform", "sgmuniform"):
        start = schedule.sigma_to_t(torch.tensor(s_max)).item()
        end = schedule.sigma_to_t(torch.tensor(s_min)).item()
        ts = torch.linspace(start, end, n + 1)[:-1]
        sigs = [schedule.t_to_sigma(t).item() for t in ts] + [0.0]
        sigmas = torch.tensor(sigs, dtype=torch.float32)
        label = "SGM Uniform"
    elif key in ("kl_optimal", "kl optimal"):
        a_min = math.atan(s_min)
        a_max = math.atan(s_max)
        idx = torch.arange(n + 1, dtype=torch.float32)
        sigmas = torch.tan(idx / n * a_min + (1.0 - idx / n) * a_max)
        label = "KL Optimal"
    elif key in ("align_your_steps", "align your steps", "ays"):
        base = [14.615, 6.315, 3.771, 2.181, 1.342, 0.862, 0.555, 0.380, 0.234, 0.113, 0.029]
        if n != len(base):
            xs = np.linspace(0, 1, len(base))
            ys = np.log(base[::-1])
            interp = np.exp(np.interp(np.linspace(0, 1, n), xs, ys))[::-1].copy()
            sigs = list(interp) + [0.0]
        else:
            sigs = base + [0.0]
        sigmas = torch.tensor(sigs, dtype=torch.float32)
        label = "Align Your Steps"
    elif key == "simple":
        ss = len(schedule.sigmas) / n
        sigs = [float(schedule.sigmas[-(1 + int(x * ss))].item()) for x in range(n)] + [0.0]
        sigmas = torch.tensor(sigs, dtype=torch.float32)
        label = "Simple"
    elif key == "normal":
        start = schedule.sigma_to_t(torch.tensor(s_max)).item()
        end = schedule.sigma_to_t(torch.tensor(s_min)).item()
        ts = torch.linspace(start, end, n)
        sigs = [schedule.t_to_sigma(t).item() for t in ts] + [0.0]
        sigmas = torch.tensor(sigs, dtype=torch.float32)
        label = "Normal"
    elif key == "ddim":
        ss = max(len(schedule.sigmas) // n, 1)
        x = 1
        sigs = []
        while x < len(schedule.sigmas):
            sigs.append(float(schedule.sigmas[x].item()))
            x += ss
        sigmas = torch.tensor(sigs[::-1] + [0.0], dtype=torch.float32)
        label = "DDIM"
    elif key == "beta":
        curve = [stats.beta.ppf(x, beta_alpha, beta_beta) for x in np.linspace(1, 0, n)]
        start = schedule.sigma_to_t(torch.tensor(s_max)).item()
        end = schedule.sigma_to_t(torch.tensor(s_min)).item()
        sigs = [schedule.t_to_sigma(torch.tensor(end + x * (start - end))).item() for x in curve] + [0.0]
        sigmas = torch.tensor(sigs, dtype=torch.float32)
        label = "Beta"
    else:
        sigmas = schedule.get_uniform_sigmas(n)
        label = "Uniform"

    if discard_next_to_last_sigma:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])

    return sigmas.cpu(), label
