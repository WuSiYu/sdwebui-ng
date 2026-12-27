"""Exact A1111 / CompVis / k-diffusion Discrete Schedule (`alphas_cumprod`) & All Sigma Schedulers."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats
import torch


class DiscreteEpsSchedule:
    """
    Exact match to `sgm.modules.diffusionmodules.discretizer.LegacyDDPMDiscretization`
    + `CompVisDenoiser` (`prediction_type="eps"`) and `CompVisVDenoiser` (`prediction_type="v_pred"`, optional `ztsnr=True`).
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        linear_start: float = 0.00085,
        linear_end: float = 0.0120,
        quantize: bool = False,
        device: str | torch.device = "cuda",
        prediction_type: str = "eps",
        ztsnr: bool = False,
    ) -> None:
        self.num_timesteps = num_timesteps
        self.quantize = quantize
        self.prediction_type = "v_pred" if prediction_type in ("v_pred", "v_pred_ztsnr", "v") else "eps"
        self.ztsnr = bool(ztsnr or prediction_type == "v_pred_ztsnr")

        betas = (
            torch.linspace(linear_start**0.5, linear_end**0.5, num_timesteps, dtype=torch.float64) ** 2
        ).numpy()
        alphas = 1.0 - betas
        alphas_cumprod_np = np.cumprod(alphas, axis=0)
        base_ac = torch.tensor(alphas_cumprod_np, dtype=torch.float32, device=device)
        self.base_sigmas = ((1.0 - base_ac) / base_ac) ** 0.5
        self.base_log_sigmas = self.base_sigmas.log()

        if self.ztsnr:
            # Exact ComfyUI `rescale_zero_terminal_snr_sigmas` (`alphas_bar[-1] = 4.8973451890853435e-08`, sigma_max ~ 4518.8)
            ab_sqrt = base_ac.sqrt()
            a0 = ab_sqrt[0].clone()
            a_t = ab_sqrt[-1].clone()
            ab_sqrt = (ab_sqrt - a_t) * (a0 / (a0 - a_t))
            ab = ab_sqrt ** 2
            ab[-1] = 4.8973451890853435e-08
            self.alphas_cumprod = ab
            self.sigmas = ((1.0 - ab) / ab) ** 0.5
        else:
            self.alphas_cumprod = base_ac
            self.sigmas = self.base_sigmas

        self.log_sigmas = self.sigmas.log()

    @property
    def sigma_min(self) -> float:
        return float(self.sigmas[0].item())

    @property
    def sigma_max(self) -> float:
        return float(self.sigmas[-1].item())

    @property
    def base_sigma_min(self) -> float:
        return float(self.base_sigmas[0].item())

    @property
    def base_sigma_max(self) -> float:
        return float(self.base_sigmas[-1].item())

    @staticmethod
    def _interp_sigma_to_t(sigma: torch.Tensor, ref_log_sigmas: torch.Tensor, quantize: bool) -> torch.Tensor:
        sigma_d = sigma.to(device=ref_log_sigmas.device, dtype=torch.float32)
        log_sigma = sigma_d.log()
        dists = log_sigma - ref_log_sigmas[:, None]
        if quantize:
            return dists.abs().argmin(dim=0).view(sigma.shape)
        low_idx = dists.ge(0).cumsum(dim=0).argmax(dim=0).clamp(max=ref_log_sigmas.shape[0] - 2)
        high_idx = low_idx + 1
        low = ref_log_sigmas[low_idx]
        high = ref_log_sigmas[high_idx]
        w = ((low - log_sigma) / (low - high)).clamp(0.0, 1.0)
        t = (1.0 - w) * low_idx + w * high_idx
        return t.view(sigma.shape)

    def sigma_to_t(self, sigma: torch.Tensor, quantize: bool | None = None) -> torch.Tensor:
        q = self.quantize if quantize is None else quantize
        return self._interp_sigma_to_t(sigma, self.log_sigmas, q)

    def base_sigma_to_t(self, sigma: torch.Tensor, quantize: bool = False) -> torch.Tensor:
        return self._interp_sigma_to_t(sigma, self.base_log_sigmas, quantize)

    def map_base_sigmas(self, base_sigs: torch.Tensor) -> torch.Tensor:
        """Maps canonical [14.6146 .. 0.0292] sigmas onto the active ZTSNR schedule via continuous timestep `t`."""
        if not self.ztsnr:
            return base_sigs
        out = base_sigs.clone()
        pos = out > 0
        if torch.any(pos):
            t_pos = self.base_sigma_to_t(out[pos], quantize=False)
            out[pos] = self.t_to_sigma(t_pos).to(device=out.device, dtype=out.dtype)
        return out

    def t_to_sigma(self, t: torch.Tensor) -> torch.Tensor:
        t_f = t.to(device=self.log_sigmas.device, dtype=torch.float32)
        low_idx = t_f.floor().long().clamp(0, self.num_timesteps - 1)
        high_idx = t_f.ceil().long().clamp(0, self.num_timesteps - 1)
        w = t_f.frac()
        log_sigma = (1.0 - w) * self.log_sigmas[low_idx] + w * self.log_sigmas[high_idx]
        return log_sigma.exp()

    def get_full_scalings(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(c_skip, c_out, c_in)` in float32 for either `eps` or `v_pred` parameterization."""
        s = sigma.float()
        s2_p1 = s * s + 1.0
        inv_sqrt = 1.0 / s2_p1.sqrt()
        if self.prediction_type == "v_pred":
            c_skip = 1.0 / s2_p1
            c_out = -s * inv_sqrt
        else:
            c_skip = torch.ones_like(s)
            c_out = -s
        return c_skip, c_out, inv_sqrt

    def get_scalings(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(c_out, c_in)` in float32."""
        _, c_out, c_in = self.get_full_scalings(sigma)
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
    "GITS",
    "Simple",
    "Normal",
    "DDIM",
    "Beta",
]

_AYS_SDXL_BASE: list[float] = [14.615, 6.315, 3.771, 2.181, 1.342, 0.862, 0.555, 0.380, 0.234, 0.113, 0.029]

# Precomputed GITS (Geometry-Inspired Time Scheduling, Chen et al. NeurIPS 2024) DP lookup table (coeff = 1.20)
_GITS_120_TABLE: dict[int, list[float]] = {
    2: [14.61464119, 0.02916753],
    3: [14.61464119, 0.803307, 0.02916753],
    4: [14.61464119, 1.56271636, 0.52423614, 0.02916753],
    5: [14.61464119, 2.36326075, 0.92192322, 0.36617002, 0.02916753],
    6: [14.61464119, 2.84484982, 1.24153244, 0.59516323, 0.25053367, 0.02916753],
    7: [14.61464119, 5.85520077, 2.05039096, 0.95350921, 0.45573691, 0.17026083, 0.02916753],
    8: [14.61464119, 5.85520077, 2.45070267, 1.24153244, 0.64427125, 0.29807833, 0.09824532, 0.02916753],
    9: [14.61464119, 5.85520077, 2.45070267, 1.36964464, 0.803307, 0.45573691, 0.25053367, 0.09824532, 0.02916753],
    10: [14.61464119, 6.77309084, 3.07277966, 1.84880662, 1.12534678, 0.72133851, 0.43325692, 0.22545385, 0.09824532, 0.02916753],
    11: [14.61464119, 6.77309084, 3.07277966, 1.91321158, 1.24153244, 0.803307, 0.52423614, 0.34370604, 0.19894916, 0.09824532, 0.02916753],
    12: [14.61464119, 7.49001646, 4.86714602, 2.95596409, 1.91321158, 1.24153244, 0.803307, 0.52423614, 0.34370604, 0.19894916, 0.09824532, 0.02916753],
    13: [14.61464119, 7.49001646, 4.86714602, 3.07277966, 2.05039096, 1.36964464, 0.95350921, 0.69515091, 0.4783645, 0.32104823, 0.19894916, 0.09824532, 0.02916753],
    14: [14.61464119, 7.49001646, 4.86714602, 3.07277966, 2.12350607, 1.51179266, 1.08895338, 0.803307, 0.59516323, 0.43325692, 0.29807833, 0.19894916, 0.09824532, 0.02916753],
    15: [14.61464119, 7.49001646, 4.86714602, 3.07277966, 2.12350607, 1.51179266, 1.08895338, 0.803307, 0.59516323, 0.45573691, 0.34370604, 0.25053367, 0.17026083, 0.09824532, 0.02916753],
    16: [14.61464119, 7.49001646, 4.86714602, 3.07277966, 2.19988537, 1.61558151, 1.24153244, 0.95350921, 0.74807048, 0.59516323, 0.45573691, 0.34370604, 0.25053367, 0.17026083, 0.09824532, 0.02916753],
    17: [14.61464119, 7.49001646, 4.86714602, 3.1956799, 2.45070267, 1.78698075, 1.32549286, 1.01931262, 0.803307, 0.64427125, 0.50118381, 0.38853383, 0.29807833, 0.22545385, 0.17026083, 0.09824532, 0.02916753],
    18: [14.61464119, 7.49001646, 4.86714602, 3.1956799, 2.45070267, 1.78698075, 1.32549286, 1.01931262, 0.803307, 0.64427125, 0.52423614, 0.41087446, 0.32104823, 0.25053367, 0.19894916, 0.13792117, 0.09824532, 0.02916753],
    19: [14.61464119, 7.49001646, 4.86714602, 3.1956799, 2.45070267, 1.84880662, 1.41535246, 1.12534678, 0.89115214, 0.72133851, 0.59516323, 0.4783645, 0.38853383, 0.32104823, 0.25053367, 0.19894916, 0.13792117, 0.09824532, 0.02916753],
    20: [14.61464119, 7.49001646, 4.86714602, 3.1956799, 2.45070267, 1.84880662, 1.41535246, 1.12534678, 0.89115214, 0.72133851, 0.59516323, 0.50118381, 0.41087446, 0.34370604, 0.27464288, 0.22545385, 0.17026083, 0.13792117, 0.09824532, 0.02916753],
    21: [14.61464119, 7.49001646, 4.86714602, 3.1956799, 2.45070267, 1.84880662, 1.41535246, 1.12534678, 0.89115214, 0.72133851, 0.59516323, 0.50118381, 0.41087446, 0.34370604, 0.29807833, 0.25053367, 0.19894916, 0.17026083, 0.13792117, 0.09824532, 0.02916753],
}


def _loglinear_interp(base_sigmas: list[float], n: int) -> list[float]:
    if n <= 1:
        return [float(base_sigmas[0])]
    xs = np.linspace(0.0, 1.0, len(base_sigmas))
    ys = np.log(np.asarray(base_sigmas, dtype=np.float64)[::-1])
    interp = np.exp(np.interp(np.linspace(0.0, 1.0, n), xs, ys))[::-1].copy()
    return [float(v) for v in interp]


def _subcurve_from_sigma_start(master_sigmas_desc: list[float], sigma_start: float, n: int) -> torch.Tensor:
    """Preserves the step-density CDF of `master_sigmas_desc` inside `[sigma_start, sigma_min]`."""
    if n <= 1:
        return torch.tensor([float(sigma_start), 0.0], dtype=torch.float32)
    arr = np.asarray(master_sigmas_desc, dtype=np.float64)
    log_asc = np.log(arr[::-1])
    u_asc = np.linspace(1.0, 0.0, len(arr))
    u_start = float(np.interp(math.log(max(sigma_start, float(arr[-1]))), log_asc, u_asc))
    u_start = min(max(u_start, 0.0), 0.98)
    u_query = np.linspace(u_start, 1.0, n)
    log_out = np.interp(u_query, np.linspace(0.0, 1.0, len(arr)), np.log(arr))
    sigs = [float(v) for v in np.exp(log_out)] + [0.0]
    return torch.tensor(sigs, dtype=torch.float32)


def karras_equiv_sigma_start(ds: float, sigma_min: float, sigma_max: float, rho: float = 7.0) -> float:
    """Continuous Karras-equivalent starting sigma for `denoising_strength = ds` (e.g. 0.8 -> 6.082)."""
    ramp = 1.0 - min(max(float(ds), 0.0), 0.999)
    min_inv = sigma_min ** (1.0 / rho)
    max_inv = sigma_max ** (1.0 / rho)
    return float((max_inv + ramp * (min_inv - max_inv)) ** rho)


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
    bs_min, bs_max = schedule.base_sigma_min, schedule.base_sigma_max

    if key == "karras":
        sigmas = schedule.map_base_sigmas(get_sigmas_karras(n, bs_min, bs_max, rho=7.0))
        label = "Karras"
    elif key == "exponential":
        sigmas = schedule.map_base_sigmas(get_sigmas_exponential(n, bs_min, bs_max))
        label = "Exponential"
    elif key == "polyexponential":
        sigmas = schedule.map_base_sigmas(get_sigmas_polyexponential(n, bs_min, bs_max, rho=1.0))
        label = "Polyexponential"
    elif key in ("sgm_uniform", "sgm uniform", "sgmuniform"):
        start = schedule.sigma_to_t(torch.tensor(s_max)).item()
        end = schedule.sigma_to_t(torch.tensor(s_min)).item()
        ts = torch.linspace(start, end, n + 1)[:-1]
        sigs = [schedule.t_to_sigma(t).item() for t in ts] + [0.0]
        sigmas = torch.tensor(sigs, dtype=torch.float32)
        label = "SGM Uniform"
    elif key in ("kl_optimal", "kl optimal"):
        a_min = math.atan(bs_min)
        a_max = math.atan(bs_max)
        idx = torch.arange(n + 1, dtype=torch.float32)
        sigmas = schedule.map_base_sigmas(torch.tan(idx / n * a_min + (1.0 - idx / n) * a_max))
        label = "KL Optimal"
    elif key in ("align_your_steps", "align your steps", "ays"):
        if n != len(_AYS_SDXL_BASE):
            sigs = _loglinear_interp(_AYS_SDXL_BASE, n) + [0.0]
        else:
            sigs = list(_AYS_SDXL_BASE) + [0.0]
        sigmas = schedule.map_base_sigmas(torch.tensor(sigs, dtype=torch.float32))
        label = "Align Your Steps"
    elif key == "gits":
        if n <= 1:
            sigs = [float(_GITS_120_TABLE[2][0]), 0.0]
        elif n in _GITS_120_TABLE:
            sigs = list(_GITS_120_TABLE[n]) + [0.0]
        else:
            sigs = _loglinear_interp(_GITS_120_TABLE[21], n) + [0.0]
        sigmas = schedule.map_base_sigmas(torch.tensor(sigs, dtype=torch.float32))
        label = "GITS"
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


def build_partial_sigmas(
    steps: int,
    denoising_strength: float,
    fix_steps: bool,
    scheduler_name: str,
    default_scheduler_for_sampler: str | None,
    schedule: DiscreteEpsSchedule,
    discard_next_to_last_sigma: bool = False,
    beta_alpha: float = 0.6,
    beta_beta: float = 0.6,
) -> tuple[torch.Tensor, str, int]:
    """
    Constructs Hires.fix (`fix_steps=True`) and img2img (`fix_steps=opts.img2img_fix_steps`) sigma schedules:
    - Classic schedulers (`Karras`, `Uniform`, `Exponential`, etc.): exact A1111 `setup_img2img_steps` index-slicing.
    - Strongly non-uniform schedulers (`Align Your Steps`, `GITS`, `Beta`): anchors `sigmas[0]` to the
      Karras-equivalent physical noise level `sigma_start(ds)` and redistributes all `eff_steps` across
      `[sigma_start, sigma_min]` so `Denoising strength` preserves consistent strength without wasting knots.
    Returns `(sigmas_cpu_fp32, resolved_scheduler_label, prompt_schedule_total_steps)`.
    """
    ds_raw = float(denoising_strength)
    resolved = scheduler_name or "Automatic"
    if resolved.lower() == "automatic":
        resolved = default_scheduler_for_sampler or "Uniform"
    key = resolved.lower().strip()

    if ds_raw <= 0.0 or steps <= 0:
        _, lbl = build_sigmas(max(1, steps), scheduler_name, default_scheduler_for_sampler, schedule)
        return torch.empty(0, dtype=torch.float32), lbl, 0

    ds = min(max(ds_raw, 0.0), 0.999)
    if fix_steps:
        full_steps = int(steps / ds) if ds > 0 else 0
        t_enc = steps - 1
        eff_steps = steps
    else:
        full_steps = steps
        t_enc = int(ds * steps)
        eff_steps = t_enc

    if full_steps <= 0 or t_enc < 0 or eff_steps <= 0:
        _, lbl = build_sigmas(max(1, steps), scheduler_name, default_scheduler_for_sampler, schedule)
        return torch.empty(0, dtype=torch.float32), lbl, 0

    is_nonuniform_opt = key in ("align_your_steps", "align your steps", "ays", "gits", "beta")
    if not is_nonuniform_opt or ds_raw >= 0.999:
        sigmas_all, lbl = build_sigmas(
            full_steps,
            scheduler_name,
            default_scheduler_for_sampler,
            schedule,
            discard_next_to_last_sigma=discard_next_to_last_sigma,
            beta_alpha=beta_alpha,
            beta_beta=beta_beta,
        )
        sliced = sigmas_all[full_steps - t_enc - 1 :]
        return sliced.cpu(), lbl, full_steps

    bs_min, bs_max = schedule.base_sigma_min, schedule.base_sigma_max
    base_sigma_start = karras_equiv_sigma_start(ds, bs_min, bs_max, rho=7.0)
    n = eff_steps + (1 if discard_next_to_last_sigma else 0)

    if key in ("align_your_steps", "align your steps", "ays"):
        sigmas = schedule.map_base_sigmas(_subcurve_from_sigma_start(_AYS_SDXL_BASE, base_sigma_start, n))
        lbl = "Align Your Steps"
    elif key == "gits":
        sigmas = schedule.map_base_sigmas(_subcurve_from_sigma_start(_GITS_120_TABLE[21], base_sigma_start, n))
        lbl = "GITS"
    else:
        # Beta redistributed over `[t(sigma_start), t(sigma_min)]`
        start_t = schedule.base_sigma_to_t(torch.tensor(base_sigma_start, dtype=torch.float32)).item()
        end_t = schedule.sigma_to_t(torch.tensor(schedule.sigma_min, dtype=torch.float32)).item()
        if n <= 1:
            s0 = float(schedule.t_to_sigma(torch.tensor(start_t, dtype=torch.float32)).item())
            sigmas = torch.tensor([s0, 0.0], dtype=torch.float32)
        else:
            curve = [stats.beta.ppf(x, beta_alpha, beta_beta) for x in np.linspace(1.0, 0.0, n)]
            sigs = [schedule.t_to_sigma(torch.tensor(end_t + x * (start_t - end_t))).item() for x in curve] + [0.0]
            sigmas = torch.tensor(sigs, dtype=torch.float32)
        lbl = "Beta"

    if discard_next_to_last_sigma and len(sigmas) >= 3:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])

    return sigmas.cpu(), lbl, max(1, len(sigmas) - 1)
