"""Configuration and directory management for sdwebui-ng."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


from sdwebui_ng import __version__
from sdwebui_ng.hardware import get_hardware_profile

# Guard against inherited umask 0000 creating world-writable 0777 directories and 0666 files
_INHERITED_UMASK = os.umask(0o022)
if _INHERITED_UMASK != 0:
    os.umask(_INHERITED_UMASK)


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
LEGACY_WEBUI_ROOT = Path(os.environ.get("SDWEBUI_LEGACY_ROOT", os.path.expanduser("~/stable-diffusion-webui")))


@dataclass
class EngineOptions:
    """A1111-compatible generation & modern engine options."""

    # Model & VAE
    sd_model_checkpoint: str = ""  # Empty = auto-select first discovered SDXL checkpoint in models/Stable-diffusion
    sd_vae: str = "Automatic"  # "Automatic", "None" (built-in), or filename in models/VAE
    model_prediction_type: str = "auto"  # "auto" | "eps" | "v_pred_ztsnr" | "v_pred"
    vae_precision: str = "bf16"  # "bf16" (Ampere+ fast & overflow-free; auto-falls back to fp32 on Turing sm_75) or "fp32"
    enable_tiled_vae: bool = True
    tiled_vae_Threshold_px: int = 2048 * 2048  # auto-clamped per GPU VRAM tier or on OOM fallback

    # A1111 Math Parity Settings
    CLIP_stop_at_last_layers: int = 2
    sdxl_clip_l_skip: bool = False
    sdxl_crop_top: int = 0
    sdxl_crop_left: int = 0
    emphasis: str = "Original"  # "Original", "No norm", "Ignore", "None"
    comma_padding_backtrack: int = 20
    enable_prompt_comments: bool = True
    randn_source: str = "NV"  # "NV" (Cross-GPU Philox deterministic default), "GPU" (Legacy A1111 SM-bound), "CPU"
    eta_noise_seed_delta: int = 0
    eta_ancestral: float = 1.0
    eta_ddim: float = 0.0
    s_churn: float = 0.0
    s_tmin: float = 0.0
    s_tmax: float = 0.0
    s_noise: float = 1.0
    sgm_noise_multiplier: bool = False
    always_discard_next_to_last_sigma: bool = False
    img2img_fix_steps: bool = False
    pad_cond_uncond: bool = False

    # Aggressive Hardware & Algorithmic Accelerations
    use_triton_kernels: bool = True
    use_cudagraph: bool = True
    use_vae_cudagraph: bool = True
    use_l2_persistence: bool = True
    attention_backend: str = "cudnn_sdpa"  # "cudnn_sdpa" or "sage_int8"
    fp8_linear_mode: str = "off"  # "off" | "hires_only" | "full"
    enable_late_cfg_cache: bool = False
    late_cfg_start_ratio: float = 0.44
    deepcache_mode: str = "off"  # "off" | "balanced" (mid-window) | "aggressive" (wide-window)

    # Output & Saving
    samples_save: bool = True
    samples_format: str = "png"
    enable_pnginfo: bool = True
    save_to_dirs: bool = True
    live_previews_enable: bool = True
    show_progress_every_n_steps: int = 5
    show_tqdm: bool = True

    # Runtime Directories (resolved from CLI flags or host auto-detection; not persisted into config.json)
    models_dir: str = field(default_factory=lambda: str(WORKSPACE_ROOT / "models"))
    embeddings_dir: str = field(default_factory=lambda: str(WORKSPACE_ROOT / "embeddings"))
    legacy_models_dir: str = field(
        default_factory=lambda: str(LEGACY_WEBUI_ROOT / "models") if (LEGACY_WEBUI_ROOT / "models").is_dir() else ""
    )
    legacy_embeddings_dir: str = field(
        default_factory=lambda: (
            str(LEGACY_WEBUI_ROOT / "embeddings") if (LEGACY_WEBUI_ROOT / "embeddings").is_dir() else ""
        )
    )
    outputs_dir: str = field(default_factory=lambda: str(WORKSPACE_ROOT / "outputs"))
    legacy_outputs_dir: str = field(default_factory=lambda: str(LEGACY_WEBUI_ROOT / "outputs"))
    _config_path: Path | None = field(default=None, init=False, repr=False, compare=False)
    _explicit_a1111_dir: bool = field(default=False, init=False, repr=False, compare=False)

    def model_search_dirs(self) -> list[Path]:
        """Returns ordered model roots: own `models_dir` first, plus legacy A1111 `models/` when applicable."""
        primary = Path(self.models_dir)
        dirs: list[Path] = [primary]
        if self.legacy_models_dir and (primary == WORKSPACE_ROOT / "models" or self._explicit_a1111_dir):
            leg = Path(self.legacy_models_dir)
            if leg != primary and leg.is_dir():
                dirs.append(leg)
        return dirs

    def lora_search_dirs(self) -> list[Path]:
        return [d / "Lora" for d in self.model_search_dirs()]

    def embedding_search_dirs(self) -> list[Path]:
        primary = Path(self.embeddings_dir)
        dirs: list[Path] = [primary]
        if self.legacy_embeddings_dir and (primary == WORKSPACE_ROOT / "embeddings" or self._explicit_a1111_dir):
            leg = Path(self.legacy_embeddings_dir)
            if leg != primary and leg.is_dir():
                dirs.append(leg)
        return dirs

    def ensure_local_dirs(self) -> None:
        """Ensures local workspace model/output directories exist (0755) without touching external mounts."""
        mroot = Path(self.models_dir)
        if mroot == WORKSPACE_ROOT / "models":
            for sub in ("Stable-diffusion", "VAE", "Lora", "SwinIR", "ESRGAN", "RealESRGAN"):
                (mroot / sub).mkdir(mode=0o755, parents=True, exist_ok=True)
        eroot = Path(self.embeddings_dir)
        if eroot == WORKSPACE_ROOT / "embeddings":
            eroot.mkdir(mode=0o755, parents=True, exist_ok=True)
        try:
            Path(self.outputs_dir).mkdir(mode=0o755, parents=True, exist_ok=True)
        except OSError:
            pass

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}

    def to_persisted_dict(self) -> dict[str, Any]:
        transient_keys = {
            "models_dir",
            "embeddings_dir",
            "legacy_models_dir",
            "legacy_embeddings_dir",
            "outputs_dir",
            "legacy_outputs_dir",
            "show_tqdm",
        }
        return {k: v for k, v in self.to_dict().items() if k not in transient_keys}

    def update_from_dict(self, data: dict[str, Any]) -> None:
        transient_keys = {
            "models_dir",
            "embeddings_dir",
            "legacy_models_dir",
            "legacy_embeddings_dir",
            "outputs_dir",
            "legacy_outputs_dir",
            "show_tqdm",
        }
        for k, v in data.items():
            if k.startswith("_") or k in transient_keys:
                continue
            if hasattr(self, k):
                setattr(self, k, v)
        if self.fp8_linear_mode not in ("off", "hires_only", "full"):
            self.fp8_linear_mode = "off"
        if self.deepcache_mode not in ("off", "balanced", "aggressive"):
            self.deepcache_mode = "off"
        if self.model_prediction_type not in ("auto", "eps", "v_pred_ztsnr", "v_pred"):
            self.model_prediction_type = "auto"

    def save(self, path: Path | None = None) -> None:
        target = path or self._config_path
        if target is None:
            # Unbound in-memory EngineOptions instance (e.g. unit tests): never clobber workspace config.json!
            return
        target.write_text(json.dumps(self.to_persisted_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> EngineOptions:
        target = path or (WORKSPACE_ROOT / "config.json")
        opts = cls()
        opts._config_path = target
        if target.exists():
            try:
                opts.update_from_dict(json.loads(target.read_text(encoding="utf-8")))
            except Exception:
                pass
        return opts


PRESET_DISPLAY_TAGS: dict[str, str] = {
    "fast": "Fast",
    "fast_plus": "Fast+",
    "turbo": "Turbo",
    "turbo_plus": "Turbo+",
    "slow": "Slow",
    "custom": "Custom",
}


def detect_engine_preset_id(opts: EngineOptions, hw=None) -> str:
    """Strict 8-field signature check across all 5 unified tiers; manual deviations map to `'custom'`."""
    hw = hw or get_hardware_profile()
    fm = str(opts.fp8_linear_mode)
    dm = str(opts.deepcache_mode)
    base_on = (
        bool(opts.use_triton_kernels)
        and bool(opts.use_cudagraph)
        and bool(opts.use_vae_cudagraph)
        and bool(opts.use_l2_persistence)
    )
    base_off = (
        not bool(opts.use_triton_kernels)
        and not bool(opts.use_cudagraph)
        and not bool(opts.use_vae_cudagraph)
        and not bool(opts.use_l2_persistence)
    )
    attn = str(opts.attention_backend)
    lcfg = bool(opts.enable_late_cfg_cache)

    if base_off and attn == "cudnn_sdpa" and not lcfg and fm == "off" and dm == "off":
        return "slow"
    if not base_on:
        return "custom"
    if attn == "cudnn_sdpa" and not lcfg and fm == "off" and dm == "off":
        return "fast"

    if attn == "sage_int8" and lcfg:
        want_hr_fm = "hires_only" if hw.supports_fp8_linear else "off"
        want_full_fm = "full" if hw.supports_fp8_linear else "off"
        if fm == want_hr_fm and dm == "off":
            return "fast_plus"
        if fm == want_hr_fm and dm == "balanced":
            return "turbo"
        if fm == want_full_fm and dm == "aggressive":
            return "turbo_plus"
    return "custom"


def format_engine_version_tag(opts: EngineOptions, hw=None) -> str:
    """Formats PNG `Version` metadata string including active acceleration tier, e.g. `sdwebui-ng-v0.2.0 (Fast+)`."""
    pid = detect_engine_preset_id(opts, hw)
    tag = PRESET_DISPLAY_TAGS.get(pid, "Custom")
    return f"sdwebui-ng-v{__version__} ({tag})"


GLOBAL_OPTS = EngineOptions.load()
GLOBAL_OPTS.ensure_local_dirs()
