"""In-Place GPU Delta LoRA Manager & Textual Inversion Loader for SDXL.
Crucial Optimization:
Merges and restores LoRA weights IN-PLACE (`.copy_()` / `.add_()`) on existing GPU parameter storage
(including slices of fused `w_qkv` and `w_kv`!), so UNet parameter memory addresses NEVER CHANGE
and captured `CUDAGraph` instances remain 100% valid across LoRA hot-swaps!
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path
import re
from typing import Any

from safetensors import safe_open
import torch
import torch.nn as nn


class LoRAManager:
    def __init__(
        self,
        lora_dir: str | Path | Sequence[str | Path],
        embeddings_dir: str | Path | Sequence[str | Path],
    ) -> None:
        self.lora_dirs: list[Path] = []
        self.embeddings_dirs: list[Path] = []
        self.set_search_dirs(lora_dir, embeddings_dir)
        self.available_loras: dict[str, Path] = {}
        self.lora_hashes: dict[str, str] = {}
        self.active_signature: tuple[tuple[str, float], ...] = ()

        # Stores clean base weights on CPU pinned memory ONLY for layers touched by active LoRAs!
        self._backed_up_params: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._param_lookup: dict[str, torch.Tensor] = {}
        self.refresh()

    @staticmethod
    def _norm_dirs(dirs: str | Path | Sequence[str | Path]) -> list[Path]:
        if isinstance(dirs, (str, Path)):
            return [Path(dirs)]
        out: list[Path] = []
        for item in dirs:
            p = Path(item)
            if p not in out:
                out.append(p)
        return out

    def set_search_dirs(
        self,
        lora_dir: str | Path | Sequence[str | Path],
        embeddings_dir: str | Path | Sequence[str | Path] | None = None,
    ) -> None:
        self.lora_dirs = self._norm_dirs(lora_dir)
        self.lora_dir = self.lora_dirs[0] if self.lora_dirs else Path("models/Lora")
        if embeddings_dir is not None:
            self.embeddings_dirs = self._norm_dirs(embeddings_dir)
            self.embeddings_dir = self.embeddings_dirs[0] if self.embeddings_dirs else Path("embeddings")

    def refresh(
        self,
        lora_dir: str | Path | Sequence[str | Path] | None = None,
        embeddings_dir: str | Path | Sequence[str | Path] | None = None,
    ) -> None:
        if lora_dir is not None:
            self.set_search_dirs(lora_dir, embeddings_dir)
        self.available_loras.clear()
        for ldir in self.lora_dirs:
            if not ldir.exists():
                continue
            for ext in ("*.safetensors", "*.pt", "*.ckpt"):
                for p in sorted(ldir.rglob(ext)):
                    if p.is_file() and p.stem not in self.available_loras:
                        self.available_loras[p.stem] = p

    def get_lora_shorthash(self, name: str) -> str:
        if name in self.lora_hashes:
            return self.lora_hashes[name]
        p = self.available_loras.get(name)
        if p is None or not p.exists():
            return ""
        h = hashlib.sha256()
        with open(p, "rb") as f:
            # Read header + first 16MB or full file for fast deterministic hash
            while chunk := f.read(4 * 1024 * 1024):
                h.update(chunk)
        sh = h.hexdigest()[:12]
        self.lora_hashes[name] = sh
        return sh

    def _populate_lookup(
        self,
        unet: nn.Module,
        clip_l: nn.Module,
        clip_g: nn.Module,
    ) -> None:
        self._param_lookup.clear()

        for name, param in unet.named_parameters():
            if param.ndim >= 2 and name.endswith(".weight"):
                mod_key = "lora_unet_" + name[: -len(".weight")].replace(".", "_")
                self._param_lookup[mod_key] = param.data

        for name, param in clip_l.named_parameters():
            if param.ndim >= 2 and name.endswith(".weight"):
                mod_key = "lora_te1_" + name[: -len(".weight")].replace(".", "_")
                self._param_lookup[mod_key] = param.data

        # OpenCLIP ViT-bigG-14 mapping (`lora_te2_text_model_encoder_layers_N_...`)
        for idx, blk in enumerate(clip_g.transformer.resblocks):
            prefix = f"lora_te2_text_model_encoder_layers_{idx}"
            in_w = blk.attn.in_proj_weight.data
            d = 1280
            self._param_lookup[f"{prefix}_self_attn_q_proj"] = in_w[0:d]
            self._param_lookup[f"{prefix}_self_attn_k_proj"] = in_w[d : 2 * d]
            self._param_lookup[f"{prefix}_self_attn_v_proj"] = in_w[2 * d : 3 * d]
            self._param_lookup[f"{prefix}_self_attn_out_proj"] = blk.attn.out_proj.weight.data
            self._param_lookup[f"{prefix}_mlp_fc1"] = blk.mlp.c_fc.weight.data
            self._param_lookup[f"{prefix}_mlp_fc2"] = blk.mlp.c_proj.weight.data

    def bind_models(
        self,
        unet: nn.Module,
        clip_l: nn.Module,
        clip_g: nn.Module,
    ) -> None:
        """Builds fast Kohya/A1111 LoRA key -> target GPU tensor slice map."""
        self._backed_up_params.clear()
        self.active_signature = ()
        self._populate_lookup(unet, clip_l, clip_g)

    def refresh_param_views(
        self,
        unet: nn.Module,
        clip_l: nn.Module,
        clip_g: nn.Module,
    ) -> None:
        """Re-binds tensor slice views after CLIP CPU/GPU offload transitions while preserving backups."""
        self._populate_lookup(unet, clip_l, clip_g)
        for k, (_old_view, cpu_clean) in list(self._backed_up_params.items()):
            new_view = self._param_lookup.get(k)
            if new_view is not None:
                self._backed_up_params[k] = (new_view, cpu_clean)

    def _restore_base_weights(self) -> bool:
        if not self._backed_up_params:
            return False
        for _, (target, cpu_clean) in self._backed_up_params.items():
            target.copy_(cpu_clean.to(device=target.device), non_blocking=target.is_cuda)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._backed_up_params.clear()
        return True

    @torch.inference_mode()
    def apply_loras(
        self,
        requested: list[tuple[str, float]],
        on_te_changed=None,
        on_unet_changed=None,
    ) -> dict[str, str]:
        """
        Applies requested [(lora_name, multiplier), ...] IN-PLACE on GPU weights.
        Returns dict of {lora_name: shorthash} actually applied (for A1111 `Lora hashes` infotext!).
        """
        normalized = tuple((name, round(float(mult), 5)) for name, mult in requested if name in self.available_loras and mult != 0.0)
        if normalized == self.active_signature:
            return {name: self.get_lora_shorthash(name) for name, _ in normalized}

        te_touched = any(k.startswith("lora_te") for k in self._backed_up_params)
        unet_touched = any(k.startswith("lora_unet") for k in self._backed_up_params)
        self._restore_base_weights()

        applied_hashes: dict[str, str] = {}
        for lora_name, mult in normalized:
            path = self.available_loras[lora_name]
            sd: dict[str, torch.Tensor] = {}
            if path.suffix.lower() == ".safetensors":
                with safe_open(str(path), framework="pt", device="cuda") as f:
                    iter_keys = f.offset_keys() if hasattr(f, "offset_keys") else f.keys()
                    for k in iter_keys:
                        sd[k] = f.get_tensor(k)
            else:
                raw = torch.load(str(path), map_location="cuda", weights_only=True)
                sd = raw.get("state_dict", raw) if isinstance(raw, dict) else {}

            # Group by prefix before `.lora_down.weight` / `.lora_up.weight` / `.alpha`
            groups: dict[str, dict[str, torch.Tensor]] = {}
            for k, v in sd.items():
                if ".lora_down.weight" in k:
                    base = k.split(".lora_down.weight")[0]
                    groups.setdefault(base, {})["down"] = v
                elif ".lora_up.weight" in k:
                    base = k.split(".lora_up.weight")[0]
                    groups.setdefault(base, {})["up"] = v
                elif k.endswith(".alpha"):
                    base = k[: -len(".alpha")]
                    groups.setdefault(base, {})["alpha"] = v

            for base_key, parts in groups.items():
                if "down" not in parts or "up" not in parts:
                    continue
                target = self._param_lookup.get(base_key)
                if target is None:
                    continue

                if base_key not in self._backed_up_params:
                    clean_copy = torch.empty_like(target, device="cpu", pin_memory=True)
                    clean_copy.copy_(target, non_blocking=True)
                    self._backed_up_params[base_key] = (target, clean_copy)

                down = parts["down"].float()
                up = parts["up"].float()
                rank = down.shape[0]
                alpha = float(parts["alpha"].item()) if "alpha" in parts else float(rank)
                scale = float(mult) * (alpha / float(rank))

                if down.ndim == 4 and up.ndim == 4:
                    if down.shape[2:] == (1, 1) and up.shape[2:] == (1, 1):
                        delta = (up.squeeze(3).squeeze(2) @ down.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
                    else:
                        # Conv3x3 LoRA
                        delta = torch.nn.functional.conv2d(down.permute(1, 0, 2, 3), up).permute(1, 0, 2, 3)
                else:
                    delta = up.reshape(up.shape[0], -1) @ down.reshape(down.shape[0], -1)
                    delta = delta.view_as(target)

                target.add_((delta * scale).to(device=target.device, dtype=target.dtype))
                if base_key.startswith("lora_te"):
                    te_touched = True
                else:
                    unet_touched = True

            applied_hashes[lora_name] = self.get_lora_shorthash(lora_name)

        torch.cuda.synchronize()
        self.active_signature = normalized
        if te_touched and on_te_changed is not None:
            on_te_changed()
        if unet_touched and on_unet_changed is not None:
            on_unet_changed()
        return applied_hashes


_LORA_TAG_RE = re.compile(r"<lora:([^:>]+):([+-]?\d+(?:\.\d+)?)(?::[^>]+)?>", re.IGNORECASE)


def extract_loras_from_prompt(prompt: str) -> tuple[str, list[tuple[str, float]]]:
    """Strips `<lora:name:weight>` tags from prompt (matching A1111 extra_networks) and returns (clean_prompt, loras)."""
    found: list[tuple[str, float]] = []

    def _repl(m: re.Match) -> str:
        found.append((m.group(1).strip(), float(m.group(2))))
        return ""

    cleaned = _LORA_TAG_RE.sub(_repl, prompt)
    return cleaned, found
