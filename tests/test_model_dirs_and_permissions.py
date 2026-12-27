"""Unit tests for 0755 directory permissions under umask 0000 and multi-root (local + legacy A1111) model discovery."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import tempfile
import unittest

from safetensors.torch import save_file
import torch

from sdwebui_ng.config import EngineOptions, WORKSPACE_ROOT
from sdwebui_ng.models.loader import discover_sdxl_checkpoints, discover_vaes, resolve_checkpoint_path
from sdwebui_ng.models.lora import LoRAManager
from sdwebui_ng.models.upscaler import discover_upscaler_files, resolve_upscaler_path


class TestModelDirsAndPermissions(unittest.TestCase):
    def test_mkdir_never_777_even_under_zero_umask(self) -> None:
        old_umask = os.umask(0)
        try:
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td) / "outputs" / "sub"
                out_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
                leaf_mode = stat.S_IMODE(out_dir.stat().st_mode)
                self.assertEqual(leaf_mode & 0o022, 0, f"Directory has group/world write bits: {oct(leaf_mode)}")
        finally:
            os.umask(old_umask)

    def test_multi_root_discovery_merges_local_and_legacy_with_local_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            local_m = base / "local_models"
            legacy_m = base / "legacy_a1111_models"
            for root in (local_m, legacy_m):
                for sub in ("Stable-diffusion", "VAE", "Lora", "SwinIR"):
                    (root / sub).mkdir(mode=0o755, parents=True, exist_ok=True)

            # 1. Checkpoints: pruned/FP8 (<5GB!) SDXL in local_m, full SDXL + legacy SD1.5 in legacy_m, plus shared name override
            sdxl_stub = {"model.diffusion_model.label_emb.0.0.weight": torch.zeros((1, 1))}
            sd15_stub = {"cond_stage_model.transformer.text_model.embeddings.weight": torch.zeros((1, 1))}

            save_file(sdxl_stub, str(local_m / "Stable-diffusion" / "local_fp8_sdxl.safetensors"))
            save_file(sdxl_stub, str(local_m / "Stable-diffusion" / "shared_model.safetensors"))
            save_file(sdxl_stub, str(legacy_m / "Stable-diffusion" / "legacy_only_sdxl.safetensors"))
            save_file(sdxl_stub, str(legacy_m / "Stable-diffusion" / "shared_model.safetensors"))
            save_file(sd15_stub, str(legacy_m / "Stable-diffusion" / "old_sd15.safetensors"))

            opts = EngineOptions(models_dir=str(local_m), legacy_models_dir=str(legacy_m))
            opts._explicit_a1111_dir = True
            roots = opts.model_search_dirs()
            self.assertEqual(roots, [local_m, legacy_m])

            ckpts = discover_sdxl_checkpoints(roots)
            names = [p.name for p in ckpts]
            self.assertIn("local_fp8_sdxl.safetensors", names)
            self.assertIn("legacy_only_sdxl.safetensors", names)
            self.assertIn("shared_model.safetensors", names)
            self.assertNotIn("old_sd15.safetensors", names)
            self.assertEqual(names.count("shared_model.safetensors"), 1)
            # Local root must win when filename exists in both!
            self.assertEqual(
                resolve_checkpoint_path("shared_model.safetensors", roots),
                local_m / "Stable-diffusion" / "shared_model.safetensors",
            )

            # 2. VAEs: merged across both roots with local priority
            (local_m / "VAE" / "local_vae.safetensors").write_bytes(b"v")
            (legacy_m / "VAE" / "legacy_vae.safetensors").write_bytes(b"v")
            vae_names = [p.name for p in discover_vaes(roots)]
            self.assertEqual(vae_names, ["local_vae.safetensors", "legacy_vae.safetensors"])

            # 3. LoRAs: merged across both roots with local priority
            (local_m / "Lora" / "style_local.safetensors").write_bytes(b"l")
            (local_m / "Lora" / "dup_lora.safetensors").write_bytes(b"l1")
            (legacy_m / "Lora" / "style_legacy.safetensors").write_bytes(b"l")
            (legacy_m / "Lora" / "dup_lora.safetensors").write_bytes(b"l2")
            lm = LoRAManager(opts.lora_search_dirs(), opts.embedding_search_dirs())
            self.assertIn("style_local", lm.available_loras)
            self.assertIn("style_legacy", lm.available_loras)
            self.assertEqual(lm.available_loras["dup_lora"], local_m / "Lora" / "dup_lora.safetensors")

            # 4. Upscalers: merged across both roots without re-downloading existing legacy weights
            (legacy_m / "SwinIR" / "SwinIR_4x.v2.pth").write_bytes(b"u")
            (local_m / "SwinIR" / "Custom_2x.pth").write_bytes(b"u")
            up_files = discover_upscaler_files(roots)
            self.assertIn("Custom_2x", up_files)
            self.assertEqual(
                resolve_upscaler_path("SwinIR_4x.v2", roots),
                legacy_m / "SwinIR" / "SwinIR_4x.v2.pth",
            )

    def test_default_workspace_includes_legacy_while_custom_models_dir_stays_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_legacy = Path(td) / "legacy_models"
            fake_legacy.mkdir(mode=0o755)
            custom_m = Path(td) / "custom_only"
            custom_m.mkdir(mode=0o755)

            default_opts = EngineOptions(
                models_dir=str(WORKSPACE_ROOT / "models"),
                legacy_models_dir=str(fake_legacy),
            )
            self.assertEqual(default_opts.model_search_dirs(), [WORKSPACE_ROOT / "models", fake_legacy])

            isolated_opts = EngineOptions(
                models_dir=str(custom_m),
                legacy_models_dir=str(fake_legacy),
            )
            self.assertEqual(isolated_opts.model_search_dirs(), [custom_m])


if __name__ == "__main__":
    unittest.main()
