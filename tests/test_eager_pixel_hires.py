"""Regression tests for NCHW/NHWC layout safety in VAE encode + non-CUDAGraph (`Slow` / fallback) Hires & img2img."""

from __future__ import annotations

import unittest
import torch

from sdwebui_ng.engine.cudagraph_runner import CUDAGraphUNetRunner, PreparedTrajectoryDenoiser
from sdwebui_ng.engine.schedulers import DiscreteEpsSchedule, build_sigmas
from sdwebui_ng.kernels import fused_cfg_denoised
from sdwebui_ng.models.unet_sdxl import SDXLUNetModel
from sdwebui_ng.models.vae_sdxl import SDXLAutoencoderKL


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestEagerPixelHiresLayout(unittest.TestCase):
    def test_vae_encode_returns_nchw_contiguous(self) -> None:
        device = torch.device("cuda")
        with device:
            vae = SDXLAutoencoderKL().bfloat16()
        vae.finalize_for_inference(torch.bfloat16)

        img = torch.randn(1, 3, 256, 256, device=device, dtype=torch.float32).clamp(-1.0, 1.0)
        z_eag = vae.encode(img, use_triton=False, enable_tiling=False)
        z_tri = vae.encode(img, use_triton=True, enable_tiling=False)

        self.assertTrue(z_eag.is_contiguous(), f"Expected NCHW contiguous latent, got stride={z_eag.stride()}")
        self.assertTrue(z_tri.is_contiguous(), f"Expected NCHW contiguous latent, got stride={z_tri.stride()}")
        self.assertLess((z_eag.float() - z_tri.float()).abs().max().item(), 0.02)

    def test_fused_cfg_denoised_channels_last_input_safety(self) -> None:
        device = torch.device("cuda")
        x_nchw = torch.randn(1, 4, 32, 32, device=device, dtype=torch.float32)
        x_nhwc = x_nchw.contiguous(memory_format=torch.channels_last)
        self.assertFalse(x_nhwc.is_contiguous())

        eps = torch.randn(2, 4, 32, 32, device=device, dtype=torch.float16)
        c_out = torch.tensor([-2.5], device=device, dtype=torch.float32)
        cfg = torch.tensor([7.0], device=device, dtype=torch.float32)

        out_from_nchw = fused_cfg_denoised(eps, x_nchw, c_out, cfg, mode=0)
        out_from_nhwc = fused_cfg_denoised(eps, x_nhwc, c_out, cfg, mode=0)
        self.assertTrue(out_from_nhwc.is_contiguous())
        self.assertTrue(torch.allclose(out_from_nchw, out_from_nhwc, atol=1e-6))

        bad_out = torch.empty((1, 4, 32, 32), device=device, dtype=torch.float32).contiguous(
            memory_format=torch.channels_last
        )
        with self.assertRaises(ValueError):
            fused_cfg_denoised(eps, x_nchw, c_out, cfg, out_buf=bad_out, mode=0)

    def test_eager_vs_cudagraph_nhwc_input_and_kv_uid_uniqueness(self) -> None:
        torch.manual_seed(0)
        device = torch.device("cuda")
        with device:
            unet = SDXLUNetModel().half()
        unet.finalize_for_inference(torch.float16)
        runner = CUDAGraphUNetRunner(unet, max_cached_graphs=4)
        sched = DiscreteEpsSchedule(device=device)
        sigs, _ = build_sigmas(4, "Karras", "karras", sched)
        sigs = sigs.to(device)

        cond_a = [
            (
                10,
                {
                    "crossattn": torch.randn(1, 77, 2048, device=device, dtype=torch.float16) * 0.2,
                    "vector": torch.randn(1, 2816, device=device, dtype=torch.float16) * 0.2,
                },
            )
        ]
        cond_b = [
            (
                10,
                {
                    "crossattn": torch.randn(1, 77, 2048, device=device, dtype=torch.float16) * 0.5,
                    "vector": torch.randn(1, 2816, device=device, dtype=torch.float16) * 0.5,
                },
            )
        ]

        x_nhwc = torch.randn(1, 4, 48, 32, device=device, dtype=torch.float32).contiguous(
            memory_format=torch.channels_last
        )

        t_cg_a = PreparedTrajectoryDenoiser(
            runner, sched, cond_a, cond_a, sigs, 1, 48, 32, 7.0, use_cudagraph=True, use_triton=True
        )
        y_cg_a = t_cg_a(x_nhwc, sigs[0], 0, 0)
        del t_cg_a  # Allow Python to reuse object memory address for the next PreparedTrajectoryDenoiser!

        t_cg_b = PreparedTrajectoryDenoiser(
            runner, sched, cond_b, cond_b, sigs, 1, 48, 32, 7.0, use_cudagraph=True, use_triton=True
        )
        y_cg_b = t_cg_b(x_nhwc, sigs[0], 0, 0)

        t_slow_b = PreparedTrajectoryDenoiser(
            runner, sched, cond_b, cond_b, sigs, 1, 48, 32, 7.0, use_cudagraph=False, use_triton=False
        )
        y_slow_b = t_slow_b(x_nhwc, sigs[0], 0, 0)

        self.assertTrue(y_slow_b.is_contiguous())
        self.assertGreater((y_cg_a - y_cg_b).abs().mean().item(), 1e-3)
        self.assertLess((y_cg_b - y_slow_b).abs().mean().item(), 0.05)


if __name__ == "__main__":
    unittest.main()
