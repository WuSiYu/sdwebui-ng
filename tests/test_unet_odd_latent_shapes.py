"""Regression tests for non-multiple-of-4 latent dimensions in SDXL UNet (e.g. 896x1344 @ 1.6x Hires -> 179x268)."""

from __future__ import annotations

import unittest

import torch

from sdwebui_ng.models.unet_sdxl import SDXLUNetModel, _Downsample, _Upsample


class TestUNetOddLatentShapes(unittest.TestCase):
    def test_downsample_upsample_roundtrip_for_all_mod4_remainders(self) -> None:
        d1 = _Downsample(8)
        d2 = _Downsample(8)
        u1 = _Upsample(8)
        u2 = _Upsample(8)

        # Covers exact user Hires shapes:
        # - 896x1344 @ 1.6x -> lat (268, 179) [mod 4 = (0, 3)]
        # - 1024x1536 @ 1.6x -> lat (307, 204) [mod 4 = (3, 0)]
        # - 832x1280 @ 1.75x -> lat (280, 182) [mod 4 = (0, 2)]
        # - arbitrary %8px sizes -> mod 4 = (1, 1), (2, 3), etc.
        for h_lat, w_lat in [(268, 179), (307, 204), (280, 182), (45, 37), (46, 39)]:
            h0 = torch.zeros((1, 8, h_lat, w_lat))
            h1 = d1(h0)
            h2 = d2(h1)

            up1 = u1(h2, output_size=(h1.shape[2], h1.shape[3]))
            self.assertEqual(up1.shape, h1.shape)

            up0 = u2(up1, output_size=(h0.shape[2], h0.shape[3]))
            self.assertEqual(up0.shape, h0.shape)

    @torch.inference_mode()
    def test_full_sdxl_unet_and_deepcache_on_non_div4_latents(self) -> None:
        unet = SDXLUNetModel()
        unet.finalize_for_inference(dtype=torch.float32)

        c_noises = torch.tensor([500.0], dtype=torch.float32)
        adm = torch.zeros((2, 2816), dtype=torch.float32)
        ctx = torch.zeros((2, 77, 2048), dtype=torch.float32)
        step_rbs = [e[0] for e in unet.precompute_step_resblock_embeddings(c_noises, adm)]
        kvs = unet.precompute_cross_kv(ctx)

        # Test mod-4 remainders 1, 2, and 3 (both Level-0 odd and Level-1 odd) + DeepCache buffer copy & shallow replay
        for h_lat, w_lat in [(21, 19), (22, 18)]:
            x = torch.randn((2, 4, h_lat, w_lat), dtype=torch.float32)
            dc_buf = torch.empty((2, 640, h_lat, w_lat), dtype=torch.float32)

            out_full = unet.forward_precomputed(
                x,
                step_rbs,
                kvs,
                use_triton=False,
                enable_fp8=False,
                deepcache_save_buf=dc_buf,
            )
            self.assertEqual(out_full.shape, (2, 4, h_lat, w_lat))

            out_shallow = unet.forward_deepcache_shallow(
                x,
                step_rbs,
                dc_buf,
                use_triton=False,
            )
            self.assertEqual(out_shallow.shape, (2, 4, h_lat, w_lat))


if __name__ == "__main__":
    unittest.main()
