"""Exact A1111 RNG Parity (`GPU`, `CPU`, and `NV` Philox 4x32), Slerp Subseeds, and Batch Seed Advancement."""

from __future__ import annotations

import random

import numpy as np
import torch


_PHILOX_M = [0xD2511F53, 0xCD9E8D57]
_PHILOX_W = [0x9E3779B9, 0xBB67AE85]
_TWO_POW32_INV = np.array([2.3283064e-10], dtype=np.float32)
_TWO_POW32_INV_2PI = np.array([2.3283064e-10 * 6.2831855], dtype=np.float32)


class PhiloxGenerator:
    """Exact A1111 `rng_philox.Generator` portable NVidia Philox 4x32 RNG."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.offset = 0

    @staticmethod
    def _uint32(x: np.ndarray) -> np.ndarray:
        return x.view(np.uint32).reshape(-1, 2).transpose(1, 0)

    def _philox4_round(self, counter: np.ndarray, key: np.ndarray) -> None:
        v1 = self._uint32(counter[0].astype(np.uint64) * _PHILOX_M[0])
        v2 = self._uint32(counter[2].astype(np.uint64) * _PHILOX_M[1])
        counter[0] = v2[1] ^ counter[1] ^ key[0]
        counter[1] = v2[0]
        counter[2] = v1[1] ^ counter[3] ^ key[1]
        counter[3] = v1[0]

    def randn(self, shape: tuple[int, ...]) -> np.ndarray:
        n = 1
        for x in shape:
            n *= x
        counter = np.zeros((4, n), dtype=np.uint32)
        counter[0] = self.offset
        counter[2] = np.arange(n, dtype=np.uint32)
        self.offset += 1

        key_u64 = np.empty(n, dtype=np.uint64)
        key_u64.fill(self.seed)
        key = self._uint32(key_u64).copy()

        for _ in range(9):
            self._philox4_round(counter, key)
            key[0] = key[0] + np.uint32(_PHILOX_W[0])
            key[1] = key[1] + np.uint32(_PHILOX_W[1])
        self._philox4_round(counter, key)

        u = counter[0] * _TWO_POW32_INV + _TWO_POW32_INV / 2
        v = counter[1] * _TWO_POW32_INV_2PI + _TWO_POW32_INV_2PI / 2
        s = np.sqrt(-2.0 * np.log(u))
        r1 = (s * np.sin(v)).astype(np.float32)
        return r1.reshape(shape)


def resolve_seed(seed: int | None) -> int:
    if seed is None or int(seed) == -1:
        return random.randint(0, 2**32 - 1)
    return int(seed)


def slerp(val: float, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    low_norm = low / torch.norm(low, dim=1, keepdim=True)
    high_norm = high / torch.norm(high, dim=1, keepdim=True)
    dot = (low_norm * high_norm).sum(1)
    if dot.mean() > 0.9995:
        return low * val + high * (1.0 - val)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    return (torch.sin((1.0 - val) * omega) / so).unsqueeze(1) * low + (torch.sin(val * omega) / so).unsqueeze(1) * high


class ImageRNG:
    """Exact A1111 `modules/rng.py` ImageRNG reproducing identical initial & step latent noise."""

    def __init__(
        self,
        shape: tuple[int, int, int],
        seeds: list[int],
        device: torch.device,
        randn_source: str = "GPU",
        subseeds: list[int] | None = None,
        subseed_strength: float = 0.0,
        seed_resize_from_h: int = 0,
        seed_resize_from_w: int = 0,
        eta_noise_seed_delta: int = 0,
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]), int(shape[2]))
        self.seeds = [int(s) for s in seeds]
        self.device = device
        self.randn_source = randn_source.upper()
        self.subseeds = [int(s) for s in subseeds] if subseeds else None
        self.subseed_strength = float(subseed_strength)
        self.seed_resize_from_h = int(seed_resize_from_h)
        self.seed_resize_from_w = int(seed_resize_from_w)
        self.eta_noise_seed_delta = int(eta_noise_seed_delta)
        self.generators = [self._create_generator(s) for s in self.seeds]
        self.is_first = True

    def _create_generator(self, seed: int):
        if self.randn_source == "NV":
            return PhiloxGenerator(seed)
        gen_dev = torch.device("cpu") if (self.randn_source == "CPU" or self.device.type != "cuda") else self.device
        return torch.Generator(device=gen_dev).manual_seed(int(seed))

    def _randn_with_gen(self, shape: tuple[int, ...], gen, seed: int | None = None) -> torch.Tensor:
        if seed is not None and self.randn_source != "NV":
            torch.manual_seed(int(seed))
        if self.randn_source == "NV":
            g = gen if isinstance(gen, PhiloxGenerator) else PhiloxGenerator(seed or 0)
            return torch.asarray(g.randn(shape), device=self.device, dtype=torch.float32)
        gen_dev = torch.device("cpu") if (self.randn_source == "CPU" or self.device.type != "cuda") else self.device
        return torch.randn(shape, device=gen_dev, generator=gen, dtype=torch.float32).to(self.device)

    def first(self) -> torch.Tensor:
        noise_shape = (
            self.shape
            if self.seed_resize_from_h <= 0 or self.seed_resize_from_w <= 0
            else (self.shape[0], self.seed_resize_from_h // 8, self.seed_resize_from_w // 8)
        )
        xs: list[torch.Tensor] = []
        for i, (seed, gen) in enumerate(zip(self.seeds, self.generators)):
            subnoise = None
            if self.subseeds is not None and self.subseed_strength != 0.0:
                subseed = 0 if i >= len(self.subseeds) else self.subseeds[i]
                subnoise = self._randn_with_gen(noise_shape, self._create_generator(subseed), seed=subseed)

            if noise_shape != self.shape:
                noise = self._randn_with_gen(noise_shape, self._create_generator(seed), seed=seed)
            else:
                noise = self._randn_with_gen(self.shape, gen, seed=seed)

            if subnoise is not None:
                noise = slerp(self.subseed_strength, noise, subnoise)

            if noise_shape != self.shape:
                x = self._randn_with_gen(self.shape, gen, seed=seed)
                dx = (self.shape[2] - noise_shape[2]) // 2
                dy = (self.shape[1] - noise_shape[1]) // 2
                w = noise_shape[2] if dx >= 0 else noise_shape[2] + 2 * dx
                h = noise_shape[1] if dy >= 0 else noise_shape[1] + 2 * dy
                tx = max(dx, 0)
                ty = max(dy, 0)
                dx = max(-dx, 0)
                dy = max(-dy, 0)
                x[:, ty : ty + h, tx : tx + w] = noise[:, dy : dy + h, dx : dx + w]
                noise = x

            xs.append(noise)

        if self.eta_noise_seed_delta > 0:
            self.generators = [self._create_generator(s + self.eta_noise_seed_delta) for s in self.seeds]

        return torch.stack(xs).to(self.device)

    def next(self) -> torch.Tensor:
        if self.is_first:
            self.is_first = False
            return self.first()
        xs = [self._randn_with_gen(self.shape, gen) for gen in self.generators]
        return torch.stack(xs).to(self.device)
