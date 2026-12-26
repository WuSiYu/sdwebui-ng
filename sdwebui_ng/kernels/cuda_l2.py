"""RTX 5090 (96MB L2) CUDA L2 Cache Persistence Pinning via cudaAccessPolicyWindow."""

from __future__ import annotations

import ctypes
from typing import Any

import torch

from sdwebui_ng.hardware import get_hardware_profile


# CUDA Runtime constants (CUDA 12.x ABI)
_CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE = 108
_CUDA_DEV_ATTR_ACCESS_POLICY_MAX_WINDOW_SIZE = 109
_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
_CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW = 1

_CUDA_ACCESS_PROPERTY_NORMAL = 0
_CUDA_ACCESS_PROPERTY_STREAMING = 1
_CUDA_ACCESS_PROPERTY_PERSISTING = 2


class _CudaAccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _CudaStreamAttrValue(ctypes.Union):
    _fields_ = [
        ("accessPolicyWindow", _CudaAccessPolicyWindow),
        ("_pad", ctypes.c_byte * 64),
    ]


class L2PersistenceManager:
    """Manages RTX 5090 L2 cache persistence windows on CUDA streams."""

    def __init__(self, device_id: int = 0, target_reserve_mb: int = 64) -> None:
        self.device_id = device_id
        self.supported = False
        self.max_persisting_bytes = 0
        self.max_window_bytes = 128 * 1024 * 1024
        self.reserved_bytes = 0
        self._libcudart: Any = None
        self._init_cudart(target_reserve_mb)

    def _init_cudart(self, target_reserve_mb: int) -> None:
        if not torch.cuda.is_available() or not get_hardware_profile().supports_l2_persistence:
            return
        for libname in ("libcudart.so.12", "libcudart.so"):
            try:
                self._libcudart = ctypes.CDLL(libname)
                break
            except OSError:
                continue
        if self._libcudart is None:
            return

        try:
            max_bytes = ctypes.c_int(0)
            rc = self._libcudart.cudaDeviceGetAttribute(
                ctypes.byref(max_bytes),
                ctypes.c_int(_CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE),
                ctypes.c_int(self.device_id),
            )
            if rc != 0 or max_bytes.value <= 0:
                self._libcudart.cudaGetLastError()
                return
            max_win = ctypes.c_int(0)
            rc_w = self._libcudart.cudaDeviceGetAttribute(
                ctypes.byref(max_win),
                ctypes.c_int(_CUDA_DEV_ATTR_ACCESS_POLICY_MAX_WINDOW_SIZE),
                ctypes.c_int(self.device_id),
            )
            if rc_w == 0 and max_win.value > 0:
                self.max_window_bytes = int(max_win.value)
            else:
                self._libcudart.cudaGetLastError()

            self.max_persisting_bytes = int(max_bytes.value)
            want = min(int(target_reserve_mb * 1024 * 1024), self.max_persisting_bytes)
            rc = self._libcudart.cudaDeviceSetLimit(
                ctypes.c_int(_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE),
                ctypes.c_size_t(want),
            )
            if rc == 0:
                self.reserved_bytes = want
                self.supported = True
            else:
                self._libcudart.cudaGetLastError()
        except Exception:
            self.supported = False

    def pin_buffer_on_stream(
        self,
        tensor: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        hit_ratio: float = 1.0,
    ) -> bool:
        """Pin a contiguous GPU tensor/arena inside RTX 5090's L2 cache on a non-default CUDA stream."""
        if not self.supported or self._libcudart is None or not tensor.is_cuda:
            return False
        cuda_stream = (stream or torch.cuda.current_stream(tensor.device)).cuda_stream
        if not cuda_stream:
            # Default NULL stream (0) does not accept stream attributes in CUDA Runtime
            return False
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes <= 0 or self.reserved_bytes <= 0:
            return False
        window_bytes = min(nbytes, self.max_window_bytes)
        actual_ratio = min(max(float(hit_ratio), 0.01), 1.0)
        if window_bytes > self.reserved_bytes:
            actual_ratio = min(actual_ratio, float(self.reserved_bytes) / float(window_bytes))

        val = _CudaStreamAttrValue()
        val.accessPolicyWindow.base_ptr = ctypes.c_void_p(tensor.data_ptr())
        val.accessPolicyWindow.num_bytes = ctypes.c_size_t(window_bytes)
        val.accessPolicyWindow.hitRatio = ctypes.c_float(actual_ratio)
        val.accessPolicyWindow.hitProp = ctypes.c_int(_CUDA_ACCESS_PROPERTY_PERSISTING)
        val.accessPolicyWindow.missProp = ctypes.c_int(_CUDA_ACCESS_PROPERTY_STREAMING)

        rc = self._libcudart.cudaStreamSetAttribute(
            ctypes.c_void_p(cuda_stream),
            ctypes.c_int(_CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        )
        if rc != 0:
            self._libcudart.cudaGetLastError()
            return False
        return True

    def reset_stream_window(self, stream: torch.cuda.Stream | None = None) -> None:
        if not self.supported or self._libcudart is None:
            return
        cuda_stream = (stream or torch.cuda.current_stream(self.device_id)).cuda_stream
        if not cuda_stream:
            return
        val = _CudaStreamAttrValue()
        val.accessPolicyWindow.base_ptr = ctypes.c_void_p(0)
        val.accessPolicyWindow.num_bytes = ctypes.c_size_t(0)
        val.accessPolicyWindow.hitRatio = ctypes.c_float(0.0)
        val.accessPolicyWindow.hitProp = ctypes.c_int(_CUDA_ACCESS_PROPERTY_NORMAL)
        val.accessPolicyWindow.missProp = ctypes.c_int(_CUDA_ACCESS_PROPERTY_NORMAL)
        rc = self._libcudart.cudaStreamSetAttribute(
            ctypes.c_void_p(cuda_stream),
            ctypes.c_int(_CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        )
        if rc != 0:
            self._libcudart.cudaGetLastError()


GLOBAL_L2_MANAGER: L2PersistenceManager | None = None


def get_l2_manager() -> L2PersistenceManager:
    global GLOBAL_L2_MANAGER
    if GLOBAL_L2_MANAGER is None:
        GLOBAL_L2_MANAGER = L2PersistenceManager()
    return GLOBAL_L2_MANAGER
