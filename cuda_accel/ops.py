# -*- coding: utf-8 -*-
"""
算子层：模型代码只调用这里的函数，不直接碰 CUDA 细节
"""
import ctypes

import numpy as np

from . import kernels

_BACKEND = "cpu"
BLOCK = 256


def cuda_available():
    return kernels.is_available()


def set_backend(name):
    global _BACKEND
    if name not in ("cpu", "cuda"):
        raise ValueError("backend 只能是 'cpu' 或 'cuda'")
    if name == "cuda" and not kernels.is_available():
        raise RuntimeError(
            "CUDA 不可用：请确认有 NVIDIA 显卡、驱动正常，"
            "且环境里装了 cuda-python 与 nvidia-cuda-nvrtc-cu12")
    _BACKEND = name


def get_backend():
    return _BACKEND


# =====================================================================
#  ReLU
# =====================================================================
def relu(x):
    """逐元素 ReLU：y = max(x, 0)"""
    if _BACKEND == "cuda":
        return _relu_cuda(x)
    return np.maximum(0.0, x)


def _relu_cuda(x):
    env = kernels.env()
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty_like(x)
    n = int(x.size)
    nbytes = x.nbytes

    d_x = env.malloc(nbytes)
    d_y = env.malloc(nbytes)
    try:
        env.htod(d_x, x)
        func = env.function("relu", "relu_forward")
        grid = (n + BLOCK - 1) // BLOCK
        env.launch(func, grid, BLOCK, [
            ctypes.c_void_p(int(d_x)),
            ctypes.c_void_p(int(d_y)),
            ctypes.c_int(n),
        ])
        env.sync()
        env.dtoh(y, d_y)
    finally:
        env.free(d_x)
        env.free(d_y)
    return y


# =====================================================================
#  给性能测试用的底层接口（数据已在显存，不重复搬运）
# =====================================================================
def relu_device(d_x, d_y, n):
    env = kernels.env()
    func = env.function("relu", "relu_forward")
    grid = (n + BLOCK - 1) // BLOCK
    env.launch(func, grid, BLOCK, [
        ctypes.c_void_p(int(d_x)),
        ctypes.c_void_p(int(d_y)),
        ctypes.c_int(int(n)),
    ])
    env.sync()
