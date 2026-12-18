# -*- coding: utf-8 -*-
"""验证 CudaConvolution(NCHW) 与 test2 里的 Convolution 数值一致"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from simple_convnet import Convolution          # noqa: E402
from cuda_conv_nchw import CudaConvolution, cuda_conv_available   # noqa: E402


def check(shape, F, k, stride, pad, seed=0):
    rng = np.random.default_rng(seed)
    N, C, H, W = shape
    w = rng.standard_normal((F, C, k, k)).astype(np.float32)
    b = rng.standard_normal(F).astype(np.float32)
    x = rng.standard_normal(shape).astype(np.float32)
    oh = (H + 2 * pad - k) // stride + 1
    ow = (W + 2 * pad - k) // stride + 1
    dout = rng.standard_normal((N, F, oh, ow)).astype(np.float32)

    cpu = Convolution(w.copy(), b.copy(), stride, pad)
    gpu = CudaConvolution(w.copy(), b.copy(), stride, pad)

    yc = cpu.forward(x)
    yg = gpu.forward(x)
    dxc = cpu.backward(dout)
    dxg = gpu.backward(dout)

    err = {
        "y": float(np.abs(yc - yg).max()),
        "dx": float(np.abs(dxc - dxg).max()),
        "dw": float(np.abs(cpu.dw - gpu.dw).max()),
        "db": float(np.abs(cpu.db - gpu.db).max()),
    }
    ok = all(v < 1e-4 for v in err.values())
    print("shape=%s F=%d k=%d stride=%d pad=%d -> %s"
          % (shape, F, k, stride, pad, "OK" if ok else "FAIL"))
    print("   误差: y=%.2e dx=%.2e dw=%.2e db=%.2e"
          % (err["y"], err["dx"], err["dw"], err["db"]))
    return ok


def main():
    print("CUDA 可用:", cuda_conv_available())
    if not cuda_conv_available():
        sys.exit(1)

    allok = True
    allok &= check((2, 3, 8, 8), 4, 3, 1, 1)
    allok &= check((2, 3, 8, 8), 4, 3, 1, 0)
    allok &= check((2, 2, 9, 9), 3, 3, 2, 1)
    allok &= check((2, 4, 16, 16), 6, 3, 1, 1)

    print()
    print("全部通过" if allok else "存在不一致")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
