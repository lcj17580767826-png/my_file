# -*- coding: utf-8 -*-
"""三个手写kernel，略简cuda，可用于加速
im2col_nchw   (N,C,H,W) -> (N*OH*OW, C*FH*FW)
     gemm          矩阵乘（带转置开关 + 可选偏置）
     col2im_nchw   (N*OH*OW, C*FH*FW) -> (N,C,H,W)
"""
import ctypes     ###生成c类型参数###
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from cuda_accel import kernels as _k          # noqa: E402

BLOCK = 256     ###每个thread 用256个线程###


def _p(ptr):
    """设备指针 -> ctypes 参数（必须 64 位）"""
    """防止截断地址，32位会被截断###"""
    return ctypes.c_void_p(int(ptr))


def _i(v):
    """整型参数 -> ctypes 参数"""      
    return ctypes.c_int(int(v))


def cuda_conv_available():
    return _k.is_available()


# =====================================================================
#  CUDA C 源码
# =====================================================================
###NVRTC需要二进制字节流编译，“b”###
###global代表从主机调用，在gpu上执行的kernel入口###
_IM2COL_SRC = rb"""     
extern "C" __global__ void im2col_nchw(
    const float* __restrict__ x, float* __restrict__ col,
    int N, int C, int H, int W,
    int FH, int FW, int stride, int pad,
    int OH, int OW)
{
    int total = N * OH * OW * C * FH * FW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int t = idx;       // t = (((((n)*OH + oh)*OW + ow)*C + c)*FH + fh)*FW + fw
    int fw = t % FW; t /= FW;
    int fh = t % FH; t /= FH;
    int c  = t % C;  t /= C;
    int ow = t % OW; t /= OW;
    int oh = t % OH; t /= OH;
    int n  = t;

    int ih = oh * stride - pad + fh;
    int iw = ow * stride - pad + fw;
    float v = 0.0f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        v = x[((n * C + c) * H + ih) * W + iw];
    }
    col[idx] = v;   // write value to this window slot
}
"""

_GEMM_SRC = rb"""
extern "C" __global__ void gemm(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    int transA, int transB,     // whether A/B is transposed
    const float* __restrict__ bias)
{
    int total = M * N;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int n = idx % N;
    int m = idx / N;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = transA ? A[k * M + m] : A[m * K + k];
        float b = transB ? B[n * K + k] : B[k * N + n];
        acc += a * b;
    }
    if (bias != 0) acc += bias[n];
    C[idx] = acc;  // output buffer C (different from the const C above)
}
"""

_COL2IM_SRC = rb"""
extern "C" __global__ void col2im_nchw(
    const float* __restrict__ dcol, float* __restrict__ dx,
    int N, int C, int H, int W,
    int FH, int FW, int stride, int pad,
    int OH, int OW)
{
    int total = N * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int t = idx;
    int w = t % W; t /= W;
    int h = t % H; t /= H;
    int c = t % C; t /= C;
    int n = t;

    int K = C * FH * FW;
    float acc = 0.0f;
    for (int fh = 0; fh < FH; ++fh) {
        int ih = h + pad - fh;
        if (ih < 0 || ih % stride != 0) continue;
        int oh = ih / stride;
        if (oh >= OH) continue;
        for (int fw = 0; fw < FW; ++fw) {
            int iw = w + pad - fw;
            if (iw < 0 || iw % stride != 0) continue;
            int ow = iw / stride;
            if (ow >= OW) continue;
            int p = (n * OH + oh) * OW + ow;
            acc += dcol[p * K + (c * FH + fh) * FW + fw];
        }
    }
    dx[idx] = acc;
}
"""

_k.KERNEL_SOURCES["im2col_nchw"] = _IM2COL_SRC
_k.KERNEL_SOURCES["gemm_nchw"] = _GEMM_SRC
_k.KERNEL_SOURCES["col2im_nchw"] = _COL2IM_SRC


# =====================================================================
#  CudaConvolution：接口与 test2 里的 Convolution 一致
# =====================================================================
class CudaConvolution:
    def __init__(self, w, b, stride=1, pad=0):
        self.w = w
        self.b = b
        self.stride = stride
        self.pad = pad
        self.db = None
        self.dw = None
        self.col = None
        self.col_w = None
        self.x = None
        self._dev = None

    def _release(self):
        if self._dev is not None:
            e = _k.env()
            e.free(self._dev["d_col"])
            e.free(self._dev["d_w"])
            self._dev = None

    # -------------------------------------------------------------
    def forward(self, x):
        e = _k.env()
        self._release()

        x = np.ascontiguousarray(x, dtype=np.float32)
        FN, C, FH, FW = self.w.shape
        N, C2, H, W = x.shape
        s, p = self.stride, self.pad
        out_h = (H + 2 * p - FH) // s + 1
        out_w = (W + 2 * p - FW) // s + 1
        P = N * out_h * out_w
        K = C * FH * FW

        wc = np.ascontiguousarray(self.w, dtype=np.float32)
        bc = np.ascontiguousarray(self.b, dtype=np.float32)

        d_x = e.malloc(x.nbytes)
        d_w = e.malloc(wc.nbytes)
        d_b = e.malloc(bc.nbytes)
        d_col = e.malloc(P * K * 4)
        d_out = e.malloc(P * FN * 4)
        try:
            e.htod(d_x, x) ###???###   htod 就是 Host to Device，
            ###把主机（CPU）内存里的 numpy 数组拷贝到 GPU 显存。
            e.htod(d_w, wc)
            e.htod(d_b, bc)

            f_im = e.function("im2col_nchw", "im2col_nchw")
            total = P * K
            e.launch(f_im, (total + BLOCK - 1) // BLOCK, BLOCK, [
                _p(d_x), _p(d_col), _i(N), _i(C), _i(H), _i(W),
                _i(FH), _i(FW), _i(s), _i(p), _i(out_h), _i(out_w)])

            f_gm = e.function("gemm_nchw", "gemm")
            total2 = P * FN
            e.launch(f_gm, (total2 + BLOCK - 1) // BLOCK, BLOCK, [
                _p(d_col), _p(d_w), _p(d_out),
                _i(P), _i(FN), _i(K), _i(0), _i(1), _p(d_b)])

            out = np.empty((P, FN), dtype=np.float32)
            e.sync()
            e.dtoh(out, d_out)
        finally:
            e.free(d_x)
            e.free(d_b)
            e.free(d_out)

        self.x = x
        self._dev = dict(d_col=d_col, d_w=d_w, N=N, C=C, H=H, W=W,
                         FH=FH, FW=FW, s=s, p=p, out_h=out_h, out_w=out_w,
                         P=P, K=K, FN=FN)
        self.col_w = self.w.reshape(FN, -1).T
        return out.reshape(N, out_h, out_w, FN).transpose(0, 3, 1, 2)

    # -------------------------------------------------------------
    def backward(self, dout):
        e = _k.env()
        dv = self._dev
        if dv is None:
            raise RuntimeError("CudaConvolution.backward: 没有前向缓存，请先 forward")

        N, C, H, W = dv["N"], dv["C"], dv["H"], dv["W"]
        FH, FW = dv["FH"], dv["FW"]
        s, p = dv["s"], dv["p"]
        out_h, out_w = dv["out_h"], dv["out_w"]
        P, K, FN = dv["P"], dv["K"], dv["FN"]

        d = np.ascontiguousarray(dout.transpose(0, 2, 3, 1)).reshape(P, FN)
        ###连续数组 reshape 结果会错，所以先拷成连续；
        d_d = e.malloc(d.nbytes)
        d_dw = e.malloc(FN * K * 4)
        d_dcol = e.malloc(P * K * 4)
        d_dx = e.malloc(N * C * H * W * 4)
        try:
            e.htod(d_d, d)
            f_gm = e.function("gemm_nchw", "gemm")

            # dW = d^T @ col   -> (FN, K)
            e.launch(f_gm, (FN * K + BLOCK - 1) // BLOCK, BLOCK, [
                _p(d_d), _p(dv["d_col"]), _p(d_dw),
                _i(FN), _i(K), _i(P), _i(1), _i(0), _p(0)])

            # dcol = d @ W     -> (P, K)
            e.launch(f_gm, (P * K + BLOCK - 1) // BLOCK, BLOCK, [
                _p(d_d), _p(dv["d_w"]), _p(d_dcol),
                _i(P), _i(K), _i(FN), _i(0), _i(0), _p(0)])

            # dx = col2im(dcol) -> (N, C, H, W)
            f_c2 = e.function("col2im_nchw", "col2im_nchw")
            total = N * C * H * W
            e.launch(f_c2, (total + BLOCK - 1) // BLOCK, BLOCK, [
                _p(d_dcol), _p(d_dx), _i(N), _i(C), _i(H), _i(W),
                _i(FH), _i(FW), _i(s), _i(p), _i(out_h), _i(out_w)])

            dW = np.empty((FN, K), dtype=np.float32)
            dx = np.empty((N, C, H, W), dtype=np.float32)
            e.sync()
            e.dtoh(dW, d_dw)
            e.dtoh(dx, d_dx)

            self.db = d.sum(axis=0)
            self.dw = dW.reshape(FN, C, FH, FW)
            return dx
        finally:
            e.free(d_d)
            e.free(d_dw)
            e.free(d_dcol)
            e.free(d_dx)
            self._release()
