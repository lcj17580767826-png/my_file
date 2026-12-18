# -*- coding: utf-8 -*-
"""
CUDA 基础设施：设备上下文、NVRTC 编译、显存管理、kernel 启动
"""
import ctypes

import numpy as np
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc


# =====================================================================
#  【1】自行编写的 CUDA kernel 源码
#  每加一个算子，就在这里加一段 __global__ 函数
# =====================================================================
KERNEL_SOURCES = {
    "relu": rb"""
extern "C" __global__ void relu_forward(const float* x, float* y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = x[i] > 0.0f ? x[i] : 0.0f;
    }
}
""",
}


class CudaEnv:
    """管理 CUDA 设备上下文与已编译的 kernel"""

    def __init__(self):
        err, = cu.cuInit(0)
        self._check(err, "cuInit")

        err, ndev = cu.cuDeviceGetCount()
        self._check(err, "cuDeviceGetCount")
        if ndev == 0:
            raise RuntimeError("没有找到 CUDA 设备")

        err, self.device = cu.cuDeviceGet(0)
        self._check(err, "cuDeviceGet")

        err, name = cu.cuDeviceGetName(128, self.device)
        self.device_name = name.rstrip(b"\x00 ").decode()

        err, major = cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            self.device)
        err, minor = cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            self.device)
        self.sm_major, self.sm_minor = major, minor

        # 用主上下文：不需要自己 Create/Destroy，进程内共享
        err, self.context = cu.cuDevicePrimaryCtxRetain(self.device)
        self._check(err, "cuDevicePrimaryCtxRetain")
        err, = cu.cuCtxSetCurrent(self.context)
        self._check(err, "cuCtxSetCurrent")

        self._functions = {}   # 算子名 -> CUfunction 句柄
        self._modules = []     # 保持模块引用，防止被回收

    # ---------------------------------------------------------------
    @staticmethod
    def _check(err, what):
        if int(err) != 0:
            raise RuntimeError("%s 失败: %s" % (what, err))

    @property
    def arch(self):
        return "sm_%d%d" % (self.sm_major, self.sm_minor)

    # ---------------------------------------------------------------
    def compile(self, source, module_name):
        """把 CUDA C 源码编译成 CUBIN 并加载到当前上下文

        为什么用 CUBIN 而不是 PTX：
            NVRTC 版本可能比显卡驱动新，生成的 PTX 版本号会超过驱动支持范围，
            加载时报 CUDA_ERROR_UNSUPPORTED_PTX_VERSION。
            直接编译成 CUBIN（SASS 机器码）就绕过了 PTX 版本协商。
        """
        err, prog = nvrtc.nvrtcCreateProgram(
            source, module_name.encode(), 0, [], [])
        self._check(err, "nvrtcCreateProgram")

        opts = [
            ("--gpu-architecture=" + self.arch).encode(),
            b"--std=c++17",
        ]
        err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)

        # 编译日志（失败时非常有用）
        _, log_size = nvrtc.nvrtcGetProgramLogSize(prog)
        log_text = ""
        if log_size > 1:
            logbuf = b" " * log_size
            nvrtc.nvrtcGetProgramLog(prog, logbuf)
            log_text = logbuf.decode(errors="replace").strip("\x00").strip()

        if int(err) != 0:
            raise RuntimeError("NVRTC 编译失败: %s\n%s" % (err, log_text))

        err, cubin_size = nvrtc.nvrtcGetCUBINSize(prog)
        self._check(err, "nvrtcGetCUBINSize")
        cubin = b" " * cubin_size
        nvrtc.nvrtcGetCUBIN(prog, cubin)

        err, module = cu.cuModuleLoadData(cubin)
        self._check(err, "cuModuleLoadData")
        self._modules.append(module)
        return module

    def function(self, op_name, func_name):
        """取（必要时先编译）某个算子对应的 kernel 函数句柄"""
        if op_name not in self._functions:
            module = self.compile(KERNEL_SOURCES[op_name], op_name + ".cu")
            err, func = cu.cuModuleGetFunction(module, func_name.encode())
            self._check(err, "cuModuleGetFunction " + func_name)
            self._functions[op_name] = func
        return self._functions[op_name]

    # ---------------------------------------------------------------
    def malloc(self, nbytes):
        err, ptr = cu.cuMemAlloc(nbytes)
        self._check(err, "cuMemAlloc")
        return ptr

    def free(self, ptr):
        cu.cuMemFree(ptr)

    def htod(self, dst, src_array):
        err, = cu.cuMemcpyHtoD(dst, src_array.ctypes.data, src_array.nbytes)
        self._check(err, "cuMemcpyHtoD")

    def dtoh(self, dst_array, src):
        err, = cu.cuMemcpyDtoH(dst_array.ctypes.data, src, dst_array.nbytes)
        self._check(err, "cuMemcpyDtoH")

    def sync(self):
        err, = cu.cuCtxSynchronize()
        self._check(err, "cuCtxSynchronize")

    def launch(self, func, grid, block, holders):
        """启动 kernel

        holders: 与 kernel 形参一一对应的 ctypes 对象，必须自己按类型构造
                 - 设备指针：ctypes.c_void_p(int(ptr))   ← 64 位，不能用 c_int！
                 - 整型参数：ctypes.c_int(n)
        """
        params = (ctypes.c_void_p * len(holders))(*[
            ctypes.cast(ctypes.pointer(h), ctypes.c_void_p) for h in holders
        ])

        err, = cu.cuLaunchKernel(
            func, grid, 1, 1, block, 1, 1, 0, 0, params, 0)
        self._check(err, "cuLaunchKernel")


# 全局单例：整个进程只初始化一次设备与上下文
_ENV = None


def env():
    global _ENV
    if _ENV is None:
        _ENV = CudaEnv()
    return _ENV


def is_available():
    try:
        env()
        return True
    except Exception:
        return False
