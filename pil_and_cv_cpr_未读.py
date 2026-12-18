# -*- coding: utf-8 -*-
"""PIL / OpenCV 读图速度与内存对比（最简版，手动跑两次）

用法（VS Code 终端，选 dl 环境）：
    python pil_and_cv_cpr_未读.py pil 200
    python pil_and_cv_cpr_未读.py cv2 200

为什么要跑两次、开两个进程：
    同一进程里先 import PIL 再 import cv2，内存峰值会混在一起；
    分开跑，每次只加载一个库，测出来的峰值才是这个库自己的。

三个数字的含义：
    每张 ms   —— 解码一张 224×224 JPEG 的平均耗时（3 轮取中位数）
    张/秒     —— 1000 / 每张 ms
    峰值内存  —— 同时拿着 n 张解码图时，进程 working set 的峰值增量
"""

import ctypes
import glob
import os
import sys
import time

try:
    import numpy as np
except ModuleNotFoundError:
    print("这个解释器里没有 numpy：%s" % sys.executable)
    print("请先激活装有依赖的环境（例如 conda activate dl），再运行：")
    print("    python pil_and_cv_cpr_未读.py pil 200")
    raise SystemExit(2)

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_root():
    """找图片数据集根目录（里面要有 train/ 和 test/）"""
    cands = []
    env = os.environ.get("BUTTERFLY_DATASET")
    if env:
        cands.append(env)
    cands += [
        os.path.join(HERE, "competition", "dataset"),
        os.path.join(HERE, "dataset", "butterfly"),
        os.path.join(HERE, "butterfly"),
        os.path.join(HERE, "data", "butterfly"),
        os.path.join(os.getcwd(), "competition", "dataset"),
        os.path.join(os.getcwd(), "butterfly"),
    ]
    for c in cands:
        if os.path.isdir(os.path.join(c, "train")):
            return c
    return None


ROOT = _find_root()     # 图片根目录；也可用环境变量 BUTTERFLY_DATASET 指定

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def mem_bytes():
    """返回 (当前 working set, 峰值 working set)，单位字节。"""
    if os.name != "nt":            # 非 Windows 就用 0，时间仍可测
        return 0, 0

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    p = PMC()
    p.cb = ctypes.sizeof(p)
    # 注意：必须显式声明 argtypes，否则 64 位下 GetCurrentProcess() 的伪句柄 -1
    # 会被 ctypes 当成 32 位 int 传进去，调用静默失败、结构体全是 0。
    psapi = ctypes.windll.psapi
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    if not ok:
        raise OSError("GetProcessMemoryInfo 调用失败")
    return int(p.WorkingSetSize), int(p.PeakWorkingSetSize)


def load_one(path, lib):
    """读一张图，返回 (H,W,3) uint8 的 RGB 数组。"""
    if lib == "pil":
        from PIL import Image
        with Image.open(path) as im0:          # 只读头
            return np.array(im0.convert("RGB"), dtype=np.uint8)   # 这里才解码

    import cv2
    # 中文路径别用 cv2.imread，它会返回 None
    buf = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)   # OpenCV 默认 BGR，转成 RGB 才和 PIL 可比


def main():
    print("解释器: %s" % sys.executable)   # 出错时先看这行，确认用的是不是 dl 环境
    lib = (sys.argv[1] if len(sys.argv) > 1 else "pil").lower()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if lib == "cv2":
        try:
            import cv2
        except ModuleNotFoundError:
            print("当前解释器没有 OpenCV：%s" % sys.executable)
            print("请先 conda activate dl（或改用装好 OpenCV 的环境），再运行本脚本")
            raise SystemExit(2)
        cv2.setNumThreads(1)                   # 钉成单线程，和 PIL 才公平

    if not ROOT:
        raise SystemExit("没找到数据集（需要 train/ 子目录）。请把数据集放到 competition/dataset，"
                         "或设置环境变量 BUTTERFLY_DATASET 指向数据集根目录")
    files = sorted(glob.glob(os.path.join(ROOT, "train", "*", "*.jpg")))
    files = files[::max(1, len(files) // n)][:n]
    if not files:
        raise SystemExit("没找到图片，检查 ROOT: %s" % ROOT)

    for p in files[:10]:                       # 预热：吃掉库初始化/文件缓存的一次性开销
        load_one(p, lib)

    base = mem_bytes()[0]                      # 预热后的常驻内存，作为基线
    round_ms = []
    for _ in range(3):
        keep = []                              # 保留数组：模拟“同时拿着 n 张图”
        t0 = time.perf_counter()
        for p in files:
            keep.append(load_one(p, lib))
        round_ms.append((time.perf_counter() - t0) * 1000.0)

    per = sorted(ms / len(files) for ms in round_ms)
    ms = per[len(per) // 2]                    # 3 轮取中位数
    ws, peak = mem_bytes()
    arr_mb = keep[0].nbytes / 2**20            # 单张数组理论大小

    print("库: %s   图片: %d 张 %s" % (lib, len(files), keep[0].shape))
    print("每张耗时: %.3f ms   速度: %.0f 张/秒" % (ms, 1000.0 / ms))
    print("三轮: " + " / ".join("%.1f s" % (x / 1000.0) for x in round_ms))
    print("峰值内存增量: %.2f MB   (当前常驻 +%.2f MB, 单张数组 %.3f MB)"
          % ((peak - base) / 2**20, (ws - base) / 2**20, arr_mb))
    print("理论验证: n 张数组 = %.2f MB，峰值增量约为它的 ~1 倍说明没有额外大副本"
          % (arr_mb * len(files)))


if __name__ == "__main__":
    main()
