# -*- coding: utf-8 -*-
"""自己实现的 im2col / col2im（NCHW 布局，纯 numpy 下标运算，不调用任何卷积/池化 API）

为什么需要这两个函数
--------------------
卷积的每个输出位置都要取输入的一个 FH×FW 小窗口，窗口之间大量重叠，逐点用
Python 循环算很慢。im2col 把所有窗口按固定顺序摊平成矩阵的一行，之后一次矩阵
乘法就完成整层卷积；col2im 是它的反向——把每个窗口拿到的梯度加回原图对应位置。

约定（和 common/util.py 完全一致，所以可以直接替换）
---------------------------------------------------
    x      : (N, C, H, W)
    im2col : 返回 (N*OH*OW, C*FH*FW)，行号 = (n, oh, ow)，列号 = (c, fh, fw)
    col2im : (N*OH*OW, C*FH*FW) -> (N, C, H, W)，重叠处按元素累加

    OH = (H + 2*pad - FH) // stride + 1
    OW = (W + 2*pad - FW) // stride + 1

行号里 N、OH、OW 在前，列号里 C、FH、FW 在后，这个顺序必须和卷积核
W.reshape(FN, -1) 的顺序一致，否则矩阵乘法对不上。
"""
import numpy as np


def im2col(x, fh, fw, stride=1, pad=0):
    """把每个卷积窗口摊平成一行：(N,C,H,W) -> (N*OH*OW, C*FH*FW)"""
    n, c, h, w = x.shape
    oh = (h + 2 * pad - fh) // stride + 1
    ow = (w + 2 * pad - fw) // stride + 1

    # 只在 H、W 两个方向补零；补完之后每个窗口都能完整取到
    if pad:
        xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    else:
        xp = x

    # 先按 (N, C, FH, FW, OH, OW) 填，最后统一 transpose，写起来最直观
    col = np.empty((n, c, fh, fw, oh, ow), dtype=x.dtype)
    for y in range(fh):
        y_end = y + stride * oh
        for xx in range(fw):
            x_end = xx + stride * ow
            # 第 (y, xx) 个核位置，在整张图上按 stride 跳着取
            col[:, :, y, xx, :, :] = xp[:, :, y:y_end:stride, xx:x_end:stride]

    # 把 (N, OH, OW) 排到前面、(C, FH, FW) 排到后面，再摊成二维
    return col.transpose(0, 4, 5, 1, 2, 3).reshape(n * oh * ow, c * fh * fw)


def col2im(col, x_shape, fh, fw, stride=1, pad=0):
    """im2col 的反向：(N*OH*OW, C*FH*FW) -> (N,C,H,W)，重叠的像素要累加"""
    n, c, h, w = x_shape
    oh = (h + 2 * pad - fh) // stride + 1
    ow = (w + 2 * pad - fw) // stride + 1

    # 还原成六维，并把轴顺序换回 (N, C, FH, FW, OH, OW)
    col = col.reshape(n, oh, ow, c, fh, fw).transpose(0, 3, 4, 5, 1, 2)

    # 画布比 H+2*pad 多留 stride-1，因为切片终点可能正好顶到边界外一格
    img = np.zeros((n, c, h + 2 * pad + stride - 1, w + 2 * pad + stride - 1),
                   dtype=col.dtype)
    for y in range(fh):
        y_end = y + stride * oh
        for xx in range(fw):
            x_end = xx + stride * ow
            # 同一个像素被多个窗口覆盖时梯度要相加，所以这里是 +=
            img[:, :, y:y_end:stride, xx:x_end:stride] += col[:, :, y, xx, :, :]

    # 把 padding 裁掉
    return img[:, :, pad:pad + h, pad:pad + w]


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common.util import im2col as ref_im2col, col2im as ref_col2im

    rng = np.random.RandomState(0)
    x = rng.rand(2, 3, 8, 8).astype(np.float32)

    print("== 1. 形状 ==")
    col = im2col(x, 3, 3, 1, 1)
    print("  im2col (2,3,8,8), 3x3, pad=1 ->", col.shape, "应为 (128, 27)")
    print("  col2im 还原 ->", col2im(col, x.shape, 3, 3, 1, 1).shape, "应为", x.shape)

    print("== 2. 往返：stride=1,pad=0 时每个像素被覆盖的次数看位置（角上少、中间多）==")

    def cover(n, f):
        i = np.arange(n)
        return np.minimum(np.minimum(f, i + 1), n - i)

    expect = np.outer(cover(8, 3), cover(8, 3)).astype(np.float32)   # (H,W) 的覆盖次数
    got = col2im(im2col(x, 3, 3, 1, 0), x.shape, 3, 3, 1, 0)
    err = float(np.abs(got - x * expect).max())
    print("  max|col2im(im2col(x)) - x*覆盖率| =", err)
    assert err < 1e-4, "往返检查失败，八成是 transpose 轴顺序错了"

    print("== 3. 和 common/util 逐元素对拍 ==")
    for fh, fw, st, pd in [(3, 3, 1, 0), (3, 3, 1, 1), (3, 3, 2, 0), (3, 3, 2, 1),
                           (5, 5, 1, 2), (3, 2, 1, 1), (2, 2, 2, 0)]:
        a = im2col(x, fh, fw, st, pd)
        b = col2im(a, x.shape, fh, fw, st, pd)
        ra = ref_im2col(x, fh, fw, st, pd)
        rb = ref_col2im(ra, x.shape, fh, fw, st, pd)
        same_col = np.array_equal(a, ra)
        same_back = np.array_equal(b, rb)
        print("  f=%dx%d stride=%d pad=%d  col%s  im2col一致=%s col2im一致=%s"
              % (fh, fw, st, pd, a.shape, same_col, same_back))
        assert same_col and same_back, "与 common/util 不一致"

    print("== 4. 第 0 行是不是左上角那个窗口 ==")
    idx = np.arange(2 * 3 * 8 * 8, dtype=np.float32).reshape(2, 3, 8, 8)
    c0 = im2col(idx, 3, 3, 1, 0)[0]          # 第 0 行 = (n=0, oh=0, ow=0)
    win = idx[0, :, 0:3, 0:3].reshape(-1)    # 左上角 3x3，按 (c, fh, fw) 摊平
    print("  一致:", np.array_equal(c0, win))

    print("\n全部通过")
