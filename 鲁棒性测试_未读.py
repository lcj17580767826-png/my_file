# -*- coding: utf-8 -*-
import os                      
import sys                     
import time                    
import numpy as np             
from PIL import Image, ImageFilter  

HERE = os.path.dirname(os.path.abspath(__file__))  
if HERE not in sys.path:
    sys.path.insert(0, HERE)                     # 把本文件所在目录加进搜索路径，下面两行才能 import
##r 是 raw string（原始字符串）前缀，意思是“这个字符串里的反斜杠不是转义符，就是普通字符”
from simple_convnet import load_network       # 读取权重、得到网络对象
from dataset.butterfly import load_butterfly  # 读图片数据集

CKPT = os.path.join(HERE, "test_params.npz")        # 权重文件（96x96 模型训练结束后保存）
SIZE = 96          # 图片边长，与 test2.py 的 96x96 保持一致（旧权重是 64 时改回 64）
BATCH = 100        # 每次送多少张进网络；内存不够就改小
VAL_RATIO = 0.2    # 验证集比例，必须和训练时一致
SEED = 42          # 切验证集的随机种子，必须和训练时一致

assert os.path.exists(CKPT), "找不到 %s，请先训练并保存权重" % CKPT


# ---------------------------------------------------------------- 4 种干扰
def noise(x, sigma, rng):
    # """加高斯噪声：sigma 越大越糊。结果裁回 0~1。"""
    return np.clip(x + rng.normal(0, sigma, x.shape).astype(np.float32), 0, 1)
    # rng.normal(0, sigma, x.shape) 生成均值为 0、标准差为 sigma 的正态分布随机数，形状与 x 相同


def blur(x, r, rng=None):
    """高斯模糊：r 越大越模糊。逐张交给 PIL 处理。"""
    out = np.empty_like(x)                        # 准备一个同样形状的空数组
    for i in range(len(x)):              ##变gbr##         # 一张一张处理
        pic = Image.fromarray((x[i].transpose(1, 2, 0) * 255).astype(np.uint8))  # 变图片
        ##而 PIL、OpenCV、matplotlib 的 imshow 用的是 HWC。所以只在“可视化/存图”这一刻转一次，训练全程保持 CHW。
        pic = pic.filter(ImageFilter.GaussianBlur(r))                            # 模糊
        out[i] = np.asarray(pic, np.float32).transpose(2, 0, 1) / 255.0          # 变回数组
    return out


def brightness(x, k, rng=None):
    """调亮度：整体乘以 k。k<1 变暗，k>1 变亮。"""
    return np.clip(x * k, 0, 1) ##再次压缩，防止亮度出现大于1的值


def contrast(x, a, rng=None):
    """调对比度：像素以 0.5 为中心缩放。a<1 变灰，a>1 更锐利。"""
    return np.clip((x - 0.5) * a + 0.5, 0, 1)


def gray(x, _=None, rng=None):
    """转灰度：三个通道取平均，再复制回 3 通道（形状必须不变）。"""
    g = x.mean(axis=1, keepdims=True)             # (N,3,H,W) -> (N,1,H,W)
    return np.repeat(g, x.shape[1], axis=1)       # (N,1,H,W) -> (N,3,H,W)


# 每一行 =（名字，干扰函数，参数）。想加一组就照抄一行改参数。
CASES = [
    ("噪声 σ=0.05", noise, 0.05),
    ("模糊 r=1.0", blur, 1.0),
    ("模糊 r=2.0", blur, 2.0),
    ("亮度 *0.7", brightness, 0.7),
    ("亮度 *1.3", brightness, 1.3),
    ("对比度 *0.7", contrast, 0.7),
    ("对比度 *1.3", contrast, 1.3),
    ("灰度", gray, None),
]


# ---------------------------------------------------------------- 工具函数
def trace(net, x):
    """把一批图送进网络，逐层记下输出，返回 {层名: 输出数组}。"""
    outs = {}                                     # 存每一层的输出
    h = x              ###赋值，防止污染原数据#     # 当前数据，一开始就是输入
    for name, layer in net.layers.items():        # 按顺序过每一层
        if hasattr(layer, "training"):
            layer.training = False                # BN 用训练时存的均值方差；Dropout 关闭
        h = layer.forward(h)                      # 前向一层
        outs[name] = h                            # 记下来
    return outs


def row_norm(a):
    """把每张图的输出摊平成一维，求长度（L2 范数）。""" ##相当于flatten##
    return np.linalg.norm(a.reshape(len(a), -1), axis=1)



# ---------------------------------------------------------------- 主流程
def main():
    t0 = time.time()                              # 开始计时

    # 1. 读数据，切出验证集（和 test2.py 的切法完全一样）
    (x_tr, t_tr), _ = load_butterfly(normalize=True, one_hot_label=True,
                                     flatten=False, size=SIZE)   # 返回 NCHW 的 [0,1] 图片
    rng = np.random.RandomState(SEED)             # 固定种子，保证每次切得一样
    perm = rng.permutation(len(x_tr))             # 打乱所有下标
    n_val = int(len(x_tr) * VAL_RATIO)            # 验证集有多少张
    idx = perm[:n_val]        ##获取打乱后的验证集的索引##   # 取前 20% 当验证集
    x_val = np.ascontiguousarray(x_tr[idx]).astype(np.float32)  # 验证集图片 (N,3,64,64)
    y_val = t_tr[idx].argmax(axis=1)              # one-hot 变回类别数字 (N,)
    del x_tr                                      # 训练集用不到了，释放内存

    # 2. 加载权重
    net = load_network(CKPT)                      # 从 npz 读出参数，建好网络
    names = list(net.layers.keys())               # 层名列表，顺序就是前向顺序
    n_case = len(CASES)                           # 干扰组数

    # 3. 准备累加器（存“平方和”，最后再开方，数值更稳）
    drift_sq = np.zeros((n_case, len(names)))     # 每层：Σ‖扰动后-干净‖²
    clean_sq = np.zeros((n_case, len(names)))     # 每层：Σ‖干净‖²
    din_sq = np.zeros(n_case)                     # 输入：Σ‖扰动图-原图‖²
    xin_sq = np.zeros(n_case)                     # 输入：Σ‖原图‖²
    correct = np.zeros(n_case, dtype=np.int64)    # 每组干扰答对多少张
    clean_correct = 0                             # 不加干扰时答对多少张

    # 4. 一批一批地跑
    for bi in range(0, len(x_val), BATCH):        # bi 是这一批的起始下标
        xb = x_val[bi:bi + BATCH]                 # 这一批的图
        yb = y_val[bi:bi + BATCH]                 # 这一批的答案

        acts0 = trace(net, xb)                    # 干净图前向一次，留下每层输出
        clean_correct += int((acts0["Affine2"].argmax(1) == yb).sum())  # 末层输出取最大 = 预测
        ##计算干净图片的正确张数##

        for ci, (cname, fn, param) in enumerate(CASES):   # 挨个试每种干扰
            prng = np.random.RandomState(1000 + ci)       # 每组干扰用自己的固定种子
            xp = fn(xb, param, prng)                      # 生成被干扰的图
            acts = trace(net, xp)                         # 被干扰的图前向一次

            din_sq[ci] += float((row_norm(xp - xb) ** 2).sum())   # 输入改了多少
            xin_sq[ci] += float((row_norm(xb) ** 2).sum())        # 原图本身多大
            correct[ci] += int((acts["Affine2"].argmax(1) == yb).sum())  # 这组答对多少

            for li, name in enumerate(names):                     # 逐层比较
                d = acts[name] - acts0[name]                      # 这层输出被改了多少
                drift_sq[ci, li] += float((row_norm(d) ** 2).sum())
                clean_sq[ci, li] += float((row_norm(acts0[name]) ** 2).sum())

        print("  已处理 %4d / %d 张  (%.0f 秒)" % (min(bi + BATCH, len(x_val)),
                                                 len(x_val), time.time() - t0),
              end="\r", flush=True)                   # 进度，同一行刷新
        ##flush=True使得print后可立刻输出，不缓存在缓冲区，\r表示不换行，下一行输出覆盖当行##
    print()                                           # 换行，别让后面的输出接在进度后面

    # 5. 把累加结果换算成“相对漂移”和“放大倍数”
    n = len(x_val)                                    # 总共多少张
    acc = correct / n                                 # 每组干扰的准确率
    clean_acc = clean_correct / n                     # 干净准确率
    din = np.sqrt(din_sq / (xin_sq + 1e-12))          # 输入被改动的相对大小
    drift = np.sqrt(drift_sq / (clean_sq + 1e-12))    # 每层输出被改动的相对大小
    amp = drift / (din[:, None] + 1e-12)              # 放大倍数 = 输出改动 / 输入改动

    jump = np.ones_like(amp)                          # 增量放大：这一层比上一层又放大了几倍
    jump[:, 0] = amp[:, 0]                            # 第一层就是它自己
    jump[:, 1:] = amp[:, 1:] / (amp[:, :-1] + 1e-12)  # 后面的层除以前一层，计算层之间的相对倍数
    ###***###

    # 6. 打印准确率表，并存 CSV
    print("\n========== 表 1  准确率 ==========")
    print("%-14s %10s %10s" % ("干扰", "accuracy", "相对干净"))
    print("%-14s %10.4f %10s" % ("原始", clean_acc, "—"))
    rows = [("原始", clean_acc, 0.0)]                 # 先放干净那一行
    for ci, (cname, _, _) in enumerate(CASES):        # 再放每组干扰
        d = acc[ci] - clean_acc                       # 和干净差多少
        print("%-14s %10.4f %+10.4f" % (cname, acc[ci], d))
        rows.append((cname, acc[ci], d))

    with open(os.path.join(HERE, "robustness_accuracy.csv"), "w",
              encoding="utf-8-sig") as f:             # utf-8-sig 让 Excel 不亂码
        f.write("perturbation,accuracy,delta\n")      # 表头
        for name, a, d in rows:                       # 一行一组
            f.write("%s,%.4f,%.4f\n" % (name, a, d))

    # 7. 打印“每种干扰放大最猛的一层”
    print("\n========== 表 2  每种干扰放大最猛的一层 ==========")
    for ci, (cname, _, _) in enumerate(CASES):        # 每行一组干扰
        li = int(np.argmax(jump[ci]))                 # 找 jump 最大的层
        print("  %-14s -> %-8s  jump=%.2f，累计 %.2f"
              % (cname, names[li], jump[ci, li], amp[ci, li]))

    # 8. 画热图并存 PNG
    import matplotlib                             # 画图库
    matplotlib.use("Agg")                         # 不开窗口，只存文件
    import matplotlib.pyplot as plt               # 常用别名

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]  # 中文不乱码
    ##matplotlib本身没有汉字字形，需要更改字形，否则只会输出方框##
    plt.rcParams["axes.unicode_minus"] = False    

    fig, ax = plt.subplots(figsize=(9, 4.6))      
    im = ax.imshow(amp, cmap="YlOrRd", aspect="auto")   
    ax.set_xticks(range(len(names)))              
    ax.set_xticklabels(names, fontsize=7, rotation=45)  
    ax.set_yticks(range(n_case))                 
    ax.set_yticklabels([c[0] for c in CASES], fontsize=8)
    ax.set_title("逐层放大倍数：输出改动 / 输入改动（>1 表示被这一层放大）")
    for i in range(n_case):                       
        for j in range(len(names)):
            ax.text(j, i, "%.1f" % amp[i, j], ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)  
    fig.tight_layout()                            # 自动排版
    png = os.path.join(HERE, "robustness_heatmap.png") 
    fig.savefig(png, dpi=150)                    
    plt.close(fig)                                

    print("\n准确率表: %s" % os.path.join(HERE, "robustness_accuracy.csv"))
    print("热图:     %s" % png)
    print("总耗时 %.1f 秒" % (time.time() - t0))


if __name__ == "__main__":                        # 只有直接运行才执行，import 时不跑
    main()

# 在验证集上，高斯模糊 r=2 使准确率从 63.98% 降到 17.36%（−46.62 个百分点），
# 是所有扰动中最严重的；而 σ=0.05 的高斯噪声仅下降 2.07 个百分点。
# 原因在于两类扰动对信息的改变方向相反：模糊是低通滤波，直接抹除蝴蝶翅膀上的高频纹理，
# 而蝴蝶 100 类的判别依据主要就是条纹、斑点等细纹理；同时本网络输入为96*96
# 经三次池化后特征图只有 8×8，纹理信息被再次压缩，且训练增强中未包含模糊，属于分布外输入。
# 逐层漂移显示模糊的放大倍数从 1.9 单调升至 5.7 且从不回落，说明特征在后段趋于塌缩。
# 噪声则是零均值、空间不相关的高频扰动，3×3 卷积与 2×2 池化的平均作用使其方差显著衰减，
# 且不改变颜色与结构信息；逐层数据也显示其放大倍数在 Relu2 达到 2.5 后回落到 1.7，
# 说明网络对噪声具有抑制作用。灰度扰动同样造成 −45.0 个百分点的下降，
# 进一步说明本模型同时高度依赖颜色特征。

