# -*- coding: utf-8 -*-
"""蝴蝶数据集加载器 —— 接口和 dataset/mnist.py 的 load_mnist 保持一致

用法：
    from dataset.butterfly import load_butterfly
    (x_train, t_train), (x_test, t_test) = load_butterfly(
        normalize=True, flatten=False, one_hot_label=True, size=32)

    默认 backend="pil"，和以前的代码完全一致（旧的 butterfly_96.npz 缓存继续可用）。
    想换成 OpenCV 读图（赛题进阶第 5 条）：
    (x_train, t_train), (x_test, t_test) = load_butterfly(size=96, backend="cv2")

返回：
    x: (N, 3, size, size)  float32，normalize=True 时已除以 255
    t: one_hot_label=True 时 (N, 100)，否则 (N,) 的类别下标

两个后端的区别（实测见 pil_and_cv_cpr_未读.py）：
    pil : Image.open().convert("RGB") + resize(BILINEAR)
          —— 惰性加载，速度约 0.66 ms/张（224×224 JPEG），旧缓存名 butterfly_{size}.npz
    cv2 : np.fromfile + cv2.imdecode + cvtColor(BGR→RGB) + resize(INTER_AREA)
          —— 速度约 0.46 ms/张；必须用 imdecode 读，cv2.imread 遇到中文路径会返回 None
          —— 下采样用 INTER_AREA 抗锯齿更好；缓存名 butterfly_{size}_cv2.npz
    两者解码出的像素逐位一致（libjpeg-turbo 内核相同），但 resize 算法不同，
    所以同一个模型用不同后端训练，结果会有零点几个点的波动，对比实验时别混用缓存。
"""

import os
import pickle

import numpy as np
from PIL import Image

def _looks_like_dataset(p):
    """判断 p 是否像 butterfly 数据集根目录（里面有 train/ 或 test/，且含类别子目录）"""
    if not p or not os.path.isdir(p):
        return False
    for split in ("train", "test"):
        d = os.path.join(p, split)
        if os.path.isdir(d):
            try:
                if any(os.path.isdir(os.path.join(d, x)) for x in os.listdir(d)):
                    return True
            except OSError:
                pass
    return False


def _find_root():
    """找数据集根目录。优先级：
    1) 环境变量 BUTTERFLY_DATASET
    2) 项目根目录下 competition/dataset（赛题统一约定）
    3) 若干常见相对位置
    找不到时返回 None（允许只用 npz 缓存，不读原始图片）
    """
    env = os.environ.get("BUTTERFLY_DATASET")
    if env:
        if _looks_like_dataset(env):
            return os.path.abspath(env)
        raise RuntimeError("环境变量 BUTTERFLY_DATASET=%r 不是有效的数据集目录" % env)
    here = os.path.dirname(os.path.abspath(__file__))    # .../dataset
    proj = os.path.dirname(here)                          # 项目根目录
    candidates = [
        os.path.join(proj, "competition", "dataset"),
        os.path.join(proj, "competition", "dataset", "butterfly"),
        os.path.join(proj, "butterfly"),
        os.path.join(proj, "data", "butterfly"),
        os.path.join(proj, "数据集", "butterfly"),
        os.path.join(proj, "..", "butterfly"),
        os.path.join(os.getcwd(), "butterfly"),
        os.path.join(os.getcwd(), "dataset", "butterfly"),
    ]
    for c in candidates:
        if _looks_like_dataset(c):
            return os.path.abspath(c)
    return None


def _require_root():
    """需要读取原始图片时调用；找不到数据集就给出明确提示"""
    if ROOT is None:
        proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        comp = os.path.join(proj, "competition", "dataset")
        raise RuntimeError(
            "没找到蝴蝶数据集（需要 train/ 和 test/ 两个文件夹，每个里面是类别子目录）。\n"
            "请把数据集放到：%s\n"
            "或者设置环境变量 BUTTERFLY_DATASET 指向数据集根目录。\n"
            "（如果 %s 下只有 test.txt，请用真正的 test 文件夹替换它。）"
            % (comp, comp))
    return ROOT


ROOT = _find_root()
CACHE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES_FILE = os.path.join(CACHE_DIR, "butterfly_classes.pkl")

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
BACKENDS = ("pil", "cv2")


def _cache_path(size, backend="pil"):
    """缓存文件名按后端区分，避免把 PIL 缓存当成 cv2 结果读进来。

    pil 保持 butterfly_{size}.npz 不变（兼容已有缓存）；
    cv2 用 butterfly_{size}_cv2.npz，两个文件互不覆盖。
    """
    suffix = "" if backend == "pil" else "_" + backend
    return os.path.join(CACHE_DIR, "butterfly_%d%s.npz" % (size, suffix))


def _check_backend(backend):
    backend = str(backend).lower()
    if backend not in BACKENDS:
        raise ValueError("backend 只能是 %s，收到 %r" % (BACKENDS, backend))
    return backend


def _read_rgb(path, backend="pil"):
    """读一张图并解码成 (H,W,3) uint8 RGB。

    两个后端都返回 RGB：OpenCV 原生是 BGR，这里统一转过来，
    否则后面喂进网络红蓝通道对调，精度会莫名掉一截。
    """
    if backend == "pil":
        with Image.open(path) as im0:          # 只读文件头，惰性加载
            im = im0.convert("RGB")            # 这里才真正解码 JPEG
            return np.array(im, dtype=np.uint8)  # 拷贝出可写缓冲，脱离 PIL 对象

    if backend == "cv2":
        import cv2

        # 不用 cv2.imread：它走 ANSI 路径，中文路径（如 数据集\...）会返回 None，
        # 而且只打一行 warning 不报错，很容易后面才炸在 reshape 上。
        buf = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("cv2.imdecode 解码失败（文件损坏或不是图片）: %s" % path)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    raise ValueError("未知 backend: %r" % (backend,))


def _resize(arr, size, backend="pil"):
    """缩放到 size×size。

    PIL 用 BILINEAR（保持和旧缓存一致）；
    OpenCV 用 INTER_AREA：从 224 缩到 96 是下采样，AREA 按面积平均，
    抗摩尔纹比 INTER_LINEAR 好，实测也比 PIL 的 BILINEAR 快。
    """
    if backend == "pil":
        img = Image.fromarray(arr)             # uint8 RGB，不涉及 float 往返
        return np.array(img.resize((size, size), Image.BILINEAR), dtype=np.uint8)

    import cv2

    return cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)


def _load_one(path, size, backend="pil"):
    """一步到位：读图 + 缩放 + 转 float32，返回 (size,size,3) 的 RGB 数组。

    这里按后端各写一条最短路径，避免“数组→PIL→数组”这种来回拷贝：
        pil : open → convert("RGB") → resize → np.array(float32)
              —— 和改之前 _load_split 里的顺序完全一致，所以旧缓存仍然对得上
        cv2 : fromfile → imdecode → resize → cvtColor → astype(float32)
    """
    if backend == "pil":
        with Image.open(path) as im0:
            im = im0.convert("RGB").resize((size, size), Image.BILINEAR)
            return np.array(im, dtype=np.float32)      # (size,size,3) 0~255

    if backend == "cv2":
        import cv2

        buf = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("cv2.imdecode 解码失败（文件损坏或不是图片）: %s" % path)
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb.astype(np.float32)                  # (size,size,3) 0~255

    raise ValueError("未知 backend: %r" % (backend,))


def _load_split(split, size, backend="pil", classes=None):
    """把 train/ 或 test/ 下的每张图读成 size×size 的 RGB 数组

    classes 给定时按这个「规范类序」编号（保证 test 的标签编号和训练一致），
    否则按该 split 文件夹名的字母序；某类文件夹不存在就跳过。
    """
    backend = _check_backend(backend)
    split_dir = os.path.join(_require_root(), split)
    if not os.path.isdir(split_dir):
        raise RuntimeError(
            "找不到 %s 文件夹（数据集根目录是 %s）。\n"
            "请把数据集放成里面同时有 train/ 和 test/ 两个文件夹。" % (split, _require_root()))
    if classes is None:
        classes = sorted(os.listdir(split_dir))          # 类别名按字母排序，固定编号
    xs, ts = [], []

    for label, name in enumerate(classes):
        cls_dir = os.path.join(split_dir, name)
        if not os.path.isdir(cls_dir):
            continue
        for fn in sorted(os.listdir(cls_dir)):
            if not fn.lower().endswith(IMG_EXTS):
                continue
            arr = _load_one(os.path.join(cls_dir, fn), size, backend)  # (size,size,3) float32
            xs.append(arr.transpose(2, 0, 1))                          # → (3, size, size)
            ts.append(label)

    if not xs:
        raise RuntimeError("在 %s 下没读到任何图片，检查数据集目录结构" % split_dir)
    x = np.stack(xs)                                  # (N, 3, size, size)
    t = np.array(ts, dtype=np.int64)
    return x, t, classes


def load_butterfly(normalize=True, flatten=False, one_hot_label=True,
                   size=32, use_cache=True, backend="pil"):
    """读取蝴蝶数据集（首次会解码所有图片并缓存为 npz）

    参数：
        backend : "pil"（默认，行为不变）或 "cv2"（OpenCV 解码 + INTER_AREA 缩放）
        use_cache : 是否复用 dataset/ 下的 npz 缓存；换后端会自动换缓存文件
    """
    backend = _check_backend(backend)
    cache = _cache_path(size, backend)

    if use_cache and os.path.exists(cache):
        d = np.load(cache)
        x_train, t_train = d["x_train"], d["t_train"]
        x_test, t_test = d["x_test"], d["t_test"]
        cached_backend = str(d["backend"]) if "backend" in d.files else "pil"
        if cached_backend != backend:
            # 理论上文件名已经分开了，这里是兜底：防止有人手动改名/覆盖
            raise RuntimeError("缓存 %s 是 %s 后端生成的，和请求的 %s 不一致，"
                               "请删掉它或换 use_cache=False" % (cache, cached_backend, backend))
        if os.path.exists(CLASSES_FILE):
            with open(CLASSES_FILE, "rb") as f:
                classes = pickle.load(f)
        else:
            classes = None
    else:
        print("首次加载：正在用 %s 解码图片并缩放到 %d×%d，请稍等……" % (backend, size, size))
        x_train, t_train, classes = _load_split("train", size, backend)
        x_test, t_test, _ = _load_split("test", size, backend, classes=classes)
        np.savez_compressed(cache, x_train=x_train, t_train=t_train,
                            x_test=x_test, t_test=t_test,
                            backend=np.array(backend))
        with open(CLASSES_FILE, "wb") as f:
            pickle.dump(classes, f)
        print("已缓存到:", cache)

    if normalize:
        x_train = x_train.astype(np.float32) / 255.0
        x_test = x_test.astype(np.float32) / 255.0

    if one_hot_label:
        n_cls = (int(t_train.max()) + 1) if classes is None else len(classes)
        t_train = _to_one_hot(t_train, n_cls)
        t_test = _to_one_hot(t_test, n_cls)

    if flatten:
        x_train = x_train.reshape(len(x_train), -1)
        x_test = x_test.reshape(len(x_test), -1)

    return (x_train, t_train), (x_test, t_test)


def load_split(split, size=64, backend="pil", normalize=True, classes=None):
    """只读取一个 split（如 "test"），不读缓存、不加载 train。

    返回 (x, t, classes)：x 是 (N, 3, size, size) float32，
    normalize=True 时已除以 255；t 是 (N,) 的类别编号。
    评委拿到的只有 train/test 文件夹时，评测脚本用这个函数就够了。
    """
    if classes is None and split == "test" and os.path.exists(CLASSES_FILE):
        with open(CLASSES_FILE, "rb") as f:
            classes = pickle.load(f)
    x, t, classes = _load_split(split, size, backend, classes=classes)
    if normalize:
        x = x.astype(np.float32) / 255.0
    return x, t, classes


def _to_one_hot(t, n_cls):
    out = np.zeros((t.size, n_cls), dtype=np.float32)
    out[np.arange(t.size), t] = 1
    return out


def class_names():
    """返回 100 个类别名（按编号顺序）"""
    if os.path.exists(CLASSES_FILE):
        with open(CLASSES_FILE, "rb") as f:
            return pickle.load(f)
    return sorted(os.listdir(os.path.join(_require_root(), "train")))


def compare_backends(n=20, size=96):
    """抽查 n 张图，对比 PIL 与 cv2 两条读取链的结果（写报告用）。

    返回 dict：解码后（缩放前）最大像素差，以及缩放到 size 后的平均/最大差。
    解码差应为 0（两者都走 libjpeg-turbo）；缩放差的来源是 BILINEAR vs INTER_AREA。
    """
    paths = []
    for split in ("train", "test"):
        for dirpath, _dirs, files in os.walk(os.path.join(_require_root(), split)):
            for fn in files:
                if fn.lower().endswith(IMG_EXTS):
                    paths.append(os.path.join(dirpath, fn))
    paths.sort()
    if not paths:
        raise RuntimeError("在 %s 下没找到图片" % _require_root())
    step = max(1, len(paths) // n)
    paths = paths[::step][:n]

    dec_diff, rs_diff = 0, []
    for p in paths:
        a = _read_rgb(p, "pil")
        b = _read_rgb(p, "cv2")
        if a.shape != b.shape:
            raise RuntimeError("形状不一致: %s %s vs %s" % (p, a.shape, b.shape))
        dec_diff = max(dec_diff, int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()))
        ra = _resize(a, size, "pil").astype(np.int16)
        rb = _resize(b, size, "cv2").astype(np.int16)
        d = np.abs(ra - rb)
        rs_diff.append((float(d.mean()), int(d.max())))

    mean_rs = sum(x[0] for x in rs_diff) / len(rs_diff)
    max_rs = max(x[1] for x in rs_diff)
    out = {"n": len(paths), "decode_max_diff": dec_diff,
           "resize_mean_diff": mean_rs, "resize_max_diff": max_rs}
    print("对比 %d 张图：解码后最大差 = %d；缩放到 %d 后平均差 = %.2f，最大差 = %d"
          % (len(paths), dec_diff, size, mean_rs, max_rs))
    return out


if __name__ == "__main__":
    import sys
    import time

    backend = sys.argv[1] if len(sys.argv) > 1 else "pil"
    t0 = time.time()
    (x_train, t_train), (x_test, t_test) = load_butterfly(size=32, backend=backend)
    print("[%s] 训练集: %s %s %s" % (backend, x_train.shape, t_train.shape, x_train.dtype))
    print("[%s] 测试集: %s %s" % (backend, x_test.shape, t_test.shape))
    print("像素范围: %g ~ %g" % (float(x_train.min()), float(x_train.max())))
    print("耗时: %.2f s" % (time.time() - t0))
    names = class_names()
    print("类别数: %d  前 5 个: %s" % (len(names), names[:5]))
    if len(sys.argv) > 2 and sys.argv[2] == "--check":
        compare_backends()
