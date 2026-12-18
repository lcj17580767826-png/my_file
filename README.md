# 绘蓝杯 B 组 —— 蝴蝶 100 类分类（纯 NumPy 卷积神经网络）

不使用 PyTorch / TensorFlow / Paddle / MindSpore；卷积（im2col + 矩阵乘）、池化、
BatchNorm、Dropout、反向传播与优化器（Momentum）全部用 NumPy 手写。

## 当前结果

| 项目 | 内容 |
|---|---|
| 模型 | SimpleConvNet，输入 96×96×3，约 36.7 万参数 |
| 结构 | Conv3×3 24 + BN + ReLU + MaxPool ×3 → Affine 3456→100 + BN + ReLU + Dropout + Affine 100→100 |
| 权重 | `test_params.npz` |
| test（500 张，100 类） | 原图 **0.8320**，原图 + 水平翻转 TTA **0.8360** |
| 验证集（2519 张，raw） | **0.7454** |

> TTA 说明：在验证集上对比过中心裁剪、旋转、平移、亮度等视图——裁剪与旋转明显掉点，
> 亮度提升在噪声范围内（test 上反而略低），所以最终只保留「原图 + 水平翻转」两路。

## 快速开始（评委）

1. 把数据集放成：`competition\dataset\test\类别名\*.jpg`（结构同 train）。
   压缩包里的 `competition/dataset/test.txt` 只是占位文件，正式评测时替换成 `test` 文件夹。
2. 建环境（任选其一）：
   - Windows：`conda env create -f environment.yml`，然后 `conda activate dl`
   - Linux：`conda env create -f environment-linux.yml`
   - macOS：`conda env create -f environment-macos.yml`
   - 不用 conda：`pip install -r requirements.txt`（numpy / Pillow / matplotlib）
3. 运行评测：

```bat
python test2_预训评测.py
```

   会加载 `test_params.npz`，对 test 每张图做「原图 + 水平翻转」两路概率平均（TTA），
   打印逐张 top-3、test loss、test accuracy（实测 TTA 0.8360），并把混淆矩阵图片/文本
   写到系统临时目录。

数据集不在 `competition\dataset` 时，设环境变量 `BUTTERFLY_DATASET` 指向数据集根目录
（该目录里要有 `train\`、`test\`）；或把 test 放到 `competition\dataset\butterfly\test\`
也可以自动找到。

## 目录结构

```
绘蓝杯/
├─ readme.txt                    提交说明（评委看这个）
├─ README.md                     本文件（详细说明）
├─ test2.py                      ★ 训练主程序（从零训练）
├─ test2_预训评测.py              ★ 预训练评测（加载 test_params.npz 算 test 准确率，只读 test）
├─ test_params.npz               训练好的模型参数（96×96 SimpleConvNet，约 36.7 万参数）
├─ simple_convnet.py             网络结构 / save_network / load_network
├─ my_im2col.py                  im2col / col2im
├─ dataset/
│   ├─ __init__.py
│   ├─ butterfly.py              数据集加载器（自动寻找数据集）
│   └─ butterfly_classes.pkl     100 个类别名（与模型输出下标一一对应）
├─ environment.yml               Windows 环境导出（conda）
├─ environment-linux.yml         Linux 环境
├─ environment-macos.yml         macOS 环境（已去掉 CUDA 包）
├─ requirements.txt              最小 pip 依赖（numpy / Pillow / matplotlib）
├─ requirements-cuda.txt         CUDA 加速额外依赖（可选）
├─ competition/dataset/test.txt  占位文件
├─ cuda_conv_nchw.py, cuda_accel/  可选手写 CUDA 卷积（cuda-python + 手写 kernel）
├─ test_cuda_nchw.py             CUDA 卷积数值一致性自检
├─ _smoke_cuda_nchw.py           CUDA 集成自检（加载 test2.py 的模型定义）
├─ web_demo_test2_未读.py        Gradio 网页演示（可选，需 gradio；不在最小提交包内）
├─ 鲁棒性测试_未读.py             鲁棒性实验（可选，不在最小提交包内）
├─ accuracy.py                   旧的独立评测入口（不在最小提交包内）
├─ test_provide_*.py 等          训练过程对比实验（不在提交包内）
└─ pack_submission.py            打提交包用（输出 深度学习-2600320225-雷纯嘉-b组.zip）
```

## 训练（`test2.py`）

```bat
python test2.py
```

- 需要 `competition\dataset\train\` 和 `test\` 都在（`load_butterfly` 会读两份并缓存 96×96 数据）；
- 当前 `iter_nums=4000`（本次提交的 `test_params.npz` 即由 4000 次迭代训练、按验证集最佳权重保存而来）；
  完整训练可按需要继续调大（例如 5000 / 6000）。
  `batch_size=64`，每个 epoch 约 157 步；
- 已固定 `np.random.seed(42)`（权重初始化、batch 抽样、Dropout），数据打乱固定
  `RandomState(42)`、数据增强固定 `RandomState(178)`，同一配置两次训练可复现；
- 学习率：warmup 200 步到 0.04，之后余弦退火；weight decay 5e-4，梯度裁剪 5.0，
  label smoothing 0.1，Dropout 0.5；
- **按验证集保存最佳权重**：每个 epoch 评估一次 val（以及训练结束时评估一次最终模型），
  `val_acc` 创新高就保存 `test2_best_val.npz`；训练结束后会用这份最佳权重做最终 test 评估；
- 训练结束后会询问是否保存权重（y/n），以及是否同时更新 `test_params.npz`（y/n）——
  若想让提交/评测用的权重更新为这次训练结果，两处都答 `y`；
- 曲线保存到 `learning_curve.png`，混淆矩阵写到系统临时目录。

## CUDA 加速（可选）

`test2.py` 支持用 `BUTTERFLY_CUDA=1` 把 3 个卷积层（im2col + 矩阵乘 + col2im）放到 GPU，
BN / ReLU / Pool / 全连接 / 优化器仍在 CPU；需要 NVIDIA 显卡 + 驱动 + `cuda-python`
（`environment.yml`/`environment-linux.yml` 已包含；也可以 `pip install -r requirements-cuda.txt`）。

```powershell
$env:BUTTERFLY_CUDA = "1"
python test2.py
```

启动时打印「使用 CUDA 卷积加速」表示生效；macOS 不支持 CUDA，自动走 CPU。
`test2_预训评测.py` 是纯 CPU 推理，不受该变量影响。
数值自检：`python test_cuda_nchw.py`（应输出 4 个配置全部 OK）。

## 提交包

`python pack_submission.py` 会生成 `深度学习-2600320225-雷纯嘉-b组.zip`。
包含：`readme.txt`、`test2.py`、`test2_预训评测.py`、`test_params.npz`、`simple_convnet.py`、
`my_im2col.py`、`cuda_conv_nchw.py`、`test_cuda_nchw.py`、`cuda_accel/`、三个 `environment*.yml`、
`requirements.txt`、`requirements-cuda.txt`、`dataset/butterfly.py`、`dataset/butterfly_classes.pkl`、
`dataset/__init__.py`、`competition/dataset/test.txt`。
不包含数据集、缓存、网页演示、鲁棒性脚本和 `test_provide_*` 实验脚本。

## 网页演示 / 鲁棒性（可选，不在最小提交包）

```bat
pip install -r requirements-demo.txt
python web_demo_test2_未读.py
python 鲁棒性测试_未读.py
```

网页演示读 `test_params.npz`，会展示上传图片的前 3 名置信度、特征图和逐层形状表；
鲁棒性脚本评估噪声/模糊/亮度/对比度/灰度等干扰下的准确率。
