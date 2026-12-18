绘蓝杯 B 组 —— 蝴蝶 100 类图像分类（纯 NumPy 实现）
========================================================

一、文件结构
------------------------------------
  readme.txt                        本说明
  test2.py                          训练主程序（从零训练；需要 train 和 test；
                                    默认 iter_nums=4000；完整训练可按需要调大）
  test2_预训评测.py                  ★ 预训练评测：加载 test_params.npz 计算 test 准确率（只读 test）
  test_params.npz                   训练好的模型参数（96×96 SimpleConvNet，约 36.7 万参数）
  simple_convnet.py                 网络结构 / 保存加载函数（test2.py 保存权重时使用）
  my_im2col.py                      im2col / col2im（卷积底层实现）
  cuda_conv_nchw.py                 NCHW 版 CUDA 卷积（可选加速，见第五节）
  cuda_accel/                       CUDA 基础设施（kernels.py / ops.py / __init__.py）
  test_cuda_nchw.py                 CUDA 卷积数值一致性自检（可选）
  requirements-cuda.txt             CUDA 加速额外依赖（可选）
  dataset/
      __init__.py
      butterfly.py                  数据集加载器（自动寻找数据集）
      butterfly_classes.pkl         100 个类别名（与模型输出下标一一对应）
  environment.yml                   Windows 环境导出（conda）
  environment-linux.yml             Linux 环境
  environment-macos.yml             macOS 环境
  requirements.txt                  最小 pip 依赖（numpy / Pillow / matplotlib）
  competition/dataset/test.txt      占位文件（正式评测时把 test.txt 替换为 test 文件夹）

二、环境
------------------------------------
tips：不提前搭建环境可能导致代码无法运行


方式一（conda，按你的系统选一个文件）：
    Windows:  conda env create -f environment.yml
    Linux:    conda env create -f environment-linux.yml
    macOS:    conda env create -f environment-macos.yml
    然后:     conda activate dl

方式二（不用 conda，最少只需三个包）：
    pip install -r requirements.txt
    （numpy / Pillow / matplotlib）

方式三（可选，要开启 CUDA 加速时需要）：
    pip install -r requirements-cuda.txt
    （cuda-python / nvidia-cuda-nvrtc-cu12 / nvidia-cuda-runtime-cu12；
      需要 NVIDIA 显卡 + 驱动，Windows / Linux 可用，macOS 不支持）
    注意：方式一装 conda 环境时，environment.yml / environment-linux.yml
          已包含这些 CUDA 包；environment-macos.yml 不含（macOS 无 CUDA）。

三、准备数据集
------------------------------------
把比赛数据放到项目根目录下：
    tips：已给出占位文件

    competition\dataset\test\类别名\*.jpg      （test 结构同 train）

训练 test2.py 时还需要：

    competition\dataset\train\类别名\*.jpg

压缩包里的 competition\dataset\test.txt 只是占位，正式评测时删掉它并放入 test 文件夹。
数据集不在 competition\dataset 时，可设置环境变量 BUTTERFLY_DATASET：

    Windows cmd:  set BUTTERFLY_DATASET=D:\butterfly
    PowerShell:   $env:BUTTERFLY_DATASET="D:\butterfly"

（环境变量指向同时含 train\ 和 test\ 的目录。）

四、运行
------------------------------------
1) 计算 test 准确率（不需要 train 文件夹，有test文件夹即可）：

       python test2_预训评测.py

   它会加载 test_params.npz，对 test 每张图做「原图 + 水平翻转」两路平均（TTA），
   打印逐张 top-3、test loss、test accuracy，并把混淆矩阵图片/文本写到系统临时目录。
   在 500 张 test 图上实测：原图准确率 0.8320，水平翻转 TTA 后 0.8360。
   评测脚本每次直接读取 test 图片（不使用缓存），500 张通常几秒到十几秒。

2) 从零训练（可选）：

       python test2.py

   需要 competition\dataset\train\ 和 test\ 都在；首次运行会先把图片缩放到 96×96
   并缓存到 dataset/butterfly_96.npz，之后再运行会快一些；CPU 上较慢。
   当前 iter_nums=4000（本次提交的 test_params.npz 即由 4000 次迭代、按验证集最佳权重保存而来）；
   完整训练可按需要继续调大。
   训练时每个 epoch 会评估验证集，验证集准确率创新高就保存 test2_best_val.npz；
   训练结束后会用这份「验证集最佳」权重做最终 test 评估，并询问是否保存权重（y/n）。

五、CUDA 加速（可选）
------------------------------------
  CUDA 加速只作用于 test2.py 里的 3 个卷积层（im2col + 矩阵乘 + col2im），
  其余 BN / ReLU / Pool / 全连接仍走 CPU。
  需要 NVIDIA 显卡 + 驱动，以及 requirements-cuda.txt 里的库
  （用 conda environment.yml 装环境时已经自带）。

  开启方式（在项目根目录、已激活环境后）：

      Windows PowerShell:
          $env:BUTTERFLY_CUDA = "1"
          python test2.py
      Windows cmd:
          set BUTTERFLY_CUDA=1
          python test2.py
      Linux:
          BUTTERFLY_CUDA=1 python test2.py

  启动时会打印 “使用 CUDA 卷积加速”，表示生效；
  不设置该变量（或没有 NVIDIA 显卡 / macOS）时自动走纯 NumPy CPU，行为不变。
  注意：test2_预训评测.py 是纯 CPU 推理，不受该变量影响。

  数值自检（可选）：
      python test_cuda_nchw.py
  应输出 4 个配置全部 OK。

六、说明
------------------------------------
- 不使用 PyTorch / TensorFlow / PaddlePaddle / MindSpore；卷积、池化、BatchNorm、
  Dropout、反向传播全部用 NumPy 手写，(纯古法手搓代码)
- 模型输入 96×96×3，约 36.7 万参数；预训练权重 test_params.npz 在 500 张 test 上：
  原图 0.8320，原图 + 水平翻转 TTA 0.8360。
- 纯 CPU 即可运行；CUDA 为可选加速（见第五节），不装 CUDA 依赖也不影响运行。
- 不用 conda 时，environment*.yml 只是参考；最小依赖见 requirements.txt。
- 训练含随机初始化/数据增强，每次训练结果会有轻微波动；预训练评测加载固定权重，不受影响。
