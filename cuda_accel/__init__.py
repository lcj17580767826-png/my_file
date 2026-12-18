# -*- coding: utf-8 -*-
"""cuda_accel 
对外只暴露算子级接口（见 ops.py），模型代码通过调用它们来使用 GPU。
"""

from .ops import relu, set_backend, get_backend, cuda_available

__all__ = ["relu", "set_backend", "get_backend", "cuda_available"]
