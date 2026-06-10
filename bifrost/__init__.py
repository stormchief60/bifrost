"""
Bifrost — AMD gfx1201 (RX 9070 XT / RDNA 4) GPU compute library.

A lightweight alternative to PyTorch's ROCm backend for users whose
GPU isn't yet fully supported. Provides GPU-accelerated ops for
transformer training and inference via hand-tuned HIP kernels.

GitHub: https://github.com/abyssalpoato/bifrost
"""

import os
import sys

# Try to load the compiled HIP extension
try:
    from .bifrost_cuda import (
        matmul,
        attention,
        rmsnorm,
        swiglu,
        softmax,
        cross_entropy,
        adamw_step,
        device_name,
    )
    GPU_AVAILABLE = True
    print(f"[Bifrost] GPU: {device_name()}")
except ImportError:
    GPU_AVAILABLE = False
    print("[Bifrost] WARNING: compiled extension not found — run: python setup.py build_ext")
    print("[Bifrost] Falling back to numpy CPU ops")
    from .cpu_fallback import (
        matmul,
        attention,
        rmsnorm,
        swiglu,
        softmax,
        cross_entropy,
        adamw_step,
    )

from .autograd import Tensor, no_grad
from .nn import Linear, RMSNorm, Embedding, SwiGLU, CausalAttention
from .optim import AdamW

__version__ = "0.1.0"
__all__ = [
    "Tensor", "no_grad",
    "Linear", "RMSNorm", "Embedding", "SwiGLU", "CausalAttention",
    "AdamW",
    "GPU_AVAILABLE",
]
