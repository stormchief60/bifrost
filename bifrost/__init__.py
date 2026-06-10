"""Bifrost — AMD gfx1201 (RX 9070 XT / RDNA 4) GPU compute library."""

try:
    from .bifrost_cuda import (
        matmul, softmax, rmsnorm, cross_entropy, device_name,
        ptr_matmul, ptr_attention, ptr_rmsnorm, ptr_rmsnorm_backward,
        ptr_swiglu, ptr_silu_backward, ptr_softmax,
        ptr_cross_entropy, ptr_cross_entropy_backward,
        ptr_adamw, ptr_add, ptr_add_inplace, ptr_zero,
        ptr_embedding_forward, ptr_embedding_backward,
        ptr_rope,
        gpu_malloc, gpu_free, gpu_sync,
    )
    GPU_AVAILABLE = True
    print(f"[Bifrost] GPU: {device_name()}")
except ImportError as e:
    GPU_AVAILABLE = False
    print(f"[Bifrost] WARNING: compiled extension not found ({e})")
    print("[Bifrost] Run: cd /home/abyssalpoato/bifrost && cmake --build build -j$(nproc)")

__version__ = "0.2.0"
