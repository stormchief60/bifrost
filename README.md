# Bifrost

**GPU compute library for AMD RX 9070 XT (gfx1201 / RDNA 4)**

PyTorch's ROCm backend doesn't fully support RDNA 4 yet — hipBLASLt is unsupported and several kernels trigger memory access faults on gfx1201. Bifrost bypasses all of that with hand-tuned HIP kernels that work reliably on this architecture.

Built alongside [Mimir](https://github.com/abyssalpoato/mimir) — a custom AI assistant trained from scratch.

---

## What's in the box

| Kernel | File | Notes |
|---|---|---|
| GEMM | `matmul.hip` | Tiled shared-memory, avoids hipBLASLt |
| Fused attention | `attention.hip` | Online softmax, causal mask, no second pass |
| RMSNorm + backward | `normalization.hip` | Forward + gradient in one kernel |
| SiLU / SwiGLU | `activations.hip` | Fused gate*up |
| Softmax | `activations.hip` | Numerically stable |
| Cross-entropy | `activations.hip` | |
| AdamW | `optimizer.hip` | Fused, no repeated global reads |

Plus a Python autograd engine and nn layers that use these kernels automatically.

---

## Install

```bash
# Prerequisites
sudo apt install rocm-dev cmake pybind11-dev

# Build
git clone https://github.com/abyssalpoato/bifrost
cd bifrost
pip install -e .
```

## Quick start

```python
import bifrost as bf
import numpy as np

# All ops dispatch to GPU automatically
a = bf.Tensor(np.random.randn(512, 1024).astype(np.float32), requires_grad=True)
b = bf.Tensor(np.random.randn(1024, 512).astype(np.float32), requires_grad=True)
c = a @ b
c.sum().backward()
print(a.grad.shape)  # (512, 1024)

# Neural net layers
attn = bf.CausalAttention(d_model=1024, n_heads=16, n_kv_heads=8)
x = bf.Tensor(np.random.randn(1, 32, 1024).astype(np.float32))
out = attn(x)  # runs on your RX 9070 XT
```

## Why it works

The gfx1201 memory fault in PyTorch is triggered by hipBLASLt's workspace allocation pattern.
Bifrost uses a tiled shared-memory GEMM that allocates only within the kernel — no external workspace, no fault.

## GPU target

Compiled for `gfx1201` (RX 9070 XT). May work on other RDNA 4 cards.
To retarget, change `--offload-arch` in `CMakeLists.txt`.

## License

MIT
