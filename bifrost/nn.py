"""Bifrost neural network layers — drop-in replacements for PyTorch nn.Module."""

import numpy as np
from .autograd import Tensor, _grad_enabled


class Module:
    def parameters(self):
        params = []
        for v in self.__dict__.values():
            if isinstance(v, Tensor) and v.requires_grad:
                params.append(v)
            elif isinstance(v, Module):
                params.extend(v.parameters())
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        scale = (2.0 / in_features) ** 0.5
        self.weight = Tensor.randn((out_features, in_features), std=0.02, requires_grad=True)
        self.bias   = Tensor.zeros((out_features,), requires_grad=True) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight.T
        if self.bias:
            out = out + self.bias
        return out


class Embedding(Module):
    def __init__(self, vocab_size: int, d_model: int):
        self.weight = Tensor.randn((vocab_size, d_model), std=0.02, requires_grad=True)
        self.vocab_size = vocab_size
        self.d_model = d_model

    def forward(self, indices: np.ndarray) -> Tensor:
        out = Tensor(self.weight.data[indices], requires_grad=False)

        def _backward():
            if self.weight.requires_grad:
                if self.weight.grad is None:
                    self.weight.grad = np.zeros_like(self.weight.data)
                np.add.at(self.weight.grad, indices, out.grad)

        if _grad_enabled and self.weight.requires_grad:
            out.requires_grad = True
            out._prev = {self.weight}
            out._backward = _backward
        return out


class RMSNorm(Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        self.weight = Tensor(np.ones(d_model, dtype=np.float32), requires_grad=True)
        self.eps = eps
        self.d_model = d_model

    def forward(self, x: Tensor) -> Tensor:
        try:
            from . import bifrost_cuda
            result = bifrost_cuda.rmsnorm(x.data, self.weight.data, self.eps)
            out = Tensor(result)
        except Exception:
            rms = np.sqrt((x.data ** 2).mean(axis=-1, keepdims=True) + self.eps)
            out = Tensor(x.data / rms * self.weight.data)

        def _backward():
            if x.requires_grad:
                rms = np.sqrt((x.data ** 2).mean(axis=-1, keepdims=True) + self.eps)
                normed = x.data / rms
                grad = out.grad * self.weight.data
                dot = (grad * normed).sum(axis=-1, keepdims=True)
                x._accumulate_grad((grad - normed * dot / self.d_model) / rms)
            if self.weight.requires_grad:
                rms = np.sqrt((x.data ** 2).mean(axis=-1, keepdims=True) + self.eps)
                self.weight._accumulate_grad((out.grad * x.data / rms).sum(axis=tuple(range(x.data.ndim - 1))))

        if _grad_enabled and (x.requires_grad or self.weight.requires_grad):
            out.requires_grad = True
            out._prev = {x, self.weight}
            out._backward = _backward
        return out


class SwiGLU(Module):
    def __init__(self, d_model: int, d_ff: int):
        self.gate = Linear(d_model, d_ff)
        self.up   = Linear(d_model, d_ff)
        self.down = Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        g = self.gate(x)
        u = self.up(x)
        # silu(gate) * up
        sig = Tensor(1.0 / (1.0 + np.exp(-g.data)))
        silu_g = g * sig
        hidden = silu_g * u
        return self.down(hidden)


class CausalAttention(Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int = None):
        self.n_heads    = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim   = d_model // n_heads
        self.n_rep      = n_heads // self.n_kv_heads

        self.q_proj = Linear(d_model, n_heads    * self.head_dim)
        self.k_proj = Linear(d_model, self.n_kv_heads * self.head_dim)
        self.v_proj = Linear(d_model, self.n_kv_heads * self.head_dim)
        self.o_proj = Linear(n_heads * self.head_dim, d_model)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.data.shape
        H, D = self.n_heads, self.head_dim
        KH   = self.n_kv_heads

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q_data = q.data.reshape(B, T, H,  D).transpose(0, 2, 1, 3)
        k_data = k.data.reshape(B, T, KH, D).transpose(0, 2, 1, 3)
        v_data = v.data.reshape(B, T, KH, D).transpose(0, 2, 1, 3)

        # Expand KV heads
        k_data = np.repeat(k_data, self.n_rep, axis=1)
        v_data = np.repeat(v_data, self.n_rep, axis=1)

        try:
            from . import bifrost_cuda
            attn_out = bifrost_cuda.attention(q_data, k_data, v_data, causal=True)
        except Exception:
            scale = D ** -0.5
            scores = (q_data @ k_data.transpose(0, 1, 3, 2)) * scale
            mask = np.triu(np.full((T, T), -1e9), k=1)
            scores = scores + mask
            probs = np.exp(scores - scores.max(-1, keepdims=True))
            probs /= probs.sum(-1, keepdims=True) + 1e-9
            attn_out = probs @ v_data

        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, T, H * D)
        return self.o_proj(Tensor(attn_out))
