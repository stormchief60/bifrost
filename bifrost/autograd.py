"""
Bifrost autograd engine — tracks operations and computes gradients.
Inspired by micrograd but GPU-accelerated via Bifrost kernels.
"""

import numpy as np
from contextlib import contextmanager

_grad_enabled = True


@contextmanager
def no_grad():
    global _grad_enabled
    prev = _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = prev


class Tensor:
    """
    A numpy array wrapper that tracks gradients through operations.
    When GPU is available, ops dispatch to Bifrost HIP kernels.
    """

    def __init__(self, data, requires_grad: bool = False, _children=(), _op=""):
        if isinstance(data, np.ndarray):
            self.data = data.astype(np.float32)
        else:
            self.data = np.array(data, dtype=np.float32)

        self.grad = None
        self.requires_grad = requires_grad
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def shape(self):
        return self.data.shape

    @property
    def T(self):
        return Tensor(self.data.T)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, op={self._op!r})"

    # ── Ops ───────────────────────────────────────────────────────────────────

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other))
        out = Tensor(self.data + other.data, _children=(self, other), _op="+")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(_sum_to_shape(out.grad, self.shape))
            if other.requires_grad:
                other._accumulate_grad(_sum_to_shape(out.grad, other.shape))
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            out.requires_grad = True
            out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        out = Tensor(self.data * other.data, _children=(self, other), _op="*")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(_sum_to_shape(out.grad * other.data, self.shape))
            if other.requires_grad:
                other._accumulate_grad(_sum_to_shape(out.grad * self.data, other.shape))
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            out.requires_grad = True
            out._backward = _backward
        return out

    def matmul(self, other):
        try:
            from . import bifrost_cuda
            result = bifrost_cuda.matmul(self.data, other.data)
        except Exception:
            result = self.data @ other.data

        out = Tensor(result, _children=(self, other), _op="matmul")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad @ other.data.T)
            if other.requires_grad:
                other._accumulate_grad(self.data.T @ out.grad)
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            out.requires_grad = True
            out._backward = _backward
        return out

    def __matmul__(self, other):
        return self.matmul(other)

    def sum(self, axis=None):
        out = Tensor(self.data.sum(axis=axis), _children=(self,), _op="sum")

        def _backward():
            if self.requires_grad:
                grad = out.grad
                if axis is not None:
                    grad = np.expand_dims(grad, axis=axis)
                self._accumulate_grad(np.broadcast_to(grad, self.shape).copy())
        if _grad_enabled and self.requires_grad:
            out.requires_grad = True
            out._backward = _backward
        return out

    def mean(self):
        n = self.data.size
        out = Tensor(self.data.mean(), _children=(self,), _op="mean")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(np.full(self.shape, out.grad / n, dtype=np.float32))
        if _grad_enabled and self.requires_grad:
            out.requires_grad = True
            out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), _children=(self,), _op="relu")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad * (self.data > 0))
        if _grad_enabled and self.requires_grad:
            out.requires_grad = True
            out._backward = _backward
        return out

    def __neg__(self):    return self * -1
    def __sub__(self, o): return self + (-o if isinstance(o, Tensor) else Tensor(-np.array(o, dtype=np.float32)))
    def __radd__(self, o): return self + o
    def __rmul__(self, o): return self * o

    # ── Backward pass ─────────────────────────────────────────────────────────

    def backward(self):
        if self.grad is None:
            self.grad = np.ones_like(self.data)

        topo = []
        visited = set()

        def build(node):
            if id(node) not in visited:
                visited.add(id(node))
                for child in node._prev:
                    build(child)
                topo.append(node)

        build(self)

        for node in reversed(topo):
            node._backward()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _accumulate_grad(self, grad):
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += grad

    def zero_grad(self):
        self.grad = None

    def numpy(self):
        return self.data

    @staticmethod
    def zeros(shape, requires_grad=False):
        return Tensor(np.zeros(shape, dtype=np.float32), requires_grad=requires_grad)

    @staticmethod
    def randn(shape, std=0.02, requires_grad=False):
        return Tensor(np.random.normal(0, std, shape).astype(np.float32), requires_grad=requires_grad)


def _sum_to_shape(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, (g, s) in enumerate(zip(grad.shape, shape)):
        if g != s:
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)
