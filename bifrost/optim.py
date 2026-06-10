"""Bifrost optimizers — fused GPU AdamW."""

import numpy as np
from .autograd import Tensor


class AdamW:
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.params       = list(params)
        self.lr           = lr
        self.beta1, self.beta2 = betas
        self.eps          = eps
        self.weight_decay = weight_decay
        self.step_count   = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        self.step_count += 1
        t = self.step_count
        bias1 = 1.0 - self.beta1 ** t
        bias2 = 1.0 - self.beta2 ** t

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            try:
                from . import bifrost_cuda
                bifrost_cuda.adamw_step(
                    p.data, self.m[i], self.v[i], p.grad,
                    t, self.lr, self.beta1, self.beta2,
                    self.eps, self.weight_decay
                )
            except Exception:
                g = p.grad
                self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
                self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
                m_hat = self.m[i] / bias1
                v_hat = self.v[i] / bias2
                p.data -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * p.data)

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()
