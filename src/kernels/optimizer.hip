/*
 * Bifrost — Fused AdamW optimizer step for gfx1201
 *
 * Runs the entire optimizer update in one kernel — no repeated
 * global memory round-trips that PyTorch's element-wise ops cause.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include "bifrost_common.h"

__global__ void adamw_kernel(
          float* __restrict__ param,
          float* __restrict__ m,       // first moment
          float* __restrict__ v,       // second moment
    const float* __restrict__ grad,
    int n,
    float lr,
    float beta1, float beta2,
    float eps,
    float weight_decay,
    float bias_corr1,   // 1 - beta1^t
    float bias_corr2    // 1 - beta2^t
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float g = grad[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;

    m[i] = mi;
    v[i] = vi;

    float m_hat = mi / bias_corr1;
    float v_hat = vi / bias_corr2;

    // AdamW: weight decay applied directly to param, not gradient
    param[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * param[i]);
}

extern "C" void bifrost_adamw_step(
    float* param, float* m, float* v, const float* grad,
    int n, int step,
    float lr, float beta1, float beta2, float eps, float weight_decay,
    hipStream_t stream
) {
    float bias_corr1 = 1.0f - powf(beta1, (float)step);
    float bias_corr2 = 1.0f - powf(beta2, (float)step);
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    hipLaunchKernelGGL(adamw_kernel, dim3(blocks), dim3(threads), 0, stream,
                       param, m, v, grad, n, lr, beta1, beta2, eps,
                       weight_decay, bias_corr1, bias_corr2);
    BIFROST_CHECK(hipGetLastError());
}
