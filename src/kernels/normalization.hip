/*
 * Bifrost — RMSNorm + LayerNorm for gfx1201
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include "bifrost_common.h"

// RMSNorm: out = x / rms(x) * weight
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
          float* __restrict__ out,
    int N,      // sequence * batch positions (rows)
    int D,      // model dim
    float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;

    const float* xr = x + row * D;
          float* or_ = out + row * D;

    // Compute sum of squares
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        ss += xr[d] * xr[d];

    // Block reduction
    __shared__ float shared[256];
    shared[threadIdx.x] = ss;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }

    float rms = rsqrtf(shared[0] / D + eps);

    for (int d = threadIdx.x; d < D; d += blockDim.x)
        or_[d] = xr[d] * rms * weight[d];
}

// Backward pass: gradient through RMSNorm
__global__ void rmsnorm_backward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ grad_out,
          float* __restrict__ grad_x,
          float* __restrict__ grad_weight_partial,
    int N, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;

    const float* xr  = x        + row * D;
    const float* gor  = grad_out + row * D;
          float* gxr  = grad_x   + row * D;

    // Recompute RMS
    float ss = 0.0f;
    for (int d = 0; d < D; ++d) ss += xr[d] * xr[d];
    float rms = rsqrtf(ss / D + eps);
    float rms3 = rms * rms * rms;

    // grad_x = weight * grad_out * rms - x * (sum(weight * grad_out * x) * rms3 / D)
    float dot = 0.0f;
    for (int d = 0; d < D; ++d)
        dot += weight[d] * gor[d] * xr[d];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        gxr[d] = rms * weight[d] * gor[d] - xr[d] * dot * rms3 / D;
        if (grad_weight_partial)
            grad_weight_partial[row * D + d] = gor[d] * xr[d] * rms;
    }
}

extern "C" void bifrost_rmsnorm(
    const float* x, const float* weight, float* out,
    int N, int D, float eps,
    hipStream_t stream
) {
    int threads = min(D, 256);
    hipLaunchKernelGGL(rmsnorm_kernel, dim3(N), dim3(threads), 0, stream,
                       x, weight, out, N, D, eps);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_rmsnorm_backward(
    const float* x, const float* weight, const float* grad_out,
    float* grad_x, float* grad_weight_partial,
    int N, int D, float eps,
    hipStream_t stream
) {
    int threads = min(D, 256);
    hipLaunchKernelGGL(rmsnorm_backward_kernel, dim3(N), dim3(threads), 0, stream,
                       x, weight, grad_out, grad_x, grad_weight_partial, N, D, eps);
    BIFROST_CHECK(hipGetLastError());
}

// RoPE: out[b,h,t,d] = x[b,h,t,d]*cos[t+start,d] + rot_sign*x_other*sin[t+start,d]*sin_sign
// Forward: sin_sign=+1.0  Backward: sin_sign=-1.0 (transpose of rotation matrix)
__global__ void rope_kernel(
    const float* __restrict__ x,
          float* __restrict__ out,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int BH, int T, int D, int start_pos, float sin_sign
) {
    int total = BH * T * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % D;
    int t = (idx / D) % T;

    int cos_idx = (t + start_pos) * D + d;
    float c = cos_table[cos_idx];
    float s = sin_table[cos_idx] * sin_sign;

    int base = idx - d;
    int d_other = (d < D / 2) ? (d + D / 2) : (d - D / 2);
    float rot_sign = (d < D / 2) ? -1.0f : 1.0f;

    out[idx] = x[idx] * c + rot_sign * x[base + d_other] * s;
}

extern "C" void bifrost_rope(
    const float* x, float* out,
    const float* cos_table, const float* sin_table,
    int BH, int T, int D, int start_pos, float sin_sign,
    hipStream_t stream
) {
    int total = BH * T * D;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    hipLaunchKernelGGL(rope_kernel, dim3(blocks), dim3(threads), 0, stream,
                       x, out, cos_table, sin_table, BH, T, D, start_pos, sin_sign);
    BIFROST_CHECK(hipGetLastError());
}
