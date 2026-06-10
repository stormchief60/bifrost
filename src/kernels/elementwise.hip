/*
 * Bifrost — Elementwise ops and utility kernels for gfx1201
 * All ops take raw device pointers — no allocation, no copies.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include "bifrost_common.h"

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void add_inplace_kernel(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void scale_kernel(float* x, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void zero_kernel(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

// Embedding forward: out[i] = weight[indices[i]]
__global__ void embedding_forward_kernel(
    const float* __restrict__ weight,  // [vocab, dim]
    const int*   __restrict__ indices, // [N]
    float*       __restrict__ out,     // [N, dim]
    int N, int dim
) {
    int n = blockIdx.x;
    int d = threadIdx.x;
    if (n >= N || d >= dim) return;
    out[n * dim + d] = weight[indices[n] * dim + d];
}

// Embedding backward: grad_weight[indices[i]] += grad_out[i]
__global__ void embedding_backward_kernel(
    const float* __restrict__ grad_out, // [N, dim]
    const int*   __restrict__ indices,  // [N]
    float*       __restrict__ grad_w,   // [vocab, dim]
    int N, int dim
) {
    int n = blockIdx.x;
    int d = threadIdx.x;
    if (n >= N || d >= dim) return;
    atomicAdd(&grad_w[indices[n] * dim + d], grad_out[n * dim + d]);
}

// Cross-entropy backward: grad = (softmax(logits) - one_hot(target)) / N
__global__ void cross_entropy_backward_kernel(
    const float* __restrict__ logits,   // [N, vocab]
    const int*   __restrict__ targets,  // [N]
    float*       __restrict__ grad,     // [N, vocab]
    int N, int vocab, float scale
) {
    int row = blockIdx.x;
    if (row >= N) return;
    const float* lr = logits + row * vocab;
    float*       gr = grad   + row * vocab;

    float m = -1e9f;
    for (int v = 0; v < vocab; ++v) m = fmaxf(m, lr[v]);
    float s = 0.0f;
    for (int v = 0; v < vocab; ++v) s += __expf(lr[v] - m);

    int tgt = targets[row];
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
        float p = __expf(lr[v] - m) / (s + 1e-9f);
        gr[v] = scale * (p - (v == tgt ? 1.0f : 0.0f));
    }
}

// ── Host launchers ────────────────────────────────────────────────────────────

extern "C" void bifrost_add(const float* a, const float* b, float* out, int n, hipStream_t s) {
    int T = 256;
    hipLaunchKernelGGL(add_kernel, (n+T-1)/T, T, 0, s, a, b, out, n);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_add_inplace(float* a, const float* b, int n, hipStream_t s) {
    int T = 256;
    hipLaunchKernelGGL(add_inplace_kernel, (n+T-1)/T, T, 0, s, a, b, n);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_zero(float* x, int n, hipStream_t s) {
    int T = 256;
    hipLaunchKernelGGL(zero_kernel, (n+T-1)/T, T, 0, s, x, n);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_embedding_forward(
    const float* weight, const int* indices, float* out,
    int N, int dim, hipStream_t s
) {
    hipLaunchKernelGGL(embedding_forward_kernel, dim3(N), dim3(min(dim, 256)), 0, s,
                       weight, indices, out, N, dim);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_embedding_backward(
    const float* grad_out, const int* indices, float* grad_w,
    int N, int dim, hipStream_t s
) {
    hipLaunchKernelGGL(embedding_backward_kernel, dim3(N), dim3(min(dim, 256)), 0, s,
                       grad_out, indices, grad_w, N, dim);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_cross_entropy_backward(
    const float* logits, const int* targets, float* grad,
    int N, int vocab, float scale, hipStream_t s
) {
    hipLaunchKernelGGL(cross_entropy_backward_kernel, dim3(N), dim3(256), 0, s,
                       logits, targets, grad, N, vocab, scale);
    BIFROST_CHECK(hipGetLastError());
}
