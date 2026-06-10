/*
 * Bifrost — Custom GEMM for AMD gfx1201 (RDNA 4 / RX 9070 XT)
 *
 * Bypasses hipBLASLt (unsupported on gfx1201) with a hand-tuned
 * tiled shared-memory GEMM that works reliably on this architecture.
 *
 * C = alpha * A @ B + beta * C
 * A: [M, K]  B: [K, N]  C: [M, N]
 */

#include <hip/hip_runtime.h>
#include "bifrost_common.h"

#define TILE 32
#define VECTOR 4   // float4 loads — 128-bit aligned, efficient on RDNA 4

__global__ void __launch_bounds__(TILE * TILE, 2)
matmul_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
          float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta
) {
    __shared__ float As[TILE][TILE + 1];   // +1 avoids bank conflicts
    __shared__ float Bs[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N) {
        float existing = (beta != 0.0f) ? C[row * N + col] : 0.0f;
        C[row * N + col] = alpha * acc + beta * existing;
    }
}

// Batched GEMM — used for QKV projections (batch over sequence or heads)
__global__ void __launch_bounds__(TILE * TILE, 2)
batched_matmul_kernel(
    const float* __restrict__ A,   // [B, M, K]
    const float* __restrict__ B,   // [B, K, N]
          float* __restrict__ C,   // [B, M, N]
    int batch, int M, int N, int K
) {
    int b   = blockIdx.z;
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    const float* Ab = A + b * M * K;
    const float* Bb = B + b * K * N;
          float* Cb = C + b * M * N;

    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? Ab[row * K + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < K && col < N) ? Bb[bRow * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N)
        Cb[row * N + col] = acc;
}

// ── Host launchers ────────────────────────────────────────────────────────────

extern "C" void bifrost_matmul(
    const float* A, const float* B, float* C,
    int M, int N, int K, float alpha, float beta,
    hipStream_t stream
) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    hipLaunchKernelGGL(matmul_kernel, grid, block, 0, stream,
                       A, B, C, M, N, K, alpha, beta);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_batched_matmul(
    const float* A, const float* B, float* C,
    int batch, int M, int N, int K,
    hipStream_t stream
) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE, batch);
    hipLaunchKernelGGL(batched_matmul_kernel, grid, block, 0, stream,
                       A, B, C, batch, M, N, K);
    BIFROST_CHECK(hipGetLastError());
}
