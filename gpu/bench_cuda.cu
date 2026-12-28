// Phase 7: Minimal CUDA C++ Warp-Level 2-bit Packed Ternary MatVec Kernel
// Build on NVIDIA GPU / Colab:
//   nvcc -O3 -arch=sm_75 gpu/bench_cuda.cu -o gpu/bench_cuda
// Inspect PTX / SASS instruction mix:
//   nvcc -O3 -arch=sm_75 -ptx gpu/bench_cuda.cu -o gpu/bench_cuda.ptx
//   cuobjdump --dump-sass gpu/bench_cuda > gpu/bench_cuda.sass

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

__global__ void ternary_packed_matvec_cuda(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    float* __restrict__ y,
    int M,
    int K_packed
) {
    int row = blockIdx.x;
    if (row >= M) return;

    float acc = 0.0f;
    const uint8_t* w_row = w_packed + row * K_packed;

    // Each thread handles strided packed bytes (4 ternary weights per byte).
    // Branchless predication compiles cleanly to LOP3/SHF + SELP + IADD3/FADD
    // with ZERO weight multiplications (no FMUL/HFMA on weights).
    for (int b = threadIdx.x; b < K_packed; b += blockDim.x) {
        uint32_t packed = (uint32_t)w_row[b];
        int base_k = b << 2;

        #pragma unroll
        for (int slot = 0; slot < 4; slot++) {
            uint32_t code = (packed >> (slot << 1)) & 3U;
            float xv = x[base_k + slot];
            float pos = (code == 1U) ? xv : 0.0f;
            float neg = (code == 2U) ? xv : 0.0f;
            acc += (pos - neg);
        }
    }

    // Warp-level butterfly reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (threadIdx.x == 0) {
        y[row] = acc;
    }
}

int main() {
    const int M = 1024, K = 256, K_packed = K / 4;
    float *d_x = nullptr, *d_y = nullptr;
    uint8_t *d_w = nullptr;
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_w, M * K_packed * sizeof(uint8_t));
    cudaMalloc(&d_y, M * sizeof(float));
    cudaMemset(d_x, 0, K * sizeof(float));
    cudaMemset(d_w, 0x15, M * K_packed * sizeof(uint8_t));

    cudaEvent_t st, ed;
    cudaEventCreate(&st); cudaEventCreate(&ed);
    ternary_packed_matvec_cuda<<<M, 32>>>(d_x, d_w, d_y, M, K_packed);
    cudaDeviceSynchronize();

    cudaEventRecord(st);
    for (int i = 0; i < 200; i++) {
        ternary_packed_matvec_cuda<<<M, 32>>>(d_x, d_w, d_y, M, K_packed);
    }
    cudaEventRecord(ed);
    cudaEventSynchronize(ed);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, st, ed);
    printf("CUDA ternary_packed_matvec (%dx%d): %.4f ms/iter\n", M, K, ms / 200.0f);

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    return 0;
}
