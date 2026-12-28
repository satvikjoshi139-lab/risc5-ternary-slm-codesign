// Phase 7: AMD HIP Port — Warp/Wavefront 2-bit Packed Ternary MatVec Kernel
// Build on AMD ROCm GPU:
//   hipcc -O3 gpu/bench_hip.cpp -o gpu/bench_hip
// Inspect AMD ISA:
//   hipcc -O3 -save-temps gpu/bench_hip.cpp -o gpu/bench_hip

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>

__global__ void ternary_packed_matvec_hip(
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

    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset);
    }
    if (threadIdx.x == 0) {
        y[row] = acc;
    }
}

int main() {
    const int M = 1024, K = 256, K_packed = K / 4;
    float *d_x = nullptr, *d_y = nullptr;
    uint8_t *d_w = nullptr;
    hipMalloc(&d_x, K * sizeof(float));
    hipMalloc(&d_w, M * K_packed * sizeof(uint8_t));
    hipMalloc(&d_y, M * sizeof(float));
    hipMemset(d_x, 0, K * sizeof(float));
    hipMemset(d_w, 0x15, M * K_packed * sizeof(uint8_t));

    hipEvent_t st, ed;
    hipEventCreate(&st); hipEventCreate(&ed);
    hipLaunchKernelGGL(ternary_packed_matvec_hip, dim3(M), dim3(64), 0, 0, d_x, d_w, d_y, M, K_packed);
    hipDeviceSynchronize();

    hipEventRecord(st);
    for (int i = 0; i < 200; i++) {
        hipLaunchKernelGGL(ternary_packed_matvec_hip, dim3(M), dim3(64), 0, 0, d_x, d_w, d_y, M, K_packed);
    }
    hipEventRecord(ed);
    hipEventSynchronize(ed);

    float ms = 0.0f;
    hipEventElapsedTime(&ms, st, ed);
    printf("HIP ternary_packed_matvec (%dx%d): %.4f ms/iter\n", M, K, ms / 200.0f);

    hipFree(d_x); hipFree(d_w); hipFree(d_y);
    return 0;
}
