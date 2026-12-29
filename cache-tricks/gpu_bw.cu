// GPU DRAM read-bandwidth probe used for the 6d interference test: one kernel
// streams a 4 GB buffer for N seconds (globaltimer deadline) and reports GB/s.
// Build: nvcc -O3 -arch=sm_121 -o gpu_bw gpu_bw.cu ; Run: gpu_bw <seconds> [blocks]
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void hog(const uint4* b, size_t n, unsigned long long ns, unsigned long long* out) {
  unsigned long long t0 = gt(), by = 0; unsigned a = 0;
  for (;;) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = __ldcs(b + i); a ^= v.x ^ v.w; by += 16; }
    if (gt() - t0 > ns) break;
  }
  if (a == 0x9e3779b9u) out[1] = a;
  atomicAdd(out, by);
}
int main(int c, char** v) {
  double sec = atof(v[1]); int blocks = c > 2 ? atoi(v[2]) : 96;
  size_t bytes = (size_t)4 << 30; uint4* b; cudaMalloc(&b, bytes); cudaMemset(b, 1, bytes);
  unsigned long long* o; cudaMalloc(&o, 16); cudaMemset(o, 0, 16);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  hog<<<blocks, 512>>>(b, bytes / 16, 50000000ull, o); cudaDeviceSynchronize(); cudaMemset(o, 0, 16);
  cudaEventRecord(e0); hog<<<blocks, 512>>>(b, bytes / 16, (unsigned long long)(sec * 1e9), o); cudaEventRecord(e1); cudaEventSynchronize(e1);
  float ms; cudaEventElapsedTime(&ms, e0, e1); unsigned long long by; cudaMemcpy(&by, o, 8, cudaMemcpyDeviceToHost);
  printf("{\"gpu_bw\":1,\"blocks\":%d,\"seconds\":%.2f,\"GBps\":%.1f}\n", blocks, ms / 1000, by / (ms * 1e6));
  return cudaGetLastError() != cudaSuccess;
}
