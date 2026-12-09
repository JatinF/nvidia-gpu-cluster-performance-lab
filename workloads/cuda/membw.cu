// GPU memory-bandwidth and host<->device copy microbenchmark.
// Build: nvcc -O3 -arch=native -o build/membw workloads/cuda/membw.cu
// Run:   ./build/membw [MiB=1024] [iters=20]
// Prints one GPULAB_METRICS JSON line. NOT RUN in this repository's CI (no GPU); see docs/hardware-requirements.md.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); return 1; } } while (0)

__global__ void copy_kernel(const float4* __restrict__ in, float4* __restrict__ out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) out[i] = in[i];
}

static float time_ms(cudaEvent_t a, cudaEvent_t b) { float ms = 0; cudaEventElapsedTime(&ms, a, b); return ms; }

int main(int argc, char** argv) {
  size_t mib = argc > 1 ? strtoull(argv[1], nullptr, 10) : 1024;
  int iters = argc > 2 ? atoi(argv[2]) : 20;
  size_t bytes = mib << 20, n = bytes / sizeof(float4);
  int dev = 0; cudaDeviceProp prop; CHECK(cudaGetDevice(&dev)); CHECK(cudaGetDeviceProperties(&prop, dev));
  float4 *d_in, *d_out; void* h_pinned;
  CHECK(cudaMalloc(&d_in, bytes)); CHECK(cudaMalloc(&d_out, bytes)); CHECK(cudaMallocHost(&h_pinned, bytes));
  CHECK(cudaMemset(d_in, 1, bytes));
  cudaEvent_t s, e; CHECK(cudaEventCreate(&s)); CHECK(cudaEventCreate(&e));
  int blocks = prop.multiProcessorCount * 8, threads = 256;
  copy_kernel<<<blocks, threads>>>(d_in, d_out, n); CHECK(cudaDeviceSynchronize());   // warmup
  CHECK(cudaEventRecord(s));
  for (int i = 0; i < iters; ++i) copy_kernel<<<blocks, threads>>>(d_in, d_out, n);
  CHECK(cudaEventRecord(e)); CHECK(cudaEventSynchronize(e));
  double d2d = 2.0 * bytes * iters / (time_ms(s, e) / 1e3) / 1e9;   // read + write
  CHECK(cudaEventRecord(s));
  for (int i = 0; i < iters; ++i) CHECK(cudaMemcpy(d_in, h_pinned, bytes, cudaMemcpyHostToDevice));
  CHECK(cudaEventRecord(e)); CHECK(cudaEventSynchronize(e));
  double h2d = (double)bytes * iters / (time_ms(s, e) / 1e3) / 1e9;
  CHECK(cudaEventRecord(s));
  for (int i = 0; i < iters; ++i) CHECK(cudaMemcpy(h_pinned, d_out, bytes, cudaMemcpyDeviceToHost));
  CHECK(cudaEventRecord(e)); CHECK(cudaEventSynchronize(e));
  double d2h = (double)bytes * iters / (time_ms(s, e) / 1e3) / 1e9;
  printf("GPULAB_METRICS {\"workload\":\"membw\",\"device\":\"%s\",\"bytes\":%zu,\"iters\":%d,"
         "\"d2d_copy_gbs\":%.2f,\"h2d_pinned_gbs\":%.2f,\"d2h_pinned_gbs\":%.2f,\"evidence_tier\":\"single_gpu\"}\n",
         prop.name, bytes, iters, d2d, h2d, d2h);
  cudaFree(d_in); cudaFree(d_out); cudaFreeHost(h_pinned);
  return 0;
}
