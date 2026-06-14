#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__      \
                      << " - " << cudaGetErrorString(err) << std::endl;       \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

__global__ void vectorAddKernel(const float* b, const float* c, float* a, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        a[i] = b[i] + c[i];
    }
}

void vectorAddCPU(const std::vector<float>& b,
                  const std::vector<float>& c,
                  std::vector<float>& a) {
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = b[i] + c[i];
    }
}

bool checkResult(const std::vector<float>& cpu,
                 const std::vector<float>& gpu,
                 float tolerance = 1e-5f) {
    for (size_t i = 0; i < cpu.size(); ++i) {
        if (std::fabs(cpu[i] - gpu[i]) > tolerance) {
            std::cerr << "Mismatch at index " << i
                      << ": CPU = " << cpu[i]
                      << ", GPU = " << gpu[i] << std::endl;
            return false;
        }
    }
    return true;
}

float timeMemcpyH2D(float* d_b,
                    float* d_c,
                    const std::vector<float>& h_b,
                    const std::vector<float>& h_c,
                    size_t bytes) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return ms;
}

float timeMemcpyD2H(std::vector<float>& h_a_gpu,
                    const float* d_a,
                    size_t bytes) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(h_a_gpu.data(), d_a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return ms;
}

float timeKernel(const float* d_b,
                 const float* d_c,
                 float* d_a,
                 size_t n,
                 int blockSize,
                 int repeat) {
    int gridSize = static_cast<int>((n + blockSize - 1) / blockSize);

    // Warmup. This avoids measuring one-time startup effects.
    vectorAddKernel<<<gridSize, blockSize>>>(d_b, d_c, d_a, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int r = 0; r < repeat; ++r) {
        vectorAddKernel<<<gridSize, blockSize>>>(d_b, d_c, d_a, n);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return totalMs / repeat;
}

double timeCPU(const std::vector<float>& h_b,
               const std::vector<float>& h_c,
               std::vector<float>& h_a_cpu) {
    auto start = std::chrono::high_resolution_clock::now();

    vectorAddCPU(h_b, h_c, h_a_cpu);

    auto stop = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = stop - start;

    return elapsed.count();
}

void runBenchmark(size_t n, int blockSize, int repeat) {
    size_t bytes = n * sizeof(float);

    std::vector<float> h_b(n);
    std::vector<float> h_c(n);
    std::vector<float> h_a_cpu(n);
    std::vector<float> h_a_gpu(n);

    for (size_t i = 0; i < n; ++i) {
        h_b[i] = static_cast<float>(i % 100);
        h_c[i] = static_cast<float>((i * 2) % 100);
    }

    float* d_b = nullptr;
    float* d_c = nullptr;
    float* d_a = nullptr;

    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMalloc(&d_a, bytes));

    double cpuMs = timeCPU(h_b, h_c, h_a_cpu);

    float h2dMs = timeMemcpyH2D(d_b, d_c, h_b, h_c, bytes);
    float kernelMs = timeKernel(d_b, d_c, d_a, n, blockSize, repeat);
    float d2hMs = timeMemcpyD2H(h_a_gpu, d_a, bytes);

    bool correct = checkResult(h_a_cpu, h_a_gpu);

    double gpuTotalMs = static_cast<double>(h2dMs + kernelMs + d2hMs);

    // Vector add does two reads and one write: b[i], c[i], a[i].
    double kernelBytes = 3.0 * static_cast<double>(bytes);
    double kernelBandwidthGBs = kernelBytes / (kernelMs / 1000.0) / 1e9;

    double speedupKernelOnly = cpuMs / kernelMs;
    double speedupIncludingTransfers = cpuMs / gpuTotalMs;

    std::cout << std::fixed << std::setprecision(3);

    std::cout << n << ","
              << bytes / (1024.0 * 1024.0) << ","
              << blockSize << ","
              << cpuMs << ","
              << h2dMs << ","
              << kernelMs << ","
              << d2hMs << ","
              << gpuTotalMs << ","
              << kernelBandwidthGBs << ","
              << speedupKernelOnly << ","
              << speedupIncludingTransfers << ","
              << (correct ? "PASS" : "FAIL")
              << std::endl;

    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_a));
}

int main() {
    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cerr << "Using GPU: " << prop.name << std::endl;
    std::cerr << "Compute capability: " << prop.major << "." << prop.minor << std::endl;

    int blockSize = 256;
    int repeat = 100;

    std::cout << "N,MiB_per_array,block_size,cpu_ms,h2d_ms,kernel_ms,d2h_ms,gpu_total_ms,kernel_bandwidth_GBps,speedup_kernel_only,speedup_including_transfers,correct"
              << std::endl;

    std::vector<size_t> sizes = {
        1 << 20,  // about 1 million floats
        1 << 22,  // about 4 million floats
        1 << 24,  // about 16 million floats
        1 << 26   // about 67 million floats
    };

    for (size_t n : sizes) {
        runBenchmark(n, blockSize, repeat);
    }

    CUDA_CHECK(cudaDeviceReset());

    return 0;
}