// Per-component timing of ONE k-center round, for v1 (Surpreet's kernels) and v2 (coalesced, GPU-resident loop).
// Each component is repeated R times in isolation on the real features (the work per round does not depend on the values), so the numbers are a
// per-round time breakdown and an achieved memory bandwidth for the distance-update kernel.
//   build: nvcc -O2 --fmad=false -std=c++17 prof_rounds.cu -o prof_rounds        run: prof_rounds file N D [R=100]
#include <string>
#include <fstream>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstdio>
#include <cfloat>
#include <chrono>
using Clock = std::chrono::steady_clock;
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA error %s line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

// ---- v1 kernels (verbatim logic from Surpreet's kcenter_cuda.cu)
__global__ void update_distances(const float* X, const float* center, float* distances, int N, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
    float dist = 0.0f; for (int j = 0; j < dim; ++j) { float diff = X[i * dim + j] - center[j]; dist += diff * diff; }
    distances[i] = fminf(distances[i], dist);
}
__global__ void reduce_max(const float* distances, const int* selected, float* block_max, int* block_index, int N) {
    extern __shared__ unsigned char shared_memory[];
    float* sd = reinterpret_cast<float*>(shared_memory); int* si = reinterpret_cast<int*>(&sd[blockDim.x]);
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid; float value = -1.0f; int index = N;
    if (i < N && selected[i] == 0) { value = distances[i]; index = i; }
    sd[tid] = value; si[tid] = index; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) { float ov = sd[tid + s]; int oi = si[tid + s]; if (ov > sd[tid] || (ov == sd[tid] && oi < si[tid])) { sd[tid] = ov; si[tid] = oi; } }
        __syncthreads();
    }
    if (tid == 0) { block_max[blockIdx.x] = sd[0]; block_index[blockIdx.x] = si[0]; }
}
// ---- v2 kernels (same as kcenter_cuda_v2.cu)
__global__ void fill_kernel(float* a, float v, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = v; }
__global__ void transpose_kernel(const float* X, float* Xt, int N, int D) {
    __shared__ float tile[32][33]; int i0 = blockIdx.x * 32, j0 = blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
    for (int r = ty; r < 32; r += 8) { int i = i0 + r, j = j0 + tx; if (i < N && j < D) tile[r][tx] = X[(size_t)i * D + j]; }
    __syncthreads();
    for (int r = ty; r < 32; r += 8) { int j = j0 + r, i = i0 + tx; if (j < D && i < N) Xt[(size_t)j * N + i] = tile[tx][r]; }
}
__global__ void gather_center(const float* Xt, const int* sel, int it, int N, int D, float* center) { int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= D) return; center[j] = Xt[(size_t)j * N + sel[it]]; }
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
__global__ void update_blockmax(const float* Xt, const float* center, const int* sel, int it, float* dist, float* bmax, int* bidx, int N, int D) {
    extern __shared__ unsigned char smem[]; float* sv = reinterpret_cast<float*>(smem); int* si = reinterpret_cast<int*>(&sv[blockDim.x]);
    int tid = threadIdx.x, p = blockIdx.x * blockDim.x + tid; float val = -2.0f; int idx = N;
    if (p < N) { float s = 0.0f; for (int j = 0; j < D; ++j) { float diff = Xt[(size_t)j * N + p] - center[j]; s += diff * diff; }
        float nd = fminf(dist[p], s); if (p == sel[it]) nd = -1.0f; dist[p] = nd; val = nd; idx = p; }
    sv[tid] = val; si[tid] = idx; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (tid < st && better(sv[tid + st], si[tid + st], sv[tid], si[tid])) { sv[tid] = sv[tid + st]; si[tid] = si[tid + st]; } __syncthreads(); }
    if (tid == 0) { bmax[blockIdx.x] = sv[0]; bidx[blockIdx.x] = si[0]; }
}
__global__ void final_argmax(const float* bmax, const int* bidx, int nb, int* sel, int it_next, int N) {
    __shared__ float sv[1024]; __shared__ int si[1024]; int tid = threadIdx.x; float v = -3.0f; int ix = N;
    for (int b = tid; b < nb; b += blockDim.x) if (better(bmax[b], bidx[b], v, ix)) { v = bmax[b]; ix = bidx[b]; }
    sv[tid] = v; si[tid] = ix; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (tid < st && better(sv[tid + st], si[tid + st], sv[tid], si[tid])) { sv[tid] = sv[tid + st]; si[tid] = si[tid + st]; } __syncthreads(); }
    if (tid == 0) sel[it_next] = si[0];
}

template <class F> double ev_ms(int R, F launch) {                       // mean GPU time of one launch, from CUDA events
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); launch(); cudaDeviceSynchronize();
    cudaEventRecord(a); for (int r = 0; r < R; ++r) launch(); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b); return ms / R;
}
template <class F> double cpu_ms(int R, F f) { f(); auto t = Clock::now(); for (int r = 0; r < R; ++r) f(); return std::chrono::duration<double, std::milli>(Clock::now() - t).count() / R; }

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("usage: prof_rounds file N D [R]\n"); return 1; }
    const int N = std::stoi(argv[2]), D = std::stoi(argv[3]), R = argc > 4 ? std::stoi(argv[4]) : 100;
    std::vector<float> X((size_t)N * D); { std::ifstream f(argv[1], std::ios::binary); if (!f.read((char*)X.data(), X.size() * 4)) { std::printf("read failed\n"); return 1; } }
    float *dX, *dXt, *dist, *center, *bmax; int *selflags, *sel, *bidx; const double bytes = (double)N * D * 4;
    CK(cudaMalloc(&dX, bytes)); CK(cudaMalloc(&dXt, bytes)); CK(cudaMalloc(&dist, N * 4)); CK(cudaMalloc(&center, D * 4)); CK(cudaMalloc(&selflags, N * 4)); CK(cudaMalloc(&sel, 4 * 4096)); CK(cudaMalloc(&bmax, 4 * N)); CK(cudaMalloc(&bidx, 4 * N));
    CK(cudaMemcpy(dX, X.data(), bytes, cudaMemcpyHostToDevice)); transpose_kernel<<<dim3((N + 31) / 32, (D + 31) / 32), dim3(32, 8)>>>(dX, dXt, N, D);
    fill_kernel<<<(N + 255) / 256, 256>>>(dist, 1e30f, N); CK(cudaMemset(selflags, 0, N * 4)); CK(cudaMemset(sel, 0, 4 * 4096)); CK(cudaMemset(center, 0, D * 4)); CK(cudaDeviceSynchronize());
    std::vector<int> hflags(N, 0); std::vector<float> hmax(N); std::vector<int> hidx(N);
    std::printf("N=%d D=%d, one round, mean of %d repeats; update kernel streams %.1f MB\n", N, D, R, bytes / 1e6);
    std::printf("%-34s %10s %10s %10s %10s %10s | %9s %12s\n", "variant", "H2D(us)", "update(us)", "reduce(us)", "D2H(us)", "merge(us)", "round(us)", "update GB/s");
    for (int T : {256, 32}) {                                            // ---- v1
        int nb = (N + T - 1) / T; size_t shm = T * 8;
        double h2d = cpu_ms(R, [&] { cudaMemcpy(selflags, hflags.data(), N * 4, cudaMemcpyHostToDevice); cudaMemcpy(center, X.data(), D * 4, cudaMemcpyHostToDevice); }) * 1e3;
        double upd = ev_ms(R, [&] { update_distances<<<nb, T>>>(dX, center, dist, N, D); }) * 1e3;
        double red = ev_ms(R, [&] { reduce_max<<<nb, T, shm>>>(dist, selflags, bmax, bidx, N); }) * 1e3;
        double d2h = cpu_ms(R, [&] { cudaMemcpy(hmax.data(), bmax, nb * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hidx.data(), bidx, nb * 4, cudaMemcpyDeviceToHost); }) * 1e3;
        double mer = cpu_ms(R, [&] { float bd = -1.f; int bi = N; for (int b = 0; b < nb; ++b) if (hmax[b] > bd || (hmax[b] == bd && hidx[b] < bi)) { bd = hmax[b]; bi = hidx[b]; } volatile int sink = bi; (void)sink; }) * 1e3;
        double tot = h2d + upd + red + d2h + mer; char name[64]; std::snprintf(name, 64, "v1 original, %d threads/block", T);
        std::printf("%-34s %10.1f %10.1f %10.1f %10.1f %10.1f | %9.1f %12.1f\n", name, h2d, upd, red, d2h, mer, tot, bytes / (upd * 1e-6) / 1e9);
    }
    for (int T : {256, 32}) {                                            // ---- v2
        int nb = (N + T - 1) / T; size_t shm = T * 8;
        double g = ev_ms(R, [&] { gather_center<<<(D + 255) / 256, 256>>>(dXt, sel, 0, N, D, center); }) * 1e3;
        double u = ev_ms(R, [&] { update_blockmax<<<nb, T, shm>>>(dXt, center, sel, 0, dist, bmax, bidx, N, D); }) * 1e3;
        double f = ev_ms(R, [&] { final_argmax<<<1, 1024>>>(bmax, bidx, nb, sel, 1, N); }) * 1e3;
        double tot = ev_ms(R, [&] { gather_center<<<(D + 255) / 256, 256>>>(dXt, sel, 0, N, D, center); update_blockmax<<<nb, T, shm>>>(dXt, center, sel, 0, dist, bmax, bidx, N, D); final_argmax<<<1, 1024>>>(bmax, bidx, nb, sel, 1, N); }) * 1e3;
        char name[64]; std::snprintf(name, 64, "v2 coalesced+GPU loop, %d thr/blk", T);
        std::printf("%-34s %10s %10.1f %10.1f %10s %10s | %9.1f %12.1f   (gather %.1f us)\n", name, "0", u, f, "0", "0", tot, bytes / (u * 1e-6) / 1e9, g);
    }
    return 0;
}
