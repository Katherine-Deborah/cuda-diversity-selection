// Dissimilar-half selection on the GPU, plus single-thread and OpenMP CPU baselines, a correctness check and a benchmark.
//   score q_i = ||A_i - B_i||; per subset keep the top 50% by q; sample the subset's quota at random from that half.
//   build (Windows): nvcc -O2 -std=c++17 -arch=sm_75 -allow-unsupported-compiler -Xcompiler /openmp dissim_cuda.cu -o dissim_cuda.exe
//   build (Linux):   nvcc -O2 -std=c++17 -Xcompiler -fopenmp dissim_cuda.cu -o dissim_cuda
//   run: dissim_cuda N K A.f32 B.f32 sub.u8 [reps=7]     (A, B: N x 384 float32 row-major; sub: N bytes, subset id 0..3)
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <random>
#include <fstream>
#include <iostream>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <omp.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

constexpr int D = 384, S = 4;
struct Seg { int off[S]; int half[S]; };           // subset s occupies sorted positions [off[s], off[s]+count[s]); its top half is the first half[s]

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); std::exit(1); } } while (0)

// ---------------------------------------------------------------- GPU kernels
// One warp per pair: lanes read the 384 floats as 96 float4 (coalesced), then shuffle-reduce the partial sums.
__global__ void dist_kernel(const float4* A, const float4* B, float* q, int N) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= N) return;                          // whole warp exits together, so the full-mask shuffles below are safe
    const float4* a = A + (size_t)warp * (D / 4); const float4* b = B + (size_t)warp * (D / 4);
    float s = 0.f;
    for (int j = lane; j < D / 4; j += 32) { float4 x = a[j], y = b[j]; float d0 = x.x - y.x, d1 = x.y - y.y, d2 = x.z - y.z, d3 = x.w - y.w; s += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3; }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) q[warp] = sqrtf(s);
}
// Key = (subset, descending q). q >= 0, so its float bits order like the number; inverting them sorts descending. Radix sort is stable -> ties keep index order.
__global__ void key1_kernel(const float* q, const uint8_t* sub, uint64_t* key, uint32_t* idx, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
    key[i] = ((uint64_t)sub[i] << 32) | (0xFFFFFFFFu - __float_as_uint(q[i])); idx[i] = i;
}
__device__ __forceinline__ uint32_t hash32(uint32_t x) { x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16; return x; }
// Pairs in the top half of their subset get a random key; the rest get the max key and sink to the end of the second sort.
__global__ void key2_kernel(const uint32_t* idx_sorted, const uint8_t* sub, Seg seg, uint64_t* key, uint32_t* idx, int N, uint32_t seed) {
    int p = blockIdx.x * blockDim.x + threadIdx.x; if (p >= N) return;
    uint32_t i = idx_sorted[p]; int s = sub[i]; bool elig = (p - seg.off[s]) < seg.half[s];
    key[p] = elig ? (((uint64_t)s << 32) | hash32(i * 2654435761u ^ seed)) : ~0ull; idx[p] = i;
}

// ---------------------------------------------------------------- shared helpers
std::vector<int> quotas(const std::vector<int>& cnt, int K) {     // largest remainder; sums to K exactly (same rule as src/quota.py)
    int N = 0; for (int c : cnt) N += c;
    std::vector<double> raw(S); std::vector<int> q(S); int sum = 0;
    for (int s = 0; s < S; ++s) { raw[s] = (double)K * cnt[s] / N; q[s] = (int)std::floor(raw[s]); sum += q[s]; }
    std::vector<int> ord(S); std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return raw[a] - q[a] > raw[b] - q[b]; });
    for (int t = 0; t < K - sum; ++t) q[ord[t]]++;
    return q;
}

// ---------------------------------------------------------------- CPU baseline (threads == 1: single thread; otherwise OpenMP only for the distance pass)
std::vector<int> cpu_select(const std::vector<float>& A, const std::vector<float>& B, const std::vector<uint8_t>& sub, int N, int K, uint32_t seed, int threads, std::vector<float>* q_out = nullptr) {
    std::vector<float> q(N);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < N; ++i) { const float* a = &A[(size_t)i * D]; const float* b = &B[(size_t)i * D]; float s = 0.f; for (int j = 0; j < D; ++j) { float d = a[j] - b[j]; s += d * d; } q[i] = std::sqrt(s); }
    std::vector<std::vector<int>> ix(S); for (int i = 0; i < N; ++i) ix[sub[i]].push_back(i);
    std::vector<int> cnt(S); for (int s = 0; s < S; ++s) cnt[s] = (int)ix[s].size();
    std::vector<int> quo = quotas(cnt, K), out; out.reserve(K); std::mt19937 rng(seed);
    for (int s = 0; s < S; ++s) {
        std::stable_sort(ix[s].begin(), ix[s].end(), [&](int a, int b) { return q[a] > q[b]; });
        int half = cnt[s] / 2;
        for (int t = 0; t < quo[s]; ++t) { int r = t + (int)(rng() % (uint32_t)(half - t)); std::swap(ix[s][t], ix[s][r]); out.push_back(ix[s][t]); }   // partial Fisher-Yates inside the top half
    }
    if (q_out) *q_out = q;
    return out;
}

// ---------------------------------------------------------------- GPU pipeline (buffers allocated once)
struct Gpu {
    int N, K; Seg seg; std::vector<int> quo, off2;
    float4 *dA, *dB; float* dq; uint8_t* dsub; uint64_t *k1, *k1s, *k2, *k2s; uint32_t *i1, *i1s, *i2, *i2s; void* tmp; size_t tmp_bytes;
    cudaStream_t st;
    Gpu(int N_, int K_, const std::vector<int>& cnt) : N(N_), K(K_) {
        int run = 0, run2 = 0; quo = quotas(cnt, K); off2.assign(S, 0);
        for (int s = 0; s < S; ++s) { seg.off[s] = run; seg.half[s] = cnt[s] / 2; run += cnt[s]; off2[s] = run2; run2 += seg.half[s]; }
        CK(cudaMalloc(&dA, (size_t)N * D * 4)); CK(cudaMalloc(&dB, (size_t)N * D * 4)); CK(cudaMalloc(&dq, N * 4)); CK(cudaMalloc(&dsub, N));
        CK(cudaMalloc(&k1, N * 8)); CK(cudaMalloc(&k1s, N * 8)); CK(cudaMalloc(&k2, N * 8)); CK(cudaMalloc(&k2s, N * 8));
        CK(cudaMalloc(&i1, N * 4)); CK(cudaMalloc(&i1s, N * 4)); CK(cudaMalloc(&i2, N * 4)); CK(cudaMalloc(&i2s, N * 4));
        tmp_bytes = 0; cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, k1, k1s, i1, i1s, N); CK(cudaMalloc(&tmp, tmp_bytes)); CK(cudaStreamCreate(&st));
    }
    void upload(const std::vector<float>& A, const std::vector<float>& B, const std::vector<uint8_t>& sub) {
        CK(cudaMemcpyAsync(dA, A.data(), (size_t)N * D * 4, cudaMemcpyHostToDevice, st)); CK(cudaMemcpyAsync(dB, B.data(), (size_t)N * D * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dsub, sub.data(), N, cudaMemcpyHostToDevice, st));
    }
    void select(uint32_t seed) {                      // result stays on the device: first quo[s] entries of segment s of i2s
        int T = 256, nb = (N + T - 1) / T, wb = (int)(((size_t)N * 32 + T - 1) / T);
        dist_kernel<<<wb, T, 0, st>>>(dA, dB, dq, N);
        key1_kernel<<<nb, T, 0, st>>>(dq, dsub, k1, i1, N);
        size_t b = tmp_bytes; CK(cub::DeviceRadixSort::SortPairs(tmp, b, k1, k1s, i1, i1s, N, 0, 34, st));            // 34 bits: subset id (bits 32-33) + the inverted-q bits below
        key2_kernel<<<nb, T, 0, st>>>(i1s, dsub, seg, k2, i2, N, seed);
        b = tmp_bytes; CK(cub::DeviceRadixSort::SortPairs(tmp, b, k2, k2s, i2, i2s, N, 0, 64, st));
        CK(cudaGetLastError());
    }
    std::vector<int> fetch() {
        std::vector<int> out(K); int w = 0;
        for (int s = 0; s < S; ++s) { CK(cudaMemcpyAsync(out.data() + w, i2s + off2[s], quo[s] * 4, cudaMemcpyDeviceToHost, st)); w += quo[s]; }
        CK(cudaStreamSynchronize(st)); return out;
    }
    std::vector<float> fetch_q() { std::vector<float> q(N); CK(cudaMemcpy(q.data(), dq, N * 4, cudaMemcpyDeviceToHost)); return q; }
};

// ---------------------------------------------------------------- main
template <class F> double median_ms(int reps, F f) {
    std::vector<double> t; for (int r = 0; r < reps; ++r) { auto a = std::chrono::steady_clock::now(); f(); auto b = std::chrono::steady_clock::now(); t.push_back(std::chrono::duration<double, std::milli>(b - a).count()); }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
template <class T> void readfile(const char* path, std::vector<T>& v, size_t n) { v.resize(n); std::ifstream f(path, std::ios::binary); if (!f.read((char*)v.data(), n * sizeof(T))) { std::fprintf(stderr, "cannot read %s\n", path); std::exit(1); } }

// Check: right size, no duplicates, quotas per subset, every pick has q >= the subset's top-half threshold (reference q, tolerance 1e-4).
bool check(const char* name, const std::vector<int>& sel, const std::vector<float>& qref, const std::vector<uint8_t>& sub, int N, int K) {
    std::vector<int> cnt(S, 0); for (int i = 0; i < N; ++i) cnt[sub[i]]++;
    std::vector<int> quo = quotas(cnt, K), got(S, 0); std::vector<char> seen(N, 0); bool ok = (int)sel.size() == K; int bad = 0;
    std::vector<float> thr(S);
    for (int s = 0; s < S; ++s) { std::vector<float> v; for (int i = 0; i < N; ++i) if (sub[i] == s) v.push_back(qref[i]); std::sort(v.begin(), v.end(), std::greater<float>()); thr[s] = v[cnt[s] / 2 - 1]; }
    for (int i : sel) { if (i < 0 || i >= N || seen[i]) { ok = false; continue; } seen[i] = 1; got[sub[i]]++; if (qref[i] < thr[sub[i]] - 1e-4f) bad++; }
    ok = ok && got == quo && bad == 0;
    std::printf("  check %-10s %s  (picks %zu, quotas match: %s, picks below top-half threshold: %d)\n", name, ok ? "PASS" : "FAIL", sel.size(), got == quo ? "yes" : "NO", bad);
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: dissim_cuda N K A.f32 B.f32 sub.u8 [reps]\n"); return 1; }
    int N = std::stoi(argv[1]), K = std::stoi(argv[2]), reps = argc > 6 ? std::stoi(argv[6]) : 7; const uint32_t seed = 0;
    std::vector<float> A, B; std::vector<uint8_t> sub; readfile(argv[3], A, (size_t)N * D); readfile(argv[4], B, (size_t)N * D); readfile(argv[5], sub, N);
    std::vector<int> cnt(S, 0); for (int i = 0; i < N; ++i) { if (sub[i] >= S) { std::fprintf(stderr, "bad subset id\n"); return 1; } cnt[sub[i]]++; }
    int nthreads = omp_get_max_threads();
    std::printf("N=%d K=%d D=%d  subsets=%d/%d/%d/%d  OpenMP threads=%d\n", N, K, D, cnt[0], cnt[1], cnt[2], cnt[3], nthreads);

    CK(cudaFree(0)); Gpu g(N, K, cnt); g.upload(A, B, sub); g.select(seed); CK(cudaStreamSynchronize(g.st));      // warm-up: context, kernels, sorts

    // ---- correctness
    std::vector<float> qcpu; auto sel_cpu = cpu_select(A, B, sub, N, K, seed, 1, &qcpu); auto sel_omp = cpu_select(A, B, sub, N, K, seed, nthreads);
    g.upload(A, B, sub); g.select(seed); auto sel_gpu = g.fetch(); auto qgpu = g.fetch_q();
    float maxdiff = 0; for (int i = 0; i < N; ++i) maxdiff = std::max(maxdiff, std::fabs(qcpu[i] - qgpu[i]));
    std::printf("max |q_gpu - q_cpu| = %.2e\n", maxdiff);
    bool ok = check("CPU 1 thr", sel_cpu, qcpu, sub, N, K) & check("CPU OpenMP", sel_omp, qcpu, sub, N, K) & check("GPU", sel_gpu, qcpu, sub, N, K);
    g.select(seed); auto sel_gpu2 = g.fetch(); std::printf("  GPU repeat with same seed identical: %s\n", sel_gpu2 == sel_gpu ? "yes" : "NO");
    { g.select(seed + 1); auto o = g.fetch(); std::printf("  GPU different seed differs: %s\n", o != sel_gpu ? "yes" : "NO"); }
    std::printf("  (sampling uses a different RNG than Python/CPU, so the sampled sets differ by design; the top-half sets are what must agree)\n");

    // ---- benchmark (median of reps)
    double t_cpu = median_ms(reps, [&] { cpu_select(A, B, sub, N, K, seed, 1); });
    double t_omp = median_ms(reps, [&] { cpu_select(A, B, sub, N, K, seed, nthreads); });
    double t_gpu = median_ms(reps, [&] { g.select(seed); CK(cudaStreamSynchronize(g.st)); });                                  // data already on the GPU, result stays there
    double t_gpuk = median_ms(reps, [&] { int T = 256, wb = (int)(((size_t)N * 32 + T - 1) / T); dist_kernel<<<wb, T, 0, g.st>>>(g.dA, g.dB, g.dq, N); CK(cudaStreamSynchronize(g.st)); });
    double t_e2e = median_ms(reps, [&] { g.upload(A, B, sub); g.select(seed); g.fetch(); });                                   // host -> device copy, select, K indices back
    std::printf("\nmedian of %d runs (ms):\n  CPU, 1 thread           %9.2f\n  CPU, OpenMP %2d threads  %9.2f   (distance pass only is parallel)\n  GPU, data resident      %9.2f   (of which distance kernel %.2f)\n  GPU, end to end         %9.2f   (copy A,B,subset in + select + K indices out)\n", reps, t_cpu, nthreads, t_omp, t_gpu, t_gpuk, t_e2e);
    std::printf("  speedup vs 1 thread: resident %.1fx, end-to-end %.1fx;  vs OpenMP: resident %.1fx, end-to-end %.1fx\n", t_cpu / t_gpu, t_cpu / t_e2e, t_omp / t_gpu, t_omp / t_e2e);
    std::printf("CSV,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n", N, K, t_cpu, t_omp, t_gpuk, t_gpu, t_e2e);
    return ok ? 0 : 2;
}
