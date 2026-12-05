// Optimized CPU greedy k-center: OpenMP threads across points + SIMD across points on a transposed copy of X.
// For every point the sum over the features is still sequential in the same order as the scalar reference, so distances and picks are
// BIT-IDENTICAL to it (no fused multiply-add: build with -ffp-contract=off). The speedup over the scalar loop comes only from threads and SIMD.
//   build (GCC):  g++ -O3 -mavx2 -ffp-contract=off -fopenmp -std=c++17 kcenter_cpu_opt.cpp -o kcenter_cpu_opt
//   build (MSVC): cl /EHsc /O2 /std:c++17 /openmp:experimental /arch:AVX2 /fp:precise kcenter_cpu_opt.cpp
//   run:   kcenter_cpu_opt N D k file [start=0] [threads=all]
#include <string>
#pragma fp_contract(off)   // MSVC: no fused multiply-add, so sums are bit-identical to the scalar reference
#include <fstream>
#include <iostream>
#include <vector>
#include <cfloat>
#include <chrono>
#include <algorithm>
#include <omp.h>

std::vector<size_t> kcenter_cpu_opt(const std::vector<float>& X, size_t N, size_t D, size_t k, size_t start, int nthreads) {
    std::vector<float> Xt(N * D);                                              // feature-major copy: Xt[j*N + i]
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (long long i = 0; i < (long long)N; ++i) for (size_t j = 0; j < D; ++j) Xt[j * N + i] = X[(size_t)i * D + j];
    std::vector<float> dist(N, FLT_MAX); std::vector<size_t> sel; sel.reserve(k); sel.push_back(start);
    constexpr size_t CH = 1024;                                                // points per chunk: the partial sums stay in L1
    for (size_t it = 0; it < k; ++it) {
        const size_t c = sel.back(); float bv = -2.0f; size_t bi = N;
        #pragma omp parallel num_threads(nthreads)
        {
            float lv = -2.0f; size_t li = N;
            #pragma omp for schedule(static) nowait
            for (long long b = 0; b < (long long)((N + CH - 1) / CH); ++b) {
                const size_t i0 = (size_t)b * CH, m = std::min(CH, N - i0); float s[CH];
                for (size_t t = 0; t < m; ++t) s[t] = 0.0f;
                for (size_t j = 0; j < D; ++j) {
                    const float cj = Xt[j * N + c]; const float* row = &Xt[j * N + i0];
                    #pragma omp simd
                    for (size_t t = 0; t < m; ++t) { float diff = row[t] - cj; s[t] += diff * diff; }
                }
                for (size_t t = 0; t < m; ++t) {
                    const size_t i = i0 + t; float nd = std::min(dist[i], s[t]); if (i == c) nd = -1.0f; dist[i] = nd;
                    if (nd > lv || (nd == lv && i < li)) { lv = nd; li = i; }
                }
            }
            #pragma omp critical
            { if (lv > bv || (lv == bv && li < bi)) { bv = lv; bi = li; } }
        }
        if (it + 1 < k) sel.push_back(bi);
    }
    return sel;
}

int main(int argc, char** argv) {
    size_t N = argc > 1 ? std::stoull(argv[1]) : 2000, D = argc > 2 ? std::stoull(argv[2]) : 1152, k = argc > 3 ? std::stoull(argv[3]) : 100;
    size_t start = argc > 5 ? std::stoull(argv[5]) : 0; int nt = argc > 6 ? std::stoi(argv[6]) : omp_get_max_threads();
    if (N == 0 || D == 0 || k == 0 || k > N || start >= N) { std::cerr << "Invalid benchmark dimensions\n"; return 1; }
    std::vector<float> X(N * D); std::ifstream f(argv[4], std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(X.data()), (std::streamsize)(X.size() * sizeof(float)))) { std::cerr << "Failed to read embedding file\n"; return 1; }
    auto b = std::chrono::steady_clock::now(); std::vector<size_t> sel = kcenter_cpu_opt(X, N, D, k, start, nt);
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
    std::cout << "CPU-opt N=" << N << " D=" << D << " k=" << k << " threads=" << nt << "\nTime: " << s << " seconds\nSelected indices:";
    for (size_t i : sel) std::cout << " " << i;
    std::cout << "\n";
    return 0;
}
