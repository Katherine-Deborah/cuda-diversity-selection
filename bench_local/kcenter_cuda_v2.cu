// Greedy k-center, CUDA version 2 ("optimized"): coalesced loads + the whole k-round loop stays on the GPU.
//   v1 (Surpreet): thread-per-point on row-major X (neighbouring threads read rows 4.6 KB apart), N flags copied to the GPU and block winners
//                  copied back and merged on the host EVERY round.
//   v2 (this):     X is transposed once on the GPU to Xt[j*N + i], so thread i reads Xt[j*N+i] (neighbouring threads read neighbouring floats = coalesced);
//                  per point the sum over j is still sequential, so distances are BIT-IDENTICAL to the CPU reference (build with --fmad=false);
//                  selected points are marked by distance = -1 (no flag array), the block-winner merge and the next centre are chosen on the GPU,
//                  so a round is 3 kernel launches and no host copy; only the k selected indices come back at the end.
//   build: nvcc -O2 --fmad=false -std=c++17 kcenter_cuda_v2.cu -o kcenter_cuda_v2      run: kcenter_cuda_v2 N D k file [start=0] [threads=256] [warm=0]
#include <string>
#include <fstream>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <cstdlib>
#include <cfloat>
#include <chrono>

static int g_threads = 256;
static void check_cuda(cudaError_t e) { if (e != cudaSuccess) { std::cerr << "CUDA error: " << cudaGetErrorString(e) << std::endl; std::exit(EXIT_FAILURE); } }

__global__ void fill_kernel(float* a, float v, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = v; }

// X (N x D, row-major) -> Xt (D x N), 32x32 tiles through shared memory so both the reads and the writes are coalesced.
__global__ void transpose_kernel(const float* X, float* Xt, int N, int D) {
    __shared__ float tile[32][33];
    int i0 = blockIdx.x * 32, j0 = blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
    for (int r = ty; r < 32; r += 8) { int i = i0 + r, j = j0 + tx; if (i < N && j < D) tile[r][tx] = X[(size_t)i * D + j]; }
    __syncthreads();
    for (int r = ty; r < 32; r += 8) { int j = j0 + r, i = i0 + tx; if (j < D && i < N) Xt[(size_t)j * N + i] = tile[tx][r]; }
}

// centre[j] = Xt[j*N + c], c = the centre chosen for this round (read on the device, no host involvement)
__global__ void gather_center(const float* Xt, const int* sel, int it, int N, int D, float* center) {
    int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= D) return;
    center[j] = Xt[(size_t)j * N + sel[it]];
}

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }   // larger distance wins, ties -> smaller index

// One thread per point: new distance to the nearest centre, then a block-level (distance, index) max in shared memory.
// A selected point has distance -1 forever (min(-1, d) = -1), so it never wins and no selected-flag array is needed.
__global__ void update_blockmax(const float* Xt, const float* center, const int* sel, int it, float* dist, float* bmax, int* bidx, int N, int D) {
    extern __shared__ unsigned char smem[];
    float* sv = reinterpret_cast<float*>(smem); int* si = reinterpret_cast<int*>(&sv[blockDim.x]);
    int tid = threadIdx.x, p = blockIdx.x * blockDim.x + tid; float val = -2.0f; int idx = N;
    if (p < N) {
        float s = 0.0f;
        for (int j = 0; j < D; ++j) { float diff = Xt[(size_t)j * N + p] - center[j]; s += diff * diff; }   // same order as the CPU loop -> bit-identical
        float nd = fminf(dist[p], s);
        if (p == sel[it]) nd = -1.0f;
        dist[p] = nd; val = nd; idx = p;
    }
    sv[tid] = val; si[tid] = idx; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st && better(sv[tid + st], si[tid + st], sv[tid], si[tid])) { sv[tid] = sv[tid + st]; si[tid] = si[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) { bmax[blockIdx.x] = sv[0]; bidx[blockIdx.x] = si[0]; }
}

// One block: max over the block winners, writes the next centre into sel[it_next].
__global__ void final_argmax(const float* bmax, const int* bidx, int nb, int* sel, int it_next, int N) {
    __shared__ float sv[1024]; __shared__ int si[1024];
    int tid = threadIdx.x; float v = -3.0f; int ix = N;
    for (int b = tid; b < nb; b += blockDim.x) if (better(bmax[b], bidx[b], v, ix)) { v = bmax[b]; ix = bidx[b]; }
    sv[tid] = v; si[tid] = ix; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st && better(sv[tid + st], si[tid + st], sv[tid], si[tid])) { sv[tid] = sv[tid + st]; si[tid] = si[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) sel[it_next] = si[0];
}

std::vector<int> kcenter_cuda_v2(const std::vector<float>& X, int N, int D, int k, int start) {
    if (N <= 0 || D <= 0 || k <= 0 || k > N || start < 0 || start >= N || X.size() != (size_t)N * D) throw std::invalid_argument("Invalid k-center inputs");
    const int T = g_threads, nb = (N + T - 1) / T;
    float *dX, *dXt, *dist, *center, *bmax; int *sel, *bidx;
    check_cuda(cudaMalloc(&dX, (size_t)N * D * 4)); check_cuda(cudaMalloc(&dXt, (size_t)N * D * 4)); check_cuda(cudaMalloc(&dist, N * 4));
    check_cuda(cudaMalloc(&center, D * 4)); check_cuda(cudaMalloc(&bmax, nb * 4)); check_cuda(cudaMalloc(&bidx, nb * 4)); check_cuda(cudaMalloc(&sel, k * 4));
    check_cuda(cudaMemcpy(dX, X.data(), (size_t)N * D * 4, cudaMemcpyHostToDevice));
    transpose_kernel<<<dim3((N + 31) / 32, (D + 31) / 32), dim3(32, 8)>>>(dX, dXt, N, D); check_cuda(cudaGetLastError());
    fill_kernel<<<(N + 255) / 256, 256>>>(dist, FLT_MAX, N);
    check_cuda(cudaMemcpy(sel, &start, 4, cudaMemcpyHostToDevice));
    const size_t shm = (size_t)T * 8;
    for (int it = 0; it < k; ++it) {                                   // asynchronous: nothing below waits on the host
        gather_center<<<(D + 255) / 256, 256>>>(dXt, sel, it, N, D, center);
        update_blockmax<<<nb, T, shm>>>(dXt, center, sel, it, dist, bmax, bidx, N, D);
        if (it < k - 1) final_argmax<<<1, 1024>>>(bmax, bidx, nb, sel, it + 1, N);
    }
    check_cuda(cudaGetLastError());
    std::vector<int> out(k);
    check_cuda(cudaMemcpy(out.data(), sel, k * 4, cudaMemcpyDeviceToHost));          // the only device-to-host copy
    cudaFree(dX); cudaFree(dXt); cudaFree(dist); cudaFree(center); cudaFree(bmax); cudaFree(bidx); cudaFree(sel);
    return out;
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::stoi(argv[1]) : 2000, D = argc > 2 ? std::stoi(argv[2]) : 1152, k = argc > 3 ? std::stoi(argv[3]) : 100;
    if (N <= 0 || D <= 0 || k <= 0 || k > N) { std::cerr << "Invalid benchmark dimensions\n"; return 1; }
    if (argc > 6) g_threads = std::stoi(argv[6]);
    std::vector<float> X((size_t)N * D);
    if (argc > 4) { std::ifstream f(argv[4], std::ios::binary); if (!f.read(reinterpret_cast<char*>(X.data()), (std::streamsize)(X.size() * sizeof(float)))) { std::cerr << "Failed to read embedding file\n"; return 1; } }
    else for (int i = 0; i < N; ++i) for (int j = 0; j < D; ++j) X[(size_t)i * D + j] = (float)(((size_t)i * 131 + (size_t)j * 17) % 1009) / 1009.0f;
    if (argc > 7 && std::string(argv[7]) == "1") check_cuda(cudaFree(0));         // warm start: create the CUDA context before the timer
    auto b = std::chrono::steady_clock::now();
    std::vector<int> sel = kcenter_cuda_v2(X, N, D, k, argc > 5 ? std::stoi(argv[5]) : 0);
    check_cuda(cudaDeviceSynchronize());
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
    std::cout << "CUDA-v2 N=" << N << " D=" << D << " k=" << k << "\nTime: " << s << " seconds\nSelected indices:";
    for (int i : sel) std::cout << " " << i;
    std::cout << "\n";
    return 0;
}
