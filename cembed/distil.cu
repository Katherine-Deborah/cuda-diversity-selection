// DistilBERT reward-model FORWARD in CUDA (src/reward.py: DistilBERT + scalar head on the [CLS] token), for fast evaluation. Based on minilm2.cu.
// usage: distil weights.bin tokens.txt scores.bin [batch=64] [--tf32] [--prof]
//   tokens.txt: one sequence per line, space-separated ids incl. [CLS]/[SEP] (written by cembed/export_distil.py, same encoding as reward.encode)
//   scores.bin: float32 [n_sequences], reward r = head(hidden[CLS]), in input order. Padded, length-sorted batches; keys past a sequence's length are masked.
// 6 layers, hidden 768, 12 heads (64 each), FFN 3072, post-LN (sa_layer_norm after attention, output_layer_norm after FFN), exact erf GELU, LN eps 1e-12, no token-type embeddings.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <fstream>
#include <sstream>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(1); } } while (0)
constexpr int H = 768, NH = 12, HD = 64, FF = 3072, NL = 6, V = 30522, MAXP = 512, MAXS = 256, LNT = 256;  // LNT threads x 3 values = one row
constexpr float LN_EPS = 1e-12f;

__device__ float block_sum(float v) {  // sum over the block, result in every thread
  __shared__ float sh[32]; int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  __syncthreads(); if (!lane) sh[w] = v; __syncthreads();
  float r = 0; for (int i = 0, n = (blockDim.x + 31) >> 5; i < n; i++) r += sh[i]; return r;
}
__device__ void ln3(float (&v)[3], const float* g, const float* b, float* out) {  // layernorm over the row held in registers
  float mean = block_sum(v[0] + v[1] + v[2]) / H, d0 = v[0] - mean, d1 = v[1] - mean, d2 = v[2] - mean;
  float rstd = rsqrtf(block_sum(d0 * d0 + d1 * d1 + d2 * d2) / H + LN_EPS);
  for (int k = 0; k < 3; k++) { int c = threadIdx.x + LNT * k; out[c] = (v[k] - mean) * rstd * g[c] + b[c]; }
}
__global__ void embed_ln(const int* ids, int S, const float* word, const float* pos, const float* g, const float* b, float* X) {
  int t = blockIdx.x, s = t % S, id = ids[t]; float v[3];
  for (int k = 0; k < 3; k++) { int c = threadIdx.x + LNT * k; v[k] = word[(size_t)id * H + c] + pos[s * H + c]; }
  ln3(v, g, b, X + (size_t)t * H);
}
__global__ void bias_res_ln(float* Y, float* X, const float* bias, const float* g, const float* b) {  // X = LN(Y + bias + X), in place on X
  size_t r = (size_t)blockIdx.x * H; float v[3];
  for (int k = 0; k < 3; k++) { int c = threadIdx.x + LNT * k; v[k] = Y[r + c] + bias[c] + X[r + c]; }
  ln3(v, g, b, X + r);
}
__global__ void bias_gelu(float* Y, const float* bias, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float v = Y[i] + bias[i % FF]; Y[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
}
// Fused attention (see minilm2.cu): one thread = one query row of one (batch, head); K/V tiles through shared memory, online softmax, q/k/v biases added on load,
// output written straight into the merged [T,H] layout. Keys j >= len[b] are skipped.
constexpr int AQ = 64, KT = 64;
__global__ void __launch_bounds__(AQ) attn_fused(const float* QKV, const float* bias, const int* lens, int S, float* out) {
  __shared__ __align__(16) float Ks[KT][HD], Vs[KT][HD];
  int bh = blockIdx.x, b = bh / NH, h = bh % NH, len = lens[b], q = blockIdx.y * AQ + threadIdx.x; bool live = q < S;
  const float* base = QKV + (size_t)b * S * (3 * H);
  float qv[HD], o[HD];
  if (live) { const float* qp = base + (size_t)q * (3 * H) + h * HD; for (int d = 0; d < HD; d++) qv[d] = (qp[d] + bias[h * HD + d]) * 0.125f; }  // 1/sqrt(64)
  for (int d = 0; d < HD; d++) o[d] = 0.f;
  float m = -1e30f, l = 0.f;
  for (int j0 = 0; j0 < len; j0 += KT) {
    int nk = min(KT, len - j0);
    __syncthreads();
    for (int i = threadIdx.x; i < nk * HD; i += AQ) {
      int jj = i / HD, d = i % HD; const float* kp = base + (size_t)(j0 + jj) * (3 * H) + h * HD + d;
      Ks[jj][d] = kp[H] + bias[H + h * HD + d]; Vs[jj][d] = kp[2 * H] + bias[2 * H + h * HD + d];
    }
    __syncthreads();
    if (!live) continue;
    for (int jj = 0; jj < nk; jj++) {
      const float4* k4 = reinterpret_cast<const float4*>(Ks[jj]); const float4* v4 = reinterpret_cast<const float4*>(Vs[jj]);
      float s = 0.f;
#pragma unroll
      for (int d4 = 0; d4 < HD / 4; d4++) { float4 k = k4[d4]; s += qv[4 * d4] * k.x + qv[4 * d4 + 1] * k.y + qv[4 * d4 + 2] * k.z + qv[4 * d4 + 3] * k.w; }
      float p;
      if (s > m) { float c = __expf(m - s); l *= c;
#pragma unroll
        for (int d = 0; d < HD; d++) o[d] *= c;
        m = s; p = 1.f; } else p = __expf(s - m);
      l += p;
#pragma unroll
      for (int d4 = 0; d4 < HD / 4; d4++) { float4 v = v4[d4]; o[4 * d4] += p * v.x; o[4 * d4 + 1] += p * v.y; o[4 * d4 + 2] += p * v.z; o[4 * d4 + 3] += p * v.w; }
    }
  }
  if (live) { float inv = 1.f / l; float* op = out + ((size_t)b * S + q) * H + h * HD; for (int d = 0; d < HD; d++) op[d] = o[d] * inv; }
}
__global__ void cls_head(const float* X, int S, const float* hw, const float* hb, float* out) {  // reward = hidden[CLS] . w + b ; one block (LNT threads) per sequence
  const float* x = X + (size_t)blockIdx.x * S * H; float s = 0.f;
  for (int k = 0; k < 3; k++) { int c = threadIdx.x + LNT * k; s += x[c] * hw[c]; }
  s = block_sum(s); if (threadIdx.x == 0) out[blockIdx.x] = s + hb[0];
}

// --prof: per-category GPU time (events between consecutive ticks; adds a little overhead)
static bool PROF = false; static std::vector<cudaEvent_t> evs; static std::vector<int> evc; static size_t nev = 0;
static const char* CATN[9] = {"embed+LN", "GEMM qkv", "fused attention", "GEMM attn-out", "bias+res+LN", "GEMM ffn1", "bias+GELU", "GEMM ffn2", "cls head"};
static void tick(int c) { if (!PROF) return; if (nev == evs.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); evs.push_back(e); evc.push_back(0); } evc[nev] = c; CK(cudaEventRecord(evs[nev++])); }
struct Layer { const float *wqkv, *bqkv, *wo, *bo, *ln1g, *ln1b, *w1, *b1, *w2, *b2, *ln2g, *ln2b; };
static void lin(cublasHandle_t h, const float* W, const float* X, int T, int in, int out, float* Y) {  // Y[T,out] = X[T,in] W^T (row-major; W is [out,in])
  const float a = 1.f, z = 0.f; CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, out, T, in, &a, W, in, X, in, &z, Y, out));
}
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: distil weights.bin tokens.txt scores.bin [batch=64] [--tf32] [--prof]\n"); return 1; }
  int BS = argc > 4 && argv[4][0] != '-' ? atoi(argv[4]) : 64; bool tf32 = false; for (int i = 4; i < argc; i++) { if (!strcmp(argv[i], "--tf32")) tf32 = true; if (!strcmp(argv[i], "--prof")) PROF = true; }
  // ---- weights (order written by cembed/export_distil.py)
  std::ifstream wf(argv[1], std::ios::binary | std::ios::ate); size_t wn = wf.tellg() / 4; std::vector<float> hw(wn); wf.seekg(0); wf.read((char*)hw.data(), wn * 4);
  size_t expect = (size_t)V * H + (size_t)MAXP * H + 2 * H + NL * ((size_t)3 * H * H + 3 * H + (size_t)H * H + H + 2 * H + (size_t)FF * H + FF + (size_t)H * FF + H + 2 * H) + H + 1;
  if (wn != expect) { fprintf(stderr, "weights file has %zu floats, expected %zu\n", wn, expect); return 1; }
  float* dw; CK(cudaMalloc(&dw, wn * 4)); CK(cudaMemcpy(dw, hw.data(), wn * 4, cudaMemcpyHostToDevice)); const float* p = dw;
  auto take = [&](size_t n) { const float* r = p; p += n; return r; };
  const float *word = take((size_t)V * H), *pos = take((size_t)MAXP * H), *eg = take(H), *eb = take(H); Layer L[NL];
  for (auto& l : L) { l.wqkv = take((size_t)3 * H * H); l.bqkv = take(3 * H); l.wo = take((size_t)H * H); l.bo = take(H); l.ln1g = take(H); l.ln1b = take(H);
    l.w1 = take((size_t)FF * H); l.b1 = take(FF); l.w2 = take((size_t)H * FF); l.b2 = take(H); l.ln2g = take(H); l.ln2b = take(H); }
  const float *headw = take(H), *headb = take(1);
  // ---- tokens
  std::vector<std::vector<int>> tk; { std::ifstream f(argv[2]); std::string line; while (std::getline(f, line)) { std::istringstream is(line); std::vector<int> v; int x; while (is >> x) v.push_back(x); tk.push_back(v); } }
  size_t n = tk.size(); std::vector<int> order(n); std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return tk[a].size() > tk[b].size(); });
  for (auto& v : tk) if (v.size() > MAXS || v.empty()) { fprintf(stderr, "sequence length %zu outside 1..%d\n", v.size(), MAXS); return 1; }
  // ---- buffers sized for the largest batch
  size_t Tm = (size_t)BS * MAXS; int *d_ids, *d_len; float *X, *QKV, *Cm, *Tmp, *Fb, *Eo;
  CK(cudaMalloc(&d_ids, Tm * 4)); CK(cudaMalloc(&d_len, BS * 4)); CK(cudaMalloc(&X, Tm * H * 4)); CK(cudaMalloc(&QKV, Tm * 3 * H * 4));
  CK(cudaMalloc(&Cm, Tm * H * 4)); CK(cudaMalloc(&Tmp, Tm * H * 4)); CK(cudaMalloc(&Fb, Tm * FF * 4)); CK(cudaMalloc(&Eo, (size_t)BS * 4));
  cublasHandle_t cb; CB(cublasCreate(&cb)); if (tf32) CB(cublasSetMathMode(cb, CUBLAS_TF32_TENSOR_OP_MATH));
  std::vector<float> out(n); std::vector<int> hids, hlen; cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); float gpu_ms = 0; double catms[9] = {0}; size_t real = 0, padded = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (size_t s0 = 0; s0 < n; s0 += BS) {
    int B = (int)std::min<size_t>(BS, n - s0), S = (int)tk[order[s0]].size(); size_t T = (size_t)B * S; hids.assign(T, 0); hlen.assign(B, 0);
    for (int i = 0; i < B; i++) { auto& v = tk[order[s0 + i]]; hlen[i] = (int)v.size(); real += v.size(); memcpy(&hids[(size_t)i * S], v.data(), v.size() * 4); } padded += T;
    CK(cudaMemcpy(d_ids, hids.data(), T * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_len, hlen.data(), B * 4, cudaMemcpyHostToDevice));
    CK(cudaEventRecord(e0)); nev = 0; tick(-1);
    embed_ln<<<(unsigned)T, LNT>>>(d_ids, S, word, pos, eg, eb, X); tick(0);
    size_t nf = T * FF;
    for (auto& l : L) {
      lin(cb, l.wqkv, X, (int)T, H, 3 * H, QKV); tick(1);
      attn_fused<<<dim3(B * NH, (S + AQ - 1) / AQ), AQ>>>(QKV, l.bqkv, d_len, S, Cm); tick(2);
      lin(cb, l.wo, Cm, (int)T, H, H, Tmp); tick(3); bias_res_ln<<<(unsigned)T, LNT>>>(Tmp, X, l.bo, l.ln1g, l.ln1b); tick(4);
      lin(cb, l.w1, X, (int)T, H, FF, Fb); tick(5); bias_gelu<<<(unsigned)((nf + 255) / 256), 256>>>(Fb, l.b1, nf); tick(6);
      lin(cb, l.w2, Fb, (int)T, FF, H, Tmp); tick(7); bias_res_ln<<<(unsigned)T, LNT>>>(Tmp, X, l.b2, l.ln2g, l.ln2b); tick(4);
    }
    cls_head<<<B, LNT>>>(X, S, headw, headb, Eo); tick(8); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); gpu_ms += ms;
    for (size_t k = 1; k < nev; k++) { float m2; CK(cudaEventElapsedTime(&m2, evs[k - 1], evs[k])); catms[evc[k]] += m2; }
    std::vector<float> hb(B); CK(cudaMemcpy(hb.data(), Eo, B * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < B; i++) out[order[s0 + i]] = hb[i];
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  FILE* fo = fopen(argv[3], "wb"); fwrite(out.data(), 4, out.size(), fo); fclose(fo);
  double fl = (double)padded * NL * (2.0 * (3 * (double)H * H + (double)H * H + 2.0 * H * FF));  // linear-layer FLOPs on padded tokens (attention not counted)
  printf("sequences %zu  batch %d  tf32 %d  real tokens %zu  padded %zu (waste %.2f%%)\n", n, BS, (int)tf32, real, padded, 100.0 * (1.0 - (double)real / padded));
  printf("gpu %.2f s  wall %.2f s  (%.0f sequences/s = %.0f pairs/s)  linear-layer %.2f TFLOP/s on gpu time\n", gpu_ms / 1e3, wall, n / wall, n / wall / 2, fl / (gpu_ms / 1e3) / 1e12);
  if (PROF) { double tot = 0; for (double c : catms) tot += c; for (int i = 0; i < 9; i++) printf("  %-16s %7.2f s  %5.1f%%\n", CATN[i], catms[i] / 1e3, 100 * catms[i] / tot); }
  return 0;
}
