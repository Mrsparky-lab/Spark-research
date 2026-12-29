// Part 6 (6a + 6c): decode step of a tiny Part-3 transformer as
//   (1) ONE persistent cooperative "megakernel" (all layers, attention, MLP,
//       norms, tied head, argmax, next-token embed; loops over many tokens
//       without returning to the host),
//   (2) the same stage code as ~43 separate kernel launches per token,
//   (3) (2) captured in a CUDA graph,
// with weights in 2-bit ternary (T2), int8 ternary (I8) or dense BF16 (BF16),
// optionally pinned in GPU L2 with an access-policy window (persisting L2),
// optionally with a concurrent DRAM "big-model verify" bandwidth hog.
//
// Build: nvcc -O3 -arch=sm_121 -std=c++17 -o p6mk p6mk.cu
// Run:   ./p6mk model.bin <T2|I8|BF16> <test> ...   (tests listed in main)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <unistd.h>
namespace cg = cooperative_groups;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)

enum { FMT_T2 = 0, FMT_I8 = 1, FMT_BF16 = 2 };
constexpr int NT = 512, NW = NT / 32, MAXK = 2048, MAXL = 32, MAXCTX = 256;

struct Lin { const void* w; float s; int O, K; };
struct Layer { const float *n1, *n2; Lin qkv, o, fc1, fc2; };
struct Model {
  int V, D, L, CTX, H, HD;
  const __nv_bfloat16* tok; const float* pos; const float* nf;
  Layer lay[MAXL];
  float *x, *qkv, *att, *hb, *kv, *logits_all, *pval; int* pidx;
  int* st; const int* prompt; int plen; int* out_tok; int fmt;
};
__constant__ Model M;

struct Sh {
  float xs[MAXK]; int xq[MAXK / 4]; unsigned spread[256];
  float red[NW + 1]; float sc[MAXCTX]; float part[8][64]; float sinv; float sumq;
  int bi[NW]; float bv[NW]; int nxt;
};

__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
__device__ __forceinline__ float warp_max(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); return v; }
__device__ float block_sum(float v, Sh& s) {
  int w = threadIdx.x >> 5, ln = threadIdx.x & 31;
  v = warp_sum(v); if (!ln) s.red[w] = v; __syncthreads();
  if (!w) { v = ln < NW ? s.red[ln] : 0.f; v = warp_sum(v); if (!ln) s.red[NW] = v; }
  __syncthreads(); float r = s.red[NW]; __syncthreads(); return r;
}
__device__ float block_max(float v, Sh& s) {
  int w = threadIdx.x >> 5, ln = threadIdx.x & 31;
  v = warp_max(v); if (!ln) s.red[w] = v; __syncthreads();
  if (!w) { v = ln < NW ? s.red[ln] : -INFINITY; v = warp_max(v); if (!ln) s.red[NW] = v; }
  __syncthreads(); float r = s.red[NW]; __syncthreads(); return r;
}
__device__ void init_spread(Sh& s) {
  for (int b = threadIdx.x; b < 256; b += NT) {
    unsigned u = 0; for (int j = 0; j < 4; j++) u |= ((b >> (2 * j)) & 3u) << (8 * j);
    s.spread[b] = u;
  }
  __syncthreads();
}
// load an activation vector written by other blocks (L2-coherent loads), optional
// RMSNorm and 8-bit per-token absmax quantisation (BitNet-style), into shared.
__device__ void load_act(const float* src, int K, const float* g, bool quant, Sh& s) {
  float ss = 0.f;
  for (int i = threadIdx.x; i < K; i += NT) { float v = __ldcg(src + i); s.xs[i] = v; ss += v * v; }
  if (g) {
    ss = block_sum(ss, s);
    float r = rsqrtf(ss / K + 1e-6f);
    for (int i = threadIdx.x; i < K; i += NT) s.xs[i] = s.xs[i] * r * g[i];
  }
  __syncthreads();
  if (!quant) return;
  float am = 0.f;
  for (int i = threadIdx.x; i < K; i += NT) am = fmaxf(am, fabsf(s.xs[i]));
  am = block_max(am, s);
  float sc = 127.f / fmaxf(am, 1e-5f);
  float sq = 0.f;
  for (int i = threadIdx.x; i < K / 4; i += NT) {
    unsigned u = 0;
    for (int j = 0; j < 4; j++) {
      float q = fminf(fmaxf(rintf(s.xs[4 * i + j] * sc), -128.f), 127.f);
      sq += q; u |= ((unsigned)(int)q & 255u) << (8 * j);
    }
    s.xq[i] = (int)u;
  }
  sq = block_sum(sq, s);
  if (!threadIdx.x) { s.sinv = sc; s.sumq = sq; }
  __syncthreads();
}
// one output row of a linear layer, computed by one warp (result valid in all lanes)
template <int FMT>
__device__ __forceinline__ float row_dot(const Lin& W, int r, Sh& s) {
  int ln = threadIdx.x & 31;
  if (FMT == FMT_T2) {
    const unsigned* w = (const unsigned*)W.w + (size_t)r * (W.K / 16);
    int acc = 0;
    for (int c = ln; c < W.K / 16; c += 32) {
      unsigned u = __ldg(w + c);
#pragma unroll
      for (int i = 0; i < 4; i++) acc = __dp4a((int)s.spread[(u >> (8 * i)) & 255u], s.xq[4 * c + i], acc);
    }
    acc = __reduce_add_sync(~0u, acc);
    return ((float)acc - s.sumq) * W.s / s.sinv;   // trits stored as t+1 in {0,1,2}
  } else if (FMT == FMT_I8) {
    const int4* w = (const int4*)W.w + (size_t)r * (W.K / 16);
    int acc = 0;
    for (int c = ln; c < W.K / 16; c += 32) {
      int4 v = __ldg(w + c);
      acc = __dp4a(v.x, s.xq[4 * c], acc); acc = __dp4a(v.y, s.xq[4 * c + 1], acc);
      acc = __dp4a(v.z, s.xq[4 * c + 2], acc); acc = __dp4a(v.w, s.xq[4 * c + 3], acc);
    }
    acc = __reduce_add_sync(~0u, acc);
    return (float)acc * W.s / s.sinv;
  } else {
    const uint4* w = (const uint4*)W.w + (size_t)r * (W.K / 8);
    float acc = 0.f;
    for (int c = ln; c < W.K / 8; c += 32) {
      uint4 v = __ldg(w + c); const __nv_bfloat162* b = (const __nv_bfloat162*)&v;
#pragma unroll
      for (int j = 0; j < 4; j++) { float2 f = __bfloat1622float2(b[j]); acc += f.x * s.xs[8 * c + 2 * j] + f.y * s.xs[8 * c + 2 * j + 1]; }
    }
    return warp_sum(acc);
  }
}
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

template <int FMT>
__device__ void stage(int which, int l, int bid, int nb, Sh& s) {
  constexpr bool Q = FMT != FMT_BF16;
  const int w = threadIdx.x >> 5, ln = threadIdx.x & 31, gw = bid * NW + w, nw = nb * NW;
  const int D = M.D;
  const int p = __ldcg(M.st + 1);
  if (which == 0) {            // RMSNorm + qkv
    const Layer& Ly = M.lay[l];
    load_act(M.x, D, Ly.n1, Q, s);
    for (int r = gw; r < Ly.qkv.O; r += nw) { float y = row_dot<FMT>(Ly.qkv, r, s); if (!ln) M.qkv[r] = y; }
  } else if (which == 1) {     // attention, one block per head
    const int HD = M.HD;
    float* Kc = M.kv + ((size_t)l * 2) * M.CTX * D; float* Vc = Kc + (size_t)M.CTX * D;
    for (int h = bid; h < M.H; h += nb) {
      if (threadIdx.x < HD) {
        s.xs[threadIdx.x] = __ldcg(M.qkv + h * HD + threadIdx.x);
        Kc[(size_t)p * D + h * HD + threadIdx.x] = __ldcg(M.qkv + D + h * HD + threadIdx.x);
        Vc[(size_t)p * D + h * HD + threadIdx.x] = __ldcg(M.qkv + 2 * D + h * HD + threadIdx.x);
      }
      __syncthreads(); __threadfence_block();
      for (int i = w; i <= p; i += NW) {   // one warp per cached position, lanes over head dim
        const float* kr = Kc + (size_t)i * D + h * HD; float a = 0.f;
        for (int d = ln; d < HD; d += 32) a += s.xs[d] * __ldcg(kr + d);
        a = warp_sum(a);
        if (!ln) s.sc[i] = a * rsqrtf((float)HD);
      }
      __syncthreads();
      float mx = -INFINITY;
      for (int i = threadIdx.x; i <= p; i += NT) mx = fmaxf(mx, s.sc[i]);
      mx = block_max(mx, s);
      float sm = 0.f;
      for (int i = threadIdx.x; i <= p; i += NT) { float e = __expf(s.sc[i] - mx); s.sc[i] = e; sm += e; }
      sm = block_sum(sm, s);
      int g = threadIdx.x / 64, dd = threadIdx.x % 64;
      float a = 0.f;
      if (dd < HD) for (int i = g; i <= p; i += 8) a += s.sc[i] * __ldcg(Vc + (size_t)i * D + h * HD + dd);
      s.part[g][dd] = a; __syncthreads();
      if (threadIdx.x < HD) { float t = 0.f; for (int k = 0; k < 8; k++) t += s.part[k][threadIdx.x]; M.att[h * HD + threadIdx.x] = t / sm; }
      __syncthreads();
    }
  } else if (which == 2) {     // o-proj + residual
    const Layer& Ly = M.lay[l];
    load_act(M.att, D, nullptr, Q, s);
    for (int r = gw; r < D; r += nw) { float y = row_dot<FMT>(Ly.o, r, s); if (!ln) M.x[r] = __ldcg(M.x + r) + y; }
  } else if (which == 3) {     // RMSNorm + fc1 + GELU
    const Layer& Ly = M.lay[l];
    load_act(M.x, D, Ly.n2, Q, s);
    for (int r = gw; r < Ly.fc1.O; r += nw) { float y = row_dot<FMT>(Ly.fc1, r, s); if (!ln) M.hb[r] = gelu(y); }
  } else if (which == 4) {     // fc2 + residual
    const Layer& Ly = M.lay[l];
    load_act(M.hb, Ly.fc2.K, nullptr, Q, s);
    for (int r = gw; r < D; r += nw) { float y = row_dot<FMT>(Ly.fc2, r, s); if (!ln) M.x[r] = __ldcg(M.x + r) + y; }
  } else if (which == 5) {     // final norm + tied BF16 head + per-block argmax
    load_act(M.x, D, M.nf, false, s);
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int r = gw; r < M.V; r += nw) {
      const uint4* wr = (const uint4*)(M.tok + (size_t)r * D); float a = 0.f;
      for (int c = ln; c < D / 8; c += 32) {
        uint4 v = __ldg(wr + c); const __nv_bfloat162* b = (const __nv_bfloat162*)&v;
#pragma unroll
        for (int j = 0; j < 4; j++) { float2 f = __bfloat1622float2(b[j]); a += f.x * s.xs[8 * c + 2 * j] + f.y * s.xs[8 * c + 2 * j + 1]; }
      }
      a = warp_sum(a);
      if (!ln) M.logits_all[(size_t)p * M.V + r] = a;
      if (a > bv) { bv = a; bi = r; }
    }
    if (!ln) { s.bv[w] = bv; s.bi[w] = bi; }
    __syncthreads();
    if (!threadIdx.x) {
      bv = s.bv[0]; bi = s.bi[0];
      for (int k = 1; k < NW; k++) if (s.bv[k] > bv || (s.bv[k] == bv && s.bi[k] < bi)) { bv = s.bv[k]; bi = s.bi[k]; }
      M.pval[bid] = bv; M.pidx[bid] = bi;
    }
  } else if (which == 6) {     // global argmax, choose next token, embed it (block 0)
    if (bid == 0) {
      if (!threadIdx.x) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int k = 0; k < nb; k++) { float v = __ldcg(M.pval + k); int i = __ldcg(M.pidx + k); if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; } }
        M.out_tok[p] = bi;
        s.nxt = (p + 1 < M.plen) ? M.prompt[p + 1] : bi;
      }
      __syncthreads();
      int pn = min(p + 1, M.CTX - 1);
      for (int i = threadIdx.x; i < D; i += NT) M.x[i] = __bfloat162float(M.tok[(size_t)s.nxt * D + i]) + M.pos[(size_t)pn * D + i];
      __syncthreads();
      if (!threadIdx.x) { M.st[0] = s.nxt; M.st[1] = p + 1; }
    }
  }
}
template <int FMT>
__global__ void __launch_bounds__(NT, 2) k_stage(int which, int l) {
  __shared__ Sh s; init_spread(s);
  stage<FMT>(which, l, blockIdx.x, gridDim.x, s);
}
// light-weight sense/generation grid barrier (all blocks co-resident: cooperative launch)
__device__ unsigned g_bar_count = 0, g_bar_gen = 0;
__device__ __forceinline__ void gbar(int nb) {
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned gen = *(volatile unsigned*)&g_bar_gen;
    __threadfence();
    if (atomicAdd(&g_bar_count, 1u) == (unsigned)nb - 1) { g_bar_count = 0; __threadfence(); atomicAdd(&g_bar_gen, 1u); }
    else { while (*(volatile unsigned*)&g_bar_gen == gen) { } }
    __threadfence();
  }
  __syncthreads();
}
template <int FMT>
__global__ void __launch_bounds__(NT, 2) k_mega(int nsteps, int bar) {
  __shared__ Sh s; init_spread(s);
  cg::grid_group g = cg::this_grid();
  auto sync = [&]() { if (bar) gbar(gridDim.x); else g.sync(); };
  for (int t = 0; t < nsteps; t++) {
    for (int l = 0; l < M.L; l++)
      for (int st = 0; st < 5; st++) { stage<FMT>(st, l, blockIdx.x, gridDim.x, s); sync(); }
    stage<FMT>(5, 0, blockIdx.x, gridDim.x, s); sync();
    stage<FMT>(6, 0, blockIdx.x, gridDim.x, s); sync();
  }
}
__global__ void __launch_bounds__(NT, 2) k_synconly(int n, int bar) {
  cg::grid_group g = cg::this_grid();
  for (int i = 0; i < n; i++) { if (bar) gbar(gridDim.x); else g.sync(); }
}
// set position p0 (and token), embed it: used to start / restart a draft run
__global__ void k_setpos(int p0, int tokv) {
  int t = tokv >= 0 ? tokv : M.prompt[p0 < M.plen ? p0 : 0];
  for (int i = threadIdx.x; i < M.D; i += blockDim.x) M.x[i] = __bfloat162float(M.tok[(size_t)t * M.D + i]) + M.pos[(size_t)p0 * M.D + i];
  if (!threadIdx.x) { M.st[0] = t; M.st[1] = p0; }
}
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// DRAM bandwidth hog standing in for big-model verify traffic. Runs until
// `passes` passes are done or `ns` nanoseconds elapsed (never unbounded).
__global__ void k_hog(const uint4* buf, size_t n, int passes, unsigned long long ns, unsigned long long* bytes) {
  unsigned long long t0 = gtimer(), b = 0; unsigned acc = 0;
  for (int ps = 0; ps < passes; ps++) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
      uint4 v = __ldcg(buf + i); acc ^= v.x ^ v.w; b += 16;
    }
    if (gtimer() - t0 > ns) break;
  }
  if (acc == 0x12345679u) bytes[1] = acc;
  atomicAdd(bytes, b);
}

// ------------------------------------------------------------------ host
struct HostLin { float s; std::vector<int8_t> t; std::vector<float> w; int O, K; };
static std::vector<char> g_file; static size_t g_off = 0;
template <class T> static const T* take(size_t n) { const T* p = (const T*)(g_file.data() + g_off); g_off += n * sizeof(T); if (g_off > g_file.size()) { fprintf(stderr, "file short\n"); exit(1);} return p; }

struct Run {
  Model m{}; int fmt; int nb; void* arena = nullptr; size_t arena_bytes = 0, lin_bytes = 0;
  int plen, steps; std::vector<int> prompt, ref_tok, dref_tok; std::vector<float> ref_log, dref_log;
  cudaStream_t st, st2; cudaGraph_t graph = nullptr; cudaGraphExec_t gexec = nullptr; bool graph_persist = false;
  cudaAccessPolicyWindow win{};
};

static void launch_step_multi(Run& R, cudaStream_t s) {
  for (int l = 0; l < R.m.L; l++) for (int w = 0; w < 5; w++) {
    if (R.fmt == FMT_T2) k_stage<FMT_T2><<<R.nb, NT, 0, s>>>(w, l);
    else if (R.fmt == FMT_I8) k_stage<FMT_I8><<<R.nb, NT, 0, s>>>(w, l);
    else k_stage<FMT_BF16><<<R.nb, NT, 0, s>>>(w, l);
  }
  for (int w = 5; w < 7; w++) {
    if (R.fmt == FMT_T2) k_stage<FMT_T2><<<R.nb, NT, 0, s>>>(w, 0);
    else if (R.fmt == FMT_I8) k_stage<FMT_I8><<<R.nb, NT, 0, s>>>(w, 0);
    else k_stage<FMT_BF16><<<R.nb, NT, 0, s>>>(w, 0);
  }
}
static int g_bar = 0;
static void launch_mega(Run& R, cudaStream_t s, int n) {
  void* args[] = {&n, &g_bar};
  const void* f = R.fmt == FMT_T2 ? (const void*)k_mega<FMT_T2> : R.fmt == FMT_I8 ? (const void*)k_mega<FMT_I8> : (const void*)k_mega<FMT_BF16>;
  CK(cudaLaunchCooperativeKernel(f, R.nb, NT, args, 0, s));
}
static void set_persist(Run& R, bool on) {
  cudaStreamAttrValue a{};
  if (on) {
    a.accessPolicyWindow = R.win;
  } else {
    a.accessPolicyWindow.base_ptr = R.arena; a.accessPolicyWindow.num_bytes = 0;
    a.accessPolicyWindow.hitRatio = 0; a.accessPolicyWindow.hitProp = cudaAccessPropertyNormal; a.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  }
  CK(cudaStreamSetAttribute(R.st, cudaStreamAttributeAccessPolicyWindow, &a));
  if (!on) CK(cudaCtxResetPersistingL2Cache());
}
static void build_graph(Run& R, bool persist) {
  if (R.gexec) { cudaGraphExecDestroy(R.gexec); cudaGraphDestroy(R.graph); }
  CK(cudaStreamBeginCapture(R.st, cudaStreamCaptureModeGlobal));
  launch_step_multi(R, R.st);
  CK(cudaStreamEndCapture(R.st, &R.graph));
  size_t n = 0; CK(cudaGraphGetNodes(R.graph, nullptr, &n));
  std::vector<cudaGraphNode_t> nodes(n); CK(cudaGraphGetNodes(R.graph, nodes.data(), &n));
  for (auto nd : nodes) {
    cudaKernelNodeAttrValue v{};
    if (persist) v.accessPolicyWindow = R.win; else { v.accessPolicyWindow.base_ptr = R.arena; v.accessPolicyWindow.num_bytes = 0; v.accessPolicyWindow.hitRatio = 0; v.accessPolicyWindow.hitProp = cudaAccessPropertyNormal; v.accessPolicyWindow.missProp = cudaAccessPropertyNormal; }
    CK(cudaGraphKernelNodeSetAttribute(nd, cudaKernelNodeAttributeAccessPolicyWindow, &v));
  }
  CK(cudaGraphInstantiate(&R.gexec, R.graph, 0));
  R.graph_persist = persist;
}
// run `n` decode steps from position p0 with method 0=mega 1=multi 2=graph; returns ms
static float run_steps(Run& R, int method, int p0, int n, bool time_it = true) {
  k_setpos<<<1, 256, 0, R.st>>>(p0, -1);
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a, R.st));
  if (method == 0) launch_mega(R, R.st, n);
  else if (method == 1) for (int i = 0; i < n; i++) launch_step_multi(R, R.st);
  else for (int i = 0; i < n; i++) CK(cudaGraphLaunch(R.gexec, R.st));
  CK(cudaEventRecord(b, R.st)); CK(cudaEventSynchronize(b)); CK(cudaGetLastError());
  float ms; CK(cudaEventElapsedTime(&ms, a, b)); cudaEventDestroy(a); cudaEventDestroy(b); return ms;
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: p6mk model.bin T2|I8|BF16 [tests]\n"); return 1; }
  std::string fs = argv[2]; Run R; R.fmt = fs == "T2" ? FMT_T2 : fs == "I8" ? FMT_I8 : FMT_BF16;
  { FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET); g_file.resize(n); if (fread(g_file.data(), 1, n, f) != n) return 1; fclose(f); }
  const int* hd = take<int>(6); int V = hd[0], D = hd[1], L = hd[2], CTX = hd[3], H = hd[4];
  const float* tok = take<float>((size_t)V * D); const float* pos = take<float>((size_t)CTX * D); const float* nf = take<float>(D);
  std::vector<const float*> n1(L), n2(L); std::vector<HostLin> lins;
  for (int l = 0; l < L; l++) {
    n1[l] = take<float>(D); n2[l] = take<float>(D);
    int OK_[4][2] = {{3 * D, D}, {D, D}, {4 * D, D}, {D, 4 * D}};
    for (int j = 0; j < 4; j++) {
      HostLin h; h.O = OK_[j][0]; h.K = OK_[j][1]; h.s = *take<float>(1);
      const int8_t* t = take<int8_t>((size_t)h.O * h.K); h.t.assign(t, t + (size_t)h.O * h.K);
      const float* w = take<float>((size_t)h.O * h.K); h.w.assign(w, w + (size_t)h.O * h.K);
      lins.push_back(std::move(h));
    }
  }
  R.plen = *take<int>(1); R.steps = *take<int>(1);
  { const int* p = take<int>(R.plen); R.prompt.assign(p, p + R.plen); }
  { const int* p = take<int>(R.steps); R.ref_tok.assign(p, p + R.steps); const float* q = take<float>((size_t)R.steps * V); R.ref_log.assign(q, q + (size_t)R.steps * V); }
  { const int* p = take<int>(R.steps); R.dref_tok.assign(p, p + R.steps); const float* q = take<float>((size_t)R.steps * V); R.dref_log.assign(q, q + (size_t)R.steps * V); }

  // ---- pack weights into one arena: [linear weights][bf16 head][small fp32]
  std::vector<char> host;
  auto align = [&](size_t a) { while (host.size() % a) host.push_back(0); };
  std::vector<size_t> lin_off(lins.size());
  for (size_t i = 0; i < lins.size(); i++) {
    align(256); lin_off[i] = host.size(); auto& h = lins[i];
    if (R.fmt == FMT_T2) {
      size_t words = (size_t)h.O * h.K / 16;
      std::vector<unsigned> u(words, 0);
      for (int r = 0; r < h.O; r++) for (int k = 0; k < h.K; k++) u[((size_t)r * h.K + k) / 16] |= (unsigned)(h.t[(size_t)r * h.K + k] + 1) << (2 * (k % 16));
      host.insert(host.end(), (char*)u.data(), (char*)(u.data() + words));
    } else if (R.fmt == FMT_I8) {
      host.insert(host.end(), (char*)h.t.data(), (char*)(h.t.data() + h.t.size()));
    } else {
      std::vector<__nv_bfloat16> b(h.w.size()); for (size_t k = 0; k < b.size(); k++) b[k] = __float2bfloat16(h.w[k]);
      host.insert(host.end(), (char*)b.data(), (char*)(b.data() + b.size()));
    }
  }
  align(256); R.lin_bytes = host.size(); size_t tok_off = host.size();
  { std::vector<__nv_bfloat16> b((size_t)V * D); for (size_t k = 0; k < b.size(); k++) b[k] = __float2bfloat16(tok[k]); host.insert(host.end(), (char*)b.data(), (char*)(b.data() + b.size())); }
  align(256); size_t small_off = host.size();
  auto putf = [&](const float* p, size_t n) { size_t o = host.size(); host.insert(host.end(), (char*)p, (char*)(p + n)); return o; };
  size_t nf_off = putf(nf, D); std::vector<size_t> n1o(L), n2o(L);
  for (int l = 0; l < L; l++) { n1o[l] = putf(n1[l], D); n2o[l] = putf(n2[l], D); }
  size_t pos_off = putf(pos, (size_t)CTX * D);
  (void)small_off;
  R.arena_bytes = host.size();
  CK(cudaMalloc(&R.arena, R.arena_bytes)); CK(cudaMemcpy(R.arena, host.data(), R.arena_bytes, cudaMemcpyHostToDevice));
  char* A = (char*)R.arena;
  Model& m = R.m; m.V = V; m.D = D; m.L = L; m.CTX = CTX; m.H = H; m.HD = D / H; m.fmt = R.fmt;
  m.tok = (const __nv_bfloat16*)(A + tok_off); m.pos = (const float*)(A + pos_off); m.nf = (const float*)(A + nf_off);
  for (int l = 0; l < L; l++) {
    Layer& y = m.lay[l]; y.n1 = (const float*)(A + n1o[l]); y.n2 = (const float*)(A + n2o[l]);
    Lin* ls[4] = {&y.qkv, &y.o, &y.fc1, &y.fc2};
    for (int j = 0; j < 4; j++) { auto& h = lins[l * 4 + j]; ls[j]->w = A + lin_off[l * 4 + j]; ls[j]->s = R.fmt == FMT_BF16 ? 1.f : h.s; ls[j]->O = h.O; ls[j]->K = h.K; }
  }
  CK(cudaMalloc(&m.x, D * 4)); CK(cudaMalloc(&m.qkv, 3 * D * 4)); CK(cudaMalloc(&m.att, D * 4)); CK(cudaMalloc(&m.hb, 4 * D * 4));
  CK(cudaMalloc(&m.kv, (size_t)L * 2 * CTX * D * 4)); CK(cudaMalloc(&m.logits_all, (size_t)CTX * V * 4));
  CK(cudaMalloc(&m.pval, 1024 * 4)); CK(cudaMalloc(&m.pidx, 1024 * 4)); CK(cudaMalloc(&m.st, 64)); CK(cudaMalloc(&m.out_tok, CTX * 4));
  int* dp; CK(cudaMalloc(&dp, R.plen * 4)); CK(cudaMemcpy(dp, R.prompt.data(), R.plen * 4, cudaMemcpyHostToDevice)); m.prompt = dp; m.plen = R.plen;
  CK(cudaMemcpyToSymbol(M, &m, sizeof(Model)));

  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  int occ = 0;
  const void* mf = R.fmt == FMT_T2 ? (const void*)k_mega<FMT_T2> : R.fmt == FMT_I8 ? (const void*)k_mega<FMT_I8> : (const void*)k_mega<FMT_BF16>;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, mf, NT, 0));
  R.nb = pr.multiProcessorCount;  // one persistent block per SM
  if (getenv("P6_NB")) R.nb = atoi(getenv("P6_NB"));
  if (getenv("P6_BAR")) g_bar = atoi(getenv("P6_BAR"));
  CK(cudaStreamCreateWithFlags(&R.st, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&R.st2, cudaStreamNonBlocking));
  size_t pmax = pr.persistingL2CacheMaxSize;
  CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pmax));
  size_t pset = 0; CK(cudaDeviceGetLimit(&pset, cudaLimitPersistingL2CacheSize));
  R.win.base_ptr = R.arena; R.win.num_bytes = std::min<size_t>(R.arena_bytes, pr.accessPolicyMaxWindowSize);
  R.win.hitRatio = std::min(1.0f, (float)pset / (float)R.win.num_bytes);
  R.win.hitProp = cudaAccessPropertyPersisting; R.win.missProp = cudaAccessPropertyStreaming;
  printf("{\"info\":1,\"nb\":%d,\"bar\":%d,\"fmt\":\"%s\",\"sms\":%d,\"occ_per_sm\":%d,\"l2\":%d,\"persist_max\":%zu,\"persist_set\":%zu,\"max_window\":%d,\"arena_MB\":%.3f,\"lin_MB\":%.3f,\"hitRatio\":%.3f,\"V\":%d,\"D\":%d,\"L\":%d,\"H\":%d}\n",
         R.nb, g_bar, fs.c_str(), pr.multiProcessorCount, occ, pr.l2CacheSize, pmax, pset, pr.accessPolicyMaxWindowSize, R.arena_bytes / 1e6, R.lin_bytes / 1e6, R.win.hitRatio, V, D, L, H);
  fflush(stdout);

  // big buffer for the verify-traffic hog
  size_t hog_bytes = (size_t)2 << 30; uint4* hb; CK(cudaMalloc(&hb, hog_bytes)); CK(cudaMemset(hb, 1, hog_bytes));
  unsigned long long* hcnt; CK(cudaMalloc(&hcnt, 16));
  size_t hn = hog_bytes / 16;

  // ---- correctness: run all prompt+generated steps with each method, compare to PyTorch
  const std::vector<int>& rt = R.fmt == FMT_BF16 ? R.dref_tok : R.ref_tok;
  const std::vector<float>& rl = R.fmt == FMT_BF16 ? R.dref_log : R.ref_log;
  build_graph(R, false); set_persist(R, false);
  for (int method = 0; method < 3; method++) {
    CK(cudaMemset(m.logits_all, 0, (size_t)CTX * V * 4));
    k_setpos<<<1, 256, 0, R.st>>>(0, -1);
    if (method == 0) launch_mega(R, R.st, R.steps);
    else if (method == 1) for (int i = 0; i < R.steps; i++) launch_step_multi(R, R.st);
    else for (int i = 0; i < R.steps; i++) CK(cudaGraphLaunch(R.gexec, R.st));
    CK(cudaStreamSynchronize(R.st)); CK(cudaGetLastError());
    std::vector<int> ot(R.steps); std::vector<float> lg((size_t)R.steps * V);
    CK(cudaMemcpy(ot.data(), m.out_tok, R.steps * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(lg.data(), m.logits_all, (size_t)R.steps * V * 4, cudaMemcpyDeviceToHost));
    int match = 0, first_div = -1; double maxd = 0, maxref = 0; int cmp_steps = 0;
    for (int t = 0; t < R.steps; t++) { if (ot[t] == rt[t]) match++; else if (first_div < 0) first_div = t; }
    int upto = first_div < 0 ? R.steps : first_div + 1;  // logits comparable while inputs identical
    for (int t = 0; t < upto; t++) { cmp_steps++; for (int v = 0; v < V; v++) { maxd = std::max(maxd, (double)fabs(lg[(size_t)t * V + v] - rl[(size_t)t * V + v])); maxref = std::max(maxref, (double)fabs(rl[(size_t)t * V + v])); } }
    printf("{\"check\":%d,\"fmt\":\"%s\",\"argmax_match\":%d,\"steps\":%d,\"first_divergence\":%d,\"logit_max_abs_diff\":%.5f,\"logit_max_abs\":%.3f,\"compared_steps\":%d}\n", method, fs.c_str(), match, R.steps, first_div, maxd, maxref, cmp_steps);
    fflush(stdout);
  }

  for (int ai = 3; ai < argc; ai++) {
    std::string t = argv[ai];
    if (t == "synccost") {
      for (int bar = 0; bar < 2; bar++) for (int nb : {8, 16, 24, 48, 96}) {
        int n = 2000; void* args[] = {&n, &bar};
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        CK(cudaLaunchCooperativeKernel((const void*)k_synconly, nb, NT, args, 0, R.st)); CK(cudaStreamSynchronize(R.st));
        cudaEventRecord(a, R.st); CK(cudaLaunchCooperativeKernel((const void*)k_synconly, nb, NT, args, 0, R.st)); cudaEventRecord(b, R.st); CK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b);
        printf("{\"synccost\":1,\"bar\":\"%s\",\"blocks\":%d,\"us_per_sync\":%.3f}\n", bar ? "custom" : "cg_grid", nb, ms * 1000 / n); fflush(stdout);
      }
      // empty-launch gap for reference
      { cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); int n = 2000;
        cudaEventRecord(a, R.st); for (int i = 0; i < n; i++) k_setpos<<<1, 32, 0, R.st>>>(0, 0); cudaEventRecord(b, R.st); CK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b); printf("{\"tiny_launch_us\":%.3f}\n", ms * 1000 / n); fflush(stdout); }
    } else if (t == "speedmega") {
      for (int persist = 0; persist < 2; persist++) {
        set_persist(R, persist); run_steps(R, 0, 0, 16);
        std::vector<double> v; for (int r = 0; r < 5; r++) v.push_back(run_steps(R, 0, 0, R.steps) * 1000.0 / R.steps);
        printf("{\"speedmega\":1,\"fmt\":\"%s\",\"nb\":%d,\"bar\":%d,\"persist\":%d,\"us_per_tok\":%.2f}\n", fs.c_str(), R.nb, g_bar, persist, median(v)); fflush(stdout);
      }
      set_persist(R, false);
    } else if (t == "speed") {
      // steady-state per-token latency, 128 tokens from pos 0, 5 reps median, persist off/on
      for (int persist = 0; persist < 2; persist++) {
        set_persist(R, persist); build_graph(R, persist);
        for (int method = 0; method < 3; method++) {
          run_steps(R, method, 0, 16);
          std::vector<double> v; for (int r = 0; r < 5; r++) v.push_back(run_steps(R, method, 0, R.steps) * 1000.0 / R.steps);
          printf("{\"speed\":1,\"fmt\":\"%s\",\"method\":\"%s\",\"persist\":%d,\"us_per_tok\":%.2f,\"tok_s\":%.0f,\"steps\":%d}\n", fs.c_str(), method == 0 ? "mega" : method == 1 ? "multi" : "graph", persist, median(v), 1e6 / median(v), R.steps);
          fflush(stdout);
        }
      }
      set_persist(R, false);
    } else if (t == "alternate") {
      // speculative-decoding pattern: big-model verify streams ~6 GB (flushes L2),
      // then the drafter runs k=4 steps from pos 100. Time only the draft burst.
      for (int persist = 0; persist < 2; persist++) {
        set_persist(R, persist); build_graph(R, persist);
        for (int method : {0, 2}) {
          run_steps(R, method, 100, 4);
          std::vector<double> warm, cold;
          for (int r = 0; r < 15; r++) {
            warm.push_back(run_steps(R, method, 100, 4) * 1000.0 / 4);
            k_hog<<<R.nb * 2, 512, 0, R.st>>>(hb, hn, 3, ~0ull, hcnt);
            cold.push_back(run_steps(R, method, 100, 4) * 1000.0 / 4);
          }
          printf("{\"alternate\":1,\"fmt\":\"%s\",\"method\":\"%s\",\"persist\":%d,\"warm_us_per_draft_tok\":%.2f,\"after_6GB_verify_us_per_draft_tok\":%.2f}\n", fs.c_str(), method == 0 ? "mega" : "graph", persist, median(warm), median(cold));
          fflush(stdout);
        }
      }
      set_persist(R, false);
    } else if (t == "concurrent") {
      // drafter runs WHILE a bandwidth hog streams DRAM on another stream.
      cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      for (int hogblocks : {0, 8, 16, 48}) for (int persist = 0; persist < 2; persist++) {
        set_persist(R, persist); build_graph(R, persist);
        for (int method : {0, 2}) {
          std::vector<double> v; double gbs = 0;
          for (int r = 0; r < 3; r++) {
            CK(cudaMemsetAsync(hcnt, 0, 16, R.st2));
            if (hogblocks) { CK(cudaEventRecord(a, R.st2)); k_hog<<<hogblocks, 512, 0, R.st2>>>(hb, hn, 1 << 30, 150ull * 1000000ull, hcnt); CK(cudaEventRecord(b, R.st2)); }
            if (hogblocks) { usleep(5000); unsigned q = cudaStreamQuery(R.st2); if (q == cudaSuccess) fprintf(stderr, "warn: hog finished before draft\n"); }
            for (int k = 0; k < 6; k++) { double t1 = run_steps(R, method, 100, 32) * 1000.0 / 32; v.push_back(t1); if (getenv("P6_VERBOSE")) fprintf(stderr, "burst hog=%d persist=%d m=%d %.1f overlap=%d\n", hogblocks, persist, method, t1, cudaStreamQuery(R.st2) == cudaErrorNotReady); }
            CK(cudaDeviceSynchronize());
            if (hogblocks) { float ms; CK(cudaEventElapsedTime(&ms, a, b)); unsigned long long by; CK(cudaMemcpy(&by, hcnt, 8, cudaMemcpyDeviceToHost)); gbs += by / (ms * 1e6); }
          }
          gbs /= 3;
          printf("{\"concurrent\":1,\"fmt\":\"%s\",\"method\":\"%s\",\"persist\":%d,\"hog_blocks\":%d,\"us_per_draft_tok\":%.2f,\"hog_GBps\":%.1f}\n", fs.c_str(), method == 0 ? "mega" : "graph", persist, hogblocks, median(v), gbs);
          fflush(stdout);
        }
      }
      // hog alone, for reference bandwidth
      for (int hogblocks : {16, 48}) {
        CK(cudaMemsetAsync(hcnt, 0, 16, R.st2)); CK(cudaEventRecord(a, R.st2));
        k_hog<<<hogblocks, 512, 0, R.st2>>>(hb, hn, 1 << 30, 300ull * 1000000ull, hcnt); CK(cudaEventRecord(b, R.st2)); CK(cudaDeviceSynchronize());
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); unsigned long long by; CK(cudaMemcpy(&by, hcnt, 8, cudaMemcpyDeviceToHost));
        printf("{\"hog_alone\":1,\"hog_blocks\":%d,\"GBps\":%.1f}\n", hogblocks, by / (ms * 1e6)); fflush(stdout);
      }
      set_persist(R, false);
    } else if (t == "ncu") {
      // for profiling: flush L2 with a verify-sized pass, then one 4-step draft burst
      set_persist(R, ai + 1 < argc && std::string(argv[ai + 1]) == "on"); ai++;
      for (int r = 0; r < 3; r++) { k_hog<<<R.nb * 2, 512, 0, R.st>>>(hb, hn, 3, ~0ull, hcnt); run_steps(R, 0, 100, 4); }
      set_persist(R, false);
    }
  }
  CK(cudaDeviceSynchronize());
  return 0;
}
