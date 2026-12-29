// Part 9a: standalone timing of the engine's decode router kernel (router_gemv.cu, unmodified) on one GB10.
// Synthetic bf16 gate weights (40 layers x 384 x 5120), random x rows; no model weights needed.
// build: nvcc -O3 -std=c++17 -arch=sm_121a -I<engine kernels dir> -DRG_NS=<the router source's namespace> rbench.cu
#include "router_gemv.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_bf16.h>
using namespace RG_NS;
#define CK_(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)

static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }

int main(int argc, char** argv) {
    const int E = 384, NLAY = 40, K = 6, SLOTS = 7, GE = 385;
    std::vector<uint16_t> hw((size_t)NLAY * E * D), hx(16 * D);
    srand(1);
    for (auto& v : hw) v = f2bf(((rand() & 0xffff) / 65536.0f - 0.5f) * 0.05f);
    for (auto& v : hx) v = f2bf(((rand() & 0xffff) / 65536.0f - 0.5f) * 2.0f);
    std::vector<float> hb(E); for (auto& b : hb) b = ((rand() & 0xff) / 256.0f - 0.5f) * 0.01f;
    uint16_t *w, *x; float *bias, *wts, *lg; int *pick, *cnt, *gid, *gcnt, *gmem; char* flush;
    CK_(cudaMalloc(&w, hw.size() * 2)); CK_(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&x, hx.size() * 2)); CK_(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&bias, E * 4)); CK_(cudaMemcpy(bias, hb.data(), E * 4, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&wts, 16 * SLOTS * 4)); CK_(cudaMalloc(&pick, 16 * SLOTS * 4)); CK_(cudaMalloc(&lg, 16 * E * 4));
    CK_(cudaMalloc(&cnt, 128 * 4)); CK_(cudaMemset(cnt, 0, 512));
    CK_(cudaMalloc(&gid, 16 * SLOTS * 4)); CK_(cudaMalloc(&gcnt, 4)); CK_(cudaMalloc(&gmem, 16 * SLOTS * 16 * 4));
    CK_(cudaMalloc(&flush, 256 << 20));
    cudaStream_t s; CK_(cudaStreamCreate(&s));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    struct Cfg { int rt, nw, ew, select, group; const char* tag; };
    const int rowsList[] = {1, 4, 5, 6, 8};
    printf("{\"results\":[\n");
    bool first = true;
    for (int R : rowsList) {
        int rt = 1; while (rt < R) rt <<= 1;
        std::vector<Cfg> cfgs = {
            {rt, 2, 0, 1, 1, "deployed narrow nw2 +select+group"},
            {rt, 2, 0, 0, 0, "narrow nw2 gemv only"},
            {rt, 1, 0, 1, 1, "narrow nw1 +select+group"},
            {rt, 4, 0, 1, 1, "narrow nw4 +select+group"},
            {rt, 8, 0, 1, 1, "narrow nw8 +select+group"},
            {rt, 8, 1, 1, 0, "wide nw8 ew1 +select"},
            {rt, 4, 2, 1, 0, "wide nw4 ew2 +select"},
            {rt, 8, 2, 0, 0, "wide nw8 ew2 gemv only"},
        };
        for (auto& c : cfgs) {
            for (int mode = 0; mode < 3; ++mode) {   // 0 warm (one layer, L2-resident), 1 cold (40 layers cycled), 2 cold graphed
                Args a{};
                a.x = x; a.xs = D; a.bias = bias; a.pick = pick; a.wts = wts; a.lg = lg; a.cnt = cnt;
                a.R = R; a.E = E; a.K = K; a.slots = SLOTS; a.select = c.select; a.scale = 1.5f; a.kit = 1;
                a.anchor_stride = 0; a.group = c.group; a.gid = gid; a.gcnt = gcnt; a.gmem = gmem; a.GE = GE; a.maxm = 16;
                a.prune = Prune{0.0f, 0.85f, 1.5f, 3, 0, GE, 0, 1}; a.eps = 0.0f;
                const int iters = 400;
                auto run = [&](int i) {
                    a.w = w + (size_t)((mode == 0) ? 0 : (i % NLAY)) * E * D;
                    CK_(dispatch(a, c.rt, c.nw, c.ew, s));
                };
                for (int i = 0; i < 80; ++i) run(i);
                CK_(cudaStreamSynchronize(s));
                float ms = 0;
                if (mode < 2) {
                    // per-call events like the engine's profiler, summed
                    double tot = 0;
                    for (int i = 0; i < iters; ++i) {
                        if (mode == 1 && i % NLAY == 0) CK_(cudaMemsetAsync(flush, i & 0xff, 64 << 20, s));
                        cudaEventRecord(e0, s); run(i); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                        float t; cudaEventElapsedTime(&t, e0, e1); tot += t;
                    }
                    ms = tot / iters;
                } else {
                    cudaGraph_t g; cudaGraphExec_t ge;
                    CK_(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                    for (int i = 0; i < NLAY; ++i) run(i);
                    CK_(cudaStreamEndCapture(s, &g)); CK_(cudaGraphInstantiate(&ge, g, 0));
                    CK_(cudaGraphLaunch(ge, s)); CK_(cudaStreamSynchronize(s));
                    cudaEventRecord(e0, s);
                    for (int i = 0; i < 10; ++i) CK_(cudaGraphLaunch(ge, s));
                    cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                    cudaEventElapsedTime(&ms, e0, e1); ms /= 10 * NLAY;
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                }
                double gbs = (double)E * D * 2 / (ms * 1e-3) / 1e9;
                printf("%s{\"rows\":%d,\"rt\":%d,\"nw\":%d,\"ew\":%d,\"select\":%d,\"group\":%d,\"mode\":\"%s\",\"us_per_call\":%.2f,\"weight_GBps\":%.1f,\"tag\":\"%s\"}\n",
                       first ? "" : ",", R, c.rt, c.nw, c.ew, c.select, c.group, mode == 0 ? "warm" : (mode == 1 ? "cold_events" : "cold_graph"),
                       ms * 1e3, gbs, c.tag);
                first = false;
            }
        }
    }
    printf("]}\n");
    return 0;
}
