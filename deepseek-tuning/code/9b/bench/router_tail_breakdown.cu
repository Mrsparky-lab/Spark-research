// p9b: router tail breakdown (TSTOP 0 full, 1 after last-CTA detect, 2 after select, 3 after prune)
#include "rg_var.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace model_rgv;
#define CK_(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
int main() {
    const int E = 384, NL = 40, K = 6, SLOTS = 7, GE = 385;
    std::vector<uint16_t> hw((size_t)NL * E * D), hx(16 * D);
    srand(1);
    for (auto& v : hw) v = f2bf(((rand() & 0xffff) / 65536.0f - 0.5f) * 0.05f);
    for (auto& v : hx) v = f2bf(((rand() & 0xffff) / 65536.0f - 0.5f) * 2.0f);
    std::vector<float> hb(E); for (auto& b : hb) b = ((rand() & 0xff) / 256.0f - 0.5f) * 0.01f;
    uint16_t *w, *x; float *bias, *wts, *lg; int *pick, *cnt, *gid, *gcnt, *gmem;
    CK_(cudaMalloc(&w, hw.size() * 2)); CK_(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&x, hx.size() * 2)); CK_(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&bias, E * 4)); CK_(cudaMemcpy(bias, hb.data(), E * 4, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&wts, 16 * SLOTS * 4)); CK_(cudaMalloc(&pick, 16 * SLOTS * 4)); CK_(cudaMalloc(&lg, 16 * E * 4));
    CK_(cudaMalloc(&cnt, 512)); CK_(cudaMemset(cnt, 0, 512));
    CK_(cudaMalloc(&gid, 16 * SLOTS * 4)); CK_(cudaMalloc(&gcnt, 4)); CK_(cudaMalloc(&gmem, 16 * SLOTS * 16 * 4));
    cudaStream_t s; CK_(cudaStreamCreate(&s));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int R : {1, 4, 5, 6, 8}) {
        int rt = 1; while (rt < R) rt <<= 1;
        for (int nw : {2, 8}) for (int warm = 1; warm >= 0; --warm) {
            Args a{};
            a.x = x; a.xs = D; a.bias = bias; a.pick = pick; a.wts = wts; a.lg = lg; a.cnt = cnt;
            a.R = R; a.E = E; a.K = K; a.slots = SLOTS; a.select = 1; a.scale = 1.5f; a.kit = 1;
            a.group = 1; a.gid = gid; a.gcnt = gcnt; a.gmem = gmem; a.GE = GE; a.maxm = R;
            a.prune = Prune{0.0f, 0.85f, 1.5f, 3, 0, GE, 0, 1}; a.eps = 0.0f;
            auto run = [&](int i) { a.w = w + (size_t)(warm ? 0 : i % NL) * E * D; CK_(dispatch(a, rt, nw, 0, s)); };
            for (int i = 0; i < 80; ++i) run(i);
            cudaGraph_t g; cudaGraphExec_t ge;
            CK_(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < NL; ++i) run(i);
            CK_(cudaStreamEndCapture(s, &g)); CK_(cudaGraphInstantiate(&ge, g, 0));
            CK_(cudaGraphLaunch(ge, s)); CK_(cudaStreamSynchronize(s));
            cudaEventRecord(e0, s);
            for (int i = 0; i < 20; ++i) CK_(cudaGraphLaunch(ge, s));
            cudaEventRecord(e1, s); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            printf("TSTOP=%d R=%d nw=%d %s us/call=%.2f\n", TSTOP, R, nw, warm ? "warm" : "cold", ms * 1000 / (20 * NL));
        }
    }
}
