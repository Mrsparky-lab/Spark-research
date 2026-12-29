// p9b item 1: deployed router (narrow nw2) vs nw8 vs nw8 + score-in-epilogue (SC): exactness + timing
#include "router_gemv.cu"
#include "rg_par.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK_(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
template <class A> static void fill(A& a, uint16_t* x, float* bias, int* pick, float* wts, float* lg, int* cnt, int* gid, int* gcnt, int* gmem, int R, int topp_on) {
    const int E = 384, K = 6, SLOTS = 7, GE = 385;
    a.x = x; a.xs = 5120; a.bias = bias; a.pick = pick; a.wts = wts; a.lg = lg; a.cnt = cnt;
    a.R = R; a.E = E; a.K = K; a.slots = SLOTS; a.select = 1; a.scale = 1.5f; a.kit = 1; a.anchor_stride = 0;
    a.group = 1; a.gid = gid; a.gcnt = gcnt; a.gmem = gmem; a.GE = GE; a.maxm = R; a.eps = 0.0f;
    a.prune = {0.0f, 0.85f, 1.5f, 3, 0, GE, 0, topp_on};
}
// variant 0 deployed nw2, 1 nw8, 2 nw8 + SC
static void launch(int v, const model_rg::Args& a0, const model_rgp::Args& a1, int rt, cudaStream_t s) {
    if (v == 0) { CK_(model_rg::dispatch(a0, rt, 2, 0, s)); return; }
    if (v == 1) { CK_(model_rg::dispatch(a0, rt, 8, 0, s)); return; }
    const dim3 grid((a1.E + 7) / 8, (a1.R + rt - 1) / rt);
    switch (rt) {
    case 1: model_rgp::narrow_sc_kernel<1, 8><<<grid, 256, 0, s>>>(a1); break;
    case 2: model_rgp::narrow_sc_kernel<2, 8><<<grid, 256, 0, s>>>(a1); break;
    case 4: model_rgp::narrow_sc_kernel<4, 8><<<grid, 256, 0, s>>>(a1); break;
    case 8: model_rgp::narrow_sc_kernel<8, 8><<<grid, 256, 0, s>>>(a1); break;
    case 16: model_rgp::narrow_sc_kernel<16, 8><<<grid, 256, 0, s>>>(a1); break;
    }
    CK_(cudaGetLastError());
}
int main(int argc, char** argv) {
    const int E = 384, D = 5120, NL = 40, SLOTS = 7;
    const int trials = argc > 1 ? atoi(argv[1]) : 2000;
    std::vector<uint16_t> hw((size_t)NL * E * D), hx(16 * D);
    srand(7);
    for (auto& v : hw) v = f2bf(((rand() & 0xffff) / 65536.0f - 0.5f) * 0.05f);
    std::vector<float> hb(E);
    uint16_t *w, *x; float *bias, *wts[3], *lg; int *pick[3], *cnt, *gid[3], *gcnt[3], *gmem[3];
    CK_(cudaMalloc(&w, hw.size() * 2)); CK_(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&x, hx.size() * 2)); CK_(cudaMalloc(&bias, E * 4)); CK_(cudaMalloc(&lg, 16 * E * 4));
    CK_(cudaMalloc(&cnt, 512)); CK_(cudaMemset(cnt, 0, 512));
    for (int v = 0; v < 3; ++v) {
        CK_(cudaMalloc(&wts[v], 16 * SLOTS * 4)); CK_(cudaMalloc(&pick[v], 16 * SLOTS * 4));
        CK_(cudaMalloc(&gid[v], 16 * SLOTS * 4)); CK_(cudaMalloc(&gcnt[v], 4)); CK_(cudaMalloc(&gmem[v], 16 * SLOTS * 16 * 4));
    }
    cudaStream_t s; CK_(cudaStreamCreate(&s));
    // ---- exactness: random x / bias per trial, rows 1..8 and 16, prune on and off, distinct layers
    long mism = 0, checked = 0;
    for (int t = 0; t < trials; ++t) {
        const int Rs[] = {1, 2, 3, 4, 5, 6, 7, 8, 16};
        const int R = Rs[t % 9]; int rt = 1; while (rt < R) rt <<= 1;
        const float xs = (t % 3 == 0) ? 8.0f : 2.0f;               // some sharp, some flat routings
        for (auto& v : hx) v = f2bf(((rand() & 0xffff) / 65536.0f - 0.5f) * xs);
        for (auto& b : hb) b = ((rand() & 0xff) / 256.0f - 0.5f) * ((t % 5 == 0) ? 0.0f : 0.02f);   // t%5: zero bias
        CK_(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CK_(cudaMemcpy(bias, hb.data(), E * 4, cudaMemcpyHostToDevice));
        std::vector<int> hp[3], hg[3], hm[3], hc[3]; std::vector<float> hwts[3];
        for (int v = 0; v < 3; ++v) {
            model_rg::Args a0{}; model_rgp::Args a1{};
            fill(a0, x, bias, pick[v], wts[v], lg, cnt, gid[v], gcnt[v], gmem[v], R, t & 1);
            fill(a1, x, bias, pick[v], wts[v], lg, cnt, gid[v], gcnt[v], gmem[v], R, t & 1);
            a0.w = w + (size_t)(t % NL) * E * D; a1.w = a0.w;
            CK_(cudaMemset(gid[v], 0xff, 16 * SLOTS * 4)); CK_(cudaMemset(gmem[v], 0xee, 16 * SLOTS * 16 * 4));
            launch(v, a0, a1, rt, s); CK_(cudaStreamSynchronize(s));
            hp[v].resize(R * SLOTS); hwts[v].resize(R * SLOTS); hg[v].resize(R * SLOTS); hc[v].resize(1); hm[v].resize(R * SLOTS * R);
            CK_(cudaMemcpy(hp[v].data(), pick[v], R * SLOTS * 4, cudaMemcpyDeviceToHost));
            CK_(cudaMemcpy(hwts[v].data(), wts[v], R * SLOTS * 4, cudaMemcpyDeviceToHost));
            CK_(cudaMemcpy(hc[v].data(), gcnt[v], 4, cudaMemcpyDeviceToHost));
            CK_(cudaMemcpy(hg[v].data(), gid[v], R * SLOTS * 4, cudaMemcpyDeviceToHost));
            CK_(cudaMemcpy(hm[v].data(), gmem[v], R * SLOTS * R * 4, cudaMemcpyDeviceToHost));
        }
        for (int v = 1; v < 3; ++v) {
            ++checked;
            const int nu = hc[0][0];
            bool ok = hp[v] == hp[0] && memcmp(hwts[v].data(), hwts[0].data(), R * SLOTS * 4) == 0 && hc[v] == hc[0] &&
                      memcmp(hg[v].data(), hg[0].data(), nu * 4) == 0 && memcmp(hm[v].data(), hm[0].data(), nu * R * 4) == 0;
            if (!ok) { ++mism; if (mism < 5) printf("MISMATCH trial %d R %d variant %d\n", t, R, v); }
        }
    }
    printf("{\"exactness\":{\"trials\":%d,\"comparisons\":%ld,\"mismatches\":%ld}}\n", trials, checked, mism);
    // ---- timing: 40 layers cycled in a CUDA graph (cold, like decode) and one layer (warm)
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int R : {1, 2, 3, 4, 5, 6, 8}) {
        int rt = 1; while (rt < R) rt <<= 1;
        for (int v = 0; v < 3; ++v) for (int warm = 1; warm >= 0; --warm) {
            model_rg::Args a0{}; model_rgp::Args a1{};
            fill(a0, x, bias, pick[v], wts[v], lg, cnt, gid[v], gcnt[v], gmem[v], R, 1);
            fill(a1, x, bias, pick[v], wts[v], lg, cnt, gid[v], gcnt[v], gmem[v], R, 1);
            auto run = [&](int i) { a0.w = w + (size_t)(warm ? 0 : i % NL) * E * D; a1.w = a0.w; launch(v, a0, a1, rt, s); };
            for (int i = 0; i < 80; ++i) run(i);
            cudaGraph_t g; cudaGraphExec_t ge;
            CK_(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < NL; ++i) run(i);
            CK_(cudaStreamEndCapture(s, &g)); CK_(cudaGraphInstantiate(&ge, g, 0));
            CK_(cudaGraphLaunch(ge, s)); CK_(cudaStreamSynchronize(s));
            float best = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                cudaEventRecord(e0, s);
                for (int i = 0; i < 20; ++i) CK_(cudaGraphLaunch(ge, s));
                cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
            }
            const char* tag[] = {"deployed_nw2", "nw8", "nw8_sc"};
            printf("{\"rows\":%d,\"variant\":\"%s\",\"mode\":\"%s\",\"us_per_call\":%.2f}\n", R, tag[v], warm ? "warm" : "cold_graph", best * 1000 / (20 * NL));
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        }
    }
}
