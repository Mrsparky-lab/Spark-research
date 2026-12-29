// p9b item 2: x3ld_epi gate/up + down (the deployed decode expert kernels), prefetch depth PD 1 vs 2.
// Synthetic trellis words (3 bits, k2 3) for 40 layers x ~19 experts, decode shapes of one rank (TP2 width split).
#include "x3ld_epi.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#define CK_(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)
using model_x3ld_epi::Epi;
typedef void (*KFn)(const half*, const half*, const int64_t*, const int64_t*, const int*, const int*, const int*, const int*,
                    const int*, float*, int, int, int, int, int, int, const Epi);
int main(int argc, char** argv) {
    const int D = 5120, I = 1152, E = 384, ET = E + 1, R = argc > 1 ? atoi(argv[1]) : 6, SL = 7, P = R * SL, NL = 40, K2 = 3;
    const int SKG = 4, MT = (R + 15) / 16;
    srand(3);
    // routing per layer: each row 6 of a 24-expert pool + the shared expert (id E) at slot 6
    std::vector<std::vector<int>> picks(NL, std::vector<int>(P));
    std::vector<std::vector<int>> uid(NL);
    for (int l = 0; l < NL; ++l) {
        std::vector<int> pool(24); for (int i = 0; i < 24; ++i) pool[i] = (l * 37 + i * 13) % E;
        for (int r = 0; r < R; ++r) {
            std::vector<int> p = pool; std::random_shuffle(p.begin(), p.end(), [](int n) { return rand() % n; });
            for (int s = 0; s < 6; ++s) picks[l][r * SL + s] = p[s];
            picks[l][r * SL + 6] = E;
        }
        std::vector<int> u(picks[l]); std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
        uid[l].push_back(E); for (int e : u) if (e != E) uid[l].push_back(e);     // shared first, then id order
    }
    double ux = 0; for (auto& u : uid) ux += u.size(); printf("# rows %d, distinct experts a layer %.1f\n", R, ux / NL);
    // trellis words: one buffer per (layer, used expert, mat); TP tables [ET] per layer
    const size_t wg = (size_t)(D / 16) * (I / 16) * 8 * K2, wd = (size_t)(I / 16) * (D / 16) * 8 * K2;   // words a mat
    std::vector<int64_t*> tpg(NL), tpu(NL), tpd(NL); std::vector<int*> k2a(NL), dpick(NL), duid(NL), dmem(NL), dcnt(NL);
    size_t bytes = 0;
    for (int l = 0; l < NL; ++l) {
        std::vector<int64_t> hg(ET, 0), hu(ET, 0), hd(ET, 0);
        for (int e : uid[l]) {
            uint32_t *g, *u, *d;
            CK_(cudaMalloc(&g, wg * 4)); CK_(cudaMalloc(&u, wg * 4)); CK_(cudaMalloc(&d, wd * 4));
            std::vector<uint32_t> h(std::max(wg, wd)); for (auto& v : h) v = (uint32_t)rand() * 2654435761u;
            CK_(cudaMemcpy(g, h.data(), wg * 4, cudaMemcpyHostToDevice)); CK_(cudaMemcpy(u, h.data(), wg * 4, cudaMemcpyHostToDevice));
            CK_(cudaMemcpy(d, h.data(), wd * 4, cudaMemcpyHostToDevice));
            hg[e] = (int64_t)g; hu[e] = (int64_t)u; hd[e] = (int64_t)d; bytes += (2 * wg + wd) * 4;
        }
        CK_(cudaMalloc(&tpg[l], ET * 8)); CK_(cudaMemcpy(tpg[l], hg.data(), ET * 8, cudaMemcpyHostToDevice));
        CK_(cudaMalloc(&tpu[l], ET * 8)); CK_(cudaMemcpy(tpu[l], hu.data(), ET * 8, cudaMemcpyHostToDevice));
        CK_(cudaMalloc(&tpd[l], ET * 8)); CK_(cudaMemcpy(tpd[l], hd.data(), ET * 8, cudaMemcpyHostToDevice));
        std::vector<int> hk(ET, K2); CK_(cudaMalloc(&k2a[l], ET * 4)); CK_(cudaMemcpy(k2a[l], hk.data(), ET * 4, cudaMemcpyHostToDevice));
        CK_(cudaMalloc(&dpick[l], P * 4)); CK_(cudaMemcpy(dpick[l], picks[l].data(), P * 4, cudaMemcpyHostToDevice));
        const int nu = uid[l].size(); std::vector<int> hm((size_t)P * R, -1);
        for (int ui = 0; ui < nu; ++ui) { int m = 0; for (int p = 0; p < P; ++p) if (picks[l][p] == uid[l][ui]) hm[(size_t)ui * R + m++] = (p / SL) * 32 + p % SL; }
        CK_(cudaMalloc(&duid[l], P * 4)); CK_(cudaMemcpy(duid[l], uid[l].data(), nu * 4, cudaMemcpyHostToDevice));
        CK_(cudaMalloc(&dmem[l], (size_t)P * R * 4)); CK_(cudaMemcpy(dmem[l], hm.data(), (size_t)P * R * 4, cudaMemcpyHostToDevice));
        CK_(cudaMalloc(&dcnt[l], 4)); CK_(cudaMemcpy(dcnt[l], &nu, 4, cudaMemcpyHostToDevice));
    }
    printf("# expert words %.2f GB (40 layers)\n", bytes / 1e9);
    auto hrand = [](size_t n, float s) { std::vector<half> h(n); for (auto& v : h) v = __float2half(((rand() & 0xffff) / 65536.0f - 0.5f) * s); return h; };
    half *xg, *xu, *svg, *svu, *sd, *xd, *svd; float *Z, *y, *wts, *out; int* ticket;
    auto up = [&](half*& p, size_t n, float s) { auto h = hrand(n, s); CK_(cudaMalloc(&p, n * 2)); CK_(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice)); };
    up(xg, (size_t)P * D, 0.5f); up(xu, (size_t)P * D, 0.5f); up(svg, (size_t)ET * I, 0.02f); up(svu, (size_t)ET * I, 0.02f);
    up(sd, (size_t)ET * I, 1.0f); up(xd, (size_t)P * I, 0.5f); up(svd, (size_t)ET * D, 0.02f);
    CK_(cudaMalloc(&Z, (size_t)2 * SKG * P * std::max(D, I) * 4 + (size_t)P * D * 4)); CK_(cudaMalloc(&y, (size_t)P * D * 4));
    std::vector<float> hw(P); for (auto& w : hw) w = 0.15f; CK_(cudaMalloc(&wts, P * 4)); CK_(cudaMemcpy(wts, hw.data(), P * 4, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&out, (size_t)R * D * 4));
    const size_t tks = std::max((size_t)P * MT * (I / 128), (size_t)R * (D / 128)) * 4;
    CK_(cudaMalloc(&ticket, tks)); CK_(cudaMemset(ticket, 0, tks));
    KFn gu[2] = {model_x3ld_epi_gu_1_2_10, model_x3ld_epi_gu_2_2_10}, dn[2] = {model_x3ld_epi_dn_1_2_10, model_x3ld_epi_dn_2_2_10};
    cudaStream_t s; CK_(cudaStreamCreate(&s));
    auto launch = [&](int which, int pd, int l) {   // which 0 gate/up, 1 down
        Epi a{}; a.pick = dpick[l]; a.ticket = ticket; a.E = ET;
        const int nu = uid[l].size();
        if (which == 0) {
            a.sv0 = svg; a.sv1 = svu; a.sd = sd; a.xd = xd; a.limit = 10.0f; a.act_mode = 1;
            gu[pd]<<<dim3(I / 128, 2 * SKG * MT, nu), 128, 0, s>>>(xg, xu, tpg[l], tpu[l], k2a[l], k2a[l], duid[l], dcnt[l], dmem[l], Z, D, I, P, SKG, R, SL, a);
        } else {
            a.sv0 = svd; a.y = y; a.wts = wts; a.out = out;
            dn[pd]<<<dim3(D / 128, 1 * MT, nu), 128, 0, s>>>(xd, xd, tpd[l], tpd[l], k2a[l], k2a[l], duid[l], dcnt[l], dmem[l], Z, I, D, P, 1, R, SL, a);
        }
        CK_(cudaGetLastError());
    };
    // exactness pd1 vs pd2 (layer 0..3): xd after gate/up, out after down
    long mism = 0;
    for (int l = 0; l < 4; ++l) for (int which = 0; which < 2; ++which) {
        std::vector<uint8_t> r[2];
        for (int pd = 0; pd < 2; ++pd) {
            launch(which, pd, l); CK_(cudaStreamSynchronize(s));
            const size_t n = which == 0 ? (size_t)P * I * 2 : (size_t)R * D * 4;
            r[pd].resize(n); CK_(cudaMemcpy(r[pd].data(), which == 0 ? (void*)xd : (void*)out, n, cudaMemcpyDeviceToHost));
        }
        if (r[0] != r[1]) ++mism;
    }
    printf("{\"exactness\":{\"comparisons\":8,\"mismatches\":%ld}}\n", mism);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int which = 0; which < 2; ++which) for (int pd = 0; pd < 2; ++pd) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK_(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < NL; ++l) launch(which, pd, l);
        CK_(cudaStreamEndCapture(s, &g)); CK_(cudaGraphInstantiate(&ge, g, 0));
        CK_(cudaGraphLaunch(ge, s)); CK_(cudaStreamSynchronize(s));
        float best = 1e9;
        for (int rep = 0; rep < 7; ++rep) { cudaEventRecord(e0, s); for (int i = 0; i < 5; ++i) cudaGraphLaunch(ge, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, ms / 5); }
        double gb = 0; for (int l = 0; l < NL; ++l) gb += uid[l].size() * (which == 0 ? 2 * wg : wd) * 4.0;
        printf("{\"kernel\":\"%s\",\"pd\":%d,\"ms_per_40_layers\":%.3f,\"GBps\":%.1f}\n", which ? "down" : "gateup", pd + 1, best, gb / best / 1e6);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }
}
