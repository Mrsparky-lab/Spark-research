// p9b item 4: x3seg rot_in, deployed seg_rot_in_kernel vs seg_rot_in_v2_kernel: bit-exactness + timing
#include "exl3_block/x3seg.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace model_x3seg;
#define CK_(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)
static uint16_t rbf(int mode) {
    uint32_t r = (uint32_t)rand() ^ ((uint32_t)rand() << 15);
    if (mode == 0) { float f = ((r & 0xffff) / 65536.0f - 0.5f) * 6.0f; uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
    uint16_t b = (uint16_t)r;                     // any bit pattern except NaN/Inf (rows with them are not served)
    if ((b & 0x7f80u) == 0x7f80u) b &= 0x807fu;
    return b;
}
int main(int argc, char** argv) {
    const int trials = argc > 1 ? atoi(argv[1]) : 300;
    const int KMAX = 7168, MMAX = 16;
    uint16_t *x; half *suh, *xh0, *xh1; uint16_t* nw;
    CK_(cudaMalloc(&x, (size_t)MMAX * KMAX * 2 * 2)); CK_(cudaMalloc(&suh, KMAX * 2 * 2)); CK_(cudaMalloc(&nw, KMAX * 2 * 2));
    CK_(cudaMalloc(&xh0, (size_t)MMAX * KMAX * 2 * 2)); CK_(cudaMalloc(&xh1, (size_t)MMAX * KMAX * 2 * 2));
    std::vector<uint16_t> hx((size_t)MMAX * KMAX * 2), hs(KMAX * 2), hn(KMAX * 2);
    long mism = 0, cmp = 0;
    auto mk = [&](int nseg, int M, const int* Ks, bool fold, half* out) {
        RotTable t{}; t.n = nseg; size_t off = 0;
        for (int i = 0; i < nseg; ++i) {
            RotSeg& s = t.s[i];
            s.x = x + (size_t)i * MMAX * KMAX; s.suh = suh + i * KMAX; s.xh = out + off; s.ld = KMAX; s.K = Ks[i]; s.x_dtype = BF16;
            s.nw = fold ? (const void*)(nw + i * KMAX) : nullptr; s.nw_dtype = BF16; s.inv_k = 1.0f / Ks[i]; s.eps = 1e-6f;
            off += (size_t)M * Ks[i];
        }
        return t;
    };
    const int shapes[][3] = {{5120, 0, 1}, {5120, 5120, 2}, {4096, 0, 1}, {1024, 0, 1}, {7168, 0, 1}, {512, 0, 1}};
    for (int tr = 0; tr < trials; ++tr) {
        const int M = 1 + tr % MMAX, mode = tr % 3 == 0 ? 1 : 0;
        for (auto& v : hx) v = rbf(mode);
        for (auto& v : hs) { half h = __float2half(((rand() & 0xffff) / 65536.0f) * 2.0f - 1.0f); memcpy(&v, &h, 2); }
        for (auto& v : hn) v = rbf(0);
        CK_(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CK_(cudaMemcpy(suh, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
        CK_(cudaMemcpy(nw, hn.data(), hn.size() * 2, cudaMemcpyHostToDevice));
        for (auto& sh : shapes) for (int fold = 0; fold < 2; ++fold) {
            const int nseg = sh[2]; int Ks[2] = {sh[0], sh[1] ? sh[1] : sh[0]};
            RotTable t0 = mk(nseg, M, Ks, fold, xh0), t1 = mk(nseg, M, Ks, fold, xh1);
            const int kmax = Ks[0] > Ks[1] ? Ks[0] : Ks[1];
            dim3 grid((kmax / 128 + 3) / 4, M, nseg);
            CK_(cudaMemset(xh0, 0x55, (size_t)M * kmax * 2 * nseg)); CK_(cudaMemset(xh1, 0x66, (size_t)M * kmax * 2 * nseg));
            seg_rot_in_kernel<<<grid, 128>>>(t0); seg_rot_in_v2_kernel<<<grid, 128>>>(t1);
            CK_(cudaDeviceSynchronize());
            size_t n = 0; for (int i = 0; i < nseg; ++i) n += (size_t)M * Ks[i];
            std::vector<uint16_t> a(n), b(n);
            CK_(cudaMemcpy(a.data(), xh0, n * 2, cudaMemcpyDeviceToHost)); CK_(cudaMemcpy(b.data(), xh1, n * 2, cudaMemcpyDeviceToHost));
            ++cmp; if (memcmp(a.data(), b.data(), n * 2)) { if (++mism < 5) printf("MISMATCH tr %d K %d fold %d M %d\n", tr, Ks[0], fold, M); }
        }
    }
    printf("{\"exactness\":{\"comparisons\":%ld,\"mismatches\":%ld}}\n", cmp, mism);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaStream_t st; CK_(cudaStreamCreate(&st));
    for (int M : {1, 3, 5, 6, 8}) for (int fold = 1; fold >= 0; --fold) for (int v = 0; v < 2; ++v) {
        int Ks[2] = {5120, 5120};
        RotTable t = mk(1, M, Ks, fold, v ? xh1 : xh0);
        dim3 grid((5120 / 128 + 3) / 4, M, 1);
        cudaGraph_t g; cudaGraphExec_t ge;
        CK_(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < 80; ++i) { if (v) seg_rot_in_v2_kernel<<<grid, 128, 0, st>>>(t); else seg_rot_in_kernel<<<grid, 128, 0, st>>>(t); }
        CK_(cudaStreamEndCapture(st, &g)); CK_(cudaGraphInstantiate(&ge, g, 0));
        CK_(cudaGraphLaunch(ge, st)); CK_(cudaStreamSynchronize(st));
        float best = 1e9;
        for (int r = 0; r < 7; ++r) { cudaEventRecord(e0, st); for (int i = 0; i < 10; ++i) cudaGraphLaunch(ge, st); cudaEventRecord(e1, st); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms; }
        printf("{\"rows\":%d,\"fold\":%d,\"kernel\":\"%s\",\"us_per_call\":%.2f}\n", M, fold, v ? "v2" : "deployed", best * 1000 / 800);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }
}
