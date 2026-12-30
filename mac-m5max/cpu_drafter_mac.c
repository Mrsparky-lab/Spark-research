// Part 12: macOS port of Part 6d's cache-tricks/cpu_drafter.c (Apple Silicon).
// Changes vs the original: no CPU pinning (macOS has no affinity API); each thread asks for
// QOS_CLASS_USER_INTERACTIVE so the scheduler prefers the performance cores. Everything else
// (2-bit ternary SDOT kernels, int8 head, per-thread row slices, DRAM-stream job) is unchanged.
// Build: clang -O3 -mcpu=native -o cpu_drafter_mac cpu_drafter_mac.c -lm
// Part 6d: the tiny ternary Part-3 model decoded entirely on the GB10 CPU.
// 2-bit packed ternary weights + int8 activations (NEON SDOT), int8 tied head,
// fp32 KV cache. Threads are pinned to a CPU list and each thread always owns
// the same rows of every matrix, so its weight slice can stay in its own L2.
//
// Build: gcc -O3 -march=armv8.6-a+dotprod+i8mm -pthread -o cpu_drafter cpu_drafter.c -lm
// Usage: cpu_drafter model.bin bench  <cpus e.g. 5,6,7,8,9> [steps]
//        cpu_drafter model.bin loop   <cpus> <seconds>        (drafter for interference tests)
//        cpu_drafter model.bin stream <cpus> <seconds>        (DRAM-streaming CPU job, same threads)
#define _GNU_SOURCE
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int O, K; float s; uint8_t* w; } Lin;   // w: O * K/4 bytes
typedef struct { float *n1, *n2; Lin q, o, f1, f2; } Layer;
static int V, D, L, CTX, H, HD, PLEN, STEPS;
static float *pos, *nf, *kv;  // kv[L][2][CTX][D]
static int8_t* head; static float* hscale;
static Layer* lay;
static int *prompt, *ref_tok; static float* ref_log;
static float *X, *QKV, *ATT, *HB, *LOG;  // shared activations
static float* tokf;                      // fp32 embedding rows for the input lookup
static int NTH; static int cpus[64];
static atomic_int bar_cnt, bar_gen;
static int cur_tok, cur_pos, out_tok[1024];
static float bestv[64]; static int besti[64];
static volatile int stop_flag; static double t_end;
static int mode; static long tokens_done;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void barrier(void) {
  int g = atomic_load_explicit(&bar_gen, memory_order_acquire);
  if (atomic_fetch_add_explicit(&bar_cnt, 1, memory_order_acq_rel) == NTH - 1) {
    atomic_store_explicit(&bar_cnt, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&bar_gen, 1, memory_order_release);
  } else while (atomic_load_explicit(&bar_gen, memory_order_acquire) == g) __asm__ volatile("yield");
}
static void pack_t2(const int8_t* t, int O, int K, uint8_t* w) {
  for (int r = 0; r < O; r++) for (int g = 0; g < K / 64; g++) for (int i = 0; i < 16; i++) {
    const int8_t* tr = t + (size_t)r * K + 64 * g;
    w[(size_t)r * (K / 4) + 16 * g + i] = (uint8_t)((tr[i] + 1) | ((tr[16 + i] + 1) << 2) | ((tr[32 + i] + 1) << 4) | ((tr[48 + i] + 1) << 6));
  }
}
// rmsnorm (optional) + absmax int8 quantisation; returns scale, sets *sumq
static float quant(const float* x, int K, const float* g, int8_t* q, int* sumq, float* tmp) {
  float ss = 0; for (int i = 0; i < K; i++) ss += x[i] * x[i];
  float r = g ? 1.f / sqrtf(ss / K + 1e-6f) : 1.f;
  float am = 0; for (int i = 0; i < K; i++) { tmp[i] = g ? x[i] * r * g[i] : x[i]; am = fmaxf(am, fabsf(tmp[i])); }
  float s = 127.f / fmaxf(am, 1e-5f); int sq = 0;
  for (int i = 0; i < K; i++) { float v = fminf(fmaxf(rintf(tmp[i] * s), -128.f), 127.f); q[i] = (int8_t)v; sq += (int)v; }
  *sumq = sq; return s;
}
static inline int dot_t2(const uint8_t* w, const int8_t* x, int K) {
  const uint8x16_t m3 = vdupq_n_u8(3);
  int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
  for (int g = 0; g < K / 64; g++) {
    uint8x16_t v = vld1q_u8(w + 16 * g);
    const int8_t* xg = x + 64 * g;
    a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vandq_u8(v, m3)), vld1q_s8(xg));
    a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 2), m3)), vld1q_s8(xg + 16));
    a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 4), m3)), vld1q_s8(xg + 32));
    a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vshrq_n_u8(v, 6)), vld1q_s8(xg + 48));
  }
  return vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
}
static inline int dot_i8(const int8_t* w, const int8_t* x, int K) {
  int32x4_t a0 = vdupq_n_s32(0), a1 = a0;
  for (int k = 0; k < K; k += 32) { a0 = vdotq_s32(a0, vld1q_s8(w + k), vld1q_s8(x + k)); a1 = vdotq_s32(a1, vld1q_s8(w + k + 16), vld1q_s8(x + k + 16)); }
  return vaddvq_s32(vaddq_s32(a0, a1));
}
static inline void rows(int O, int id, int* r0, int* r1) { int c = (O + NTH - 1) / NTH; *r0 = id * c; *r1 = *r0 + c > O ? O : *r0 + c; }
static float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678f)); }

static void embed(int t, int p) { for (int i = 0; i < D; i++) X[i] = tokf[(size_t)t * D + i] + pos[(size_t)p * D + i]; cur_tok = t; cur_pos = p; }

static void step(int id, int8_t* q, float* tmp, float* sc) {
  int r0, r1, sq; float s; const int p = cur_pos;
  for (int l = 0; l < L; l++) {
    Layer* y = &lay[l];
    s = quant(X, D, y->n1, q, &sq, tmp); rows(3 * D, id, &r0, &r1);
    for (int r = r0; r < r1; r++) QKV[r] = (float)(dot_t2(y->q.w + (size_t)r * (D / 4), q, D) - sq) * y->q.s / s;
    barrier();
    float* Kc = kv + (size_t)l * 2 * CTX * D; float* Vc = Kc + (size_t)CTX * D;
    for (int h = id; h < H; h += NTH) {
      memcpy(Kc + (size_t)p * D + h * HD, QKV + D + h * HD, HD * 4); memcpy(Vc + (size_t)p * D + h * HD, QKV + 2 * D + h * HD, HD * 4);
      const float* qh = QKV + h * HD; float mx = -INFINITY;
      for (int i = 0; i <= p; i++) { const float* kr = Kc + (size_t)i * D + h * HD; float a = 0; for (int d = 0; d < HD; d++) a += qh[d] * kr[d]; sc[i] = a / sqrtf((float)HD); mx = fmaxf(mx, sc[i]); }
      float sm = 0; for (int i = 0; i <= p; i++) { sc[i] = expf(sc[i] - mx); sm += sc[i]; }
      float o[256] = {0};
      for (int i = 0; i <= p; i++) { const float* vr = Vc + (size_t)i * D + h * HD; for (int d = 0; d < HD; d++) o[d] += sc[i] * vr[d]; }
      for (int d = 0; d < HD; d++) ATT[h * HD + d] = o[d] / sm;
    }
    barrier();
    s = quant(ATT, D, NULL, q, &sq, tmp); rows(D, id, &r0, &r1);
    for (int r = r0; r < r1; r++) X[r] += (float)(dot_t2(y->o.w + (size_t)r * (D / 4), q, D) - sq) * y->o.s / s;
    barrier();
    s = quant(X, D, y->n2, q, &sq, tmp); rows(4 * D, id, &r0, &r1);
    for (int r = r0; r < r1; r++) HB[r] = gelu((float)(dot_t2(y->f1.w + (size_t)r * (D / 4), q, D) - sq) * y->f1.s / s);
    barrier();
    s = quant(HB, 4 * D, NULL, q, &sq, tmp + 4 * D); rows(D, id, &r0, &r1);
    for (int r = r0; r < r1; r++) X[r] += (float)(dot_t2(y->f2.w + (size_t)r * D, q, 4 * D) - sq) * y->f2.s / s;
    barrier();
  }
  // final norm + int8 tied head; per-thread best, then thread 0 picks + embeds
  s = quant(X, D, nf, q, &sq, tmp); rows(V, id, &r0, &r1);
  float bv = -INFINITY; int bi = 0;
  for (int r = r0; r < r1; r++) { float a = (float)dot_i8(head + (size_t)r * D, q, D) * hscale[r] / s; LOG[r] = a; if (a > bv) { bv = a; bi = r; } }
  bestv[id] = bv; besti[id] = bi;
  barrier();
  if (id == 0) {
    for (int k = 1; k < NTH; k++) if (bestv[k] > bv || (bestv[k] == bv && besti[k] < bi)) { bv = bestv[k]; bi = besti[k]; }
    out_tok[p] = bi;
    int nxt = p + 1 < PLEN ? prompt[p + 1] : bi;
    embed(nxt, p + 1 < CTX ? p + 1 : CTX - 1);
  }
  barrier();
}

static int g_steps = 128, g_runs = 5; static double g_tok_us[64]; static float* g_log0;
static int div_at = -1; static double maxdiff = 0;
static void* worker(void* arg) {
  int id = (int)(long)arg;
  
#ifdef __APPLE__
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
  cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[id], &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
#endif

  int8_t* q = aligned_alloc(64, 8192); float* tmp = aligned_alloc(64, 4 * 8192 * 4); float* sc = aligned_alloc(64, 4096 * 4);
  if (mode == 0) {
    for (int run = 0; run < g_runs + 1; run++) {
      if (id == 0) embed(prompt[0], 0);
      barrier();
      double t0 = now();
      for (int st = 0; st < g_steps; st++) {
        step(id, q, tmp, sc);
        if (run == 0 && id == 0 && div_at < 0) {   // correctness vs PyTorch (fp32 head) on identical inputs
          for (int v = 0; v < V; v++) { double d = fabs(LOG[v] - ref_log[(size_t)st * V + v]); if (d > maxdiff) maxdiff = d; }
          if (out_tok[st] != ref_tok[st]) div_at = st;
        }
      }
      if (id == 0 && run > 0) g_tok_us[run - 1] = (now() - t0) / g_steps * 1e6;
      barrier();
    }
  } else {
    // loop decode runs (128 steps from pos 0, restarting) until the deadline
    for (;;) {
      if (id == 0) { embed(prompt[0], 0); if (now() > t_end) stop_flag = 1; }
      barrier();
      if (stop_flag) break;
      for (int st = 0; st < g_steps; st++) step(id, q, tmp, sc);
      if (id == 0) tokens_done += g_steps;
    }
  }
  return NULL;
}
// DRAM-streaming comparison job: each thread reads its own 512 MB buffer repeatedly
static double stream_bytes[64];
static void* streamer(void* arg) {
  int id = (int)(long)arg;
  
#ifdef __APPLE__
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
  cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[id], &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
#endif

  size_t n = (size_t)512 << 20; uint64_t* b = aligned_alloc(64, n); memset(b, 1, n);
  uint64x2_t acc = vdupq_n_u64(0); double by = 0;
  while (now() < t_end) {
    for (size_t i = 0; i < n / 8; i += 8) {
      acc = veorq_u64(acc, vld1q_u64(b + i)); acc = veorq_u64(acc, vld1q_u64(b + i + 2));
      acc = veorq_u64(acc, vld1q_u64(b + i + 4)); acc = veorq_u64(acc, vld1q_u64(b + i + 6));
    }
    by += n;
  }
  stream_bytes[id] = by + (vgetq_lane_u64(acc, 0) == 42 ? 1 : 0);
  free(b); return NULL;
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage\n"); return 1; }
  FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); size_t fn = ftell(f); fseek(f, 0, SEEK_SET);
  char* buf = malloc(fn); if (fread(buf, 1, fn, f) != fn) return 1; fclose(f);
  char* c = buf; int* hd = (int*)c; c += 24; V = hd[0]; D = hd[1]; L = hd[2]; CTX = hd[3]; H = hd[4]; HD = D / H;
  float* tok = (float*)c; c += (size_t)V * D * 4; pos = (float*)c; c += (size_t)CTX * D * 4; nf = (float*)c; c += D * 4;
  lay = calloc(L, sizeof(Layer));
  for (int l = 0; l < L; l++) {
    lay[l].n1 = (float*)c; c += D * 4; lay[l].n2 = (float*)c; c += D * 4;
    Lin* ls[4] = {&lay[l].q, &lay[l].o, &lay[l].f1, &lay[l].f2}; int OK[4][2] = {{3 * D, D}, {D, D}, {4 * D, D}, {D, 4 * D}};
    for (int j = 0; j < 4; j++) {
      Lin* y = ls[j]; y->O = OK[j][0]; y->K = OK[j][1]; y->s = *(float*)c; c += 4;
      y->w = aligned_alloc(64, (size_t)y->O * y->K / 4); pack_t2((int8_t*)c, y->O, y->K, y->w);
      c += (size_t)y->O * y->K; c += (size_t)y->O * y->K * 4;
    }
  }
  PLEN = *(int*)c; c += 4; STEPS = *(int*)c; c += 4; prompt = (int*)c; c += PLEN * 4; ref_tok = (int*)c; c += STEPS * 4; ref_log = (float*)c;
  // int8 head (per-row absmax), fp32 copy of embedding rows for input lookup
  head = aligned_alloc(64, (size_t)V * D); hscale = malloc(V * 4); tokf = tok;
  size_t hbytes = (size_t)V * D;
  for (int r = 0; r < V; r++) { float am = 0; for (int k = 0; k < D; k++) am = fmaxf(am, fabsf(tok[(size_t)r * D + k])); float s = 127.f / fmaxf(am, 1e-8f); hscale[r] = 1.f / s; for (int k = 0; k < D; k++) head[(size_t)r * D + k] = (int8_t)rintf(tok[(size_t)r * D + k] * s); }
  kv = calloc((size_t)L * 2 * CTX * D, 4); X = calloc(D, 4); QKV = calloc(3 * D, 4); ATT = calloc(D, 4); HB = calloc(4 * D, 4); LOG = calloc(V, 4);
  // cpu list
  NTH = 0; for (char* t = strtok(argv[3], ","); t; t = strtok(NULL, ",")) cpus[NTH++] = atoi(t);
  size_t wbytes = 0; for (int l = 0; l < L; l++) wbytes += (size_t)(3 * D * D + D * D + 4 * D * D + 4 * D * D) / 4;
  pthread_t th[64];
  if (!strcmp(argv[2], "bench")) {
    mode = 0; if (argc > 4) g_steps = atoi(argv[4]); if (g_steps > STEPS) g_steps = STEPS;
    for (int i = 0; i < NTH; i++) pthread_create(&th[i], NULL, worker, (void*)(long)i);
    for (int i = 0; i < NTH; i++) pthread_join(th[i], NULL);
    double v[64]; memcpy(v, g_tok_us, sizeof(double) * g_runs);
    for (int i = 0; i < g_runs; i++) for (int j = i + 1; j < g_runs; j++) if (v[j] < v[i]) { double t = v[i]; v[i] = v[j]; v[j] = t; }
    int match = 0; for (int s = 0; s < g_steps; s++) match += out_tok[s] == ref_tok[s];
    printf("{\"cpu_bench\":1,\"threads\":%d,\"cpus\":\"%d..\",\"us_per_tok\":%.1f,\"tok_s\":%.0f,\"steps\":%d,\"weights_MB\":%.3f,\"head_int8_MB\":%.3f,\"argmax_match_greedy\":%d,\"first_divergence\":%d,\"logit_max_abs_diff_until_div\":%.4f}\n",
           NTH, cpus[0], v[g_runs / 2], 1e6 / v[g_runs / 2], g_steps, wbytes / 1e6, hbytes / 1e6, match, div_at, maxdiff);
  } else if (!strcmp(argv[2], "loop")) {
    mode = 1; t_end = now() + atof(argv[4]); double t0 = now();
    for (int i = 0; i < NTH; i++) pthread_create(&th[i], NULL, worker, (void*)(long)i);
    for (int i = 0; i < NTH; i++) pthread_join(th[i], NULL);
    printf("{\"cpu_loop\":1,\"threads\":%d,\"tok_s\":%.0f,\"seconds\":%.2f}\n", NTH, tokens_done / (now() - t0), now() - t0);
  } else {
    t_end = now() + atof(argv[4]); double t0 = now();
    for (int i = 0; i < NTH; i++) pthread_create(&th[i], NULL, streamer, (void*)(long)i);
    for (int i = 0; i < NTH; i++) pthread_join(th[i], NULL);
    double by = 0; for (int i = 0; i < NTH; i++) by += stream_bytes[i];
    printf("{\"cpu_stream\":1,\"threads\":%d,\"GBps\":%.1f}\n", NTH, by / (now() - t0) / 1e9);
  }
  return 0;
}
