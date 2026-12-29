// Part 5f: Part 5e's unified-memory path (GPU hit test, pinned staging, zero-copy gather) with an asynchronous
// SSD miss path. Ideas borrowed from strata-relic (MIT): submit ALL missing reads of a request as overlapped
// direct reads before waiting, reuse reads that are already in flight, and drive read-ahead from an earlier
// prediction.
//
// What changed from unicache.cu (5e):
//   * one CPU service thread owns one io_uring (O_DIRECT, registered file per layer). For a GPU request it
//     de-duplicates the missing pages and submits every read at once (queue depth = number of missing pages,
//     up to 4,096 in flight), instead of a 16-thread OpenMP team doing blocking pread (queue depth 16).
//   * the thread never blocks on one request: while one layer's (or one stream's) reads are in flight it keeps
//     picking up new requests and completions, so requests from several layers / CUDA streams overlap.
//   * read-ahead (prefetch) goes through the same ring, capped at a number of in-flight reads, into the same
//     64 MiB direct-mapped page store per layer as 5e. A demand page that is still being read ahead is not read
//     again: the demand request waits for that read (5e re-read it).
//   * the GPU side (k_miss, k_wait, k_gather, k_pf) is unchanged from 5e.
#include <cuda_runtime.h>
#include <fcntl.h>
#include <liburing.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CAP (1 << 16)      // max missing rows per call
#define PSLOTS (1 << 14)   // prefetch page store slots per layer (64 MiB)
#define PF_MAXPG 4096        // max pages read per prefetch request
#define RING 4096          // io_uring SQ entries (CQ = 2x)

struct Dev {
    const int32_t *row2slot; const uint8_t *hot; int32_t *stamp; int32_t *missidx; int32_t *pfstamp; int32_t *dcnt;
    int32_t *req; int64_t *rows; const uint8_t *stage; int32_t *done; int32_t *pfreq; int64_t *pfrows;
    int rowbytes;
};

static __device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

__global__ void k_miss(const int64_t *idx, int n, Dev d, int st) {
    __shared__ int cnt;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int64_t r = idx[i];
        if (d.row2slot[r] < 0 && atomicExch(&d.stamp[r], st) != st) {
            int m = atomicAdd(&cnt, 1);
            d.missidx[r] = m;
            if (m < CAP) d.rows[m] = r;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        d.dcnt[0] = cnt;
        if (cnt > 0) {
            ((volatile int32_t *)d.req)[1] = cnt;
            __threadfence_system();
            ((volatile int32_t *)d.req)[0] = st;
            __threadfence_system();
        }
    }
}

__global__ void k_wait(Dev d, int st) {
    if (d.dcnt[0] > 0) {
        uint64_t t0 = gtime();
        while (((volatile int32_t *)d.done)[0] < st) {
            __nanosleep(200);
            if (gtime() - t0 > 5000000000ull) { atomicAdd(&d.dcnt[1], 1); break; }  // 5 s timeout -> error count
        }
    }
    __threadfence_system();
}

__global__ void k_gather(const int64_t *idx, Dev d, uint8_t *out) {
    int i = blockIdx.x, t = threadIdx.x, nv = d.rowbytes / 16;
    if (t >= nv) return;
    int64_t r = idx[i];
    int s = d.row2slot[r];
    uint4 v;
    if (s >= 0) v = ((const uint4 *)(d.hot + (size_t)s * d.rowbytes))[t];
    else v = __ldcv(((const uint4 *)(d.stage + (size_t)d.missidx[r] * d.rowbytes)) + t);
    ((uint4 *)(out + (size_t)i * d.rowbytes))[t] = v;
}

__global__ void k_pf(const int64_t *idx, int n, Dev d, int st) {
    __shared__ int cnt;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int64_t r = idx[i];
        if (d.row2slot[r] < 0 && atomicExch(&d.pfstamp[r], st) != st) {
            int m = atomicAdd(&cnt, 1);
            if (m < CAP) d.pfrows[m] = r;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        ((volatile int32_t *)d.pfreq)[1] = cnt < CAP ? cnt : CAP;
        __threadfence_system();
        ((volatile int32_t *)d.pfreq)[0] = st;
        __threadfence_system();
    }
}

struct Layer {
    Dev d;
    int fd, rpp, rowbytes, idx;  // idx = position in the service's layer list (registered file index)
    int64_t nrows, npages;
    int32_t *pos;
    int32_t last_seq, last_pf;
    // demand state (one request in flight per layer instance)
    int active, cur_seq, cur_c, outstanding; double t0;
    uint8_t *pagebuf; int32_t *pagemark, *pagestamp, *pwait, pst;
    // read-ahead page store
    int64_t *ptag, *pinfl; uint8_t *pstore; int32_t *pfpagestamp, pfst; int64_t *pfrows_copy;
    long d_calls, d_rows, d_pages_ssd, d_pages_pf, d_pages_infl, pf_calls, pf_rows, pf_pages_ssd, pf_dropped, errors;
    double d_ns;
};

static inline void cpu_relax() { asm volatile("yield" ::: "memory"); }
static inline double now_ns() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }

static int G_pf_inflight_max = 512, G_sqpoll = 0;
extern "C" void uc_config(int pf_inflight_max, int sqpoll) { G_pf_inflight_max = pf_inflight_max; G_sqpoll = sqpoll; }

// ptrs: row2slot, hot, stamp, missidx, pfstamp, dcnt (device or pinned), req, rows, stage, done, pfreq, pfrows (pinned)
// io_threads is accepted for API compatibility with 5e and ignored.
extern "C" void *uc_new(const char *path, int64_t nrows, int rowbytes, const int32_t *pos, const int64_t *ptrs, int io_threads) {
    (void)io_threads;
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    L->fd = open(path, O_RDONLY | O_DIRECT);
    if (L->fd < 0) { free(L); return NULL; }
    L->d.row2slot = (const int32_t *)ptrs[0]; L->d.hot = (const uint8_t *)ptrs[1]; L->d.stamp = (int32_t *)ptrs[2];
    L->d.missidx = (int32_t *)ptrs[3]; L->d.pfstamp = (int32_t *)ptrs[4]; L->d.dcnt = (int32_t *)ptrs[5];
    L->d.req = (int32_t *)ptrs[6]; L->d.rows = (int64_t *)ptrs[7]; L->d.stage = (const uint8_t *)ptrs[8];
    L->d.done = (int32_t *)ptrs[9]; L->d.pfreq = (int32_t *)ptrs[10]; L->d.pfrows = (int64_t *)ptrs[11];
    L->d.rowbytes = rowbytes;
    L->rowbytes = rowbytes; L->rpp = 4096 / rowbytes; L->nrows = nrows; L->npages = (nrows + L->rpp - 1) / L->rpp;
    L->pos = (int32_t *)malloc(sizeof(int32_t) * nrows); memcpy(L->pos, pos, sizeof(int32_t) * nrows);
    if (posix_memalign((void **)&L->pagebuf, 4096, (size_t)CAP * 4096)) return NULL;
    if (posix_memalign((void **)&L->pstore, 4096, (size_t)PSLOTS * 4096)) return NULL;
    L->pagemark = (int32_t *)malloc(sizeof(int32_t) * L->npages);
    L->pagestamp = (int32_t *)calloc(L->npages, sizeof(int32_t)); L->pwait = (int32_t *)calloc(L->npages, sizeof(int32_t));
    L->ptag = (int64_t *)malloc(sizeof(int64_t) * PSLOTS); L->pinfl = (int64_t *)malloc(sizeof(int64_t) * PSLOTS);
    for (int i = 0; i < PSLOTS; i++) L->ptag[i] = L->pinfl[i] = -1;
    L->pfpagestamp = (int32_t *)calloc(L->npages, sizeof(int32_t));
    L->pfrows_copy = (int64_t *)malloc(sizeof(int64_t) * CAP);
    return L;
}

// ------------------------------------------------------------------ service thread (single owner of the ring)
static Layer **G_L; static int G_n; static volatile int G_stop; static pthread_t G_t; static int G_pf, G_start_rc;
static struct io_uring G_ring; static long G_inflight, G_pf_inflight, G_unsubmitted;
static volatile int G_ready;

// user_data: bit 63 = read-ahead; bits 32..47 = layer index; bits 0..31 = page slot (demand: j, read-ahead: store slot)
static inline uint64_t ud(int pf, int li, int64_t k) { return ((uint64_t)pf << 63) | ((uint64_t)li << 32) | (uint64_t)(uint32_t)k; }

static void reap(int wait);

static struct io_uring_sqe *sqe() {
    struct io_uring_sqe *s;
    while (G_inflight >= 2 * RING - 1) reap(1);  // never overflow the CQ
    while (!(s = io_uring_get_sqe(&G_ring))) { io_uring_submit(&G_ring); G_unsubmitted = 0; }
    G_inflight++; G_unsubmitted++;
    return s;
}

static void finish(Layer *L) {
    uint8_t *stage = (uint8_t *)L->d.stage;
    const int64_t *rows = L->d.rows;
    for (int m = 0; m < L->cur_c; m++) {
        int64_t p = L->pos[rows[m]];
        memcpy(stage + (size_t)m * L->rowbytes, L->pagebuf + (size_t)L->pagemark[p / L->rpp] * 4096 + (size_t)(p % L->rpp) * L->rowbytes, L->rowbytes);
    }
    asm volatile("dmb sy" ::: "memory");
    __atomic_store_n(L->d.done, L->cur_seq, __ATOMIC_RELEASE);
    asm volatile("dmb sy" ::: "memory");
    L->active = 0; L->d_calls++; L->d_rows += L->cur_c; L->d_ns += now_ns() - L->t0;
}

static void start_demand(Layer *L, int seq) {
    L->t0 = now_ns();
    int c = __atomic_load_n(&L->d.req[1], __ATOMIC_ACQUIRE);
    if (c > CAP) { L->errors++; c = CAP; }
    if (++L->pst == 0x7fffffff) { memset(L->pagestamp, 0, sizeof(int32_t) * L->npages); memset(L->pwait, 0, sizeof(int32_t) * L->npages); L->pst = 1; }
    int32_t pst = L->pst; int np = 0;
    const int64_t *rows = L->d.rows;
    L->active = 1; L->cur_seq = seq; L->cur_c = c; L->outstanding = 0;
    for (int m = 0; m < c; m++) {
        int64_t page = L->pos[rows[m]] / L->rpp;
        if (L->pagestamp[page] == pst) continue;
        L->pagestamp[page] = pst; int j = np++; L->pagemark[page] = j;
        int64_t slot = page % PSLOTS;
        if (L->ptag[slot] == page) {  // already read ahead
            memcpy(L->pagebuf + (size_t)j * 4096, L->pstore + slot * 4096, 4096); L->d_pages_pf++;
        } else if (L->pinfl[slot] == page) {  // being read ahead right now: wait for that read
            L->pwait[page] = pst; L->outstanding++; L->d_pages_infl++;
        } else {
            struct io_uring_sqe *s = sqe();
            io_uring_prep_read(s, L->idx, L->pagebuf + (size_t)j * 4096, 4096, (off_t)page * 4096);
            s->flags |= IOSQE_FIXED_FILE; io_uring_sqe_set_data64(s, ud(0, L->idx, j));
            L->outstanding++; L->d_pages_ssd++;
        }
    }
    if (G_unsubmitted) { io_uring_submit(&G_ring); G_unsubmitted = 0; }
    if (L->outstanding == 0) finish(L);
}

static void start_prefetch(Layer *L) {
    int c = __atomic_load_n(&L->d.pfreq[1], __ATOMIC_ACQUIRE);
    memcpy(L->pfrows_copy, L->d.pfrows, sizeof(int64_t) * c);
    if (++L->pfst == 0x7fffffff) { memset(L->pfpagestamp, 0, sizeof(int32_t) * L->npages); L->pfst = 1; }
    int32_t st = L->pfst; int np = 0;
    for (int m = 0; m < c && np < PF_MAXPG; m++) {
        int64_t r = L->pfrows_copy[m];
        if (r < 0 || r >= L->nrows) continue;
        int64_t page = L->pos[r] / L->rpp, slot = page % PSLOTS;
        if (L->pfpagestamp[page] == st) continue;
        L->pfpagestamp[page] = st;
        if (L->ptag[slot] == page || L->pinfl[slot] == page) continue;  // stored or on its way
        if (L->pinfl[slot] >= 0) continue;                              // slot busy with another read
        if (L->active && L->pagestamp[page] == L->pst) continue;          // the current demand request reads it
        if (G_pf_inflight >= G_pf_inflight_max) { L->pf_dropped++; continue; }
        L->ptag[slot] = -1; L->pinfl[slot] = page;
        struct io_uring_sqe *s = sqe();
        io_uring_prep_read(s, L->idx, L->pstore + slot * 4096, 4096, (off_t)page * 4096);
        s->flags |= IOSQE_FIXED_FILE; io_uring_sqe_set_data64(s, ud(1, L->idx, slot));
        G_pf_inflight++; np++;
    }
    if (G_unsubmitted) { io_uring_submit(&G_ring); G_unsubmitted = 0; }
    L->pf_calls++; L->pf_rows += c; L->pf_pages_ssd += np;
}

static void reap(int wait) {
    struct io_uring_cqe *cqes[256];
    if (wait) { struct io_uring_cqe *c; io_uring_wait_cqe(&G_ring, &c); }
    else io_uring_get_events(&G_ring);
    unsigned n;
    while ((n = io_uring_peek_batch_cqe(&G_ring, cqes, 256)) > 0) {
        for (unsigned q = 0; q < n; q++) {
            uint64_t u = io_uring_cqe_get_data64(cqes[q]); int res = cqes[q]->res;
            int pf = (int)(u >> 63), li = (int)((u >> 32) & 0xffff); int64_t k = (int64_t)(uint32_t)u;
            Layer *L = G_L[li];
            G_inflight--;
            if (res != 4096) L->errors++;
            if (!pf) {
                if (--L->outstanding == 0 && L->active) finish(L);
            } else {
                G_pf_inflight--;
                int64_t page = L->pinfl[k]; L->pinfl[k] = -1;
                if (res == 4096) L->ptag[k] = page;
                if (L->active && L->pagestamp[page] == L->pst && L->pwait[page] == L->pst) {
                    memcpy(L->pagebuf + (size_t)L->pagemark[page] * 4096, L->pstore + k * 4096, 4096);
                    L->pwait[page] = 0;
                    if (--L->outstanding == 0) finish(L);
                }
            }
        }
        io_uring_cq_advance(&G_ring, n);
    }
}

static void *loop(void *) {
    struct io_uring_params p; memset(&p, 0, sizeof p);
    if (G_sqpoll) { p.flags = IORING_SETUP_SQPOLL; p.sq_thread_idle = 2000; }
    p.flags |= IORING_SETUP_CQSIZE; p.cq_entries = 2 * RING;
    G_start_rc = io_uring_queue_init_params(RING, &G_ring, &p);
    if (G_start_rc == 0) {
        int *fds = (int *)malloc(sizeof(int) * G_n);
        for (int i = 0; i < G_n; i++) fds[i] = G_L[i]->fd;
        G_start_rc = io_uring_register_files(&G_ring, fds, G_n); free(fds);
    }
    G_ready = 1;
    if (G_start_rc) return NULL;
    while (!G_stop) {
        int any = 0;
        for (int i = 0; i < G_n; i++) {
            Layer *L = G_L[i];
            int s = ((volatile int32_t *)L->d.req)[0];
            if (s != L->last_seq && !L->active) { __atomic_thread_fence(__ATOMIC_ACQUIRE); L->last_seq = s; start_demand(L, s); any = 1; }
        }
        if (G_pf)
            for (int i = 0; i < G_n; i++) {
                Layer *L = G_L[i];
                int s = ((volatile int32_t *)L->d.pfreq)[0];
                if (s != L->last_pf) { __atomic_thread_fence(__ATOMIC_ACQUIRE); L->last_pf = s; start_prefetch(L); any = 1; }
            }
        if (G_inflight > 0) reap(0);
        else if (!any) cpu_relax();
    }
    while (G_inflight > 0) reap(1);
    io_uring_queue_exit(&G_ring);
    return NULL;
}

extern "C" int uc_start(void **layers, int n, int pf) {
    G_L = (Layer **)malloc(sizeof(Layer *) * n); memcpy(G_L, layers, sizeof(Layer *) * n); G_n = n; G_stop = 0; G_pf = pf;
    G_inflight = G_pf_inflight = G_unsubmitted = 0; G_ready = 0;
    for (int i = 0; i < n; i++) {
        G_L[i]->idx = i; G_L[i]->active = 0;
        G_L[i]->last_seq = ((volatile int32_t *)G_L[i]->d.req)[0]; G_L[i]->last_pf = ((volatile int32_t *)G_L[i]->d.pfreq)[0];
    }
    if (pthread_create(&G_t, NULL, loop, NULL)) return -1;
    while (!G_ready) usleep(100);
    if (G_start_rc) { pthread_join(G_t, NULL); return G_start_rc; }
    return 0;
}

extern "C" void uc_stop() { G_stop = 1; pthread_join(G_t, NULL); free(G_L); G_L = NULL; G_n = 0; }

extern "C" int uc_fetch(void *h, const int64_t *idx, int n, int st, uint8_t *out, void *stream) {
    Layer *L = (Layer *)h; cudaStream_t s = (cudaStream_t)stream;
    k_miss<<<1, 1024, 0, s>>>(idx, n, L->d, st);
    k_wait<<<1, 1, 0, s>>>(L->d, st);
    k_gather<<<n, 64, 0, s>>>(idx, L->d, out);
    return (int)cudaGetLastError();
}

extern "C" int uc_prefetch(void *h, const int64_t *idx, int n, int st, void *stream) {
    Layer *L = (Layer *)h;
    k_pf<<<1, 1024, 0, (cudaStream_t)stream>>>(idx, n, L->d, st);
    return (int)cudaGetLastError();
}

// out: d_calls, d_rows, d_pages_ssd, d_pages_pf (incl. waited-for in-flight read-ahead), pf_calls, pf_rows, pf_pages_ssd,
//      errors, d_us_total (request seen -> done published), d_pages_infl, pf_dropped
extern "C" void uc_stats(void *h, long *o) {
    Layer *L = (Layer *)h;
    o[0] = L->d_calls; o[1] = L->d_rows; o[2] = L->d_pages_ssd; o[3] = L->d_pages_pf + L->d_pages_infl; o[4] = L->pf_calls;
    o[5] = L->pf_rows; o[6] = L->pf_pages_ssd; o[7] = L->errors; o[8] = (long)(L->d_ns / 1000); o[9] = L->d_pages_infl; o[10] = L->pf_dropped;
}
// call only while the service is stopped or idle
extern "C" void uc_reset_stats(void *h) {
    Layer *L = (Layer *)h;
    L->d_calls = L->d_rows = L->d_pages_ssd = L->d_pages_pf = L->d_pages_infl = L->pf_calls = L->pf_rows = L->pf_pages_ssd = L->pf_dropped = L->errors = 0;
    L->d_ns = 0;
    for (int i = 0; i < PSLOTS; i++) { L->ptag[i] = -1; if (L->pinfl[i] >= 0 && !G_L) L->pinfl[i] = -1; }
}
extern "C" void uc_free(void *h) {
    Layer *L = (Layer *)h; close(L->fd);
    free(L->pos); free(L->pagebuf); free(L->pstore); free(L->pagemark); free(L->pagestamp); free(L->pwait);
    free(L->ptag); free(L->pinfl); free(L->pfpagestamp); free(L->pfrows_copy); free(L);
}
