// Part 5e: hot-row cache in GPU-accessible memory, cold rows from the SSD into a unified staging buffer.
//
// GB10 has one LPDDR5X pool shared by CPU and GPU, and pinned host memory is directly readable by GPU kernels
// (unified virtual addressing, hardware-coherent C2C link). So instead of the 5d path
//   GPU index -> ids copied to the host -> CPU cache lookup + copy -> rows copied back to the GPU
// this path keeps everything on the GPU unless a row actually misses:
//   k_miss   (GPU) checks every selected row against a GPU-side row->slot map; rows not in the hot set are
//            de-duplicated (per-row stamp) and written to a request list in pinned host memory, then a
//            sequence number is published with a system-scope fence. No host sync, no copy if nothing misses.
//   CPU      a service thread polls the sequence numbers, reads the missing 4 KiB pages with O_DIRECT pread
//            (OpenMP team, page cache not used), and copies the rows into a pinned staging buffer that the GPU
//            reads in place (zero copy). It then publishes "done".
//   k_wait   (GPU, 1 thread) spins on "done" only if k_miss found misses.
//   k_gather (GPU) builds the selected rows from the hot table (GPU memory or pinned host memory) or the
//            staging buffer. The caller then runs the same embedding_bag as the GPU-resident reference.
//   k_pf     (GPU) prefetch request: rows predicted for a later memory layer (from an earlier hidden state)
//            that are not hot go to a second list; a second CPU thread reads their pages into a small
//            direct-mapped page store, which the demand thread checks before going to the SSD.
#include <cuda_runtime.h>
#include <fcntl.h>
#include <omp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CAP (1 << 16)      // max missing rows per call
#define PSLOTS (1 << 14)   // prefetch page store slots per layer (64 MiB)
#define PF_MAX 4096        // max pages read per prefetch request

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
    int fd, rpp, rowbytes, io_threads;
    int64_t nrows, npages;
    int32_t *pos;
    int32_t last_seq, last_pf;
    uint8_t *pagebuf; int64_t *rdpages; int32_t *pagemark, *pagestamp, pst;
    int64_t *ptag; uint8_t *pstore; int64_t *pflist; int32_t *pfpagestamp, pfst; int32_t *slotstamp; int64_t *pfrows_copy; int64_t *rdj;
    long d_calls, d_rows, d_pages_ssd, d_pages_pf, pf_calls, pf_rows, pf_pages_ssd, errors;
    double d_ns;
};

static inline void cpu_relax() { asm volatile("yield" ::: "memory"); }
static inline double now_ns() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }

// ptrs: row2slot, hot, stamp, missidx, pfstamp, dcnt (device or pinned), req, rows, stage, done, pfreq, pfrows (pinned)
extern "C" void *uc_new(const char *path, int64_t nrows, int rowbytes, const int32_t *pos, const int64_t *ptrs, int io_threads) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    L->fd = open(path, O_RDONLY | O_DIRECT);
    if (L->fd < 0) { free(L); return NULL; }
    L->d.row2slot = (const int32_t *)ptrs[0]; L->d.hot = (const uint8_t *)ptrs[1]; L->d.stamp = (int32_t *)ptrs[2];
    L->d.missidx = (int32_t *)ptrs[3]; L->d.pfstamp = (int32_t *)ptrs[4]; L->d.dcnt = (int32_t *)ptrs[5];
    L->d.req = (int32_t *)ptrs[6]; L->d.rows = (int64_t *)ptrs[7]; L->d.stage = (const uint8_t *)ptrs[8];
    L->d.done = (int32_t *)ptrs[9]; L->d.pfreq = (int32_t *)ptrs[10]; L->d.pfrows = (int64_t *)ptrs[11];
    L->d.rowbytes = rowbytes;
    L->rowbytes = rowbytes; L->rpp = 4096 / rowbytes; L->nrows = nrows; L->npages = (nrows + L->rpp - 1) / L->rpp;
    L->io_threads = io_threads;
    L->pos = (int32_t *)malloc(sizeof(int32_t) * nrows); memcpy(L->pos, pos, sizeof(int32_t) * nrows);
    if (posix_memalign((void **)&L->pagebuf, 4096, (size_t)CAP * 4096)) return NULL;
    if (posix_memalign((void **)&L->pstore, 4096, (size_t)PSLOTS * 4096)) return NULL;
    L->rdpages = (int64_t *)malloc(sizeof(int64_t) * CAP);
    L->pagemark = (int32_t *)malloc(sizeof(int32_t) * L->npages); L->pagestamp = (int32_t *)calloc(L->npages, sizeof(int32_t));
    L->ptag = (int64_t *)malloc(sizeof(int64_t) * PSLOTS); for (int i = 0; i < PSLOTS; i++) L->ptag[i] = -1;
    L->pflist = (int64_t *)malloc(sizeof(int64_t) * PF_MAX);
    L->pfpagestamp = (int32_t *)calloc(L->npages, sizeof(int32_t)); L->slotstamp = (int32_t *)calloc(PSLOTS, sizeof(int32_t));
    L->pfrows_copy = (int64_t *)malloc(sizeof(int64_t) * CAP);
    L->rdj = (int64_t *)malloc(sizeof(int64_t) * CAP);
    return L;
}

static void serve(Layer *L, int seq) {
    double t0 = now_ns();
    int c = __atomic_load_n(&L->d.req[1], __ATOMIC_ACQUIRE);
    if (c > CAP) { L->errors++; c = CAP; }
    if (++L->pst == 0x7fffffff) { memset(L->pagestamp, 0, sizeof(int32_t) * L->npages); L->pst = 1; }
    int32_t pst = L->pst; int np = 0;
    const int64_t *rows = L->d.rows;
    for (int m = 0; m < c; m++) {
        int64_t page = L->pos[rows[m]] / L->rpp;
        if (L->pagestamp[page] != pst) { L->pagestamp[page] = pst; L->pagemark[page] = np; L->rdpages[np++] = page; }
    }
    // pages already in the prefetch store: copy, then re-check the tag (the prefetch thread may overwrite a slot)
    int nrd = 0; int64_t *rdj = L->rdj;  // (not thread-local: the OpenMP team reads it)
    for (int j = 0; j < np; j++) {
        int64_t page = L->rdpages[j], slot = page % PSLOTS;
        if (__atomic_load_n(&L->ptag[slot], __ATOMIC_ACQUIRE) == page) {
            memcpy(L->pagebuf + (size_t)j * 4096, L->pstore + slot * 4096, 4096);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__atomic_load_n(&L->ptag[slot], __ATOMIC_ACQUIRE) == page) { L->d_pages_pf++; continue; }
        }
        rdj[nrd++] = j;
    }
    if (nrd) {
        int t = nrd < L->io_threads ? nrd : L->io_threads;
        long err = 0;
#pragma omp parallel for num_threads(t) schedule(dynamic, 1) reduction(+ : err) if (t > 1)
        for (int q = 0; q < nrd; q++) {
            int64_t j = rdj[q];
            if (pread(L->fd, L->pagebuf + (size_t)j * 4096, 4096, (off_t)L->rdpages[j] * 4096) != 4096) err++;
        }
        L->errors += err; L->d_pages_ssd += nrd;
    }
    uint8_t *stage = (uint8_t *)L->d.stage;
    for (int m = 0; m < c; m++) {
        int64_t p = L->pos[rows[m]];
        memcpy(stage + (size_t)m * L->rowbytes, L->pagebuf + (size_t)L->pagemark[p / L->rpp] * 4096 + (size_t)(p % L->rpp) * L->rowbytes, L->rowbytes);
    }
    asm volatile("dmb sy" ::: "memory");
    __atomic_store_n(L->d.done, seq, __ATOMIC_RELEASE);
    asm volatile("dmb sy" ::: "memory");
    L->d_calls++; L->d_rows += c; L->d_ns += now_ns() - t0;
}

static void prefetch(Layer *L, int seq) {
    int c = __atomic_load_n(&L->d.pfreq[1], __ATOMIC_ACQUIRE);
    memcpy(L->pfrows_copy, L->d.pfrows, sizeof(int64_t) * c);
    if (++L->pfst == 0x7fffffff) { memset(L->pfpagestamp, 0, sizeof(int32_t) * L->npages); memset(L->slotstamp, 0, sizeof(int32_t) * PSLOTS); L->pfst = 1; }
    int32_t st = L->pfst; int np = 0;
    for (int m = 0; m < c && np < PF_MAX; m++) {
        int64_t r = L->pfrows_copy[m];
        if (r < 0 || r >= L->nrows) continue;
        int64_t page = L->pos[r] / L->rpp, slot = page % PSLOTS;
        if (L->pfpagestamp[page] == st || L->slotstamp[slot] == st) continue;
        L->pfpagestamp[page] = st; L->slotstamp[slot] = st;
        if (__atomic_load_n(&L->ptag[slot], __ATOMIC_ACQUIRE) == page) continue;  // already stored
        L->pflist[np++] = page;
    }
    if (np) {
        int t = np < L->io_threads ? np : L->io_threads;
#pragma omp parallel for num_threads(t) schedule(dynamic, 1) if (t > 1)
        for (int q = 0; q < np; q++) {
            int64_t page = L->pflist[q], slot = page % PSLOTS;
            __atomic_store_n(&L->ptag[slot], (int64_t)-1, __ATOMIC_RELEASE);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (pread(L->fd, L->pstore + slot * 4096, 4096, (off_t)page * 4096) == 4096)
                __atomic_store_n(&L->ptag[slot], page, __ATOMIC_RELEASE);
        }
    }
    L->pf_calls++; L->pf_rows += c; L->pf_pages_ssd += np;
}

static Layer **G_L; static int G_n; static volatile int G_stop; static pthread_t G_td, G_tp; static int G_pf;

static void *demand_loop(void *) {
    while (!G_stop) {
        int any = 0;
        for (int i = 0; i < G_n; i++) {
            Layer *L = G_L[i];
            int s = ((volatile int32_t *)L->d.req)[0];
            if (s != L->last_seq) { __atomic_thread_fence(__ATOMIC_ACQUIRE); L->last_seq = s; serve(L, s); any = 1; }
        }
        if (!any) cpu_relax();
    }
    return NULL;
}

static void *pf_loop(void *) {
    while (!G_stop) {
        int any = 0;
        for (int i = 0; i < G_n; i++) {
            Layer *L = G_L[i];
            int s = ((volatile int32_t *)L->d.pfreq)[0];
            if (s != L->last_pf) { __atomic_thread_fence(__ATOMIC_ACQUIRE); L->last_pf = s; prefetch(L, s); any = 1; }
        }
        if (!any) cpu_relax();
    }
    return NULL;
}

extern "C" int uc_start(void **layers, int n, int pf) {
    G_L = (Layer **)malloc(sizeof(Layer *) * n); memcpy(G_L, layers, sizeof(Layer *) * n); G_n = n; G_stop = 0; G_pf = pf;
    for (int i = 0; i < n; i++) { G_L[i]->last_seq = ((volatile int32_t *)G_L[i]->d.req)[0]; G_L[i]->last_pf = ((volatile int32_t *)G_L[i]->d.pfreq)[0]; }
    if (pthread_create(&G_td, NULL, demand_loop, NULL)) return -1;
    if (pf && pthread_create(&G_tp, NULL, pf_loop, NULL)) return -1;
    return 0;
}

extern "C" void uc_stop() {
    G_stop = 1; pthread_join(G_td, NULL); if (G_pf) pthread_join(G_tp, NULL); free(G_L); G_L = NULL; G_n = 0;
}

// full demand path: miss detection, wait for the CPU only if needed, gather into out (n rows)
extern "C" int uc_fetch(void *h, const int64_t *idx, int n, int st, uint8_t *out, void *stream) {
    Layer *L = (Layer *)h; cudaStream_t s = (cudaStream_t)stream;
    k_miss<<<1, 1024, 0, s>>>(idx, n, L->d, st);
    k_wait<<<1, 1, 0, s>>>(L->d, st);
    k_gather<<<n, 64, 0, s>>>(idx, L->d, out);
    return (int)cudaGetLastError();
}

// device-side wait timeouts are counted in dcnt[1]; the caller reads it after a sync
extern "C" int uc_prefetch(void *h, const int64_t *idx, int n, int st, void *stream) {
    Layer *L = (Layer *)h;
    k_pf<<<1, 1024, 0, (cudaStream_t)stream>>>(idx, n, L->d, st);
    return (int)cudaGetLastError();
}

// out: d_calls, d_rows, d_pages_ssd, d_pages_pf, pf_calls, pf_rows, pf_pages_ssd, errors, d_us_total
extern "C" void uc_stats(void *h, long *o) {
    Layer *L = (Layer *)h;
    o[0] = L->d_calls; o[1] = L->d_rows; o[2] = L->d_pages_ssd; o[3] = L->d_pages_pf; o[4] = L->pf_calls;
    o[5] = L->pf_rows; o[6] = L->pf_pages_ssd; o[7] = L->errors; o[8] = (long)(L->d_ns / 1000);
}
extern "C" void uc_reset_stats(void *h) {
    Layer *L = (Layer *)h;
    L->d_calls = L->d_rows = L->d_pages_ssd = L->d_pages_pf = L->pf_calls = L->pf_rows = L->pf_pages_ssd = L->errors = 0; L->d_ns = 0;
    for (int i = 0; i < PSLOTS; i++) L->ptag[i] = -1;  // empty the prefetch store between runs
}
extern "C" void uc_free(void *h) {
    Layer *L = (Layer *)h; close(L->fd);
    free(L->pos); free(L->pagebuf); free(L->pstore); free(L->rdpages); free(L->pagemark); free(L->pagestamp);
    free(L->ptag); free(L->pflist); free(L->pfpagestamp); free(L->slotstamp); free(L->pfrows_copy); free(L->rdj); free(L);
}
