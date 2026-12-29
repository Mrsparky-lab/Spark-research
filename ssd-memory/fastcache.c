// Part 5d: a faster pinned RAM cache in front of the SSD value table.
// Same table files, row -> position maps and O_DIRECT 4 KiB page reads as Part 5c's cache.c, but the hot path
// is cut down to what a pinned cache needs:
//   * one call per layer does the de-duplication too (per-row stamp array, O(n), first-appearance order) and
//     writes the inverse index, so Python no longer calls np.unique (a sort);
//   * hit lookup is one flat int32 array (row or page -> slot); no LRU lists, no per-call malloc;
//   * hit rows are copied single-threaded when there are few of them (batch 1: 256 rows, 229 kB), and with a
//     small OpenMP team only for large calls; the OpenMP pread team only starts when there are misses.
// Pinned only: the preloaded set never changes (Part 5c showed pinned >= LRU at every size).
#define _GNU_SOURCE
#include <fcntl.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    int fd, rowbytes, rpp, page_mode, io_threads, copy_threads;
    int64_t nrows, npages, nslots;
    int32_t *pos, *unit2slot;
    uint8_t *data;
    int32_t *rowstamp, *rowuid, stamp;      // per logical row: last call seen, unique id in that call
    int32_t *pagestamp, *pagemark;
    int64_t *rdpages, cap; uint8_t *staging;
    int32_t *src;                            // per unique row: >=0 slot, <0 -(read index)-1
    int64_t *urow;                           // per unique row: logical row id
    long hits, misses, pages_read;
} fc_t;

void *fc_new(const char *path, int64_t nrows, int rowbytes, int rpp, const int32_t *pos, int page_mode,
             int64_t nslots, int io_threads, int copy_threads) {
    fc_t *c = calloc(1, sizeof(fc_t));
    c->fd = open(path, O_RDONLY | O_DIRECT);
    if (c->fd < 0) { free(c); return NULL; }
    c->rowbytes = rowbytes; c->rpp = rpp; c->page_mode = page_mode; c->nrows = nrows;
    c->npages = (nrows + rpp - 1) / rpp; c->nslots = nslots;
    c->io_threads = io_threads; c->copy_threads = copy_threads;
    c->pos = malloc(sizeof(int32_t) * nrows); memcpy(c->pos, pos, sizeof(int32_t) * nrows);
    int64_t nunits = page_mode ? c->npages : nrows;
    c->unit2slot = malloc(sizeof(int32_t) * nunits); memset(c->unit2slot, 0xff, sizeof(int32_t) * nunits);
    c->data = nslots ? malloc((size_t)nslots * (page_mode ? 4096 : rowbytes)) : NULL;
    c->rowstamp = calloc(nrows, sizeof(int32_t)); c->rowuid = malloc(sizeof(int32_t) * nrows);
    c->pagestamp = calloc(c->npages, sizeof(int32_t)); c->pagemark = malloc(sizeof(int32_t) * c->npages);
    c->cap = 1 << 16;
    c->rdpages = malloc(sizeof(int64_t) * c->cap); c->src = malloc(sizeof(int32_t) * c->cap);
    c->urow = malloc(sizeof(int64_t) * c->cap);
    if (posix_memalign((void **)&c->staging, 4096, (size_t)c->cap * 4096)) return NULL;
    return c;
}

static int read_pages(fc_t *c, int64_t n) {
    long err = 0;
    if (n == 1) {
        err = pread(c->fd, c->staging, 4096, (off_t)c->rdpages[0] * 4096) != 4096;
    } else {
        int t = n < c->io_threads ? (int)n : c->io_threads;
#pragma omp parallel for num_threads(t) schedule(dynamic, 1) reduction(+ : err)
        for (int64_t j = 0; j < n; j++)
            if (pread(c->fd, c->staging + (size_t)j * 4096, 4096, (off_t)c->rdpages[j] * 4096) != 4096) err++;
    }
    c->pages_read += n;
    return (int)err;
}

// Pinned preload of units (rows or physical pages) in priority order.
int fc_preload(void *h, const int64_t *units, int64_t n) {
    fc_t *c = h; int64_t done = 0, used = 0;
    if (n > c->nslots) n = c->nslots;
    int ub = c->page_mode ? 4096 : c->rowbytes;
    while (done < n) {
        int64_t m = n - done; if (m > c->cap) m = c->cap;
        for (int64_t j = 0; j < m; j++) { int64_t u = units[done + j]; c->rdpages[j] = c->page_mode ? u : c->pos[u] / c->rpp; }
        if (read_pages(c, m)) return -1;
        for (int64_t j = 0; j < m; j++) {
            int64_t u = units[done + j];
            const uint8_t *s = c->staging + (size_t)j * 4096 + (c->page_mode ? 0 : (size_t)(c->pos[u] % c->rpp) * c->rowbytes);
            memcpy(c->data + (size_t)used * ub, s, ub); c->unit2slot[u] = (int32_t)used++;
        }
        done += m;
    }
    c->pages_read = 0;
    return 0;
}

// idx: n row ids (with repeats). out: unique rows (U * rowbytes), first-appearance order. inv: n int32.
// Returns U (>= 0) or < 0 on error.
int fc_fetch(void *h, const int64_t *idx, int n, uint8_t *out, int32_t *inv) {
    fc_t *c = h;
    if (++c->stamp == 0x7fffffff) {
        memset(c->rowstamp, 0, sizeof(int32_t) * c->nrows); memset(c->pagestamp, 0, sizeof(int32_t) * c->npages); c->stamp = 1;
    }
    int32_t st = c->stamp; int U = 0; int64_t nrd = 0;
    // pass 1: dedup + classify
    for (int i = 0; i < n; i++) {
        int64_t r = idx[i];
        if (c->rowstamp[r] == st) { inv[i] = c->rowuid[r]; continue; }
        if (U == c->cap) return -2;
        c->rowstamp[r] = st; c->rowuid[r] = U; inv[i] = U;
        int64_t p = c->pos[r], page = p / c->rpp;
        int32_t s = c->nslots ? c->unit2slot[c->page_mode ? page : r] : -1;
        if (s >= 0) { c->hits++; c->src[U] = s; }
        else {
            c->misses++;
            if (c->pagestamp[page] != st) { c->pagestamp[page] = st; c->pagemark[page] = (int32_t)nrd; c->rdpages[nrd++] = page; }
            c->src[U] = -c->pagemark[page] - 1;
        }
        c->urow[U] = r;
        U++;
    }
    if (nrd && read_pages(c, nrd)) return -1;
    // pass 2: copy rows
    int ub = c->page_mode ? 4096 : c->rowbytes;
    int t = U >= 1024 ? c->copy_threads : 1;
#pragma omp parallel for num_threads(t) schedule(static) if (t > 1)
    for (int u = 0; u < U; u++) {
        int64_t r = c->urow[u];
        size_t inpage = (size_t)(c->pos[r] % c->rpp) * c->rowbytes;
        const uint8_t *s;
        int32_t v = c->src[u];
        if (v >= 0) s = c->data + (size_t)v * ub + (c->page_mode ? inpage : 0);
        else s = c->staging + (size_t)(-v - 1) * 4096 + inpage;
        memcpy(out + (size_t)u * c->rowbytes, s, c->rowbytes);
    }
    return U;
}

void fc_stats(void *h, long *o) { fc_t *c = h; o[0] = c->hits; o[1] = c->misses; o[2] = c->pages_read; }
void fc_reset_stats(void *h) { fc_t *c = h; c->hits = c->misses = c->pages_read = 0; }
void fc_free(void *h) {
    fc_t *c = h; close(c->fd);
    free(c->pos); free(c->unit2slot); free(c->data); free(c->rowstamp); free(c->rowuid);
    free(c->pagestamp); free(c->pagemark); free(c->rdpages); free(c->src); free(c->urow); free(c->staging); free(c);
}
