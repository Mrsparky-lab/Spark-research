// Part 5c: a RAM cache tier in front of the SSD value table.
// The table file holds BF16 rows of `rowbytes`, `rpp` rows per 4 KiB page; logical row r lives at physical
// position pos[r] (page pos/rpp, slot pos%rpp), so the file can be re-packed (hot/co-accessed rows together).
// Cache granularity: unit_rows=1 -> one cache slot per row (rowbytes each);
//                    unit_rows=rpp -> one slot per physical 4 KiB page (all rows in it become hits).
// Policy 0 = LRU (misses are inserted, least recently used slot evicted);
// policy 1 = pinned (a fixed preloaded set; misses are not inserted).
// All SSD reads are O_DIRECT 4 KiB pages, so the OS page cache never serves a row.
#define _GNU_SOURCE
#include <fcntl.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    int fd, rowbytes, rpp, page_mode, policy, nthreads;
    int64_t nrows, npages, nunits, nslots, used;
    int32_t *pos;        // logical row -> physical position
    int32_t *unit2slot;  // unit -> slot (-1 = not cached)
    int64_t *slot2unit;
    int64_t *prev, *next, head, tail;
    uint8_t *data;       // nslots * unitbytes
    int unitbytes;
    int32_t *pagemark;   // per page: index into this call's read list, valid if pagestamp == stamp
    int32_t *pagestamp; int32_t stamp;
    int64_t *rdpages; uint8_t *staging; int64_t staging_cap;
    long hits, misses, pages_read;
} cache_t;

static void lru_unlink(cache_t *c, int64_t s) {
    if (c->prev[s] >= 0) c->next[c->prev[s]] = c->next[s]; else c->head = c->next[s];
    if (c->next[s] >= 0) c->prev[c->next[s]] = c->prev[s]; else c->tail = c->prev[s];
}
static void lru_push_head(cache_t *c, int64_t s) {
    c->prev[s] = -1; c->next[s] = c->head;
    if (c->head >= 0) c->prev[c->head] = s;
    c->head = s; if (c->tail < 0) c->tail = s;
}

void *cache_new(const char *path, int64_t nrows, int rowbytes, int rpp, const int32_t *pos, int page_mode,
                int policy, int64_t nslots, int nthreads) {
    cache_t *c = calloc(1, sizeof(cache_t));
    c->fd = open(path, O_RDONLY | O_DIRECT);
    if (c->fd < 0) { free(c); return NULL; }
    c->rowbytes = rowbytes; c->rpp = rpp; c->page_mode = page_mode; c->policy = policy; c->nthreads = nthreads;
    c->nrows = nrows; c->npages = (nrows + rpp - 1) / rpp;
    c->nunits = page_mode ? c->npages : nrows;
    c->unitbytes = page_mode ? 4096 : rowbytes;
    c->nslots = nslots;
    c->pos = malloc(sizeof(int32_t) * nrows); memcpy(c->pos, pos, sizeof(int32_t) * nrows);
    c->unit2slot = malloc(sizeof(int32_t) * c->nunits); memset(c->unit2slot, 0xff, sizeof(int32_t) * c->nunits);
    c->slot2unit = malloc(sizeof(int64_t) * (nslots + 1));
    c->prev = malloc(sizeof(int64_t) * (nslots + 1)); c->next = malloc(sizeof(int64_t) * (nslots + 1));
    c->head = c->tail = -1;
    c->data = nslots ? malloc((size_t)nslots * c->unitbytes) : NULL;
    c->pagemark = malloc(sizeof(int32_t) * c->npages); c->pagestamp = calloc(c->npages, sizeof(int32_t));
    c->staging_cap = 1 << 16;
    c->rdpages = malloc(sizeof(int64_t) * c->staging_cap);
    if (posix_memalign((void **)&c->staging, 4096, (size_t)c->staging_cap * 4096)) return NULL;
    return c;
}

static int read_pages(cache_t *c, int64_t n) {
    long err = 0;
#pragma omp parallel for num_threads(c->nthreads) schedule(dynamic, 4) reduction(+ : err)
    for (int64_t j = 0; j < n; j++)
        if (pread(c->fd, c->staging + (size_t)j * 4096, 4096, (off_t)c->rdpages[j] * 4096) != 4096) err++;
    c->pages_read += n;
    return (int)err;
}

static void insert_unit(cache_t *c, int64_t unit, const uint8_t *src) {
    int64_t s;
    if (c->used < c->nslots) s = c->used++;
    else { s = c->tail; lru_unlink(c, s); c->unit2slot[c->slot2unit[s]] = -1; }
    memcpy(c->data + (size_t)s * c->unitbytes, src, c->unitbytes);
    c->slot2unit[s] = unit; c->unit2slot[unit] = (int32_t)s; lru_push_head(c, s);
}

// Preload (pinned policy): units in priority order, up to nslots.
int cache_preload(void *h, const int64_t *units, int64_t n) {
    cache_t *c = h; int64_t done = 0;
    if (n > c->nslots) n = c->nslots;
    while (done < n) {
        int64_t m = n - done; if (m > c->staging_cap) m = c->staging_cap;
        // page of each unit
        for (int64_t j = 0; j < m; j++) {
            int64_t u = units[done + j];
            c->rdpages[j] = c->page_mode ? u : c->pos[u] / c->rpp;
        }
        if (read_pages(c, m)) return -1;
        for (int64_t j = 0; j < m; j++) {
            int64_t u = units[done + j];
            const uint8_t *src = c->staging + (size_t)j * 4096 + (c->page_mode ? 0 : (size_t)(c->pos[u] % c->rpp) * c->rowbytes);
            insert_unit(c, u, src);
        }
        done += m;
    }
    c->pages_read = 0;
    return 0;
}

// rows: unique logical row ids; out: n * rowbytes.
int cache_fetch(void *h, const int64_t *rows, int n, uint8_t *out) {
    cache_t *c = h;
    if (++c->stamp == 0x7fffffff) { memset(c->pagestamp, 0, sizeof(int32_t) * c->npages); c->stamp = 1; }
    int64_t nrd = 0;
    int32_t *src_slot = malloc(sizeof(int32_t) * n);   // >=0: cache slot, <0: -(read index)-1
    for (int i = 0; i < n; i++) {
        int64_t r = rows[i], p = c->pos[r], page = p / c->rpp;
        int64_t unit = c->page_mode ? page : r;
        int32_t s = c->nslots ? c->unit2slot[unit] : -1;
        if (s >= 0) {
            c->hits++; src_slot[i] = s;
            if (c->policy == 0) { lru_unlink(c, s); lru_push_head(c, s); }
        } else {
            c->misses++;
            if (c->pagestamp[page] != c->stamp) {
                if (nrd == c->staging_cap) { free(src_slot); return -2; }
                c->pagestamp[page] = c->stamp; c->pagemark[page] = (int32_t)nrd; c->rdpages[nrd++] = page;
            }
            src_slot[i] = -(c->pagemark[page]) - 1;
        }
    }
    if (nrd && read_pages(c, nrd)) { free(src_slot); return -1; }
#pragma omp parallel for num_threads(c->nthreads) schedule(static)
    for (int i = 0; i < n; i++) {
        int64_t r = rows[i], inpage = (c->pos[r] % c->rpp) * c->rowbytes;
        const uint8_t *src;
        if (src_slot[i] >= 0)
            src = c->data + (size_t)src_slot[i] * c->unitbytes + (c->page_mode ? inpage : 0);
        else
            src = c->staging + (size_t)(-src_slot[i] - 1) * 4096 + inpage;
        memcpy(out + (size_t)i * c->rowbytes, src, c->rowbytes);
    }
    if (c->policy == 0 && c->nslots) {
        if (c->page_mode) {
            for (int64_t j = 0; j < nrd; j++)
                if (c->unit2slot[c->rdpages[j]] < 0) insert_unit(c, c->rdpages[j], c->staging + (size_t)j * 4096);
        } else {
            for (int i = 0; i < n; i++)
                if (src_slot[i] < 0) {
                    int64_t r = rows[i];
                    insert_unit(c, r, c->staging + (size_t)(-src_slot[i] - 1) * 4096 + (size_t)(c->pos[r] % c->rpp) * c->rowbytes);
                }
        }
    }
    free(src_slot);
    return 0;
}

void cache_stats(void *h, long *o) { cache_t *c = h; o[0] = c->hits; o[1] = c->misses; o[2] = c->pages_read; }
void cache_reset_stats(void *h) { cache_t *c = h; c->hits = c->misses = c->pages_read = 0; }
void cache_free(void *h) {
    cache_t *c = h; close(c->fd);
    free(c->pos); free(c->unit2slot); free(c->slot2unit); free(c->prev); free(c->next); free(c->data);
    free(c->pagemark); free(c->pagestamp); free(c->rdpages); free(c->staging); free(c);
}
