// Part 5f: latency of reading N random 4 KiB pages with O_DIRECT: OpenMP pread team (5e) vs one io_uring batch.
// usage: iobench <file> <n_pages_per_batch> <batches> <mode: omp|uring|uring_sqpoll> <threads|qd>
#define _GNU_SOURCE
#include <fcntl.h>
#include <liburing.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv) {
    const char *path = argv[1]; int n = atoi(argv[2]), nb = atoi(argv[3]); const char *mode = argv[4]; int t = atoi(argv[5]);
    int fd = open(path, O_RDONLY | O_DIRECT); if (fd < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd, &st); int64_t np = st.st_size / 4096;
    uint8_t *buf; if (posix_memalign((void **)&buf, 4096, (size_t)n * 4096)) return 1;
    int64_t *pg = malloc(sizeof(int64_t) * n); double *lat = malloc(sizeof(double) * nb);
    srand(1234);
    struct io_uring ring; int use_ring = strncmp(mode, "uring", 5) == 0;
    if (use_ring) {
        struct io_uring_params p; memset(&p, 0, sizeof p);
        if (!strcmp(mode, "uring_sqpoll")) { p.flags = IORING_SETUP_SQPOLL; p.sq_thread_idle = 2000; }
        int qd = 1; while (qd < n) qd <<= 1; if (qd < 8) qd = 8;
        int r = io_uring_queue_init_params(qd, &ring, &p); if (r < 0) { fprintf(stderr, "ring %d\n", r); return 1; }
        io_uring_register_files(&ring, &fd, 1);
    }
    long err = 0;
    for (int b = 0; b < nb; b++) {
        for (int i = 0; i < n; i++) pg[i] = ((int64_t)rand() * RAND_MAX + rand()) % np;
        double t0 = now();
        if (!use_ring) {
#pragma omp parallel for num_threads(t) schedule(dynamic, 1) reduction(+ : err)
            for (int i = 0; i < n; i++) if (pread(fd, buf + (size_t)i * 4096, 4096, pg[i] * 4096) != 4096) err++;
        } else {
            for (int i = 0; i < n; i++) {
                struct io_uring_sqe *s = io_uring_get_sqe(&ring);
                io_uring_prep_read(s, 0, buf + (size_t)i * 4096, 4096, pg[i] * 4096); s->flags |= IOSQE_FIXED_FILE;
            }
            io_uring_submit(&ring);
            for (int got = 0; got < n;) {
                struct io_uring_cqe *c; io_uring_wait_cqe(&ring, &c);
                unsigned head, k = 0;
                io_uring_for_each_cqe(&ring, head, c) { if (c->res != 4096) err++; k++; }
                io_uring_cq_advance(&ring, k); got += k;
            }
        }
        lat[b] = now() - t0;
    }
    double tot = 0; for (int b = 0; b < nb; b++) tot += lat[b];
    qsort(lat, nb, sizeof(double), cmp);
    printf("%s n=%d t=%d: mean %.1f us p50 %.1f p90 %.1f  (%.0f kIOPS) err %ld\n", mode, n, t, 1e6 * tot / nb, 1e6 * lat[nb / 2], 1e6 * lat[nb * 9 / 10], n * nb / tot / 1e3, err);
    return 0;
}
