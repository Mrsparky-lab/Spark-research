// Row/chunk fetcher for the Part 5a SSD-table benchmark.
// Table layout: rows of `rowbytes` packed `rpp` per 4 KiB page (page-aligned, no row straddles a page).
// fetch_rows: for each row id, read it into out[i*rowbytes]. direct=1 -> fd opened with O_DIRECT, so
// read the whole aligned 4 KiB page into an aligned bounce buffer and copy the row out.
// fetch_chunks: read whole contiguous chunks (an "expert") with O_DIRECT in 1 MiB aligned reads.
#define _GNU_SOURCE
#include <fcntl.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int open_table(const char *path, int direct) {
    int fd = open(path, O_RDONLY | (direct ? O_DIRECT : 0));
    if (fd >= 0 && !direct) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);  // no readahead
    return fd;
}

int close_table(int fd) { return close(fd); }

long fetch_rows(int fd, const int64_t *idx, int n, int rowbytes, int rpp, int direct, uint8_t *out, int nthreads) {
    long err = 0;
#pragma omp parallel num_threads(nthreads) reduction(+ : err)
    {
        void *buf = NULL;
        if (direct && posix_memalign(&buf, 4096, 4096)) buf = NULL;
#pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < n; i++) {
            int64_t r = idx[i];
            off_t page = (off_t)(r / rpp) * 4096;
            off_t inpage = (off_t)(r % rpp) * rowbytes;
            if (direct) {
                if (pread(fd, buf, 4096, page) != 4096) err++;
                memcpy(out + (size_t)i * rowbytes, (uint8_t *)buf + inpage, rowbytes);
            } else {
                if (pread(fd, out + (size_t)i * rowbytes, rowbytes, page + inpage) != rowbytes) err++;
            }
        }
        free(buf);
    }
    return err;
}

long fetch_chunks(int fd, const int64_t *chunk, int n, long chunkbytes, uint8_t *out, int nthreads) {
    // chunkbytes must be a multiple of 1 MiB; out must be 4096-aligned
    long err = 0;
    long per = chunkbytes / (1 << 20);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) reduction(+ : err)
    for (long j = 0; j < (long)n * per; j++) {
        long c = j / per, part = j % per;
        off_t off = (off_t)chunk[c] * chunkbytes + part * (1 << 20);
        if (pread(fd, out + c * chunkbytes + part * (1 << 20), 1 << 20, off) != (1 << 20)) err++;
    }
    return err;
}

// Page-cache residency (bytes) of a file, via mmap + mincore (fincore is not installed).
#include <sys/mman.h>
#include <sys/stat.h>
long resident_bytes(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st; fstat(fd, &st);
    void *m = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -1;
    long pages = (st.st_size + 4095) / 4096;
    unsigned char *v = malloc(pages);
    mincore(m, st.st_size, v);
    long r = 0;
    for (long i = 0; i < pages; i++) r += v[i] & 1;
    free(v); munmap(m, st.st_size);
    return r * 4096;
}
