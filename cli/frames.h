/* Private POSIX stdin/stdout helpers for the two native examples. */
#ifndef SPARSE_FRAMES_H
#define SPARSE_FRAMES_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint32_t crc;
    int failed;
} wire;

typedef struct {
    uint32_t shape[8];
    size_t rank, count;
} header;

static uint32_t update_crc(uint32_t crc, unsigned byte) {
    crc ^= byte;
    for (int i = 0; i < 8; ++i)
        crc = (crc >> 1) ^ ((crc & 1U) ? UINT32_C(0xedb88320) : 0U);
    return crc;
}

static uint64_t read_le(wire *w, unsigned bytes) {
    uint64_t value = 0;
    for (unsigned i = 0; i < bytes; ++i) {
        int b = getchar();
        if (b == EOF) {
            w->failed = 1;
            return 0;
        }
        w->crc = update_crc(w->crc, (unsigned)b);
        value |= (uint64_t)b << (8 * i);
    }
    return value;
}

static double read_double(wire *w) {
    uint64_t bits = read_le(w, 8);
    double value;
    memcpy(&value, &bits, 8);
    return value;
}

static int read_end(wire *w) {
    uint32_t crc = ~w->crc;
    int ok = read_le(w, 4) == crc && !w->failed;
    w->crc = UINT32_MAX;
    return ok;
}

static int read_header(wire *w, header *h) {
    if (read_le(w, 4) != UINT32_C(0x31545053)) return 0; /* SPT1 */
    h->rank = (size_t)read_le(w, 1);
    if (h->rank > 8) return 0;
    for (size_t d = 0; d < h->rank; ++d) {
        h->shape[d] = (uint32_t)read_le(w, 4);
        if (!h->shape[d] || h->shape[d] > INT32_MAX) return 0;
    }
    h->count = (size_t)read_le(w, 4);
    return !w->failed && h->count <= 262144;
}

static int read_entry(wire *w, size_t rank, uint32_t *point, double *value) {
    for (size_t d = 0; d < rank; ++d) point[d] = (uint32_t)read_le(w, 4);
    *value = read_double(w);
    return !w->failed;
}

static int read_vector(wire *w, size_t n, double *values) {
    if (read_le(w, 4) != UINT32_C(0x31524144) || read_le(w, 1) != 1 ||
        read_le(w, 4) != n) return 0; /* DAR1 */
    for (size_t i = 0; i < n; ++i) {
        values[i] = read_double(w);
        if (w->failed) return 0;
    }
    return read_end(w);
}

static void write_le(wire *w, uint64_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) {
        unsigned byte = (unsigned)(value & 255U);
        if (putchar((int)byte) == EOF) w->failed = 1;
        w->crc = update_crc(w->crc, byte);
        value >>= 8;
    }
}

static void write_double(wire *w, double value) {
    uint64_t bits;
    memcpy(&bits, &value, 8);
    write_le(w, bits, 8);
}

static void write_header(wire *w, int sparse, const uint32_t *shape, size_t rank) {
    write_le(w, sparse ? UINT32_C(0x31545053) : UINT32_C(0x31524144), 4);
    write_le(w, rank, 1);
    for (size_t d = 0; d < rank; ++d) write_le(w, shape[d], 4);
}

static void write_entry(wire *w, size_t rank, const uint32_t *point, double value) {
    for (size_t d = 0; d < rank; ++d) write_le(w, point[d], 4);
    write_double(w, value);
}

static void write_dense(wire *w, const uint32_t *shape, size_t rank,
                        const double *data, size_t count) {
    write_header(w, 0, shape, rank);
    for (size_t i = 0; i < count; ++i) write_double(w, data[i]);
}

static int write_end(wire *w) {
    write_le(w, ~w->crc, 4);
    return !w->failed && fflush(stdout) == 0;
}

typedef enum { INVALID, CANONICAL, DENSE, MATVEC } operation;

static operation parse_op(int argc, char **argv) {
    if (argc != 2) return INVALID;
    if (!strcmp(argv[1], "canonical")) return CANONICAL;
    if (!strcmp(argv[1], "dense")) return DENSE;
    if (!strcmp(argv[1], "matvec")) return MATVEC;
    return INVALID;
}

#endif
