#ifndef SPARSE_TENSOR_H
#define SPARSE_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { ST_MAX_RANK = 8, ST_MAX_ENTRIES = 262144, ST_MAX_DENSE = 1048576 };
typedef enum { ST_OK, ST_INVALID, ST_LIMIT, ST_RANGE, ST_NOMEM } st_status;
typedef struct st_tensor st_tensor;
typedef struct {
    uint32_t point[ST_MAX_RANK]; /* Unused coordinates must be zero. */
    double value;
} st_entry;

/* Inputs are borrowed. Outputs require fresh slots, unchanged on failure. */
st_status st_create(const uint32_t *shape, size_t rank, const st_entry *entries,
                    size_t count, st_tensor **out);
void st_free(st_tensor *a);

/* Borrowed read-only views, valid until st_free. */
size_t st_rank(const st_tensor *a);
const uint32_t *st_shape(const st_tensor *a);
size_t st_nnz(const st_tensor *a);
const st_entry *st_entries(const st_tensor *a);
st_status st_at(const st_tensor *a, const uint32_t *point, size_t rank, double *value);

/* Release each successful output with free(). */
st_status st_dense(const st_tensor *a, double **out, size_t *size);
st_status st_matvec(const st_tensor *a, const double *x, size_t n,
                    double **out, size_t *size);

#ifdef __cplusplus
}
#endif
#endif
