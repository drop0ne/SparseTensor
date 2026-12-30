#include "../c/sparse.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>

int main(void) {
    uint32_t shape[] = {2, 3};
    st_entry entries[] = {
        {{1, 0}, 1e16}, {{0, 1}, 9}, {{1, 0}, -1e16}, {{1, 0}, 3},
        {{0, 1}, -9}, {{0, 2}, -0.0}, {{0, 0}, 4}
    };
    st_tensor *a = NULL;
    assert(st_create(shape, 2, entries, 7, &a) == ST_OK);
    entries[0].value = 17;
    shape[0] = 1;
    assert(st_rank(a) == 2 && st_shape(a)[0] == 2 && st_nnz(a) == 2);
    assert(st_entries(a)[0].value == 4 && st_entries(a)[1].value == 3);
    double v = 0;
    assert(st_at(a, entries[0].point, 2, &v) == ST_OK && v == 3);
    assert(st_at(a, entries[1].point, 2, &v) == ST_OK && v == 0);
    assert(st_at(a, shape, 2, &v) == ST_INVALID);
    assert(st_at(a, NULL, 2, &v) == ST_INVALID);
    assert(st_at(a, shape, 1, &v) == ST_INVALID);
    double *data = NULL;
    size_t size = 0;
    double x[] = {7, 0, NAN};
    assert(st_matvec(a, x, 3, &data, &size) == ST_RANGE);
    assert(st_matvec(a, x, 2, &data, &size) == ST_INVALID);
    x[0] = 1e100;
    x[2] = 1;
    assert(st_matvec(a, x, 3, &data, &size) == ST_RANGE && !data && !size);
    x[0] = 7;
    assert(st_matvec(a, x, 3, &data, &size) == ST_OK);
    assert(size == 2 && data[0] == 28 && data[1] == 21);
    free(data);
    data = NULL;
    assert(st_dense(a, &data, &size) == ST_OK);
    assert(size == 6 && data[0] == 4 && data[3] == 3 && !data[5]);
    free(data);
    st_free(a);

    a = NULL;
    assert(st_create(NULL, 1, NULL, 0, &a) == ST_INVALID);
    assert(st_create(shape, 9, NULL, 0, &a) == ST_LIMIT);
    assert(st_create(shape, 2, NULL, 1, &a) == ST_INVALID);
    assert(st_create(shape, 2, NULL, ST_MAX_ENTRIES + 1, &a) == ST_LIMIT);
    assert(st_create(shape, 2, entries, 1, &a) == ST_INVALID);
    st_entry scalar[] = {{{0}, 1e100}, {{0}, 1e100}};
    assert(st_create(NULL, 0, scalar, 2, &a) == ST_RANGE && !a);
    assert(st_create(NULL, 0, scalar, 1, &a) == ST_OK);
    assert(st_at(a, NULL, 0, &v) == ST_OK && v == 1e100);
    st_free(a);
    a = NULL;
    uint32_t huge[] = {INT32_MAX, INT32_MAX, INT32_MAX};
    assert(st_create(huge, 3, NULL, 0, &a) == ST_OK);
    data = NULL;
    assert(st_dense(a, &data, &size) == ST_LIMIT && !data);
    assert(st_nnz(a) == 0 && !st_entries(a));
    st_free(a);
    st_free(NULL);
    return 0;
}
