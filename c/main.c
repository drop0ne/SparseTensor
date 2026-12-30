#include "sparse.h"
#include "../cli/frames.h"
#include <stdlib.h>

int main(int argc, char **argv) {
    wire w = {UINT32_MAX, 0};
    header h = {{0}, 0, 0};
    operation op = parse_op(argc, argv);
    st_entry *input = NULL;
    st_tensor *a = NULL;
    double *x = NULL, *data = NULL;
    size_t size = 0;
    st_status status = ST_INVALID;
    int result = 2;

    if (op == INVALID || !read_header(&w, &h)) goto done;
    if (h.count) {
        input = calloc(h.count, sizeof(*input));
        if (!input) return 1;
    }
    for (size_t i = 0; i < h.count; ++i) {
        if (!read_entry(&w, h.rank, input[i].point, &input[i].value)) goto done;
    }
    if (!read_end(&w)) goto done;
    if (op == MATVEC) {
        if (h.rank != 2 || h.shape[1] > ST_MAX_DENSE) goto done;
        x = malloc(h.shape[1] * sizeof(*x));
        if (!x) { result = 1; goto done; }
        if (!read_vector(&w, h.shape[1], x)) goto done;
    }
    if (getchar() != EOF || ferror(stdin)) goto done;
    status = st_create(h.shape, h.rank, input, h.count, &a);
    if (status != ST_OK) goto done;
    if (op == CANONICAL) {
        write_header(&w, 1, h.shape, h.rank);
        write_le(&w, st_nnz(a), 4);
        const st_entry *records = st_entries(a);
        for (size_t i = 0; i < st_nnz(a); ++i)
            write_entry(&w, h.rank, records[i].point, records[i].value);
    } else {
        status = op == DENSE ? st_dense(a, &data, &size)
                             : st_matvec(a, x, h.shape[1], &data, &size);
        if (status != ST_OK) goto done;
        write_dense(&w, h.shape, op == DENSE ? h.rank : 1, data, size);
    }
    result = write_end(&w) ? 0 : 1;
done:
    free(input);
    free(x);
    free(data);
    st_free(a);
    return (status == ST_NOMEM || ferror(stdin)) ? 1 : result;
}
