#include "sparse.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(SIZE_MAX >= UINT32_MAX, "requires 32-bit or larger size_t");
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
               "requires binary64");

struct st_tensor {
    size_t rank, nnz;
    uint32_t shape[ST_MAX_RANK];
    st_entry entries[];
};

typedef struct {
    st_entry item;
    size_t order;
} tagged;

/* Allocation products are bounded by the public limits, even on 32-bit hosts. */
_Static_assert(ST_MAX_ENTRIES <= SIZE_MAX / sizeof(tagged), "entry limit too high");
_Static_assert(ST_MAX_ENTRIES <= (SIZE_MAX - sizeof(st_tensor)) / sizeof(st_entry),
               "tensor size exceeds platform limit");

static int valid(double x) {
    return fabs(x) <= 1e100;
}

static int compare(const uint32_t *a, const uint32_t *b, size_t rank) {
    for (size_t k = 0; k < rank; ++k) {
        if (a[k] != b[k]) return a[k] < b[k] ? -1 : 1;
    }
    return 0;
}

static int by_point_then_order(const void *left, const void *right) {
    const tagged *a = left, *b = right;
    int key = compare(a->item.point, b->item.point, ST_MAX_RANK);
    return key ? key : (a->order > b->order) - (a->order < b->order);
}

st_status st_create(const uint32_t *shape, size_t rank, const st_entry *entries,
                    size_t count, st_tensor **out) {
    if (rank > ST_MAX_RANK || count > ST_MAX_ENTRIES) return ST_LIMIT;
    if (!out || (rank && !shape) || (count && !entries)) return ST_INVALID;
    for (size_t d = 0; d < rank; ++d) {
        if (!shape[d] || shape[d] > INT32_MAX) return ST_INVALID;
    }
    for (size_t i = 0; i < count; ++i) {
        for (size_t d = 0; d < ST_MAX_RANK; ++d) {
            uint32_t limit = d < rank ? shape[d] : 1;
            if (entries[i].point[d] >= limit) return ST_INVALID;
        }
        if (!valid(entries[i].value)) return ST_RANGE;
    }

    tagged *items = count ? malloc(count * sizeof(*items)) : NULL;
    if (count && !items) return ST_NOMEM;
    for (size_t i = 0; i < count; ++i) {
        items[i].item = entries[i];
        items[i].order = i;
    }
    if (count > 1) qsort(items, count, sizeof(*items), by_point_then_order);

    size_t used = 0;
    for (size_t i = 0; i < count;) {
        size_t first = i;
        double sum = 0;
        do {
            sum += items[i++].item.value;
        } while (i < count && !compare(items[first].item.point, items[i].item.point, rank));
        if (!valid(sum)) {
            free(items);
            return ST_RANGE;
        }
        if (sum != 0) {
            items[used].item = items[first].item;
            items[used++].item.value = sum;
        }
    }

    st_tensor *a = malloc(sizeof(*a) + used * sizeof(st_entry));
    if (!a) {
        free(items);
        return ST_NOMEM;
    }
    a->rank = rank;
    a->nnz = used;
    if (rank) memcpy(a->shape, shape, rank * sizeof(*shape));
    for (size_t i = 0; i < used; ++i) a->entries[i] = items[i].item;
    free(items);
    *out = a;
    return ST_OK;
}

void st_free(st_tensor *a) { free(a); }
size_t st_rank(const st_tensor *a) { return a ? a->rank : 0; }
const uint32_t *st_shape(const st_tensor *a) { return a ? a->shape : NULL; }
size_t st_nnz(const st_tensor *a) { return a ? a->nnz : 0; }
const st_entry *st_entries(const st_tensor *a) { return a && a->nnz ? a->entries : NULL; }

st_status st_at(const st_tensor *a, const uint32_t *point, size_t rank, double *value) {
    if (!a || !value || rank != a->rank || (rank && !point)) return ST_INVALID;
    for (size_t d = 0; d < rank; ++d) {
        if (point[d] >= a->shape[d]) return ST_INVALID;
    }
    size_t lo = 0, hi = a->nnz;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = compare(a->entries[mid].point, point, rank);
        if (!cmp) {
            *value = a->entries[mid].value;
            return ST_OK;
        }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    *value = 0;
    return ST_OK;
}

st_status st_dense(const st_tensor *a, double **out, size_t *size) {
    if (!a || !out || !size) return ST_INVALID;
    size_t count = 1;
    for (size_t d = 0; d < a->rank; ++d) {
        if (a->shape[d] > ST_MAX_DENSE / count) return ST_LIMIT;
        count *= a->shape[d];
    }
    double *data = calloc(count, sizeof(*data));
    if (!data) return ST_NOMEM;
    for (size_t i = 0; i < a->nnz; ++i) {
        size_t offset = 0;
        for (size_t d = 0; d < a->rank; ++d) {
            offset = offset * a->shape[d] + a->entries[i].point[d];
        }
        data[offset] = a->entries[i].value;
    }
    *out = data;
    *size = count;
    return ST_OK;
}

st_status st_matvec(const st_tensor *a, const double *x, size_t n,
                    double **out, size_t *size) {
    if (!a || !out || !size || !x || a->rank != 2 || n != a->shape[1]) return ST_INVALID;
    if (n > ST_MAX_DENSE || a->shape[0] > ST_MAX_DENSE) return ST_LIMIT;
    for (size_t i = 0; i < n; ++i) {
        if (!valid(x[i])) return ST_RANGE;
    }
    double *data = calloc(a->shape[0], sizeof(*data));
    if (!data) return ST_NOMEM;
    for (size_t i = 0; i < a->nnz; ++i) {
        const st_entry *e = &a->entries[i];
        volatile double product = e->value * x[e->point[1]];
        data[e->point[0]] += product;
    }
    for (size_t i = 0; i < a->shape[0]; ++i) {
        if (!valid(data[i])) {
            free(data);
            return ST_RANGE;
        }
    }
    *out = data;
    *size = a->shape[0];
    return ST_OK;
}
