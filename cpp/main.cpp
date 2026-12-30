#include "sparse.hpp"
#include "../cli/frames.h"
#include <new>

int main(int argc, char **argv) try {
    wire w{UINT32_MAX, 0};
    header h{};
    auto op = parse_op(argc, argv);
    if (op == INVALID || !read_header(&w, &h)) return ferror(stdin) ? 1 : 2;
    std::vector<sparse::Entry> input(h.count);
    for (auto& e : input) {
        e.point.resize(h.rank);
        if (!read_entry(&w, h.rank, e.point.data(), &e.value)) return ferror(stdin) ? 1 : 2;
    }
    if (!read_end(&w)) return ferror(stdin) ? 1 : 2;
    std::vector<double> x;
    if (op == MATVEC) {
        if (h.rank != 2 || h.shape[1] > sparse::max_dense) return 2;
        x.resize(h.shape[1]);
        if (!read_vector(&w, x.size(), x.data())) return ferror(stdin) ? 1 : 2;
    }
    if (getchar() != EOF) return 2;
    if (ferror(stdin)) return 1;

    sparse::SparseTensor a(sparse::Point(h.shape, h.shape + h.rank), input);
    if (op == CANONICAL) {
        write_header(&w, 1, h.shape, h.rank);
        write_le(&w, a.nnz(), 4);
        for (const auto& e : a.entries()) write_entry(&w, h.rank, e.point.data(), e.value);
    } else {
        auto data = op == DENSE ? a.to_dense() : a.matvec(x);
        write_dense(&w, h.shape, op == DENSE ? h.rank : 1, data.data(), data.size());
    }
    return write_end(&w) ? 0 : 1;
} catch (const std::bad_alloc&) {
    return 1;
} catch (const std::exception&) {
    return 2;
}
