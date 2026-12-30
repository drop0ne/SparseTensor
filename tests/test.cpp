#include "../cpp/sparse.hpp"

#include <cassert>

using sparse::SparseTensor;
using Vec = std::vector<double>;

template<class Error, class Fn>
void fails(Fn fn) {
    try { fn(); } catch (const Error&) { return; }
    assert(false);
}

int main() {
    sparse::Point shape{2, 3};
    std::vector<sparse::Entry> input{
        {{1, 2}, 1e16}, {{0, 1}, 9}, {{1, 2}, -1e16}, {{1, 2}, 3},
        {{0, 1}, -9}, {{0, 2}, -0.0}, {{0, 0}, 4}
    };
    SparseTensor a(shape, input);
    shape[0] = 1;
    input.clear();
    assert(a.nnz() == 2 && a.shape().at(0) == 2);
    assert(a.entries().front().value == 4 && a.at({1, 2}) == 3 && a.at({0, 1}) == 0);
    assert(a.to_dense() == Vec({4, 0, 0, 0, 0, 3}));
    assert(a.matvec({7, 0, 2}) == Vec({28, 6}));
    fails<std::invalid_argument>([&] { a.matvec({1, 2}); });
    fails<std::invalid_argument>([&] { a.at({}); });
    fails<std::out_of_range>([&] { a.at({0, 3}); });
    fails<std::range_error>([&] { a.matvec({0, NAN, 1}); });
    fails<std::range_error>([&] { a.matvec({1e100, 0, 1}); });
    fails<std::invalid_argument>([] { SparseTensor({1}, {{{}, 2}}); });
    fails<std::invalid_argument>([] { SparseTensor({0}); });
    fails<std::range_error>([] { SparseTensor({}, {{{}, 1e100}, {{}, 1e100}}); });
    fails<std::length_error>([] { SparseTensor({INT32_MAX, INT32_MAX, 2}).to_dense(); });
    auto copy = a;
    auto moved = std::move(copy);
    assert(moved.nnz() == 2 && copy.to_dense() == Vec({0}));
    moved = SparseTensor({}, {{{}, 7}});
    assert(moved.at({}) == 7);
}
