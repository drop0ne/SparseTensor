#ifndef SPARSE_TENSOR_HPP
#define SPARSE_TENSOR_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sparse {
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8,
              "requires binary64");
static_assert(sizeof(std::size_t) >= 4, "requires 32-bit or larger size_t");
inline constexpr std::size_t max_rank = 8, max_entries = 262144, max_dense = 1048576;

using Point = std::vector<std::uint32_t>;
struct Entry {
    Point point;
    double value;
};

class SparseTensor {
    Point dims_;
    std::vector<Entry> entries_;

    static void check_value(double x) {
        if (!(std::abs(x) <= 1e100)) throw std::range_error("value out of range");
    }

    void check_point(const Point& p) const {
        if (p.size() != dims_.size()) throw std::invalid_argument("wrong coordinate rank");
        for (std::size_t d = 0; d < p.size(); ++d) {
            if (p[d] >= dims_[d]) throw std::out_of_range("coordinate outside tensor");
        }
    }

public:
    explicit SparseTensor(const Point& shape, const std::vector<Entry>& input = {}) {
        if (shape.size() > max_rank || input.size() > max_entries)
            throw std::length_error("rank or record limit exceeded");
        for (auto n : shape) {
            if (!n || n > INT32_MAX) throw std::invalid_argument("invalid extent");
        }
        dims_ = shape;
        for (const auto& e : input) {
            check_point(e.point);
            check_value(e.value);
        }
        auto sorted = input;
        std::stable_sort(sorted.begin(), sorted.end(), [](const Entry& a, const Entry& b) {
            return a.point < b.point;
        });
        for (std::size_t i = 0; i < sorted.size();) {
            const auto first = i;
            double sum = 0;
            do {
                sum += sorted[i++].value;
            } while (i < sorted.size() && sorted[first].point == sorted[i].point);
            check_value(sum);
            if (sum != 0) entries_.push_back({std::move(sorted[first].point), sum});
        }
    }

    SparseTensor(const SparseTensor&) = default;
    SparseTensor(SparseTensor&& other) noexcept {
        dims_.swap(other.dims_);
        entries_.swap(other.entries_);
    }
    SparseTensor& operator=(SparseTensor other) noexcept {
        dims_.swap(other.dims_);
        entries_.swap(other.entries_);
        return *this;
    }

    const Point& shape() const noexcept { return dims_; }
    const std::vector<Entry>& entries() const noexcept { return entries_; }
    std::size_t nnz() const noexcept { return entries_.size(); }

    double at(const Point& p) const {
        check_point(p);
        auto it = std::lower_bound(entries_.begin(), entries_.end(), p,
                                   [](const Entry& e, const Point& k) { return e.point < k; });
        return it != entries_.end() && it->point == p ? it->value : 0;
    }

    std::vector<double> to_dense() const {
        std::size_t n = 1;
        for (auto d : dims_) {
            if (d > max_dense / n) throw std::length_error("dense output exceeds limit");
            n *= d;
        }
        std::vector<double> data(n);
        for (const auto& e : entries_) {
            std::size_t index = 0;
            for (std::size_t d = 0; d < dims_.size(); ++d)
                index = index * dims_[d] + e.point[d];
            data[index] = e.value;
        }
        return data;
    }

    std::vector<double> matvec(const std::vector<double>& x) const {
        if (dims_.size() != 2 || dims_[1] != x.size())
            throw std::invalid_argument("incompatible shapes");
        if (dims_[0] > max_dense || x.size() > max_dense)
            throw std::length_error("vector exceeds limit");
        for (auto v : x) check_value(v);
        std::vector<double> y(dims_[0]);
        for (const auto& e : entries_) {
            volatile double product = e.value * x[e.point[1]];
            y[e.point[0]] += product;
        }
        for (auto v : y) check_value(v);
        return y;
    }
};
} // namespace sparse

#endif
