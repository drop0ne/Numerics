#ifndef NUMERICS_V1_HPP
#define NUMERICS_V1_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef __FAST_MATH__
#error "Numerics must be compiled without fast-math"
#endif

namespace numerics {
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53,
              "Numerics needs binary64");
using Vector = std::vector<double>;
constexpr std::size_t max_length = 1048576;
constexpr std::uint64_t max_count = 9007199254740992ULL;

namespace detail {
inline double checked(double value) {
    if (!std::isfinite(value)) throw std::overflow_error("nonfinite result");
    return value;
}

inline double maximum(const Vector &v, bool absolute) {
    if (v.empty()) throw std::invalid_argument("empty vector");
    if (v.size() > max_length) throw std::length_error("vector too long");
    double m = std::numeric_limits<double>::lowest();
    for (double x : v) {
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite element");
        m = std::max(m, absolute ? std::abs(x) : x);
    }
    return m;
}

// Neumaier compensated summation of transformed inputs.
template<class Term>
inline double sum(std::size_t n, Term term) {
    double total = 0, correction = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = checked(term(i));
        const double next = checked(total + x);
        correction += std::abs(total) >= std::abs(x)
            ? (total - next) + x : (x - next) + total;
        total = next;
    }
    return checked(total + correction);
}

inline double scaled_dot(const Vector &x, double a, const Vector &y, double b) {
    return sum(x.size(), [&](std::size_t i) { return (x[i] / a) * (y[i] / b); });
}

inline double weight(double x, double m) {
    if (x < 0 && m > std::numeric_limits<double>::max() + x) return 0;
    return std::exp(x - m);
}
}  // namespace detail

inline double dot(const Vector &x, const Vector &y) {
    if (x.size() != y.size()) throw std::invalid_argument("unequal lengths");
    detail::maximum(x, false);
    detail::maximum(y, false);
    return detail::sum(x.size(), [&](std::size_t i) { return x[i] * y[i]; });
}

inline double norm(const Vector &x) {
    const double a = detail::maximum(x, true);
    return a ? detail::checked(a * std::sqrt(detail::scaled_dot(x, a, x, a))) : 0;
}

inline double cosine(const Vector &x, const Vector &y) {
    if (x.size() != y.size()) throw std::invalid_argument("unequal lengths");
    const double a = detail::maximum(x, true);
    const double b = detail::maximum(y, true);
    if (!a || !b) throw std::invalid_argument("zero vector");
    const double length = std::sqrt(detail::scaled_dot(x, a, x, a) *
                                    detail::scaled_dot(y, b, y, b));
    return std::clamp(detail::scaled_dot(x, a, y, b) / length, -1.0, 1.0);
}

inline double logsumexp(const Vector &v) {
    const double m = detail::maximum(v, false);
    return m + std::log(detail::sum(v.size(), [&](std::size_t i) { return detail::weight(v[i], m); }));
}

inline Vector softmax(const Vector &v) {
    const double m = detail::maximum(v, false);
    Vector output(v.size());
    const double z = detail::sum(v.size(), [&](std::size_t i) {
        output[i] = detail::weight(v[i], m);
        return output[i];
    });
    for (double &x : output) x /= z;
    return output;
}

class Moments {
    std::uint64_t count_ = 0;
    double mean_ = 0, m2_ = 0;
public:
    std::uint64_t count() const noexcept { return count_; }
    double mean() const {
        if (!count_) throw std::invalid_argument("empty summary");
        return mean_;
    }
    double variance(bool sample = false) const {
        if (count_ <= static_cast<std::uint64_t>(sample))
            throw std::invalid_argument("insufficient observations");
        return m2_ / static_cast<double>(count_ - static_cast<std::uint64_t>(sample));
    }
    // Merge without changing state on arithmetic failure.
    void merge(const Moments &other) {
        if (other.count_ > max_count - count_) throw std::length_error("too many observations");
        if (!other.count_) return;
        if (!count_) {
            *this = other;
            return;
        }
        const auto total = count_ + other.count_;
        const double ratio = static_cast<double>(other.count_) / static_cast<double>(total);
        const double delta = detail::checked(other.mean_ - mean_);
        const double m = detail::checked(mean_ + delta * ratio);
        const double q = detail::checked((m2_ + other.m2_) +
                                         (delta * (static_cast<double>(count_) * ratio)) * delta);
        count_ = total;
        mean_ = m;
        m2_ = q;
    }
    void add(double value) {
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite observation");
        Moments one;
        one.count_ = 1;
        one.mean_ = value;
        merge(one);
    }
};
}  // namespace numerics
#endif
