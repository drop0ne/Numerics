#include "../cpp/numerics.hpp"
#include "driver.h"

static void exercise(const double *a, const double *b, size_t n, result *out)
{
    using namespace numerics;
    Vector x(a, a + n), y(b, b + n);
    out->dot = dot(x, y);
    out->norm = norm(x);
    out->cosine = cosine(x, y);
    out->lse = logsumexp(x);
    const auto probs = softmax(x);
    std::copy(probs.begin(), probs.end(), out->probabilities);
    Moments full, left, right;
    for (size_t i = 0; i < n; ++i) {
        full.add(a[i]);
        (i < n / 2 ? left : right).add(a[i]);
    }
    left.merge(right);
    assert(left.count() == n);
    out->mean = full.mean();
    out->merged_mean = left.mean();
    out->pop = full.variance();
    out->sample = full.variance(true);
    out->merged_var = left.variance();
}

template<class E, class F>
static void expect(F f) {
    try { f(); } catch (const E &) { return; }
    assert(false);
}

static void boundaries(void)
{
    using namespace numerics;
    const Vector large{DBL_MAX, -DBL_MAX};
    assert(dot({1e16, 1, -1e16}, {1, 1, 1}) == 1);
    assert(std::abs(norm({3e-300, 4e-300}) / 5e-300 - 1) < 1e-14);
    assert(cosine(large, large) == 1 && norm({0, 0}) == 0);
    assert(logsumexp(large) == DBL_MAX && softmax(large) == Vector({1, 0}));
    expect<std::overflow_error>([&] { norm(large); });
    expect<std::overflow_error>([&] { dot(large, large); });
    expect<std::invalid_argument>([] { dot({1}, {1, 2}); });
    expect<std::invalid_argument>([] { cosine({0}, {1}); });
    expect<std::invalid_argument>([] { norm({}); });
    expect<std::invalid_argument>([] { softmax({1, NAN}); });
    expect<std::invalid_argument>([] { logsumexp({INFINITY}); });
    expect<std::length_error>([] { norm(Vector(max_length + 1)); });
    Moments s;
    expect<std::invalid_argument>([&] { s.mean(); });
    expect<std::invalid_argument>([&] { s.add(NAN); });
    s.add(DBL_MAX);
    expect<std::invalid_argument>([&] { s.variance(true); });
    expect<std::overflow_error>([&] { s.add(-DBL_MAX); });
    assert(s.count() == 1 && s.mean() == DBL_MAX);
    for (int i = 0; i < 53; ++i) s.merge(s);
    expect<std::length_error>([&] { s.add(0); });
    assert(s.count() == max_count);
}
