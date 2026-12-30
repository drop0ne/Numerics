#include "../c/numerics.h"
#include "driver.h"

static void exercise(const double *a, const double *b, size_t n, result *out)
{
    assert(nm_dot(a, b, n, &out->dot) == NM_OK);
    assert(nm_norm(a, n, &out->norm) == NM_OK);
    assert(nm_cosine(a, b, n, &out->cosine) == NM_OK);
    assert(nm_logsumexp(a, n, &out->lse) == NM_OK);
    assert(nm_softmax(a, n, out->probabilities) == NM_OK);
    nm_moments full = {0}, left = {0}, right = {0};
    for (size_t i = 0; i < n; ++i) {
        assert(nm_add(&full, a[i]) == NM_OK);
        assert(nm_add(i < n / 2 ? &left : &right, a[i]) == NM_OK);
    }
    assert(nm_merge(&left, &right) == NM_OK && left.count == n);
    out->mean = full.mean;
    out->merged_mean = left.mean;
    assert(nm_variance(&full, 0, &out->pop) == NM_OK);
    assert(nm_variance(&full, 1, &out->sample) == NM_OK);
    assert(nm_variance(&left, 0, &out->merged_var) == NM_OK);
}

static void boundaries(void)
{
    double x[] = {1e16, 1, -1e16}, y[] = {1, 1, 1};
    double z[] = {0, 0}, large[] = {DBL_MAX, -DBL_MAX}, tiny[] = {3e-300, 4e-300};
    double bad[] = {NAN, INFINITY}, v = 0;
    assert(nm_dot(x, y, 3, &v) == NM_OK && v == 1);
    assert(nm_norm(NULL, 1, &v) == NM_INVALID && v == 1);
    assert(nm_norm(x, 0, &v) == NM_INVALID && v == 1);
    assert(nm_norm(x, 1, NULL) == NM_INVALID);
    assert(nm_norm(x, NM_MAX_LENGTH + 1, &v) == NM_LIMIT);
    assert(nm_dot(large, large, 2, &v) == NM_RANGE && v == 1);
    assert(nm_norm(large, 2, &v) == NM_RANGE && v == 1);
    assert(nm_norm(tiny, 2, &v) == NM_OK && fabs(v / 5e-300 - 1.0) < 1e-14);
    assert(nm_cosine(large, large, 2, &v) == NM_OK && v == 1);
    assert(nm_cosine(z, tiny, 2, &v) == NM_INVALID);
    assert(nm_norm(z, 2, &v) == NM_OK && v == 0);
    assert(nm_logsumexp(large, 2, &v) == NM_OK && v == DBL_MAX);
    assert(nm_dot(x, bad, 2, &v) == NM_INVALID);
    assert(nm_logsumexp(bad + 1, 1, &v) == NM_INVALID);
    assert(nm_softmax(bad, 2, z) == NM_INVALID && z[0] == 0 && z[1] == 0);
    assert(nm_softmax(large, 2, large) == NM_OK && large[0] == 1 && large[1] == 0);
    nm_moments s = {0}, invalid = {1, 0, -1};
    assert(nm_variance(&s, 0, &v) == NM_INVALID);
    assert(nm_merge(&s, &invalid) == NM_INVALID);
    assert(nm_add(&s, NAN) == NM_INVALID);
    assert(nm_add(&s, DBL_MAX) == NM_OK);
    assert(nm_variance(&s, 1, &v) == NM_INVALID);
    assert(nm_add(&s, -DBL_MAX) == NM_RANGE && s.count == 1 && s.mean == DBL_MAX);
    for (int i = 0; i < 53; ++i) assert(nm_merge(&s, &s) == NM_OK);
    assert(s.count == NM_MAX_COUNT && nm_add(&s, 0) == NM_LIMIT && s.count == NM_MAX_COUNT);
}
