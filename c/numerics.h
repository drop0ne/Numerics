#ifndef NUMERICS_V1_H
#define NUMERICS_V1_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__FAST_MATH__) || FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024
#error "Numerics needs binary64 without fast-math"
#endif

enum { NM_MAX_LENGTH = 1048576 };
typedef enum { NM_OK, NM_INVALID, NM_LIMIT, NM_RANGE } nm_status;
typedef struct { uint64_t count; double mean, m2; } nm_moments;
#define NM_MAX_COUNT UINT64_C(9007199254740992)

/* Public vector routines require nonempty spans of n doubles. Outputs are
 * unchanged on error. Helpers prefixed nm_detail_ are internal. */
typedef struct { double sum, correction; } nm_detail_sum;

static inline nm_status nm_detail_add(nm_detail_sum *s, double x)
{
    /* Neumaier compensation retains low terms lost to rounding. */
    double next = s->sum + x;
    if (!isfinite(next)) return NM_RANGE;
    s->correction += fabs(s->sum) >= fabs(x) ?
        (s->sum - next) + x : (x - next) + s->sum;
    s->sum = next;
    return isfinite(s->correction) ? NM_OK : NM_RANGE;
}

static inline nm_status nm_detail_max(const double *v, size_t n, int absolute, double *out)
{
    if (!v || !n) return NM_INVALID;
    if (n > NM_MAX_LENGTH) return NM_LIMIT;
    double maximum = -DBL_MAX;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(v[i])) return NM_INVALID;
        double x = absolute ? fabs(v[i]) : v[i];
        if (x > maximum) maximum = x;
    }
    *out = maximum;
    return NM_OK;
}

static inline nm_status nm_dot(const double *x, const double *y, size_t n, double *out)
{
    if (!x || !y || !out || !n) return NM_INVALID;
    if (n > NM_MAX_LENGTH) return NM_LIMIT;
    nm_detail_sum s = {0, 0};
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(y[i])) return NM_INVALID;
        double term = x[i] * y[i];
        if (!isfinite(term) || nm_detail_add(&s, term) != NM_OK) return NM_RANGE;
    }
    double answer = s.sum + s.correction;
    if (!isfinite(answer)) return NM_RANGE;
    *out = answer;
    return NM_OK;
}

/* Dividing by each vector's largest absolute entry avoids overflow when
 * squaring, even for vectors whose unscaled norm is not representable. */
static inline double nm_detail_scaled_dot(const double *x, double a,
                                          const double *y, double b, size_t n)
{
    nm_detail_sum s = {0, 0};
    for (size_t i = 0; i < n; ++i)
        (void)nm_detail_add(&s, (x[i] / a) * (y[i] / b));
    return s.sum + s.correction; /* At most n terms of magnitude <= 1. */
}

static inline nm_status nm_norm(const double *x, size_t n, double *out)
{
    if (!out) return NM_INVALID;
    double a;
    nm_status status = nm_detail_max(x, n, 1, &a);
    if (status != NM_OK) return status;
    double value = a ? a * sqrt(nm_detail_scaled_dot(x, a, x, a, n)) : 0.0;
    if (!isfinite(value)) return NM_RANGE;
    *out = value;
    return NM_OK;
}

static inline nm_status nm_cosine(const double *x, const double *y, size_t n, double *out)
{
    if (!out) return NM_INVALID;
    double a, b;
    nm_status status = nm_detail_max(x, n, 1, &a);
    if (status != NM_OK) return status;
    status = nm_detail_max(y, n, 1, &b);
    if (status != NM_OK) return status;
    if (!a || !b) return NM_INVALID;
    double value = nm_detail_scaled_dot(x, a, y, b, n) /
        sqrt(nm_detail_scaled_dot(x, a, x, a, n) * nm_detail_scaled_dot(y, b, y, b, n));
    *out = value < -1 ? -1 : value > 1 ? 1 : value;
    return NM_OK;
}

static inline double nm_detail_weight(double x, double maximum)
{
    /* Saturate opposite extremes before subtracting across the entire range. */
    if (x < 0 && maximum > DBL_MAX + x) return 0;
    return exp(x - maximum);
}

static inline nm_status nm_detail_partition(const double *v, size_t n, double *m, double *z)
{
    nm_status status = nm_detail_max(v, n, 0, m);
    if (status != NM_OK) return status;
    nm_detail_sum s = {0, 0};
    for (size_t i = 0; i < n; ++i)
        (void)nm_detail_add(&s, nm_detail_weight(v[i], *m));
    *z = s.sum + s.correction; /* 1 <= z <= n */
    return NM_OK;
}

static inline nm_status nm_logsumexp(const double *v, size_t n, double *out)
{
    if (!out) return NM_INVALID;
    double m, z;
    nm_status status = nm_detail_partition(v, n, &m, &z);
    if (status != NM_OK) return status;
    *out = m + log(z);
    return NM_OK;
}

/* out must hold n doubles and must be identical to v or disjoint from it. */
static inline nm_status nm_softmax(const double *v, size_t n, double *out)
{
    if (!out) return NM_INVALID;
    double m, z;
    nm_status status = nm_detail_partition(v, n, &m, &z);
    if (status != NM_OK) return status;
    for (size_t i = 0; i < n; ++i)
        out[i] = nm_detail_weight(v[i], m) / z;
    return NM_OK;
}

/* Start from {0, 0, 0}. m2 is the sum of squared deviations from the mean. */
static inline int nm_detail_valid(const nm_moments *s)
{
    return s && s->count <= NM_MAX_COUNT && isfinite(s->mean) &&
           isfinite(s->m2) && s->m2 >= 0 && (s->count || s->mean == 0) &&
           (s->count > 1 || s->m2 == 0);
}

static inline nm_status nm_merge(nm_moments *s, const nm_moments *part)
{
    if (!nm_detail_valid(s) || !nm_detail_valid(part)) return NM_INVALID;
    if (part->count > NM_MAX_COUNT - s->count) return NM_LIMIT;
    if (!part->count) return NM_OK;
    if (!s->count) {
        *s = *part;
        return NM_OK;
    }
    uint64_t total = s->count + part->count;
    double delta = part->mean - s->mean;
    double ratio = (double)part->count / (double)total;
    double mean = s->mean + delta * ratio;
    double m2 = (s->m2 + part->m2) + (delta * ((double)s->count * ratio)) * delta;
    if (!isfinite(mean) || !isfinite(m2)) return NM_RANGE;
    *s = (nm_moments){total, mean, m2};
    return NM_OK;
}

static inline nm_status nm_add(nm_moments *s, double value)
{
    const nm_moments one = {1, value, 0};
    return nm_merge(s, &one);
}

static inline nm_status nm_variance(const nm_moments *s, int sample, double *out)
{
    if (!out || !nm_detail_valid(s) || (sample != 0 && sample != 1) ||
        s->count <= (uint64_t)sample) return NM_INVALID;
    *out = s->m2 / (double)(s->count - (uint64_t)sample);
    return NM_OK;
}
#endif
