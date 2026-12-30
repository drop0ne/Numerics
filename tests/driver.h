#ifndef NUMERICS_TEST_DRIVER
#define NUMERICS_TEST_DRIVER
/* Test-only fixture protocol. Each row has n, n values of x, n values of y. */
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { DIM = 128 };
typedef struct {
    double dot, norm, cosine, lse, probabilities[DIM];
    double mean, pop, sample, merged_mean, merged_var;
} result;

static void exercise(const double *a, const double *b, size_t n, result *out);
static void boundaries(void);

int main(int argc, char **argv)
{
    double a[DIM], b[DIM];
    result out;
    if (argc == 2 && !strcmp(argv[1], "--bench")) {
        for (size_t i = 0; i < DIM; ++i) {
            a[i] = (double)(i + 1);
            b[i] = (double)(DIM - i);
        }
        double checksum = 0;
        for (size_t j = 0; j < 4000; ++j) {
            a[0] = 1 + (double)(j % 17);
            exercise(a, b, DIM, &out);
            checksum += out.dot + out.norm + out.cosine + out.lse + out.mean +
                        out.pop + out.sample + out.merged_mean + out.merged_var +
                        out.probabilities[j % DIM];
        }
        printf("%.17g\n", checksum);
        return 0;
    }
    boundaries();
    size_t n;
    while (scanf("%zu", &n) == 1) {
        if (n < 2 || n > DIM) return 2;
        for (size_t i = 0; i < n; ++i)
            if (scanf("%lf", &a[i]) != 1) return 2;
        for (size_t i = 0; i < n; ++i)
            if (scanf("%lf", &b[i]) != 1) return 2;
        exercise(a, b, n, &out);
        printf("%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g",
               out.dot, out.norm, out.cosine, out.lse, out.mean, out.pop,
               out.sample, out.merged_mean, out.merged_var);
        for (size_t i = 0; i < n; ++i) printf(" %.17g", out.probabilities[i]);
        putchar('\n');
    }
    return !feof(stdin) || ferror(stdin) || fflush(stdout);
}
#endif
