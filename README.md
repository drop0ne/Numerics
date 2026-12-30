# Numerics 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

Small standalone CPU libraries for binary64 vectors and online statistics.
The first release includes dot product, L2 norm, cosine similarity, log-sum-exp,
softmax, and a mergeable count, mean and variance summary. All processing is
local. There are no third-party packages.

## Choose one library

Copy one of **c/numerics.h**, **cpp/numerics.hpp** or **python/numerics.py**.
Each is independent. Use C11 with the math library (link with -lm on Linux),
C++17 or Python 3.9+. Each example runs next to the copied file and checks
a vector of length five in the Euclidean metric.

~~~c
#include "numerics.h"
#include <stdio.h>

int main(void) {
    double x[] = {3, 4}, length;
    nm_moments stats = {0};
    if (nm_norm(x, 2, &length) != NM_OK) return 1;
    if (nm_add(&stats, 3) != NM_OK || nm_add(&stats, 4) != NM_OK) return 1;
    printf("%g %g\n", length, stats.mean);
    return 0;
}
~~~

~~~cpp
#include "numerics.hpp"
#include <iostream>

int main() {
    numerics::Moments stats;
    stats.add(3);
    stats.add(4);
    std::cout << numerics::norm({3, 4}) << ' ' << stats.mean() << '\n';
}
~~~

~~~python
from numerics import Moments, norm

stats = Moments()
stats.add(3)
stats.add(4)
assert norm([3, 4]) == 5 and stats.mean == 3.5
~~~

## Interfaces

All vector routines accept 1 through 1,048,576 finite elements. Paired vectors
must have equal lengths. C callers supply n readable doubles per input and
valid output pointers. C++ uses std::vector<double>. Python accepts bounded
iterables of int or float and converts entries to binary64. Booleans are rejected
as values. The standard math libraries supply logarithm, exponential and square
root. No vendor BLAS is needed.

| Operation | C | C++ in namespace numerics | Python |
| --- | --- | --- | --- |
| Dot product | nm_dot(x, y, n, &value) | dot(x, y) | dot(x, y) |
| L2 norm | nm_norm(x, n, &value) | norm(x) | norm(x) |
| Cosine | nm_cosine(x, y, n, &value) | cosine(x, y) | cosine(x, y) |
| Log-sum-exp | nm_logsumexp(x, n, &value) | logsumexp(x) | logsumexp(x) |
| Probability vector | nm_softmax(x, n, out) | softmax(x) | softmax(x) |
| Empty summary | nm_moments s = {0} | Moments s | s = Moments() |
| Add observation | nm_add(&s, x) | s.add(x) | s.add(x) |
| Append summary | nm_merge(&s, &part) | s.merge(part) | s.merge(part) |
| Count | s.count | s.count() | s.count |
| Mean | s.mean after s.count > 0 | s.mean() | s.mean |
| Population variance | nm_variance(&s, 0, &value) | s.variance() | s.variance() |
| Sample variance | nm_variance(&s, 1, &value) | s.variance(true) | s.variance(True) |

C returns NM_OK, NM_INVALID for invalid data or undefined operations, NM_LIMIT
for size restrictions and NM_RANGE for arithmetic overflow. Outputs remain
unchanged on errors. The C softmax output needs n doubles. It can match its
input exactly or be disjoint. No partially overlapping spans are supported.
C++ raises std::invalid_argument, std::length_error or std::overflow_error.
Python raises TypeError, ValueError or OverflowError. Allocations are unnecessary
in the C implementation. Standard C++ and Python allocation failures propagate
as std::bad_alloc and MemoryError. Python materializes vectors with a size check.
C++ callers are responsible for bounding input vector allocation.

Start each summary empty. Never write individual state fields. Merge disjoint
partitions with the same units. A merge adds every observation represented by
the other summary, so repeated merges duplicate its contribution. The count is
bounded at 2^53. Population variance requires one observation and sample
variance needs two. The update combines count, mean and M2 (sum of squared
deviations) by the pairwise variance formula. A rejected update preserves the
prior state. A single addition is a merge with a singleton. Each summary uses
constant space. Vector operations are linear in the input size.

## Precision and limitations

Use IEEE 754 binary64, standard round-to-nearest and nontrapping floating point.
Keep fast-math disabled. Tests disable native floating-point contraction.
Native reductions use Neumaier compensation. Python uses math.fsum. The norm
and cosine scale each input by its largest absolute value before squaring.
The cosine rejects a zero vector and clamps last-bit excursions to [-1, 1].
Log-sum-exp and softmax shift by the maximum. Underflow to zero is possible
for small probabilities, products, deviations or normalized components.

Products and intermediate dot sums can overflow even if exact cancellation
would later yield a representable answer. The unscaled L2 result or M2 may
also overflow. Such calls can fail. Widely separated magnitudes and cancellation
can degrade accuracy. A summary merged in a different order can change the
last bits or lose precision for a large offset with tiny variation. These are
floating-point estimates. Reproducibility is tolerance-based across platforms.

## Verification and measurements

Use Make, Python, C and C++ compilers in a POSIX shell. The Linux GCC-compatible
sanitizer target is optional. The executables in build are test drivers.

~~~sh
make test
make bench
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 make sanitize
make clean
~~~

The test-only interchange uses one ASCII line per fixture with n, n elements
of x and n of y, separated by spaces. The fixture drivers expect finite
values and n between 2 and 128. They emit 17-significant-digit numbers in
the order dot, norm, cosine, log-sum-exp, mean, population variance, sample
variance, merged mean, merged population variance and n probabilities.

Normal and AddressSanitizer/UndefinedBehaviorSanitizer runs passed 9,738 scalar
checks per run across 126 input pairs and three languages. Leak checking was
disabled under tracing. The independent Python Decimal calculation used 80
digits for ordinary inputs and 420 digits for extreme values. The suite uses
relative and absolute tolerances of 2e-12 on these fixtures. It also checks
probability sums, cancellation, scaled tiny and extreme norms, rejected
nonfinite data, invalid lengths, count limits and unchanged state on overflow.
These measurements do not provide a uniform error bound.

A Linux x86-64 benchmark with GCC/G++ 14.2 at -O2 and Python 3.12 ran three
rounds of 4,000 vector pairs, each of length 128. Median throughput was 74,242
pairs/s in C, 74,353 in C++ and 1,584 in Python. Each pair included all five
vector operations and both sequential and merged summaries. Native timings
include process launch. Python ran in the benchmark driver. These observations
reflect the specific implementations, allocations and test host.
