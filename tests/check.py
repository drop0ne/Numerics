"""Compare three standalone implementations with a high-precision Decimal oracle."""
from decimal import Decimal as D, localcontext
from itertools import repeat
import math
from pathlib import Path
from random import Random
import statistics
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import numerics as nm

NATIVE = {"C": ROOT / "build" / "check-c", "C++": ROOT / "build" / "check-cpp"}


def compute(x, y):
    full, left, right = nm.Moments(), nm.Moments(), nm.Moments()
    for i, value in enumerate(x):
        full.add(value)
        (left if i < len(x) // 2 else right).add(value)
    left.merge(right)
    return [nm.dot(x, y), nm.norm(x), nm.cosine(x, y), nm.logsumexp(x),
            full.mean, full.variance(), full.variance(True), left.mean, left.variance(),
            *nm.softmax(x)]


def oracle(xs, ys):
    with localcontext() as ctx:
        ctx.prec = 420 if max(map(abs, xs + ys)) > 1e100 else 80
        x, y = list(map(D, xs)), list(map(D, ys))
        dot = sum(a * b for a, b in zip(x, y))
        norm = sum(a * a for a in x).sqrt()
        cosine = dot / (norm * sum(b * b for b in y).sqrt())
        m = max(x)
        weights = [(a - m).exp() for a in x]
        total = sum(weights)
        lse = m + total.ln()
        mean = sum(x) / len(x)
        q = sum((a - mean) ** 2 for a in x)
        pop = q / len(x)
        return [float(v) for v in (dot, norm, cosine, lse, mean, pop, q / (len(x) - 1),
                                   mean, pop, *(w / total for w in weights))]


def fixtures():
    yield [3., 4.], [1., -2.]
    yield [1., 1.], [2., 2.]
    yield [1000., 1000., 999.], [-4., 6., 0.]
    yield [-10000., -10001., -10002.], [2., 2., 1.]
    yield [1e150, -1e150], [1e-150, 1e-150]
    yield [1e-150, -1e-150], [1e150, 1e150]
    rng = Random(272)
    for _ in range(120):
        n = rng.randrange(2, 33)
        yield ([rng.uniform(-100, 100) for _ in range(n)],
               [rng.uniform(-100, 100) for _ in range(n)])


class Tests(unittest.TestCase):
    def test_interop_and_oracle(self):
        pairs = list(fixtures())
        source = "".join(f"{len(x)} " + " ".join(map(str, x + y)) + "\n" for x, y in pairs)
        rows = {"Python": [compute(x, y) for x, y in pairs]}
        for name, cmd in NATIVE.items():
            res = subprocess.run([cmd], input=source, capture_output=True, text=True,
                                 check=True, timeout=30)
            self.assertEqual(res.stderr, "")
            rows[name] = [list(map(float, line.split())) for line in res.stdout.splitlines()]
            self.assertEqual(len(rows[name]), len(pairs))
        checks = 0
        for i, (x, y) in enumerate(pairs):
            wanted = oracle(x, y)
            for name, values in rows.items():
                got = values[i]
                self.assertEqual(len(got), len(wanted))
                for col, (a, b) in enumerate(zip(got, wanted)):
                    self.assertTrue(math.isclose(a, b, rel_tol=2e-12, abs_tol=2e-12),
                                    (name, i, col, a, b))
                    self.assertTrue(math.isclose(a, rows["Python"][i][col],
                                                 rel_tol=2e-12, abs_tol=2e-12))
                    checks += 1
                self.assertTrue(all(0 <= q <= 1 for q in got[9:]))
                self.assertAlmostEqual(math.fsum(got[9:]), 1, places=14)
        print(f"{len(pairs)} input pairs, {checks} scalar comparisons to Decimal")

    def test_boundaries(self):
        huge = sys.float_info.max
        self.assertEqual(nm.dot([1e16, 1, -1e16], [1, 1, 1]), 1)
        self.assertEqual(nm.norm([0]), 0)
        self.assertTrue(math.isclose(nm.norm([3e-300, 4e-300]), 5e-300, rel_tol=1e-14))
        self.assertEqual(nm.cosine([huge] * 2, [huge] * 2), 1)
        self.assertEqual(nm.softmax([huge, -huge]), [1, 0])
        self.assertEqual(nm.logsumexp([huge, -huge]), huge)
        for f, args, error in [
            (nm.norm, ([],), ValueError), (nm.norm, ([True],), TypeError),
            (nm.norm, ([huge] * 2,), OverflowError),
            (nm.dot, ([1], [1, 2]), ValueError),
            (nm.dot, ([huge], [huge]), OverflowError),
            (nm.cosine, ([0], [1]), ValueError),
            (nm.softmax, ([1, math.inf],), ValueError),
            (nm.logsumexp, ([math.nan],), ValueError),
            (nm.norm, (repeat(0.0),), ValueError),
        ]:
            with self.assertRaises(error):
                f(*args)
        s = nm.Moments()
        with self.assertRaises(ValueError):
            _ = s.mean
        with self.assertRaises(ValueError):
            s.add(math.nan)
        s.add(huge)
        with self.assertRaises(ValueError):
            s.variance(True)
        with self.assertRaises(OverflowError):
            s.add(-huge)
        self.assertEqual((s.count, s.mean), (1, huge))
        for _ in range(53):
            s.merge(s)
        with self.assertRaises(ValueError):
            s.add(0)
        self.assertEqual(s.count, nm.MAX_COUNT)


def bench():
    def py():
        x, y = list(range(1, 129)), list(range(128, 0, -1))
        checksum = 0.0
        for j in range(4000):
            x[0] = 1 + j % 17
            values = compute(x, y)
            checksum += sum(values[:9]) + values[9 + j % 128]
        return checksum

    expected = None
    for label in ["Python", *NATIVE]:
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            if label == "Python":
                value = py()
            else:
                value = float(subprocess.check_output([NATIVE[label], "--bench"], timeout=30))
            samples.append(time.perf_counter() - start)
            if expected is None:
                expected = value
            if not math.isclose(value, expected, rel_tol=1e-12):
                raise AssertionError((label, value, expected))
        elapsed = statistics.median(samples)
        print(f"{label}: {elapsed:.4f} s {4000/elapsed:.0f} vector pairs/s")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        bench()
    else:
        unittest.main(verbosity=2)
