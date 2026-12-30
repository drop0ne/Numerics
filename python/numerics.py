"""Bounded binary64 vector operations and mergeable one-pass statistics."""
import math
import sys

if sys.float_info.radix != 2 or sys.float_info.mant_dig != 53 or sys.float_info.max_exp != 1024:
    raise RuntimeError("Numerics requires binary64")

MAX_LENGTH = 1 << 20
MAX_COUNT = 1 << 53


def _number(value):
    if type(value) not in (int, float):
        raise TypeError("expected an integer or float")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("nonfinite input")
    return x


def _vector(data):
    values = []
    for x in data:
        if len(values) == MAX_LENGTH:
            raise ValueError("vector too long")
        values.append(_number(x))
    if not values:
        raise ValueError("empty vector")
    return values


def _pair(x, y):
    a = _vector(x)
    b = a if x is y else _vector(y)
    if len(a) != len(b):
        raise ValueError("unequal lengths")
    return a, b


def _checked(x):
    if not math.isfinite(x):
        raise OverflowError("nonfinite result")
    return x


def dot(x, y):
    a, b = _pair(x, y)
    return _checked(math.fsum(_checked(i * j) for i, j in zip(a, b)))


def norm(x):
    v = _vector(x)
    scale = max(map(abs, v))
    if not scale:
        return 0.0
    return _checked(scale * math.sqrt(math.fsum((a / scale) ** 2 for a in v)))


def cosine(x, y):
    a, b = _pair(x, y)
    sa, sb = max(map(abs, a)), max(map(abs, b))
    if not sa or not sb:
        raise ValueError("zero vector")
    xy = math.fsum((i / sa) * (j / sb) for i, j in zip(a, b))
    xx = math.fsum((i / sa) ** 2 for i in a)
    yy = math.fsum((j / sb) ** 2 for j in b)
    return min(1.0, max(-1.0, xy / math.sqrt(xx * yy)))


def _weights(values):
    v = _vector(values)
    m = max(v)
    for i, x in enumerate(v):
        v[i] = 0.0 if x < 0 and m > sys.float_info.max + x else math.exp(x - m)
    return m, v, math.fsum(v)


def logsumexp(x):
    maximum, _, total = _weights(x)
    return maximum + math.log(total)


def softmax(x):
    _, values, total = _weights(x)
    return [v / total for v in values]


class Moments:
    """Merge disjoint finite observations. Failed operations leave the state intact."""

    __slots__ = ("_count", "_mean", "_m2")

    def __init__(self):
        self._count = 0
        self._mean = self._m2 = 0.0

    @property
    def count(self):
        return self._count

    @property
    def mean(self):
        if not self._count:
            raise ValueError("empty summary")
        return self._mean

    def variance(self, sample=False):
        if type(sample) is not bool:
            raise TypeError("sample must be boolean")
        if self._count <= int(sample):
            raise ValueError("insufficient observations")
        return self._m2 / (self._count - int(sample))

    def _combine(self, n, m, q):
        total = self._count + n
        if total > MAX_COUNT:
            raise ValueError("too many observations")
        if not n:
            return
        if self._count:
            delta = _checked(m - self._mean)
            ratio = n / total
            m = _checked(self._mean + delta * ratio)
            q = _checked((self._m2 + q) + (delta * (self._count * ratio)) * delta)
        self._count, self._mean, self._m2 = total, m, q

    def merge(self, other):
        if not isinstance(other, Moments):
            raise TypeError("expected Moments")
        self._combine(other._count, other._mean, other._m2)

    def add(self, value):
        self._combine(1, _number(value), 0.0)
