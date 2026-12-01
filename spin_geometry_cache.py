"""Exact in-process reuse for support-search geometry on line-search retries."""
from collections import OrderedDict
from time import perf_counter
import numpy as np


def array_key(a):
    return a.shape, a.dtype.str, a.tobytes()


class GeometryCache:
    def __init__(self, calculate, max_bytes=128 * 1024**2):
        self.calculate = calculate
        self.limit = max_bytes
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = 0
        self.compute_seconds = 0.

    def __call__(self, engine, pair, x):
        cid, _, _, source, target, pinball, *_ = pair
        nodes = np.union1d(source, target)
        key = (cid, pinball, array_key(source), array_key(target), array_key(x[nodes]))
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][0].copy()
        self.misses += 1
        start = perf_counter()
        result = self.calculate(engine, pair, x)
        self.compute_seconds += perf_counter() - start
        size = sum(len(part[2]) for part in key[2:]) + sum(a.nbytes for a in result.values())
        if size <= self.limit:
            while self.bytes + size > self.limit:
                _, (_, previous_size) = self.entries.popitem(last=False)
                self.bytes -= previous_size
            for a in result.values():
                a.setflags(write=False)
            self.entries[key] = result.copy(), size
            self.bytes += size
        return result
