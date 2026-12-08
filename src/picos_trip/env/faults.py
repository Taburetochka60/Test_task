from collections import Counter
from random import Random


class FaultInjector:
    """Seeded, per-key failure source: the same seed gives the same failures, whatever the call interleaving."""

    def __init__(self, seed, specs):
        self.seed = seed
        self.specs = specs
        self.calls = Counter()
        self.rngs = {}

    def fail(self, key):
        spec = self.specs.get(key)
        if spec is None:
            return None
        self.calls[key] += 1
        rng = self.rngs.setdefault(key, Random(f"{self.seed}:{key}"))
        if self.calls[key] <= spec.fail_first or rng.random() < spec.probability:
            return spec
        return None
