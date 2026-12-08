"""Benchmark: print decision quality and artifact size with threshold verdicts.

--scale small uses a routine-size workload, --scale large uses a much bigger one;
Both scales apply the same thresholds as the acceptance tests.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import schedfit as mod  # noqa: E402

TITLE = "sec19-scheduler-makespan-fairness"
QUALITY_MIN = 0.88
SIZE_MAX = 224
_D = 3
_K = 8
_SEED = 20001

_PRIMARY = (
    (0.7695, 0.6027, 0.1134),
    (0.5381, 0.2803, 0.3670),
    (0.3862, 0.8596, 0.3093),
    (0.4423, 0.0565, 0.4877),
    (0.2919, 0.9722, 0.7720),
    (0.5307, 0.6616, 0.4889),
    (0.2243, 0.7539, 0.7626),
    (0.9621, 0.7623, 0.7400),
)
_SECONDARY = (
    (0.6061, 0.3963, 0.2954),
    (0.5375, 0.3273, 0.6836),
    (0.1234, 0.7470, 0.1655),
    (0.3727, 0.2505, 0.2429),
    (0.4975, 0.7572, 0.8902),
    (0.5299, 0.3626, 0.6027),
    (0.0419, 0.5141, 0.8706),
    (0.7701, 0.5817, 0.5584),
)
_WEIGHTS = (0.62, 0.38)
_COMBO = "sum"
_JITTER = 0.020

_SCALES = {
    "small": dict(n_train=40, n_query=40),
    "large": dict(n_train=600, n_query=120),
}


def _u(seed, salt):
    x = (int(seed) * 0x9E3779B1 + int(salt) * 0x85EBCA6B + 0x7F4A7C15) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0x27D4EB2F) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x2545F491) & 0xFFFFFFFF
    return (x >> 8) / 16777216.0


def _cost(inst, action):
    feats = inst["f"]
    first = _WEIGHTS[0] * sum((feats[j] - _PRIMARY[action][j]) ** 2 for j in range(_D))
    second = _WEIGHTS[1] * sum((feats[j] - _SECONDARY[action][j]) ** 2 for j in range(_D))
    total = (first if first > second else second) if _COMBO == "max" else first + second
    return total + _JITTER * _u(inst["k"], action)


def _best(inst):
    return min(range(_K), key=lambda a: (_cost(inst, a), a))


def _gain(inst, action):
    costs = [_cost(inst, a) for a in range(_K)]
    low = min(costs)
    high = max(costs)
    span = high - low
    if span < 1e-9:
        return 1.0 if costs[action] <= low + 1e-9 else 0.0
    return max(0.0, min(1.0, (high - costs[action]) / span))


def _workload(scale):
    cfg = _SCALES[scale]
    rng = random.Random(_SEED + (0 if scale == "small" else 1))
    samples = []
    for i in range(cfg["n_train"]):
        inst = {"k": i + 1, "f": [round(rng.random(), 6) for _ in range(_D)]}
        samples.append({"f": list(inst["f"]), "a": int(_best(inst))})
    queries = [
        {"k": cfg["n_train"] + 1 + i, "f": [round(rng.random(), 6) for _ in range(_D)]}
        for i in range(cfg["n_query"])
    ]
    return samples, queries


def run(scale):
    samples, queries = _workload(scale)
    model = mod.fit(samples)
    data = mod.serialize(model)
    restored = mod.deserialize(bytes(data))
    preds = mod.score(restored, queries)
    hits = 0.0
    for inst, action in zip(queries, preds):
        hits += _gain(inst, int(action))
    return hits / len(queries), len(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description="quality and size benchmark: " + TITLE)
    parser.add_argument("--scale", choices=sorted(_SCALES), default="small")
    args = parser.parse_args(argv)
    quality, size = run(args.scale)
    ok_quality = quality >= QUALITY_MIN
    ok_size = size <= SIZE_MAX
    print("%s scale=%s quality=%.4f (min %.2f) size=%d bytes (max %d)"
          % (TITLE, args.scale, quality, QUALITY_MIN, size, SIZE_MAX))
    print("quality=%s size=%s verdict=%s"
          % ("PASS" if ok_quality else "FAIL", "PASS" if ok_size else "FAIL",
             "PASS" if ok_quality and ok_size else "FAIL"))
    return 0 if ok_quality and ok_size else 1


if __name__ == "__main__":
    sys.exit(main())