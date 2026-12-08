from __future__ import annotations

from typing import Iterable, Sequence, Set, Tuple

import numpy as np

Pair = Tuple[int, int]


def sample_negative_pairs(
    num_samples: int,
    drug_candidates: Sequence[int],
    target_candidates: Sequence[int],
    positive_set: Set[Pair],
    forbidden_set: Set[Pair] | None = None,
    seed: int = 42,
    max_trials_multiplier: int = 50,
) -> np.ndarray:
    """Sample unknown drug-target pairs as negatives.

    The sampler avoids all known positive pairs and optional forbidden pairs.
    """
    rng = np.random.default_rng(seed)
    drug_candidates = np.asarray(list(drug_candidates), dtype=np.int64)
    target_candidates = np.asarray(list(target_candidates), dtype=np.int64)
    if len(drug_candidates) == 0 or len(target_candidates) == 0:
        raise ValueError("Negative sampling received empty candidate drugs or targets.")

    forbidden = set(positive_set)
    if forbidden_set is not None:
        forbidden |= set(forbidden_set)

    out: Set[Pair] = set()
    max_trials = max(num_samples * max_trials_multiplier, 1000)
    trials = 0
    while len(out) < num_samples and trials < max_trials:
        d = int(rng.choice(drug_candidates))
        t = int(rng.choice(target_candidates))
        p = (d, t)
        if p not in forbidden and p not in out:
            out.add(p)
        trials += 1

    if len(out) < num_samples:
        # Fallback: enumerate feasible pairs. This can be slow for very large datasets,
        # but it avoids silent under-sampling on dense or small candidate spaces.
        for d in drug_candidates.tolist():
            for t in target_candidates.tolist():
                p = (int(d), int(t))
                if p not in forbidden and p not in out:
                    out.add(p)
                    if len(out) >= num_samples:
                        break
            if len(out) >= num_samples:
                break

    if len(out) < num_samples:
        print(f"[WARN] Requested {num_samples} negatives but only sampled {len(out)}.")
    if len(out) == 0:
        return np.empty((0, 2), dtype=np.int64)
    arr = np.asarray(sorted(out), dtype=np.int64)
    rng.shuffle(arr)
    return arr
