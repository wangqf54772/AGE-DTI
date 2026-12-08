from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np

Pair = Tuple[int, int]


@dataclass
class SplitResult:
    train_pos: np.ndarray
    val_pos: np.ndarray
    test_pos: np.ndarray
    allowed: Dict[str, Dict[str, Set[int]]]
    meta: Dict[str, object]


def _as_pair_array(pairs: Iterable[Pair]) -> np.ndarray:
    arr = np.asarray(list(pairs), dtype=np.int64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    return arr.reshape(-1, 2)


def _shuffle_split_indices(n: int, val_ratio: float, test_ratio: float, rng) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    test_idx = idx[:n_test]
    val_idx = idx[n_test : n_test + n_val]
    train_idx = idx[n_test + n_val :]
    return train_idx, val_idx, test_idx


def _make_allowed_from_pairs(pairs: np.ndarray, all_drugs: Set[int], all_targets: Set[int]) -> Dict[str, Set[int]]:
    if len(pairs) == 0:
        return {"drugs": set(), "targets": set()}
    return {"drugs": set(map(int, pairs[:, 0])), "targets": set(map(int, pairs[:, 1]))}


def split_positive_pairs(
    pos_pairs: np.ndarray,
    num_drugs: int,
    num_targets: int,
    split_type: str = "random",
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> SplitResult:
    """Split positive DTI pairs.

    Supported split types:
        random: pair-level random split.
        cold_drug: validation/test drugs are unseen in train.
        cold_target: validation/test targets are unseen in train.
        cold_both: validation/test pairs contain drugs and targets unseen in train.
    """
    rng = np.random.default_rng(seed)
    pos_pairs = np.asarray(pos_pairs, dtype=np.int64).reshape(-1, 2)
    all_drugs = set(range(num_drugs))
    all_targets = set(range(num_targets))
    split_type = split_type.lower()

    if split_type in ["random", "warm", "pair"]:
        tr, va, te = _shuffle_split_indices(len(pos_pairs), val_ratio, test_ratio, rng)
        train_pos, val_pos, test_pos = pos_pairs[tr], pos_pairs[va], pos_pairs[te]
        allowed = {
            "train": {"drugs": all_drugs, "targets": all_targets},
            "valid": {"drugs": all_drugs, "targets": all_targets},
            "test": {"drugs": all_drugs, "targets": all_targets},
        }
        return SplitResult(train_pos, val_pos, test_pos, allowed, {"split_type": split_type})

    if split_type == "cold_drug":
        unique_drugs = np.asarray(sorted(set(map(int, pos_pairs[:, 0]))), dtype=np.int64)
        tr_d_idx, va_d_idx, te_d_idx = _shuffle_split_indices(len(unique_drugs), val_ratio, test_ratio, rng)
        val_drugs = set(map(int, unique_drugs[va_d_idx]))
        test_drugs = set(map(int, unique_drugs[te_d_idx]))
        train_drugs = set(map(int, unique_drugs[tr_d_idx]))
        train_pos = pos_pairs[np.isin(pos_pairs[:, 0], list(train_drugs))]
        val_pos = pos_pairs[np.isin(pos_pairs[:, 0], list(val_drugs))]
        test_pos = pos_pairs[np.isin(pos_pairs[:, 0], list(test_drugs))]
        allowed = {
            "train": {"drugs": train_drugs, "targets": all_targets},
            "valid": {"drugs": val_drugs, "targets": all_targets},
            "test": {"drugs": test_drugs, "targets": all_targets},
        }
        return SplitResult(train_pos, val_pos, test_pos, allowed, {"split_type": split_type})

    if split_type == "cold_target":
        unique_targets = np.asarray(sorted(set(map(int, pos_pairs[:, 1]))), dtype=np.int64)
        tr_t_idx, va_t_idx, te_t_idx = _shuffle_split_indices(len(unique_targets), val_ratio, test_ratio, rng)
        val_targets = set(map(int, unique_targets[va_t_idx]))
        test_targets = set(map(int, unique_targets[te_t_idx]))
        train_targets = set(map(int, unique_targets[tr_t_idx]))
        train_pos = pos_pairs[np.isin(pos_pairs[:, 1], list(train_targets))]
        val_pos = pos_pairs[np.isin(pos_pairs[:, 1], list(val_targets))]
        test_pos = pos_pairs[np.isin(pos_pairs[:, 1], list(test_targets))]
        allowed = {
            "train": {"drugs": all_drugs, "targets": train_targets},
            "valid": {"drugs": all_drugs, "targets": val_targets},
            "test": {"drugs": all_drugs, "targets": test_targets},
        }
        return SplitResult(train_pos, val_pos, test_pos, allowed, {"split_type": split_type})

    if split_type == "cold_both":
        # Edge-anchored protocol: choose held-out seed positives, then hold out
        # all drugs and targets touched by those seed positives. This makes test
        # nodes unseen on both sides while avoiding empty test sets on sparse graphs.
        idx = np.arange(len(pos_pairs))
        rng.shuffle(idx)
        n_test_seed = max(1, int(round(len(pos_pairs) * test_ratio)))
        test_seed = pos_pairs[idx[:n_test_seed]]
        test_drugs = set(map(int, test_seed[:, 0]))
        test_targets = set(map(int, test_seed[:, 1]))
        test_mask = np.isin(pos_pairs[:, 0], list(test_drugs)) & np.isin(pos_pairs[:, 1], list(test_targets))
        test_pos = pos_pairs[test_mask]

        remain = pos_pairs[~(np.isin(pos_pairs[:, 0], list(test_drugs)) | np.isin(pos_pairs[:, 1], list(test_targets)))]
        if len(remain) == 0:
            raise ValueError("cold_both split removed all training candidates. Reduce test_ratio.")
        idx2 = np.arange(len(remain))
        rng.shuffle(idx2)
        n_val_seed = max(1, int(round(len(pos_pairs) * val_ratio)))
        val_seed = remain[idx2[: min(n_val_seed, len(remain))]]
        val_drugs = set(map(int, val_seed[:, 0]))
        val_targets = set(map(int, val_seed[:, 1]))
        val_mask_remain = np.isin(remain[:, 0], list(val_drugs)) & np.isin(remain[:, 1], list(val_targets))
        val_pos = remain[val_mask_remain]
        train_pos = remain[~(np.isin(remain[:, 0], list(val_drugs)) | np.isin(remain[:, 1], list(val_targets)))]

        train_drugs = set(range(num_drugs)) - test_drugs - val_drugs
        train_targets = set(range(num_targets)) - test_targets - val_targets
        allowed = {
            "train": {"drugs": train_drugs, "targets": train_targets},
            "valid": {"drugs": val_drugs, "targets": val_targets},
            "test": {"drugs": test_drugs, "targets": test_targets},
        }
        if len(train_pos) == 0 or len(val_pos) == 0 or len(test_pos) == 0:
            raise ValueError(
                f"cold_both produced an empty split: train={len(train_pos)}, valid={len(val_pos)}, test={len(test_pos)}. "
                "Try random/cold_drug/cold_target first or adjust ratios."
            )
        return SplitResult(train_pos, val_pos, test_pos, allowed, {"split_type": split_type})

    raise ValueError(f"Unknown split_type={split_type}")


def subset_pairs_by_allowed(pairs: np.ndarray, allowed_drugs: Set[int], allowed_targets: Set[int]) -> np.ndarray:
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs) == 0:
        return np.empty((0, 2), dtype=np.int64)
    mask = np.isin(pairs[:, 0], list(allowed_drugs)) & np.isin(pairs[:, 1], list(allowed_targets))
    return pairs[mask]
