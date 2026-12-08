from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .features import build_drug_features, build_target_features
from .graph import build_attribute_support_edges, build_dti_edge_index, merge_edge_indices
from .io import DTIDataTables, read_dti_tables, summarize_tables
from .negative_sampling import sample_negative_pairs
from .splits import split_positive_pairs, subset_pairs_by_allowed


@dataclass
class DTIExperimentData:
    drug_x: torch.Tensor
    target_x: torch.Tensor
    edge_index: torch.LongTensor
    train_pairs: torch.LongTensor
    train_labels: torch.FloatTensor
    val_pairs: torch.LongTensor
    val_labels: torch.FloatTensor
    test_pairs: torch.LongTensor
    test_labels: torch.FloatTensor
    train_pos_pairs: torch.LongTensor
    num_drugs: int
    num_targets: int
    drug_id_to_idx: Dict[str, int]
    target_id_to_idx: Dict[str, int]
    idx_to_drug_id: Dict[int, str]
    idx_to_target_id: Dict[int, str]
    stats: Dict[str, object]


class PairDataset(Dataset):
    def __init__(self, pairs: torch.LongTensor, labels: torch.FloatTensor):
        self.pairs = pairs.long()
        self.labels = labels.float()

    def __len__(self) -> int:
        return int(self.pairs.size(0))

    def __getitem__(self, idx: int):
        pair = self.pairs[idx]
        return pair[0], pair[1], self.labels[idx]


def _pairs_and_labels(pos: np.ndarray, neg: np.ndarray, seed: int) -> Tuple[torch.LongTensor, torch.FloatTensor]:
    if len(pos) == 0:
        pos = np.empty((0, 2), dtype=np.int64)
    if len(neg) == 0:
        neg = np.empty((0, 2), dtype=np.int64)
    pairs = np.concatenate([pos, neg], axis=0).astype(np.int64)
    labels = np.concatenate([np.ones(len(pos), dtype=np.float32), np.zeros(len(neg), dtype=np.float32)], axis=0)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    return torch.from_numpy(pairs[idx]).long(), torch.from_numpy(labels[idx]).float()


def _split_existing_negatives(
    neg_pairs: np.ndarray,
    split_allowed,
    split_type: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    neg_pairs = np.asarray(neg_pairs, dtype=np.int64).reshape(-1, 2)
    if len(neg_pairs) == 0:
        empty = np.empty((0, 2), dtype=np.int64)
        return {"train": empty, "valid": empty, "test": empty}

    split_type = split_type.lower()
    if split_type in {"random", "warm", "pair"}:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(neg_pairs))
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_ratio))
        n_val = int(round(len(idx) * val_ratio))
        test_idx = idx[:n_test]
        val_idx = idx[n_test : n_test + n_val]
        train_idx = idx[n_test + n_val :]
        return {
            "train": neg_pairs[train_idx],
            "valid": neg_pairs[val_idx],
            "test": neg_pairs[test_idx],
        }

    out = {}
    used = set()
    for name in ["train", "valid", "test"]:
        cand = subset_pairs_by_allowed(
            neg_pairs,
            split_allowed[name]["drugs"],
            split_allowed[name]["targets"],
        )
        if len(cand) > 0:
            cand = np.asarray([p for p in cand.tolist() if tuple(p) not in used], dtype=np.int64).reshape(-1, 2)
            used.update(map(tuple, cand.tolist()))
        out[name] = cand if len(cand) > 0 else np.empty((0, 2), dtype=np.int64)
    return out


def _safe_name(text: str) -> str:
    keep = []
    for ch in str(text):
        if ch.isalnum() or ch in {"-", "_"}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_")


def target_feature_cache_path(processed_dir: Path, cfg) -> Path:
    feature_type = str(cfg.features.get("target_feature_type", "handcrafted")).lower()
    kmer_bits = int(cfg.features.get("target_kmer_bits", 512))
    if feature_type == "handcrafted":
        return processed_dir / f"target_features_handcrafted_kmer{kmer_bits}.pt"

    model_path = str(cfg.features.get("esm2_model_path", "esm2_t12_35M_UR50D.pt"))
    model_name = _safe_name(Path(model_path).stem)
    layer = int(cfg.features.get("esm2_repr_layer", 12))
    max_len = int(cfg.features.get("esm2_max_len", 1022))
    if feature_type == "esm2":
        return processed_dir / f"target_features_{model_name}_layer{layer}_max{max_len}.pt"
    if feature_type == "concat":
        return processed_dir / f"target_features_handcrafted{kmer_bits}_{model_name}_layer{layer}_max{max_len}.pt"
    raise ValueError("features.target_feature_type must be one of: handcrafted, esm2, concat")


def _build_features_from_lists(
    smiles: List[str],
    sequences: List[str],
    processed_dir: Path,
    cfg,
) -> Tuple[torch.Tensor, torch.Tensor]:
    drug_x = build_drug_features(
        smiles,
        cache_path=processed_dir / f"drug_features_{cfg.features.get('drug_n_bits', 1024)}.pt",
        n_bits=int(cfg.features.get("drug_n_bits", 1024)),
        force_rebuild=bool(cfg.features.get("force_rebuild", False)),
    )
    target_x = build_target_features(
        sequences,
        cache_path=target_feature_cache_path(processed_dir, cfg),
        kmer_bits=int(cfg.features.get("target_kmer_bits", 512)),
        force_rebuild=bool(cfg.features.get("force_rebuild", False)),
        target_feature_type=str(cfg.features.get("target_feature_type", "handcrafted")),
        esm_model_path=cfg.features.get("esm2_model_path", "esm2_t12_35M_UR50D.pt"),
        esm_repr_layer=int(cfg.features.get("esm2_repr_layer", 12)),
        esm_batch_size=int(cfg.features.get("esm2_batch_size", 8)),
        esm_device=str(cfg.features.get("esm2_device", "auto")),
        esm_max_len=int(cfg.features.get("esm2_max_len", 1022)),
        esm_normalize=bool(cfg.features.get("esm2_normalize", True)),
    )
    return drug_x, target_x


# -----------------------------------------------------------------------------
# Standard three-CSV dataset: drug.csv / target.csv / dti.csv
# -----------------------------------------------------------------------------

def _prepare_standard_dti_data(cfg) -> DTIExperimentData:
    data_dir = Path(cfg.data.data_dir)
    processed_cfg = cfg.data.get("processed_dir", None)
    processed_dir = Path(processed_cfg) if processed_cfg else data_dir / "processed_pace"
    processed_dir.mkdir(parents=True, exist_ok=True)

    tables = read_dti_tables(
        data_dir=data_dir,
        drug_file=cfg.data.get("drug_file", "drug.csv"),
        target_file=cfg.data.get("target_file", "target.csv"),
        dti_file=cfg.data.get("dti_file", "dti.csv"),
    )
    print("[DATA]", summarize_tables(tables))

    drug_ids = tables.drugs[tables.drug_id_col].tolist()
    target_ids = tables.targets[tables.target_id_col].tolist()
    drug_id_to_idx = {str(x): i for i, x in enumerate(drug_ids)}
    target_id_to_idx = {str(x): i for i, x in enumerate(target_ids)}
    idx_to_drug_id = {i: str(x) for x, i in drug_id_to_idx.items()}
    idx_to_target_id = {i: str(x) for x, i in target_id_to_idx.items()}

    smiles = tables.drugs[tables.smiles_col].fillna("").astype(str).tolist()
    sequences = tables.targets[tables.sequence_col].fillna("").astype(str).tolist()
    drug_x, target_x = _build_features_from_lists(smiles, sequences, processed_dir, cfg)
    print(f"[FEATURE] drug_x={tuple(drug_x.shape)}, target_x={tuple(target_x.shape)}")

    dti = tables.dti.copy()
    dti["drug_idx"] = dti[tables.dti_drug_col].map(drug_id_to_idx)
    dti["target_idx"] = dti[tables.dti_target_col].map(target_id_to_idx)
    dti = dti.dropna(subset=["drug_idx", "target_idx"])
    dti["drug_idx"] = dti["drug_idx"].astype(int)
    dti["target_idx"] = dti["target_idx"].astype(int)

    label_col = tables.label_col
    pos_df = dti[dti[label_col] > 0]
    neg_df = dti[dti[label_col] <= 0]
    pos_pairs = pos_df[["drug_idx", "target_idx"]].drop_duplicates().to_numpy(dtype=np.int64)
    existing_neg_pairs = neg_df[["drug_idx", "target_idx"]].drop_duplicates().to_numpy(dtype=np.int64)
    positive_set = set(map(tuple, pos_pairs.tolist()))

    split = split_positive_pairs(
        pos_pairs=pos_pairs,
        num_drugs=len(drug_ids),
        num_targets=len(target_ids),
        split_type=str(cfg.split.get("type", "random")),
        val_ratio=float(cfg.split.get("val_ratio", 0.1)),
        test_ratio=float(cfg.split.get("test_ratio", 0.1)),
        seed=int(cfg.seed),
    )
    print(
        f"[SPLIT:pos] train={len(split.train_pos)}, valid={len(split.val_pos)}, test={len(split.test_pos)}, type={cfg.split.get('type', 'random')}"
    )

    neg_ratio = float(cfg.negative_sampling.get("ratio", 1.0))
    split_type = str(cfg.split.get("type", "random"))
    use_existing_neg = bool(cfg.negative_sampling.get("use_existing_if_available", True)) and len(existing_neg_pairs) > 0
    if use_existing_neg:
        neg_split = _split_existing_negatives(
            existing_neg_pairs,
            split.allowed,
            split_type=split_type,
            val_ratio=float(cfg.split.get("val_ratio", 0.1)),
            test_ratio=float(cfg.split.get("test_ratio", 0.1)),
            seed=int(cfg.seed) + 7,
        )
        forbidden = set(map(tuple, existing_neg_pairs.tolist()))
        for name, pos in [("train", split.train_pos), ("valid", split.val_pos), ("test", split.test_pos)]:
            desired = int(round(len(pos) * neg_ratio))
            current = len(neg_split[name])
            if current < desired:
                extra = sample_negative_pairs(
                    desired - current,
                    split.allowed[name]["drugs"],
                    split.allowed[name]["targets"],
                    positive_set=positive_set,
                    forbidden_set=forbidden,
                    seed=int(cfg.seed) + {"train": 11, "valid": 22, "test": 33}[name],
                )
                neg_split[name] = np.concatenate([neg_split[name], extra], axis=0)
                forbidden.update(map(tuple, extra.tolist()))
    else:
        neg_split = {}
        forbidden = set()
        for name, pos in [("train", split.train_pos), ("valid", split.val_pos), ("test", split.test_pos)]:
            desired = int(round(len(pos) * neg_ratio))
            neg_split[name] = sample_negative_pairs(
                desired,
                split.allowed[name]["drugs"],
                split.allowed[name]["targets"],
                positive_set=positive_set,
                forbidden_set=forbidden,
                seed=int(cfg.seed) + {"train": 11, "valid": 22, "test": 33}[name],
            )
            forbidden.update(map(tuple, neg_split[name].tolist()))

    train_pairs, train_labels = _pairs_and_labels(split.train_pos, neg_split["train"], seed=int(cfg.seed) + 101)
    val_pairs, val_labels = _pairs_and_labels(split.val_pos, neg_split["valid"], seed=int(cfg.seed) + 102)
    test_pairs, test_labels = _pairs_and_labels(split.test_pos, neg_split["test"], seed=int(cfg.seed) + 103)

    edge_index = build_dti_edge_index(split.train_pos, num_drugs=len(drug_ids), num_targets=len(target_ids))
    if bool(cfg.graph.get("use_attribute_support", False)):
        support = build_attribute_support_edges(
            drug_x=drug_x,
            target_x=target_x,
            drug_topk=int(cfg.graph.get("drug_topk", 0)),
            target_topk=int(cfg.graph.get("target_topk", 0)),
            threshold=float(cfg.graph.get("support_threshold", 0.0)),
        )
        edge_index = merge_edge_indices(edge_index, support)
        print(f"[GRAPH] attribute support edges={support.size(1)}, merged_edges={edge_index.size(1)}")
    else:
        print(f"[GRAPH] train DTI edges={edge_index.size(1)}")

    stats = {
        "data_format": "standard",
        "tables": summarize_tables(tables),
        "num_drugs": len(drug_ids),
        "num_targets": len(target_ids),
        "num_pos": len(pos_pairs),
        "num_existing_neg": len(existing_neg_pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "train_neg": int(len(neg_split["train"])),
        "val_neg": int(len(neg_split["valid"])),
        "test_neg": int(len(neg_split["test"])),
        "negative_source": "existing" if use_existing_neg else "sampled_unobserved",
        "split_meta": split.meta,
    }

    return DTIExperimentData(
        drug_x=drug_x,
        target_x=target_x,
        edge_index=edge_index,
        train_pairs=train_pairs,
        train_labels=train_labels,
        val_pairs=val_pairs,
        val_labels=val_labels,
        test_pairs=test_pairs,
        test_labels=test_labels,
        train_pos_pairs=torch.from_numpy(split.train_pos).long(),
        num_drugs=len(drug_ids),
        num_targets=len(target_ids),
        drug_id_to_idx=drug_id_to_idx,
        target_id_to_idx=target_id_to_idx,
        idx_to_drug_id=idx_to_drug_id,
        idx_to_target_id=idx_to_target_id,
        stats=stats,
    )


# -----------------------------------------------------------------------------
# ESP-DTI official split format:
# DataESP/<dataset>/<random|cold|cluster>/<train|valid|test>/{samples,smiles,sequence}.csv
# -----------------------------------------------------------------------------

def _read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def _pick_id_col(df: pd.DataFrame, value_col: str) -> str:
    candidates = ["id", "index", "Unnamed: 0"]
    for col in candidates:
        if col in df.columns and col != value_col:
            return col
    for col in df.columns:
        if col != value_col:
            return col
    raise ValueError(f"Cannot infer id column from columns={list(df.columns)}")


def _pick_sample_cols(df: pd.DataFrame) -> Tuple[str, str, str]:
    drug_col = "smiles" if "smiles" in df.columns else None
    target_col = "sequence" if "sequence" in df.columns else None
    label_col = "interactions" if "interactions" in df.columns else None
    if drug_col is None or target_col is None or label_col is None:
        raise ValueError(
            "ESP samples.csv must contain columns smiles, sequence, interactions. "
            f"Got columns={list(df.columns)}"
        )
    return drug_col, target_col, label_col


def _resolve_esp_split_dir(data_dir: Path, cfg) -> Tuple[Path, str]:
    """Accept either DataESP/bindingdb or DataESP/bindingdb/random as data_dir."""
    data_dir = Path(data_dir)
    if all((data_dir / p).exists() for p in ["train", "valid", "test"]):
        return data_dir, data_dir.name

    esp_split = str(cfg.data.get("esp_split", "") or cfg.split.get("type", "random")).lower()
    # allow our previous cold-start names as aliases when using ESP format
    alias = {
        "cold_drug": "cold",
        "cold_target": "cold",
        "cold_both": "cold",
        "cross_domain": "cluster",
        "cross-domain": "cluster",
    }
    esp_split = alias.get(esp_split, esp_split)
    split_dir = data_dir / esp_split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"Cannot find ESP split directory: {split_dir}. "
            "Use --data_dir DataESP/<dataset> --esp_split random/cold/cluster, "
            "or --data_dir DataESP/<dataset>/<split>."
        )
    return split_dir, esp_split


def _part_to_pairs(
    part_dir: Path,
    drug_value_to_idx: Dict[str, int],
    target_value_to_idx: Dict[str, int],
) -> Tuple[torch.LongTensor, torch.FloatTensor, Dict[str, object]]:
    samples = _read_csv_required(part_dir / "samples.csv")
    smiles_df = _read_csv_required(part_dir / "smiles.csv")
    seq_df = _read_csv_required(part_dir / "sequence.csv")

    if "smiles" not in smiles_df.columns or "sequence" not in seq_df.columns:
        raise ValueError(f"ESP smiles.csv needs smiles column and sequence.csv needs sequence column in {part_dir}")

    smiles_id_col = _pick_id_col(smiles_df, "smiles")
    seq_id_col = _pick_id_col(seq_df, "sequence")
    smiles_map = {str(row[smiles_id_col]): str(row["smiles"]) for _, row in smiles_df.iterrows()}
    seq_map = {str(row[seq_id_col]): str(row["sequence"]) for _, row in seq_df.iterrows()}

    d_col, t_col, y_col = _pick_sample_cols(samples)
    records: List[Tuple[int, int, float]] = []
    missing_d = 0
    missing_t = 0
    for _, row in samples.iterrows():
        d_local = str(row[d_col])
        t_local = str(row[t_col])
        if d_local not in smiles_map:
            missing_d += 1
            continue
        if t_local not in seq_map:
            missing_t += 1
            continue
        smi = smiles_map[d_local]
        seq = seq_map[t_local]
        records.append((drug_value_to_idx[smi], target_value_to_idx[seq], float(row[y_col])))

    if not records:
        raise ValueError(f"No valid samples parsed from {part_dir / 'samples.csv'}")
    df = pd.DataFrame(records, columns=["drug_idx", "target_idx", "label"])
    # If duplicated pairs exist, use max label so any known interaction dominates unknown/noninteraction.
    df = df.groupby(["drug_idx", "target_idx"], as_index=False)["label"].max()
    pairs = torch.from_numpy(df[["drug_idx", "target_idx"]].to_numpy(dtype=np.int64)).long()
    labels = torch.from_numpy(df["label"].to_numpy(dtype=np.float32)).float()
    meta = {
        "raw_samples": int(len(samples)),
        "unique_pairs": int(len(df)),
        "positives": int((labels > 0.5).sum().item()),
        "negatives": int((labels <= 0.5).sum().item()),
        "missing_drug_rows": int(missing_d),
        "missing_target_rows": int(missing_t),
        "num_local_drugs": int(len(smiles_df)),
        "num_local_targets": int(len(seq_df)),
    }
    return pairs, labels, meta


def _collect_esp_entities(split_dir: Path) -> Tuple[List[str], List[str], Dict[str, int], Dict[str, int]]:
    drug_values: List[str] = []
    target_values: List[str] = []
    drug_value_to_idx: Dict[str, int] = {}
    target_value_to_idx: Dict[str, int] = {}

    for part in ["train", "valid", "test"]:
        part_dir = split_dir / part
        smiles_df = _read_csv_required(part_dir / "smiles.csv")
        seq_df = _read_csv_required(part_dir / "sequence.csv")
        for smi in smiles_df["smiles"].fillna("").astype(str).tolist():
            if smi not in drug_value_to_idx:
                drug_value_to_idx[smi] = len(drug_values)
                drug_values.append(smi)
        for seq in seq_df["sequence"].fillna("").astype(str).tolist():
            if seq not in target_value_to_idx:
                target_value_to_idx[seq] = len(target_values)
                target_values.append(seq)
    return drug_values, target_values, drug_value_to_idx, target_value_to_idx


def _prepare_esp_dti_data(cfg) -> DTIExperimentData:
    data_dir = Path(cfg.data.data_dir)
    split_dir, split_name = _resolve_esp_split_dir(data_dir, cfg)
    dataset_name = split_dir.parent.name if split_dir.name in {"random", "cold", "cluster"} else split_dir.name

    processed_cfg = cfg.data.get("processed_dir", None)
    if processed_cfg:
        processed_dir = Path(processed_cfg)
    else:
        processed_dir = split_dir / "processed_pace"
    processed_dir.mkdir(parents=True, exist_ok=True)

    drug_values, target_values, drug_value_to_idx, target_value_to_idx = _collect_esp_entities(split_dir)
    print(
        f"[DATA:ESP] dataset={dataset_name}, split={split_name}, drugs={len(drug_values)}, targets={len(target_values)}, dir={split_dir}"
    )

    drug_x, target_x = _build_features_from_lists(drug_values, target_values, processed_dir, cfg)
    print(f"[FEATURE] drug_x={tuple(drug_x.shape)}, target_x={tuple(target_x.shape)}")

    train_pairs, train_labels, train_meta = _part_to_pairs(split_dir / "train", drug_value_to_idx, target_value_to_idx)
    val_pairs, val_labels, val_meta = _part_to_pairs(split_dir / "valid", drug_value_to_idx, target_value_to_idx)
    test_pairs, test_labels, test_meta = _part_to_pairs(split_dir / "test", drug_value_to_idx, target_value_to_idx)

    train_pos_pairs = train_pairs[train_labels > 0.5]
    edge_index = build_dti_edge_index(
        train_pos_pairs.detach().cpu().numpy().astype(np.int64),
        num_drugs=len(drug_values),
        num_targets=len(target_values),
    )
    if bool(cfg.graph.get("use_attribute_support", False)):
        support = build_attribute_support_edges(
            drug_x=drug_x,
            target_x=target_x,
            drug_topk=int(cfg.graph.get("drug_topk", 0)),
            target_topk=int(cfg.graph.get("target_topk", 0)),
            threshold=float(cfg.graph.get("support_threshold", 0.0)),
        )
        edge_index = merge_edge_indices(edge_index, support)
        print(f"[GRAPH] train DTI positive edges={int(train_pos_pairs.size(0)) * 2}, support_edges={support.size(1)}, merged_edges={edge_index.size(1)}")
    else:
        print(f"[GRAPH] train DTI edges={edge_index.size(1)}")

    # Generated IDs keep logs compact. Exact SMILES/sequence strings are also accepted as keys for prediction utilities.
    drug_ids = [f"ESP_D{idx:06d}" for idx in range(len(drug_values))]
    target_ids = [f"ESP_T{idx:06d}" for idx in range(len(target_values))]
    drug_id_to_idx = {drug_ids[i]: i for i in range(len(drug_ids))}
    target_id_to_idx = {target_ids[i]: i for i in range(len(target_ids))}
    # Also allow exact raw attributes as aliases, useful for manual prediction files.
    drug_id_to_idx.update({drug_values[i]: i for i in range(len(drug_values))})
    target_id_to_idx.update({target_values[i]: i for i in range(len(target_values))})
    idx_to_drug_id = {i: drug_ids[i] for i in range(len(drug_ids))}
    idx_to_target_id = {i: target_ids[i] for i in range(len(target_ids))}

    stats = {
        "data_format": "esp",
        "dataset": dataset_name,
        "split": split_name,
        "split_dir": str(split_dir),
        "num_drugs": len(drug_values),
        "num_targets": len(target_values),
        "train": train_meta,
        "valid": val_meta,
        "test": test_meta,
        "train_pairs": int(len(train_pairs)),
        "val_pairs": int(len(val_pairs)),
        "test_pairs": int(len(test_pairs)),
        "num_pos": int((train_labels > 0.5).sum() + (val_labels > 0.5).sum() + (test_labels > 0.5).sum()),
        "num_existing_neg": int((train_labels <= 0.5).sum() + (val_labels <= 0.5).sum() + (test_labels <= 0.5).sum()),
        "note": "ESP format uses official samples.csv labels directly; no extra negative sampling is performed.",
    }

    return DTIExperimentData(
        drug_x=drug_x,
        target_x=target_x,
        edge_index=edge_index,
        train_pairs=train_pairs,
        train_labels=train_labels,
        val_pairs=val_pairs,
        val_labels=val_labels,
        test_pairs=test_pairs,
        test_labels=test_labels,
        train_pos_pairs=train_pos_pairs.long(),
        num_drugs=len(drug_values),
        num_targets=len(target_values),
        drug_id_to_idx=drug_id_to_idx,
        target_id_to_idx=target_id_to_idx,
        idx_to_drug_id=idx_to_drug_id,
        idx_to_target_id=idx_to_target_id,
        stats=stats,
    )


def prepare_dti_data(cfg) -> DTIExperimentData:
    data_format = str(cfg.data.get("format", cfg.data.get("data_format", "standard"))).lower()
    if data_format in {"esp", "esp-dti", "esp_dti"}:
        return _prepare_esp_dti_data(cfg)
    if data_format in {"standard", "csv", "pace"}:
        return _prepare_standard_dti_data(cfg)
    raise ValueError(f"Unknown data.format={data_format}. Use standard or esp.")
