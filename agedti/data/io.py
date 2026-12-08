from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd


@dataclass
class DTIDataTables:
    drugs: pd.DataFrame
    targets: pd.DataFrame
    dti: pd.DataFrame
    drug_id_col: str
    smiles_col: str
    target_id_col: str
    sequence_col: str
    dti_drug_col: str
    dti_target_col: str
    label_col: str


def _infer_col(columns, candidates, table_name: str) -> str:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(
        f"Cannot infer column for {table_name}. Candidates={candidates}, available={list(columns)}"
    )


def read_dti_tables(
    data_dir: str | Path,
    drug_file: str = "drug.csv",
    target_file: str = "target.csv",
    dti_file: str = "dti.csv",
) -> DTIDataTables:
    """Read the three CSV files used by the project.

    Expected default format:
        drug.csv:   drugid, smiles
        target.csv: targetid, fastas or sequence
        dti.csv:    drugid, targetid, label
    """
    data_dir = Path(data_dir)
    drug_path = data_dir / drug_file
    target_path = data_dir / target_file
    dti_path = data_dir / dti_file
    for p in [drug_path, target_path, dti_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    drugs = pd.read_csv(drug_path)
    targets = pd.read_csv(target_path)
    dti = pd.read_csv(dti_path)

    drug_id_col = _infer_col(drugs.columns, ["drugid", "drug_id", "drug", "id"], "drug id")
    smiles_col = _infer_col(drugs.columns, ["smiles", "SMILES"], "SMILES")
    target_id_col = _infer_col(targets.columns, ["targetid", "target_id", "target", "id"], "target id")
    sequence_col = _infer_col(targets.columns, ["fastas", "fasta", "sequence", "seq"], "target sequence")
    dti_drug_col = _infer_col(dti.columns, ["drugid", "drug_id", "drug"], "DTI drug id")
    dti_target_col = _infer_col(dti.columns, ["targetid", "target_id", "target"], "DTI target id")
    label_col = _infer_col(dti.columns, ["label", "y", "interaction", "affinity"], "DTI label")

    # Use string ids internally to avoid mismatches between numeric and string ids.
    drugs = drugs[[drug_id_col, smiles_col]].drop_duplicates(subset=[drug_id_col]).copy()
    targets = targets[[target_id_col, sequence_col]].drop_duplicates(subset=[target_id_col]).copy()
    dti = dti[[dti_drug_col, dti_target_col, label_col]].copy()

    drugs[drug_id_col] = drugs[drug_id_col].astype(str)
    targets[target_id_col] = targets[target_id_col].astype(str)
    dti[dti_drug_col] = dti[dti_drug_col].astype(str)
    dti[dti_target_col] = dti[dti_target_col].astype(str)
    dti[label_col] = dti[label_col].astype(float)

    # Keep only interactions whose entities appear in the entity tables.
    valid_drugs = set(drugs[drug_id_col])
    valid_targets = set(targets[target_id_col])
    before = len(dti)
    dti = dti[dti[dti_drug_col].isin(valid_drugs) & dti[dti_target_col].isin(valid_targets)].copy()
    after = len(dti)
    if after < before:
        print(f"[WARN] Dropped {before - after} DTI rows with unknown drug/target ids.")

    return DTIDataTables(
        drugs=drugs.reset_index(drop=True),
        targets=targets.reset_index(drop=True),
        dti=dti.reset_index(drop=True),
        drug_id_col=drug_id_col,
        smiles_col=smiles_col,
        target_id_col=target_id_col,
        sequence_col=sequence_col,
        dti_drug_col=dti_drug_col,
        dti_target_col=dti_target_col,
        label_col=label_col,
    )


def summarize_tables(tables: DTIDataTables) -> str:
    label_counts = tables.dti[tables.label_col].value_counts().sort_index().to_dict()
    return (
        f"drugs={len(tables.drugs)}, targets={len(tables.targets)}, "
        f"dti_rows={len(tables.dti)}, label_counts={label_counts}"
    )
