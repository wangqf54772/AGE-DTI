# AGE-DTI

This repository contains the main implementation of **AGE-DTI**, an attribute-guided evidence selection framework for generalizable drug--target interaction (DTI) prediction.

## Environment

```bash
pip install -r requirements.txt
```

## Data

The repository supports the two data formats used in the paper.

### 1. Sequence-based datasets (`AttData`)

BindingDB and BioSNAP sequence-style splits are stored as:

```text
AttData/<dataset>/<split>/
  train/samples.csv, train/smiles.csv, train/sequence.csv
  valid/samples.csv, valid/smiles.csv, valid/sequence.csv
  test/samples.csv,  test/smiles.csv,  test/sequence.csv
```

where `<dataset>` is `bindingdb` or `biosnap`, and `<split>` is `random`, `cold`, or `cluster`. These files contain the original positive and negative labels. The code uses these labels directly and does not perform additional negative sampling for `AttData`.

Example:

```bash
python scripts/train.py \
  --data_format esp \
  --data_dir ./AttData/bindingdb \
  --esp_split cold \
  --output_dir ./runs/bindingdb_cold
```

### 2. Graph-based datasets (`GraphData`)

KIBA and graph-version BindingDB are stored as:

```text
GraphData/<dataset>/
  drug.csv    # columns: drugid, smiles
  target.csv  # columns: targetid, fastas or sequence
  dti.csv     # columns: drugid, targetid, label
```

where `<dataset>` is `KIBA` or `BindingDB`. Positive labels should be larger than 0. For graph-based datasets with only observed positive interactions, the code randomly samples negative pairs from unobserved drug--target pairs while avoiding all known positives and cross-split duplicates.

Example:

```bash
python scripts/train.py \
  --data_format standard \
  --data_dir ./GraphData/KIBA \
  --split random \
  --output_dir ./runs/kiba_random
```

## Features

Drug features include Morgan fingerprints, MACCS keys, and molecular descriptors when RDKit is available. Target features support:

- `handcrafted`: amino-acid composition, dipeptide composition, hashed k-mer, and length features;
- `esm2`: mean-pooled ESM-2 protein representations;
- `concat`: handcrafted features concatenated with ESM-2 representations.

The lightweight default configuration uses handcrafted target features. The paper setting uses `concat` target features with pre-extracted or cached ESM-2 representations.

## Training

```bash
python scripts/train.py --config configs/default.yaml
```

Common options:

```bash
python scripts/train.py \
  --data_format standard \
  --data_dir ./GraphData/BindingDB \
  --split random \
  --num_hops 3 \
  --state_type gru \
  --target_feature_type handcrafted \
  --output_dir ./runs/gbd_age_dti
```

Supported state evolution modules are `identity`, `gru`, `transformer`, and `mamba`.

## Outputs

Training writes the following files to `output_dir`:

```text
best_model.pt
best_metrics.json
data_stats.json
train.log
```

The validation set is used to select the classification threshold by F1, and the selected threshold is applied to the test set. Reported metrics include AUC, AUPR, ACC, F1, precision, and recall.
