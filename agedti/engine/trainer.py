from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from agedti.data.dataset import DTIExperimentData, PairDataset, prepare_dti_data
from agedti.models import AGEDTI
from agedti.utils.logger import setup_logger
from agedti.utils.metrics import binary_classification_metrics, format_metrics, select_best_threshold_by_f1
from agedti.utils.seed import get_device, set_seed


def _batch_positive_pairs(drug_idx: torch.Tensor, target_idx: torch.Tensor, labels: torch.Tensor) -> torch.LongTensor:
    mask = labels > 0.5
    if mask.sum() == 0:
        return torch.empty((0, 2), dtype=torch.long, device=drug_idx.device)
    return torch.stack([drug_idx[mask], target_idx[mask]], dim=1).long()


def build_model(data: DTIExperimentData, cfg) -> AGEDTI:
    return AGEDTI(
        drug_in_dim=data.drug_x.size(1),
        target_in_dim=data.target_x.size(1),
        num_drugs=data.num_drugs,
        num_targets=data.num_targets,
        hidden_dim=int(cfg.model.get("hidden_dim", 256)),
        num_hops=int(cfg.model.get("num_hops", 3)),
        state_type=str(cfg.model.get("state_type", "gru")),
        dropout=float(cfg.model.get("dropout", 0.1)),
        mlp_layers=int(cfg.model.get("mlp_layers", 2)),
        align_temperature=float(cfg.model.get("align_temperature", 0.07)),
    )


@torch.no_grad()
def collect_scores(
    model: AGEDTI,
    data: DTIExperimentData,
    pairs: torch.LongTensor,
    labels: torch.FloatTensor,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(PairDataset(pairs, labels), batch_size=batch_size, shuffle=False, num_workers=0)
    drug_x = data.drug_x.to(device)
    target_x = data.target_x.to(device)
    edge_index = data.edge_index.to(device)

    all_scores, all_labels = [], []
    for d, t, y in loader:
        out = model(
            drug_x=drug_x,
            target_x=target_x,
            edge_index=edge_index,
            drug_idx=d.to(device).long(),
            target_idx=t.to(device).long(),
            positive_pairs_for_align=None,
        )
        all_scores.append(torch.sigmoid(out["logits"]).detach().cpu().numpy())
        all_labels.append(y.numpy())

    return np.concatenate(all_labels, axis=0), np.concatenate(all_scores, axis=0)


@torch.no_grad()
def evaluate_with_validation_threshold(
    model: AGEDTI,
    data: DTIExperimentData,
    batch_size: int,
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[str, float], float]:
    val_y_true, val_y_score = collect_scores(model, data, data.val_pairs, data.val_labels, batch_size, device)
    threshold, val_metrics = select_best_threshold_by_f1(val_y_true, val_y_score)

    test_y_true, test_y_score = collect_scores(model, data, data.test_pairs, data.test_labels, batch_size, device)
    test_metrics = binary_classification_metrics(test_y_true, test_y_score, threshold=threshold)
    val_metrics["threshold"] = float(threshold)
    test_metrics["threshold"] = float(threshold)
    return val_metrics, test_metrics, float(threshold)


def train(cfg) -> Tuple[AGEDTI, DTIExperimentData, Dict[str, float]]:
    set_seed(int(cfg.seed), deterministic=bool(cfg.train.get("deterministic", False)))
    out_dir = Path(cfg.train.get("output_dir", "runs/age_dti"))
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_file=out_dir / "train.log")

    device = get_device(str(cfg.train.get("device", "auto")))
    logger.info(f"Using device: {device}")

    data = prepare_dti_data(cfg)
    with (out_dir / "data_stats.json").open("w", encoding="utf-8") as f:
        json.dump(data.stats, f, indent=2, ensure_ascii=False)

    model = build_model(data, cfg).to(device)
    logger.info(model.__class__.__name__)
    logger.info(f"train_pairs={len(data.train_pairs)}, val_pairs={len(data.val_pairs)}, test_pairs={len(data.test_pairs)}")

    train_loader = DataLoader(
        PairDataset(data.train_pairs, data.train_labels),
        batch_size=int(cfg.train.get("batch_size", 1024)),
        shuffle=True,
        num_workers=int(cfg.train.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.get("lr", 1e-3)),
        weight_decay=float(cfg.train.get("weight_decay", 1e-4)),
    )

    num_pos = float((data.train_labels > 0.5).sum().item())
    num_neg = float((data.train_labels <= 0.5).sum().item())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(num_neg / max(num_pos, 1.0), device=device))

    drug_x = data.drug_x.to(device)
    target_x = data.target_x.to(device)
    edge_index = data.edge_index.to(device)

    best_metric = str(cfg.train.get("monitor", "aupr"))
    best_score = -float("inf")
    best_val_metrics: Dict[str, float] = {}
    best_test_metrics: Dict[str, float] = {}
    bad_epochs = 0

    lambda_align = float(cfg.loss.get("lambda_align", 0.1))
    max_grad_norm = float(cfg.train.get("max_grad_norm", 5.0))
    eval_batch_size = int(cfg.train.get("eval_batch_size", cfg.train.get("batch_size", 1024)))

    for epoch in range(1, int(cfg.train.get("epochs", 200)) + 1):
        model.train()
        losses, cls_losses, align_losses = [], [], []

        for d, t, y in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            d = d.to(device).long()
            t = t.to(device).long()
            y = y.to(device).float()
            pos_pairs = _batch_positive_pairs(d, t, y)

            optimizer.zero_grad(set_to_none=True)
            out = model(drug_x, target_x, edge_index, d, t, positive_pairs_for_align=pos_pairs)
            cls_loss = criterion(out["logits"], y)
            align_loss = out["align_loss"]
            loss = cls_loss + lambda_align * align_loss
            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            losses.append(float(loss.item()))
            cls_losses.append(float(cls_loss.item()))
            align_losses.append(float(align_loss.item()))

        val_metrics, test_metrics, threshold = evaluate_with_validation_threshold(model, data, eval_batch_size, device)
        logger.info(
            f"Epoch {epoch:03d} | loss={np.mean(losses):.4f} | cls={np.mean(cls_losses):.4f} | "
            f"align={np.mean(align_losses):.4f} | threshold={threshold:.6f} | "
            f"valid {format_metrics(val_metrics)} | test {format_metrics(test_metrics)}"
        )

        score = val_metrics.get(best_metric, float("nan"))
        score = -float("inf") if np.isnan(score) else score
        if score > best_score:
            best_score = score
            best_val_metrics = val_metrics
            best_test_metrics = test_metrics
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "cfg": dict(cfg),
                    "data_stats": data.stats,
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "threshold": float(threshold),
                    "epoch": epoch,
                },
                out_dir / "best_model.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= int(cfg.train.get("patience", 30)):
                logger.info(f"Early stopping at epoch {epoch}; best valid {best_metric}={best_score:.4f}")
                break

    with (out_dir / "best_metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"best_val_score": best_score, "valid": best_val_metrics, "test": best_test_metrics}, f, indent=2)

    logger.info(f"Best valid {best_metric}={best_score:.4f}; test {format_metrics(best_test_metrics)}")
    return model, data, best_test_metrics
