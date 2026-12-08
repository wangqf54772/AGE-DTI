from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def build_dti_edge_index(train_pos_pairs, num_drugs: int, num_targets: int) -> torch.LongTensor:
    """Build an undirected PyG edge_index for the DTI bipartite graph.

    Drug nodes are indexed [0, num_drugs), target nodes are indexed
    [num_drugs, num_drugs + num_targets).
    """
    pairs = torch.as_tensor(train_pos_pairs, dtype=torch.long)
    if pairs.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    d = pairs[:, 0]
    t = pairs[:, 1] + num_drugs
    src = torch.cat([d, t], dim=0)
    dst = torch.cat([t, d], dim=0)
    return torch.stack([src, dst], dim=0).long()


def _topk_similarity_edges(x: torch.Tensor, offset: int, k: int, threshold: float) -> torch.LongTensor:
    if k <= 0 or x.size(0) <= 1:
        return torch.empty((2, 0), dtype=torch.long)
    with torch.no_grad():
        x = F.normalize(x.float(), dim=-1)
        sim = x @ x.t()
        sim.fill_diagonal_(-1.0)
        vals, idx = torch.topk(sim, k=min(k, x.size(0) - 1), dim=1)
        row = torch.arange(x.size(0)).unsqueeze(1).expand_as(idx).reshape(-1)
        col = idx.reshape(-1)
        val = vals.reshape(-1)
        keep = val >= threshold
        row = row[keep] + offset
        col = col[keep] + offset
        if row.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long)
        src = torch.cat([row, col], dim=0)
        dst = torch.cat([col, row], dim=0)
        edges = torch.stack([src, dst], dim=0).long()
        edges = torch.unique(edges, dim=1)
        return edges


def build_attribute_support_edges(
    drug_x: torch.Tensor,
    target_x: torch.Tensor,
    drug_topk: int = 0,
    target_topk: int = 0,
    threshold: float = 0.0,
) -> torch.LongTensor:
    """Construct optional drug-drug and target-target support edges from attributes."""
    dd = _topk_similarity_edges(drug_x, offset=0, k=drug_topk, threshold=threshold)
    tt = _topk_similarity_edges(target_x, offset=drug_x.size(0), k=target_topk, threshold=threshold)
    if dd.numel() == 0 and tt.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    if dd.numel() == 0:
        return tt
    if tt.numel() == 0:
        return dd
    return torch.cat([dd, tt], dim=1)


def merge_edge_indices(*edge_indices: torch.LongTensor) -> torch.LongTensor:
    valid = [e for e in edge_indices if e is not None and e.numel() > 0]
    if not valid:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.unique(torch.cat(valid, dim=1).long(), dim=1)
