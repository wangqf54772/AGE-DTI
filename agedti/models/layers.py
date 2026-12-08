from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_batchnorm: bool = False,
        final_norm: bool = False,
    ):
        super().__init__()
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        layers = []
        act_layer = nn.GELU if activation.lower() == "gelu" else nn.ReLU
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            is_last = i == len(dims) - 2
            if not is_last:
                if use_batchnorm:
                    layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(act_layer())
                layers.append(nn.Dropout(dropout))
            elif final_norm:
                layers.append(nn.LayerNorm(dims[i + 1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def normalized_edge_propagation(
    x: torch.Tensor,
    edge_index: torch.LongTensor,
    num_nodes: int,
    edge_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric normalized propagation: D^{-1/2} A D^{-1/2} X.

    edge_index follows PyG convention: shape [2, num_edges], source -> target.
    """
    if edge_index.numel() == 0:
        return torch.zeros_like(x)
    src, dst = edge_index[0], edge_index[1]
    if edge_weight is None:
        edge_weight = torch.ones(src.size(0), dtype=x.dtype, device=x.device)
    else:
        edge_weight = edge_weight.to(device=x.device, dtype=x.dtype)

    deg = torch.zeros(num_nodes, dtype=x.dtype, device=x.device)
    deg.index_add_(0, dst, edge_weight)
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    norm = deg_inv_sqrt[src] * edge_weight * deg_inv_sqrt[dst]

    out = torch.zeros_like(x)
    out.index_add_(0, dst, x[src] * norm.unsqueeze(-1))
    return out


def multi_positive_contrastive_loss(
    drug_emb: torch.Tensor,
    target_emb: torch.Tensor,
    positive_pairs: torch.LongTensor,
    temperature: torch.Tensor | float,
    batch_drugs: torch.LongTensor | None = None,
    batch_targets: torch.LongTensor | None = None,
) -> torch.Tensor:
    """Many-to-many DTI contrastive alignment within the current mini-batch."""
    if positive_pairs is None or positive_pairs.numel() == 0:
        return drug_emb.new_tensor(0.0)

    positive_pairs = positive_pairs.long().to(drug_emb.device)
    if batch_drugs is None:
        batch_drugs = positive_pairs[:, 0]
    if batch_targets is None:
        batch_targets = positive_pairs[:, 1]
    unique_d = torch.unique(batch_drugs.long().to(drug_emb.device), sorted=True)
    unique_t = torch.unique(batch_targets.long().to(drug_emb.device), sorted=True)
    if unique_d.numel() == 0 or unique_t.numel() == 0:
        return drug_emb.new_tensor(0.0)

    d = F.normalize(drug_emb[unique_d], dim=-1)
    t = F.normalize(target_emb[unique_t], dim=-1)
    if isinstance(temperature, torch.Tensor):
        temp = temperature.clamp(min=1e-4, max=10.0)
    else:
        temp = max(float(temperature), 1e-4)
    logits = d @ t.t() / temp

    d_pos = torch.searchsorted(unique_d, positive_pairs[:, 0].contiguous())
    t_pos = torch.searchsorted(unique_t, positive_pairs[:, 1].contiguous())
    valid = (d_pos < unique_d.numel()) & (t_pos < unique_t.numel())
    valid = valid & (unique_d[d_pos.clamp(max=unique_d.numel() - 1)] == positive_pairs[:, 0])
    valid = valid & (unique_t[t_pos.clamp(max=unique_t.numel() - 1)] == positive_pairs[:, 1])
    if not bool(valid.any()):
        return drug_emb.new_tensor(0.0)

    pos_mask = torch.zeros_like(logits, dtype=torch.bool)
    pos_mask[d_pos[valid], t_pos[valid]] = True

    row_has_pos = pos_mask.any(dim=1)
    logits_dt = logits[row_has_pos]
    mask_dt = pos_mask[row_has_pos]
    numerator_dt = torch.logsumexp(logits_dt.masked_fill(~mask_dt, -1e9), dim=1)
    denominator_dt = torch.logsumexp(logits_dt, dim=1)
    loss_dt = -(numerator_dt - denominator_dt).mean() if logits_dt.numel() > 0 else drug_emb.new_tensor(0.0)

    logits_td = logits.t()
    mask_td = pos_mask.t()
    row_has_pos = mask_td.any(dim=1)
    logits_td2 = logits_td[row_has_pos]
    mask_td2 = mask_td[row_has_pos]
    numerator_td = torch.logsumexp(logits_td2.masked_fill(~mask_td2, -1e9), dim=1)
    denominator_td = torch.logsumexp(logits_td2, dim=1)
    loss_td = -(numerator_td - denominator_td).mean() if logits_td2.numel() > 0 else drug_emb.new_tensor(0.0)
    return 0.5 * (loss_dt + loss_td)
