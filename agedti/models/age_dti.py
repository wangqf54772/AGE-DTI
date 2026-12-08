from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP, multi_positive_contrastive_loss, normalized_edge_propagation
from .state_evolution import StateEvolution


class AGEDTI(nn.Module):
    """AGE-DTI model: semantic alignment, multi-hop evidence evolution, and pair-conditioned selection."""

    def __init__(
        self,
        drug_in_dim: int,
        target_in_dim: int,
        num_drugs: int,
        num_targets: int,
        hidden_dim: int = 256,
        num_hops: int = 3,
        state_type: str = "gru",
        dropout: float = 0.1,
        mlp_layers: int = 2,
        align_temperature: float = 0.07,
    ):
        super().__init__()
        self.num_drugs = num_drugs
        self.num_targets = num_targets
        self.hidden_dim = hidden_dim
        self.num_hops = num_hops

        enc_hidden = [hidden_dim] * max(0, mlp_layers - 1)
        self.drug_encoder = MLP(drug_in_dim, enc_hidden, hidden_dim, dropout=dropout, final_norm=True)
        self.target_encoder = MLP(target_in_dim, enc_hidden, hidden_dim, dropout=dropout, final_norm=True)

        self.state_evolution = StateEvolution(
            hidden_dim=hidden_dim,
            num_hops=num_hops,
            state_type=state_type,
            dropout=dropout,
        )

        # target-conditioned drug-side hop selection
        self.q_t_to_d = nn.Linear(hidden_dim, hidden_dim)
        self.k_d = nn.Linear(hidden_dim, hidden_dim)

        # drug-conditioned target-side hop selection
        self.q_d_to_t = nn.Linear(hidden_dim, hidden_dim)
        self.k_t = nn.Linear(hidden_dim, hidden_dim)

        self.predictor = MLP(
            in_dim=hidden_dim * 4,
            hidden_dims=[hidden_dim, hidden_dim // 2],
            out_dim=1,
            dropout=dropout,
            final_norm=False,
        )

        # Learnable log temperature keeps the value positive after exp.
        self.log_temperature = nn.Parameter(torch.tensor(math.log(align_temperature), dtype=torch.float32))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def encode_attributes(self, drug_x: torch.Tensor, target_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_d = self.drug_encoder(drug_x)
        q_t = self.target_encoder(target_x)
        q_d = F.normalize(q_d, dim=-1)
        q_t = F.normalize(q_t, dim=-1)
        return q_d, q_t

    def build_hop_sequence(self, h0: torch.Tensor, edge_index: torch.LongTensor) -> torch.Tensor:
        num_nodes = h0.size(0)
        hops = [h0]
        cur = h0
        for _ in range(self.num_hops):
            cur = normalized_edge_propagation(cur, edge_index=edge_index, num_nodes=num_nodes)
            hops.append(cur)
        return torch.stack(hops, dim=1)  # [N, L+1, H]

    def forward_all_nodes(self, drug_x: torch.Tensor, target_x: torch.Tensor, edge_index: torch.LongTensor) -> Dict[str, torch.Tensor]:
        q_d, q_t = self.encode_attributes(drug_x, target_x)
        h0 = torch.cat([q_d, q_t], dim=0)
        hop_seq = self.build_hop_sequence(h0, edge_index)
        states = self.state_evolution(hop_seq)
        return {"q_d": q_d, "q_t": q_t, "hop_seq": hop_seq, "states": states}

    def pair_conditioned_select(
        self,
        states: torch.Tensor,
        q_d: torch.Tensor,
        q_t: torch.Tensor,
        drug_idx: torch.LongTensor,
        target_idx: torch.LongTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        drug_states = states[drug_idx]  # [B, L+1, H]
        target_states = states[self.num_drugs + target_idx]

        target_query = self.q_t_to_d(q_t[target_idx]).unsqueeze(1)  # [B,1,H]
        drug_keys = self.k_d(drug_states)  # [B,L+1,H]
        logits_d = (target_query * drug_keys).sum(dim=-1) / math.sqrt(self.hidden_dim)
        alpha = torch.softmax(logits_d, dim=-1)
        h_d = (alpha.unsqueeze(-1) * drug_states).sum(dim=1)

        drug_query = self.q_d_to_t(q_d[drug_idx]).unsqueeze(1)
        target_keys = self.k_t(target_states)
        logits_t = (drug_query * target_keys).sum(dim=-1) / math.sqrt(self.hidden_dim)
        beta = torch.softmax(logits_t, dim=-1)
        h_t = (beta.unsqueeze(-1) * target_states).sum(dim=1)

        return h_d, h_t, alpha, beta

    def predict_from_pair_representations(self, h_d: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        pair_repr = torch.cat([h_d, h_t, h_d * h_t, torch.abs(h_d - h_t)], dim=-1)
        return self.predictor(pair_repr).squeeze(-1)

    def forward(
        self,
        drug_x: torch.Tensor,
        target_x: torch.Tensor,
        edge_index: torch.LongTensor,
        drug_idx: torch.LongTensor,
        target_idx: torch.LongTensor,
        positive_pairs_for_align: Optional[torch.LongTensor] = None,
    ) -> Dict[str, torch.Tensor]:
        all_out = self.forward_all_nodes(drug_x, target_x, edge_index)
        h_d, h_t, alpha, beta = self.pair_conditioned_select(
            all_out["states"], all_out["q_d"], all_out["q_t"], drug_idx, target_idx
        )
        logits = self.predict_from_pair_representations(h_d, h_t)
        align_loss = multi_positive_contrastive_loss(
            all_out["q_d"],
            all_out["q_t"],
            positive_pairs_for_align,
            self.temperature,
            batch_drugs=drug_idx,
            batch_targets=target_idx,
        )
        return {
            "logits": logits,
            "align_loss": align_loss,
            "alpha": alpha,
            "beta": beta,
            "temperature": self.temperature.detach(),
        }
