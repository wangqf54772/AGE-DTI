from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class PureMambaBlock(nn.Module):
    """A lightweight pure-PyTorch Mamba-style selective SSM block.

    This block is designed for the hop-wise graph evidence sequence used in AGE-DTI.
    It does not depend on mamba-ssm or custom CUDA kernels.

    Input / output shape:
        [batch_size, num_steps, hidden_dim]

    """

    def __init__(
        self,
        hidden_dim: int,
        d_state: int = 16,
        expand: int = 2,
        conv_kernel: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if d_state <= 0:
            raise ValueError("d_state must be positive.")
        if expand <= 0:
            raise ValueError("expand must be positive.")
        if conv_kernel <= 0:
            raise ValueError("conv_kernel must be positive.")

        self.hidden_dim = hidden_dim
        self.d_state = d_state
        self.inner_dim = hidden_dim * expand
        self.conv_kernel = conv_kernel

        # Input projection produces an SSM stream and an output gate stream.
        self.in_proj = nn.Linear(hidden_dim, self.inner_dim * 2, bias=False)

        # Causal depthwise convolution mixes local neighboring hops before SSM.
        self.conv1d = nn.Conv1d(
            in_channels=self.inner_dim,
            out_channels=self.inner_dim,
            kernel_size=conv_kernel,
            groups=self.inner_dim,
            bias=True,
        )
        self.act = nn.SiLU()

        # Generate input-dependent SSM parameters: dt, B, C.
        # dt is expanded to each inner channel; B and C are shared across inner
        # channels for efficiency, which is sufficient for short hop sequences.
        dt_rank = max(4, math.ceil(hidden_dim / 16))
        self.x_proj = nn.Linear(self.inner_dim, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, self.inner_dim, bias=True)

        # Stable diagonal continuous-time dynamics A < 0.
        # Shape: [inner_dim, d_state]
        a = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a).repeat(self.inner_dim, 1))
        self.D = nn.Parameter(torch.ones(self.inner_dim))

        self.out_proj = nn.Linear(self.inner_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.xavier_uniform_(self.x_proj.weight)
        nn.init.xavier_uniform_(self.dt_proj.weight)
        nn.init.constant_(self.dt_proj.bias, -2.0)
        nn.init.normal_(self.conv1d.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv1d.bias)

    def _causal_depthwise_conv(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, inner_dim]
        x_t = x.transpose(1, 2)  # [B, inner_dim, L]
        if self.conv_kernel > 1:
            x_t = F.pad(x_t, (self.conv_kernel - 1, 0))
        y = self.conv1d(x_t)
        y = y[..., : x.shape[1]]
        return y.transpose(1, 2)  # [B, L, inner_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, hidden_dim]
        residual = x
        batch_size, num_steps, _ = x.shape

        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1)  # [B, L, inner_dim]

        u = self._causal_depthwise_conv(u)
        u = self.act(u)

        params = self.x_proj(u)
        dt_raw, b_raw, c_raw = torch.split(
            params,
            [self.dt_proj.in_features, self.d_state, self.d_state],
            dim=-1,
        )
        dt = F.softplus(self.dt_proj(dt_raw))
        dt = torch.clamp(dt, min=1e-4, max=10.0)

        # A is negative for stable recurrent evolution.
        A = -torch.exp(self.A_log.float()).to(dtype=x.dtype, device=x.device)
        D = self.D.to(dtype=x.dtype, device=x.device)

        # Recurrent selective scan. This loop is cheap because num_steps is the
        # number of graph hops, usually only 4 or 5 in this project.
        state = torch.zeros(
            batch_size,
            self.inner_dim,
            self.d_state,
            device=x.device,
            dtype=x.dtype,
        )
        outputs: List[torch.Tensor] = []
        for step in range(num_steps):
            u_t = u[:, step, :]          # [B, inner_dim]
            dt_t = dt[:, step, :]        # [B, inner_dim]
            b_t = b_raw[:, step, :]      # [B, d_state]
            c_t = c_raw[:, step, :]      # [B, d_state]

            dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
            dB_u = dt_t.unsqueeze(-1) * b_t.unsqueeze(1) * u_t.unsqueeze(-1)
            state = state * dA + dB_u

            y_t = (state * c_t.unsqueeze(1)).sum(dim=-1) + D.unsqueeze(0) * u_t
            y_t = y_t * self.act(z[:, step, :])
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # [B, L, inner_dim]
        y = self.out_proj(y)
        y = self.dropout(y)
        return self.norm(residual + y)


class StateEvolution(nn.Module):
    """Model ordered multi-hop graph evidence as a state evolution trajectory."""

    def __init__(
        self,
        hidden_dim: int,
        num_hops: int,
        state_type: str = "gru",
        dropout: float = 0.1,
        num_layers: int = 1,
        num_heads: int = 4,
        mamba_d_state: int = 16,
        mamba_expand: int = 2,
        mamba_conv_kernel: int = 3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_hops = num_hops
        self.state_type = state_type.lower()
        self.hop_embedding = nn.Embedding(num_hops + 1, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        if self.state_type in ["identity", "none"]:
            self.block = nn.Identity()
        elif self.state_type == "gru":
            self.block = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        elif self.state_type == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.block = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        elif self.state_type in ["mamba", "pure_mamba", "mamba_lite"]:
            self.block = nn.Sequential(
                *[
                    PureMambaBlock(
                        hidden_dim=hidden_dim,
                        d_state=mamba_d_state,
                        expand=mamba_expand,
                        conv_kernel=mamba_conv_kernel,
                        dropout=dropout,
                    )
                    for _ in range(num_layers)
                ]
            )
        else:
            raise ValueError(f"Unknown state_type={state_type}")

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, hop_sequence: torch.Tensor) -> torch.Tensor:
        """Args:
            hop_sequence: [num_nodes, num_hops + 1, hidden_dim]
        Returns:
            states: [num_nodes, num_hops + 1, hidden_dim]
        """
        _, steps, _ = hop_sequence.shape
        if steps > self.num_hops + 1:
            raise ValueError(
                f"Got {steps} hop states, but num_hops={self.num_hops} only supports {self.num_hops + 1}."
            )

        hop_ids = torch.arange(steps, device=hop_sequence.device)
        x = hop_sequence + self.hop_embedding(hop_ids).unsqueeze(0)
        x = self.dropout(x)

        if self.state_type in ["identity", "none"]:
            return self.norm(x)
        if self.state_type == "gru":
            out, _ = self.block(x)
        else:
            out = self.block(x)
        return self.norm(out + hop_sequence)
