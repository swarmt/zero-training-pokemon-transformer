"""Zero-training, weight-space-programmed Looped Graph Neural Network (19 params).

A 19-parameter Looped Graph Neural Network (GNN) that propagates an exact
integer shortest-path BFS wave backward across the discovered warp adjacency
matrix ``adj: (M, M)`` (where ``adj[u, v] > 0`` means map ``u`` has a warp or
border exit leading to map ``v``) from any binary set of target maps
``goal_map_mask: (M,)``.

Architecture (**19 exact dense parameters**, zero training, ``requires_grad=False``):
- Node residual state ``x`` of shape ``(M, 2)`` = ``[r, v]``:
  - ``r``: exact binary reachability in ``{0, 1}``
  - ``v``: accumulated integer wave value ``v_T(u) = max(0, T + 1 - hop_dist(u, goals))``
- Single weight-tied Looped GNN block ``WorldGraphGNNBlock`` (17 params):
  - ``W_msg = nn.Linear(2, 1, bias=False)`` (2 params): reads ``r`` for graph
    message passing ``msg = adj @ W_msg(x)``.
  - ``fc1 = nn.Linear(2, 3, bias=True)`` (9 params) on ``[r, msg]``:
    deadzone-thresholded binary step ``r_new = ReLU(4*(r + msg) - 2) - ReLU(4*(r + msg) - 3)``
    plus pass-through ``ReLU(r)``.
  - ``fc2 = nn.Linear(3, 2, bias=False)`` (6 params): residual updates
    ``r <- r_new`` and ``v <- v + r_new``.
- ``readout_v = nn.Linear(2, 1, bias=False)`` (2 params): extracts ``v_T`` so
  choosing the optimal next neighbor map from ``current_map_idx`` is strictly
  ``argmax(neighbor_scores)`` over the GNN wave outputs.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

NODE_DIM = 2
CH_GRAPH_R = 0
CH_GRAPH_V = 1


class WorldGraphBFSOutput(NamedTuple):
    """Structured 4-tuple output from ``WorldGraphGNN.forward``."""

    neighbor_scores: torch.Tensor
    wave_values: torch.Tensor
    num_iterations: int
    is_reachable: bool

    @property
    def best_neighbor(self) -> int | None:
        """Index of highest-scoring outgoing neighbor map, or ``None`` if unreachable."""
        if self.neighbor_scores.numel() == 0:
            return None
        max_val = float(self.neighbor_scores.max().item())
        if max_val <= 0.0:
            return None
        return int(torch.argmax(self.neighbor_scores).item())


class WorldGraphGNNBlock(nn.Module):
    """Single weight-tied Looped GNN message-passing + ReLU FFN block (17 exact params)."""

    def __init__(self) -> None:
        super().__init__()
        self.W_msg = nn.Linear(NODE_DIM, 1, bias=False)  # 2 params
        self.fc1 = nn.Linear(2, 3, bias=True)  # 9 params
        self.fc2 = nn.Linear(3, NODE_DIM, bias=False)  # 6 params

        self._init_analytical_weights()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_analytical_weights(self) -> None:
        """Analytically construct exact graph-BFS message passing and ReLU FFN weights."""
        self.W_msg.weight.zero_()
        self.fc1.weight.zero_()
        self.fc1.bias.zero_()
        self.fc2.weight.zero_()

        # Extract r channel for graph aggregation msg = adj @ W_msg(x)
        self.W_msg.weight[0, CH_GRAPH_R] = 1.0

        # fc1 on [r, msg]:
        #   n0 = ReLU(4*(r + msg) - 2)
        #   n1 = ReLU(4*(r + msg) - 3)
        #   n2 = ReLU(r)
        # => n0 - n1 = clamp(r + msg, 0, 1) in exact {0, 1}
        self.fc1.weight[0, 0] = 4.0
        self.fc1.weight[0, 1] = 4.0
        self.fc1.bias[0] = -2.0

        self.fc1.weight[1, 0] = 4.0
        self.fc1.weight[1, 1] = 4.0
        self.fc1.bias[1] = -3.0

        self.fc1.weight[2, 0] = 1.0
        self.fc1.bias[2] = 0.0

        # Residual fc2 updates:
        #   r <- r + (n0 - n1 - n2) = r_new
        #   v <- v + (n0 - n1)      = v + r_new
        self.fc2.weight[CH_GRAPH_R, 0] = 1.0
        self.fc2.weight[CH_GRAPH_R, 1] = -1.0
        self.fc2.weight[CH_GRAPH_R, 2] = -1.0

        self.fc2.weight[CH_GRAPH_V, 0] = 1.0
        self.fc2.weight[CH_GRAPH_V, 1] = -1.0

    @torch.no_grad()
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Execute one graph-BFS propagation step over ``x: (M, 2)`` and ``adj: (M, M)``."""
        msg = torch.matmul(adj, self.W_msg(x))  # (M, 1)
        r_col = x[:, CH_GRAPH_R : CH_GRAPH_R + 1]
        ffn_in = torch.cat([r_col, msg], dim=-1)  # (M, 2)
        return x + self.fc2(torch.relu(self.fc1(ffn_in)))


class WorldGraphGNN(nn.Module):
    """Hand-written 19-parameter Looped Graph Neural Network (GNN) over warp adjacency."""

    def __init__(self) -> None:
        super().__init__()
        self.block = WorldGraphGNNBlock()
        self.readout_v = nn.Linear(NODE_DIM, 1, bias=False)  # 2 params

        self._init_readout()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_readout(self) -> None:
        self.readout_v.weight.zero_()
        self.readout_v.weight[0, CH_GRAPH_V] = 1.0

    def parameter_count(self) -> int:
        """Return total number of scalar parameters (exact 19)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def forward(
        self,
        adj: torch.Tensor,
        goal_map_mask: torch.Tensor,
        current_map_idx: int = 0,
        num_steps: int | None = None,
    ) -> WorldGraphBFSOutput:
        """Propagate a multi-source BFS wave across the discovered map graph.

        Args:
            adj: ``(M, M)`` adjacency matrix where ``adj[u, v] > 0`` indicates
                an exit/warp from map ``u`` to map ``v``.
            goal_map_mask: ``(M,)`` binary/bool mask of goal maps (e.g., maps
                with unexplored fog-of-war frontiers or un-interacted POIs).
            current_map_idx: Index ``u in 0..M-1`` of the player's current map.
            num_steps: Optional fixed iteration count. When ``None``, loops up
                to ``M`` iterations until reachability converges.

        Returns:
            ``WorldGraphBFSOutput(neighbor_scores, wave_values, num_iterations, is_reachable)``.
        """
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError(f"adj must be square (M, M), got shape {tuple(adj.shape)}")
        num_nodes = int(adj.shape[0])
        if num_nodes <= 0:
            raise ValueError("adj must have at least 1 node")
        if goal_map_mask.ndim != 1 or int(goal_map_mask.shape[0]) != num_nodes:
            raise ValueError(
                f"goal_map_mask must have shape ({num_nodes},), got {tuple(goal_map_mask.shape)}"
            )
        cur = int(current_map_idx)
        if not (0 <= cur < num_nodes):
            raise ValueError(f"current_map_idx={cur} out of bounds for {num_nodes} nodes")
        if num_steps is not None and num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        dtype = self.readout_v.weight.dtype
        device = self.readout_v.weight.device

        adj_bin = (adj.to(device=device).to(dtype) > 0.0).to(dtype)
        goals = (goal_map_mask.to(device=device).to(dtype) > 0.5).to(dtype)

        x = torch.zeros((num_nodes, NODE_DIM), dtype=dtype, device=device)
        x[:, CH_GRAPH_R] = goals
        x[:, CH_GRAPH_V] = goals

        max_steps = int(num_steps) if num_steps is not None else num_nodes
        fixed_loop = num_steps is not None
        executed = 0

        for _ in range(max_steps):
            prev_r = x[:, CH_GRAPH_R]
            x = self.block(x, adj_bin)
            executed += 1
            if not fixed_loop and torch.equal(x[:, CH_GRAPH_R], prev_r):
                break

        wave_values = self.readout_v(x).squeeze(-1)  # (M,)
        neighbor_mask = adj_bin[cur].clone()
        neighbor_mask[cur] = 0.0  # exclude self-loops when scoring neighbor transitions
        neighbor_scores = neighbor_mask * wave_values
        is_reachable = bool(float(x[cur, CH_GRAPH_R].item()) >= 0.5)

        return WorldGraphBFSOutput(
            neighbor_scores=neighbor_scores,
            wave_values=wave_values,
            num_iterations=executed,
            is_reachable=is_reachable,
        )


# Backwards-compatible aliases
WorldGraphGNNOutput = WorldGraphBFSOutput
WorldGraphBFSBlock = WorldGraphGNNBlock
WorldGraphBFSTransformer = WorldGraphGNN
