"""Zero-training, weight-space-programmed Looped BFS Transformer (394 parameters).

Every parameter in this module is analytically constructed by hand with
``requires_grad=False``. No gradient descent, optimizers, or fallback search
algorithms are used anywhere.

Compact Multi-Query Attention (MQA) architecture (**394 dense parameters**):
- ``d_model = 10`` token channels:
  ``[x_c, y_c, r2, is_grid, is_oob, is_walkable, is_goal, r, v, scratch_r_sum]``
- ``n_heads = 4`` (UP, DOWN, LEFT, RIGHT), ``d_k = 5``, 1 shared K-head,
  1 shared V-head (``d_v = 1``):
  - ``W_Q`` (`10 -> 20`, 200 params): 4 directional queries with ``beta = 420.0``.
  - ``W_K`` (`10 -> 5`, 50 params): 1 shared geometric key.
  - ``W_V`` (`10 -> 1`, 10 params): 1 shared value reading binary reachability ``r``.
  - ``W_O`` (`4 -> 10`, 40 params): sums all 4 heads into ``scratch_r_sum``.
- ``d_ff = 4`` 2-layer ReLU FFN with residual connection:
  - ``fc1`` (`10 -> 4` + bias, 44 params): ``[4*z - 2, 4*z - 3, r, scratch_r_sum]``.
  - ``fc2`` (`4 -> 10`, 40 params): deadzone-thresholded binary BFS update
    ``r_new = ReLU(4z - 2) - ReLU(4z - 3)``, integer accumulator ``v <- v + r_new``
    so ``v_T(cell) = max(0, T + 1 - dist(cell, goal))``, and scratch reset.
- ``readout_v`` (`10 -> 1`, 10 params): extracts ``v`` so
  ``(attn_weights @ readout_v(h))`` yields exact directional wave values
  ``[v_UP, v_DOWN, v_LEFT, v_RIGHT]`` at every cell (exact ``0.0`` for walls/OOB).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import nn


class Action(IntEnum):
    """Cardinal movement actions matching the 4 attention heads and readout logits."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


ACTION_NAMES: tuple[str, str, str, str] = ("UP", "DOWN", "LEFT", "RIGHT")
# (dx, dy) with y increasing downward (row index in (H, W) grids indexed [y, x]).
ACTION_DELTAS: tuple[tuple[int, int], ...] = (
    (0, -1),  # UP
    (0, 1),  # DOWN
    (-1, 0),  # LEFT
    (1, 0),  # RIGHT
)

# Compact channel indices for d_model = 10
CH_XC = 0
CH_YC = 1
CH_R2 = 2
CH_IS_GRID = 3
CH_IS_OOB = 4
CH_IS_WALKABLE = 5
CH_IS_GOAL = 6
CH_R = 7
CH_V = 8
CH_SCRATCH_R_SUM = 9

D_MODEL = 10
N_HEADS = 4
D_K = 5
D_V = 1
D_FF = 4

# Default inverse temperature baked into W_Q.
# The unscaled score gap between an exact target and the next closest token is
# 0.25 (0.0 vs -0.25 for interior cells, -0.25 vs -0.5 for boundary cells).
# With beta = 420.0, 0.25 * beta = 105.0, and exp(-105.0) flushes to exact 0.0
# in IEEE-754 float32 so OOB/wall logits never exhibit positive tail leakage.
DEFAULT_BETA = 420.0


@dataclass(frozen=True)
class BFSForwardOutput:
    """Structured output from a single LoopedBFSTransformer forward pass."""

    logits: torch.Tensor
    action: int
    all_logits: torch.Tensor
    wave_history: torch.Tensor
    reached_history: torch.Tensor
    is_reachable: bool
    num_iterations: int
    player_residual: torch.Tensor | None = None
    player_ffn_hidden: torch.Tensor | None = None
    player_head_oob_weights: torch.Tensor | None = None


class LoopedBFSTransformerBlock(nn.Module):
    """Single compact MQA Transformer block executing one exact BFS step (384 params)."""

    def __init__(self, beta: float = DEFAULT_BETA) -> None:
        super().__init__()
        self.d_model = D_MODEL
        self.n_heads = N_HEADS
        self.d_k = D_K
        self.d_v = D_V
        self.d_ff = D_FF
        self.beta = float(beta)

        # Multi-Query Attention: 4 query heads, 1 shared key head, 1 shared value head
        self.W_Q = nn.Linear(D_MODEL, N_HEADS * D_K, bias=False)  # 200 params
        self.W_K = nn.Linear(D_MODEL, D_K, bias=False)  #  50 params
        self.W_V = nn.Linear(D_MODEL, D_V, bias=False)  #  10 params
        self.W_O = nn.Linear(N_HEADS * D_V, D_MODEL, bias=False)  #  40 params

        # Minimal 4-neuron ReLU FFN
        self.fc1 = nn.Linear(D_MODEL, D_FF, bias=True)  #  44 params
        self.fc2 = nn.Linear(D_FF, D_MODEL, bias=False)  #  40 params

        self._init_analytical_weights()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_analytical_weights(self) -> None:
        """Analytically construct every MQA and FFN weight matrix by hand."""
        self.W_Q.weight.zero_()
        self.W_K.weight.zero_()
        self.W_V.weight.zero_()
        self.W_O.weight.zero_()
        self.fc1.weight.zero_()
        self.fc1.bias.zero_()
        self.fc2.weight.zero_()

        # Scale W_Q so (Q @ K^T) / sqrt(d_k) == beta * (-0.5 * ||target - key||^2)
        # for grid keys, -0.25 * beta for the OOB sink key, and +1.0 * beta for
        # OOB self-attention.
        q_scale = self.beta * math.sqrt(self.d_k)

        for head_idx, (dx, dy) in enumerate(ACTION_DELTAS):
            q_base = head_idx * D_K

            # W_Q for head (dx, dy):
            #   q = scale * [x_c + dx*is_grid,
            #                y_c + dy*is_grid,
            #                is_grid,
            #                -0.5*r2 - dx*x_c - dy*y_c - 0.5*is_grid,
            #                -0.25*is_grid + 1.0*is_oob]
            self.W_Q.weight[q_base + 0, CH_XC] = q_scale * 1.0
            self.W_Q.weight[q_base + 0, CH_IS_GRID] = q_scale * float(dx)

            self.W_Q.weight[q_base + 1, CH_YC] = q_scale * 1.0
            self.W_Q.weight[q_base + 1, CH_IS_GRID] = q_scale * float(dy)

            self.W_Q.weight[q_base + 2, CH_IS_GRID] = q_scale * 1.0

            self.W_Q.weight[q_base + 3, CH_R2] = q_scale * (-0.5)
            self.W_Q.weight[q_base + 3, CH_XC] = q_scale * float(-dx)
            self.W_Q.weight[q_base + 3, CH_YC] = q_scale * float(-dy)
            self.W_Q.weight[q_base + 3, CH_IS_GRID] = q_scale * (-0.5)

            self.W_Q.weight[q_base + 4, CH_IS_GRID] = q_scale * (-0.25)
            self.W_Q.weight[q_base + 4, CH_IS_OOB] = q_scale * 1.0

            # W_O sums all 4 heads' attended reachability into CH_SCRATCH_R_SUM.
            self.W_O.weight[CH_SCRATCH_R_SUM, head_idx] = 1.0

        # Shared W_K (1 K-head broadcast across all 4 directional Q-heads):
        #   k = [x_c, y_c, -0.5*r2, is_grid, is_oob]
        self.W_K.weight[0, CH_XC] = 1.0
        self.W_K.weight[1, CH_YC] = 1.0
        self.W_K.weight[2, CH_R2] = -0.5
        self.W_K.weight[3, CH_IS_GRID] = 1.0
        self.W_K.weight[4, CH_IS_OOB] = 1.0

        # Shared W_V (1 V-head reading binary reachability r)
        self.W_V.weight[0, CH_R] = 1.0

        # FFN layer 1 (4 ReLU units):
        # z = r + scratch_r_sum + 10*is_goal - 6*(is_grid - is_walkable) - 20*is_oob
        # r_new = ReLU(4*z - 2) - ReLU(4*z - 3) in exact {0, 1}.
        for neuron_idx, bias_val in ((0, -2.0), (1, -3.0)):
            self.fc1.weight[neuron_idx, CH_R] = 4.0
            self.fc1.weight[neuron_idx, CH_SCRATCH_R_SUM] = 4.0
            self.fc1.weight[neuron_idx, CH_IS_GOAL] = 40.0
            self.fc1.weight[neuron_idx, CH_IS_GRID] = -24.0
            self.fc1.weight[neuron_idx, CH_IS_WALKABLE] = 24.0
            self.fc1.weight[neuron_idx, CH_IS_OOB] = -80.0
            self.fc1.bias[neuron_idx] = bias_val

        # Neuron 2: ReLU(r) to reset r <- r_new via residual (-r).
        self.fc1.weight[2, CH_R] = 1.0

        # Neuron 3: ReLU(scratch_r_sum) to zero scratch_r_sum via residual.
        self.fc1.weight[3, CH_SCRATCH_R_SUM] = 1.0

        # FFN layer 2 (residual updates h <- h + fc2(u)):
        # r <- r + (u0 - u1 - u2) = r_new
        self.fc2.weight[CH_R, 0] = 1.0
        self.fc2.weight[CH_R, 1] = -1.0
        self.fc2.weight[CH_R, 2] = -1.0

        # v <- v + (u0 - u1) = v + r_new
        self.fc2.weight[CH_V, 0] = 1.0
        self.fc2.weight[CH_V, 1] = -1.0

        # scratch_r_sum <- scratch_r_sum - u3 = 0
        self.fc2.weight[CH_SCRATCH_R_SUM, 3] = -1.0

    @torch.no_grad()
    def compute_attention_weights(self, h: torch.Tensor) -> torch.Tensor:
        """Compute MQA scaled dot-product attention ``softmax(Q @ K^T / sqrt(d_k))``.

        Because ``W_Q`` and ``W_K`` read strictly from the static positional
        channels (``0..4``), the resulting ``(..., n_heads, N, N)`` attention
        matrix is mathematically invariant across loop iterations of a grid.
        """
        prefix_shape = h.shape[:-1]
        q = self.W_Q(h).view(*prefix_shape, self.n_heads, self.d_k).transpose(-3, -2)
        k = self.W_K(h).unsqueeze(-3)  # (..., 1, N, d_k) broadcasts across n_heads
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return torch.softmax(scores, dim=-1)

    @torch.no_grad()
    def forward(
        self,
        h: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one compact MQA Transformer block step (attention + ReLU FFN)."""
        attn = self.compute_attention_weights(h) if attn_weights is None else attn_weights
        v = self.W_V(h).unsqueeze(-3)  # (..., 1, N, 1) broadcasts across n_heads

        ctx = torch.matmul(attn, v)  # (..., n_heads, N, 1)
        ctx_concat = ctx.squeeze(-1).transpose(-2, -1)  # (..., N, n_heads)

        h = h + self.W_O(ctx_concat)
        h = h + self.fc2(torch.relu(self.fc1(h)))
        return h


class LoopedBFSTransformer(nn.Module):
    """Weight-space-programmed Looped MQA Transformer computing exact shortest paths.

    Holds ONE ``LoopedBFSTransformerBlock`` (384 params) iterated ``T`` times
    plus a hand-written ``readout_v`` linear projection (10 params) -> **394
    exact dense parameters total**.
    """

    def __init__(self, beta: float = DEFAULT_BETA) -> None:
        super().__init__()
        self.block = LoopedBFSTransformerBlock(beta=beta)
        self.readout_v = nn.Linear(D_MODEL, 1, bias=False)  # 10 params

        self._init_readout()
        self.requires_grad_(False)

    @property
    def readout(self) -> nn.Linear:
        """Backwards-compatible alias for ``readout_v`` (zero extra parameters)."""
        return self.readout_v

    @torch.no_grad()
    def _init_readout(self) -> None:
        """Analytically extract accumulated wave value ``v`` (channel 8)."""
        self.readout_v.weight.zero_()
        self.readout_v.weight[0, CH_V] = 1.0

    def parameter_count(self) -> int:
        """Return total number of scalar parameters in the model (exact 394)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def encode_grid(
        self,
        walkable: torch.Tensor,
        player_xy: tuple[int, int],
        goal_xy: tuple[int, int] | None = None,
        goal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a 2D walkability grid into ``(H * W + 1, 10)`` token embeddings.

        Tokens ``0 .. H*W - 1`` correspond to row-major grid cells ``(y, x)``
        and token ``H * W`` is the out-of-bounds sink token.

        Supports either a single ``goal_xy``, a multi-source ``goal_mask`` of
        shape ``(H, W)`` (seeding ``CH_IS_GOAL``, ``CH_R``, and ``CH_V`` to
        ``1.0`` on every cell where ``goal_mask > 0.5``), or both (union).
        """
        if walkable.ndim != 2:
            raise ValueError(f"walkable must be 2D (H, W), got shape {tuple(walkable.shape)}")
        height, width = int(walkable.shape[0]), int(walkable.shape[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"walkable grid must be non-empty, got shape {(height, width)}")

        if goal_xy is None and goal_mask is None:
            raise ValueError("Either goal_xy or goal_mask must be provided")

        px, py = int(player_xy[0]), int(player_xy[1])
        if not (0 <= px < width and 0 <= py < height):
            raise ValueError(f"player_xy={player_xy} out of bounds for grid {(height, width)}")

        if goal_xy is not None:
            gx, gy = int(goal_xy[0]), int(goal_xy[1])
            if not (0 <= gx < width and 0 <= gy < height):
                raise ValueError(f"goal_xy={goal_xy} out of bounds for grid {(height, width)}")

        if goal_mask is not None and tuple(goal_mask.shape) != (height, width):
            raise ValueError(
                f"goal_mask shape {tuple(goal_mask.shape)} does not match grid {(height, width)}"
            )

        dtype = self.readout_v.weight.dtype
        device = self.readout_v.weight.device
        num_cells = height * width

        h = torch.zeros((num_cells + 1, D_MODEL), dtype=dtype, device=device)

        ys = torch.arange(height, dtype=dtype, device=device) - (height - 1) / 2.0
        xs = torch.arange(width, dtype=dtype, device=device) - (width - 1) / 2.0
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        xc = grid_x.reshape(-1)
        yc = grid_y.reshape(-1)

        h[:num_cells, CH_XC] = xc
        h[:num_cells, CH_YC] = yc
        h[:num_cells, CH_R2] = xc * xc + yc * yc
        h[:num_cells, CH_IS_GRID] = 1.0
        h[:num_cells, CH_IS_WALKABLE] = (walkable.to(device=device) != 0).to(dtype).reshape(-1)

        # Seed initial BFS wavefront at all goal cells (t = 0 -> r=1, v=1) so after
        # T iterations v_T(cell) = max(0, T + 1 - min_{g in G} shortest_dist(cell, g)).
        if goal_mask is not None:
            gm = (goal_mask.to(device=device).to(dtype) > 0.5).to(dtype).reshape(-1)
            h[:num_cells, CH_IS_GOAL] = gm
            h[:num_cells, CH_R] = gm
            h[:num_cells, CH_V] = gm

        if goal_xy is not None:
            goal_idx = int(goal_xy[1]) * width + int(goal_xy[0])
            h[goal_idx, CH_IS_GOAL] = 1.0
            h[goal_idx, CH_R] = 1.0
            h[goal_idx, CH_V] = 1.0

        # Out-of-bounds sink token at index H * W.
        h[num_cells, CH_IS_OOB] = 1.0
        return h

    @torch.no_grad()
    def forward(
        self,
        walkable: torch.Tensor,
        player_xy: tuple[int, int],
        goal_xy: tuple[int, int] | None = None,
        num_steps: int | None = None,
        stop_when_reached: bool = False,
        goal_mask: torch.Tensor | None = None,
    ) -> BFSForwardOutput:
        """Run the looped MQA Transformer block and read out optimal action logits.

        Supports both single-source (``goal_xy``) and multi-source
        (``goal_mask``) BFS using the exact same 394 hand-written parameters.

        Loop stopping semantics:
        - ``num_steps is not None`` and ``stop_when_reached=False``:
          Executes a fixed loop of exactly ``num_steps`` iterations.
        - ``num_steps is not None`` and ``stop_when_reached=True``:
          Executes up to ``num_steps`` iterations, stopping early 1 iteration
          after the wave reaches the player (yielding strong contrast
          ``v(d-1)=3, v(d)=2, v(d+1)=1, wall/OOB=0``), or immediately once
          reachability saturates without reaching the player.
        - ``num_steps is None`` and ``stop_when_reached=True``:
          Same early stopping with cap ``H * W``.
        - ``num_steps is None`` and ``stop_when_reached=False``:
          Executes up to ``H * W`` iterations, stopping once the BFS wave
          saturates the entire reachable component so ``all_logits`` is optimal
          at every reachable cell on the grid.
        """
        if num_steps is not None and num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        height, width = int(walkable.shape[0]), int(walkable.shape[1])
        num_cells = height * width
        px, py = int(player_xy[0]), int(player_xy[1])

        h = self.encode_grid(walkable, player_xy, goal_xy, goal_mask=goal_mask)
        is_player_mask = torch.zeros((num_cells,), dtype=h.dtype, device=h.device)
        is_player_mask[py * width + px] = 1.0

        attn_weights = self.block.compute_attention_weights(h)

        max_steps = int(num_steps) if num_steps is not None else num_cells
        fixed_loop = num_steps is not None and not stop_when_reached

        wave_frames: list[torch.Tensor] = []
        reached_frames: list[torch.Tensor] = []

        post_reach_steps = 0
        player_reached = False
        h_last_in = h

        for _ in range(max_steps):
            h_last_in = h
            prev_r = h[:num_cells, CH_R]
            h = self.block(h, attn_weights=attn_weights)
            curr_r = h[:num_cells, CH_R]
            curr_v = h[:num_cells, CH_V]

            wave_frames.append(curr_v.reshape(height, width).clone())
            reached_frames.append(curr_r.reshape(height, width).clone())

            if fixed_loop:
                continue

            if stop_when_reached:
                if not player_reached and float((is_player_mask @ curr_r).item()) >= 0.5:
                    player_reached = True
                if player_reached:
                    if post_reach_steps >= 1:
                        break
                    post_reach_steps += 1
                elif torch.equal(curr_r, prev_r):
                    # Wave frontier saturated without reaching player -> provably unreachable.
                    break
            else:
                # num_steps is None and stop_when_reached=False:
                # Stop once the entire reachable component has converged.
                if torch.equal(curr_r, prev_r):
                    break

        # Final directional readout: gather neighbor wave values [v_U, v_D, v_L, v_R]
        # via attention weights and readout_v (exact 0.0 for walls and OOB).
        v_vals = self.readout_v(h)  # (N, 1)
        all_logits_flat = (
            torch.matmul(attn_weights, v_vals.unsqueeze(0)).squeeze(-1).transpose(0, 1)
        )  # (N, 4)
        all_logits_grid = all_logits_flat[:num_cells]
        all_logits = all_logits_grid.reshape(height, width, N_HEADS)
        logits = is_player_mask @ all_logits_grid
        action = int(torch.argmax(logits).item())
        is_reachable = bool(float((is_player_mask @ h[:num_cells, CH_R]).item()) >= 0.5)

        # Capture live player-token internal activations from the final iteration
        player_idx = py * width + px
        player_residual = h[player_idx].clone()
        player_head_oob_weights = attn_weights[:, player_idx, -1].clone()
        v_last_in = self.block.W_V(h_last_in)  # (N, 1)
        ctx_player_last = torch.matmul(attn_weights[:, player_idx, :], v_last_in).squeeze(
            -1
        )  # (4,)
        h1_player_last = h_last_in[player_idx] + self.block.W_O(ctx_player_last)
        player_ffn_hidden = torch.relu(self.block.fc1(h1_player_last))

        wave_history = torch.stack(wave_frames, dim=0)
        reached_history = torch.stack(reached_frames, dim=0)

        return BFSForwardOutput(
            logits=logits,
            action=action,
            all_logits=all_logits,
            wave_history=wave_history,
            reached_history=reached_history,
            is_reachable=is_reachable,
            num_iterations=len(wave_frames),
            player_residual=player_residual,
            player_ffn_hidden=player_ffn_hidden,
            player_head_oob_weights=player_head_oob_weights,
        )
