"""Zero-training, weight-space-programmed Looped BFS Transformer.

Every parameter in this module is analytically constructed by hand with
``requires_grad=False``. No gradient descent, optimizers, or fallback search
algorithms are used anywhere.

Architecture (2,017 parameters total):
- ``d_model = 22`` token channels:
  ``[x_c, y_c, r2, is_grid, is_oob, is_walkable, is_goal, is_player, r, v,
     scratch_r_{U,D,L,R}, scratch_v_{U,D,L,R}, out_v_{U,D,L,R}]``
- ``n_heads = 4`` (UP, DOWN, LEFT, RIGHT), ``d_k = 5``, ``d_v = 2``:
  Scaled dot-product attention over ``H * W + 1`` tokens (grid cells + one OOB
  sink token). Unscaled scores are ``0.0`` at the exact 4-connected neighbor,
  ``-0.25`` at the OOB sink token, and ``<= -0.5`` at all other grid cells.
  With temperature ``beta`` baked into ``W_Q``, boundary cells attend cleanly to
  the OOB sink (``r=0, v=0``) and interior cells attend cleanly to their exact
  4-connected neighbor.
- ``d_ff = 15`` 2-layer ReLU FFN with residual connection:
  Deadzone-thresholded binary BFS update ``r_new = ReLU(4z - 2) - ReLU(4z - 3)``
  keeps ``r`` in exact ``{0, 1}`` and accumulates ``v <- v + r_new`` so after
  ``T`` iterations ``v_T(cell) = max(0, T + 1 - dist(cell, goal))`` with zero
  exponential underflow, while moving ``scratch_v`` into persistent ``out_v``
  and zeroing all scratch channels.
- ``readout = nn.Linear(22, 4, bias=False)`` reads ``[out_v_UP, out_v_DOWN,
  out_v_LEFT, out_v_RIGHT]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import torch
import torch.nn as nn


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
    (0, 1),   # DOWN
    (-1, 0),  # LEFT
    (1, 0),   # RIGHT
)

# Channel indices for d_model = 22
CH_XC = 0
CH_YC = 1
CH_R2 = 2
CH_IS_GRID = 3
CH_IS_OOB = 4
CH_IS_WALKABLE = 5
CH_IS_GOAL = 6
CH_IS_PLAYER = 7
CH_R = 8
CH_V = 9
CH_SCRATCH_R_START = 10  # 10, 11, 12, 13 -> UP, DOWN, LEFT, RIGHT
CH_SCRATCH_V_START = 14  # 14, 15, 16, 17 -> UP, DOWN, LEFT, RIGHT
CH_OUT_V_START = 18      # 18, 19, 20, 21 -> UP, DOWN, LEFT, RIGHT

D_MODEL = 22
N_HEADS = 4
D_K = 5
D_V = 2
D_FF = 15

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


class LoopedBFSTransformerBlock(nn.Module):
    """Single weight-space-programmed Transformer block executing one BFS step."""

    def __init__(self, beta: float = DEFAULT_BETA) -> None:
        super().__init__()
        self.d_model = D_MODEL
        self.n_heads = N_HEADS
        self.d_k = D_K
        self.d_v = D_V
        self.d_ff = D_FF
        self.beta = float(beta)

        self.W_Q = nn.Linear(D_MODEL, N_HEADS * D_K, bias=False)
        self.W_K = nn.Linear(D_MODEL, N_HEADS * D_K, bias=False)
        self.W_V = nn.Linear(D_MODEL, N_HEADS * D_V, bias=False)
        self.W_O = nn.Linear(N_HEADS * D_V, D_MODEL, bias=False)

        self.fc1 = nn.Linear(D_MODEL, D_FF, bias=True)
        self.fc2 = nn.Linear(D_FF, D_MODEL, bias=True)

        self._init_analytical_weights()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_analytical_weights(self) -> None:
        """Analytically construct every attention and FFN weight matrix by hand."""
        self.W_Q.weight.zero_()
        self.W_K.weight.zero_()
        self.W_V.weight.zero_()
        self.W_O.weight.zero_()
        self.fc1.weight.zero_()
        self.fc1.bias.zero_()
        self.fc2.weight.zero_()
        self.fc2.bias.zero_()

        # Scale W_Q so (Q @ K^T) / sqrt(d_k) == beta * (-0.5 * ||target - key||^2)
        # for grid keys, -0.25 * beta for the OOB sink key, and +1.0 * beta for
        # OOB self-attention.
        q_scale = self.beta * math.sqrt(self.d_k)

        for head_idx, (dx, dy) in enumerate(ACTION_DELTAS):
            qk_base = head_idx * D_K
            v_base = head_idx * D_V

            # W_Q for head (dx, dy):
            #   q = scale * [x_c + dx*is_grid,
            #                y_c + dy*is_grid,
            #                is_grid,
            #                -0.5*r2 - dx*x_c - dy*y_c - 0.5*is_grid,
            #                -0.25*is_grid + 1.0*is_oob]
            self.W_Q.weight[qk_base + 0, CH_XC] = q_scale * 1.0
            self.W_Q.weight[qk_base + 0, CH_IS_GRID] = q_scale * float(dx)

            self.W_Q.weight[qk_base + 1, CH_YC] = q_scale * 1.0
            self.W_Q.weight[qk_base + 1, CH_IS_GRID] = q_scale * float(dy)

            self.W_Q.weight[qk_base + 2, CH_IS_GRID] = q_scale * 1.0

            self.W_Q.weight[qk_base + 3, CH_R2] = q_scale * (-0.5)
            self.W_Q.weight[qk_base + 3, CH_XC] = q_scale * float(-dx)
            self.W_Q.weight[qk_base + 3, CH_YC] = q_scale * float(-dy)
            self.W_Q.weight[qk_base + 3, CH_IS_GRID] = q_scale * (-0.5)

            self.W_Q.weight[qk_base + 4, CH_IS_GRID] = q_scale * (-0.25)
            self.W_Q.weight[qk_base + 4, CH_IS_OOB] = q_scale * 1.0

            # W_K for head (dx, dy):
            #   k = [x_c, y_c, -0.5*r2, is_grid, is_oob]
            self.W_K.weight[qk_base + 0, CH_XC] = 1.0
            self.W_K.weight[qk_base + 1, CH_YC] = 1.0
            self.W_K.weight[qk_base + 2, CH_R2] = -0.5
            self.W_K.weight[qk_base + 3, CH_IS_GRID] = 1.0
            self.W_K.weight[qk_base + 4, CH_IS_OOB] = 1.0

            # W_V extracts [r, v] from the attended neighbor (or OOB sink).
            self.W_V.weight[v_base + 0, CH_R] = 1.0
            self.W_V.weight[v_base + 1, CH_V] = 1.0

            # W_O routes head outputs into scratch_r and scratch_v channels.
            self.W_O.weight[CH_SCRATCH_R_START + head_idx, v_base + 0] = 1.0
            self.W_O.weight[CH_SCRATCH_V_START + head_idx, v_base + 1] = 1.0

        # FFN layer 1 (15 hidden ReLU units):
        # z = r + sum(scratch_r) + 10*is_goal - 6*(is_grid - is_walkable) - 20*is_oob
        # r_new = ReLU(4*z - 2) - ReLU(4*z - 3) in exact {0, 1}.
        for neuron_idx, bias_val in ((0, -2.0), (1, -3.0)):
            self.fc1.weight[neuron_idx, CH_R] = 4.0
            for head_idx in range(N_HEADS):
                self.fc1.weight[neuron_idx, CH_SCRATCH_R_START + head_idx] = 4.0
            self.fc1.weight[neuron_idx, CH_IS_GOAL] = 40.0
            self.fc1.weight[neuron_idx, CH_IS_GRID] = -24.0
            self.fc1.weight[neuron_idx, CH_IS_WALKABLE] = 24.0
            self.fc1.weight[neuron_idx, CH_IS_OOB] = -80.0
            self.fc1.bias[neuron_idx] = bias_val

        # Neuron 2: pass-through ReLU(r) to reset r <- r_new via residual (-r).
        self.fc1.weight[2, CH_R] = 1.0

        # Neurons 3..6: pass-through ReLU(scratch_r_h) to zero scratch_r.
        for head_idx in range(N_HEADS):
            self.fc1.weight[3 + head_idx, CH_SCRATCH_R_START + head_idx] = 1.0

        # Neurons 7..10: pass-through ReLU(scratch_v_h) to zero scratch_v and
        # write scratch_v into out_v.
        for head_idx in range(N_HEADS):
            self.fc1.weight[7 + head_idx, CH_SCRATCH_V_START + head_idx] = 1.0

        # Neurons 11..14: pass-through ReLU(out_v_h) to clear previous out_v.
        for head_idx in range(N_HEADS):
            self.fc1.weight[11 + head_idx, CH_OUT_V_START + head_idx] = 1.0

        # FFN layer 2 (residual updates h <- h + fc2(u)):
        # r <- r + (u0 - u1 - u2) = r_new
        self.fc2.weight[CH_R, 0] = 1.0
        self.fc2.weight[CH_R, 1] = -1.0
        self.fc2.weight[CH_R, 2] = -1.0

        # v <- v + (u0 - u1) = v + r_new
        self.fc2.weight[CH_V, 0] = 1.0
        self.fc2.weight[CH_V, 1] = -1.0

        for head_idx in range(N_HEADS):
            # scratch_r_h <- 0
            self.fc2.weight[CH_SCRATCH_R_START + head_idx, 3 + head_idx] = -1.0
            # scratch_v_h <- 0
            self.fc2.weight[CH_SCRATCH_V_START + head_idx, 7 + head_idx] = -1.0
            # out_v_h <- scratch_v_h
            self.fc2.weight[CH_OUT_V_START + head_idx, 7 + head_idx] = 1.0
            self.fc2.weight[CH_OUT_V_START + head_idx, 11 + head_idx] = -1.0

    @torch.no_grad()
    def compute_attention_weights(self, h: torch.Tensor) -> torch.Tensor:
        """Compute scaled dot-product attention weights ``softmax(Q @ K^T / sqrt(d_k))``.

        Because ``W_Q`` and ``W_K`` read strictly from the static positional
        channels (``0..4``), the resulting ``(..., n_heads, N, N)`` attention
        matrix is mathematically invariant across loop iterations of a grid.
        """
        prefix_shape = h.shape[:-1]
        q = self.W_Q(h).view(*prefix_shape, self.n_heads, self.d_k).transpose(-3, -2)
        k = self.W_K(h).view(*prefix_shape, self.n_heads, self.d_k).transpose(-3, -2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return torch.softmax(scores, dim=-1)

    @torch.no_grad()
    def forward(
        self,
        h: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one Transformer block step (multi-head attention + ReLU FFN)."""
        prefix_shape = h.shape[:-1]
        attn = self.compute_attention_weights(h) if attn_weights is None else attn_weights
        v = self.W_V(h).view(*prefix_shape, self.n_heads, self.d_v).transpose(-3, -2)

        ctx = torch.matmul(attn, v)
        ctx_concat = ctx.transpose(-3, -2).reshape(*prefix_shape, self.n_heads * self.d_v)

        h = h + self.W_O(ctx_concat)
        h = h + self.fc2(torch.relu(self.fc1(h)))
        return h


class LoopedBFSTransformer(nn.Module):
    """Weight-space-programmed Looped Transformer computing exact shortest paths.

    Holds a single ``LoopedBFSTransformerBlock`` iterated ``T`` times plus a
    hand-written 4-way ``readout`` linear layer.
    """

    def __init__(self, beta: float = DEFAULT_BETA) -> None:
        super().__init__()
        self.block = LoopedBFSTransformerBlock(beta=beta)
        self.readout = nn.Linear(D_MODEL, N_HEADS, bias=False)

        self._init_readout()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_readout(self) -> None:
        """Analytically map persistent directional wave channels to action logits."""
        self.readout.weight.zero_()
        for head_idx in range(N_HEADS):
            self.readout.weight[head_idx, CH_OUT_V_START + head_idx] = 1.0

    def parameter_count(self) -> int:
        """Return total number of scalar parameters in the model."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def encode_grid(
        self,
        walkable: torch.Tensor,
        player_xy: tuple[int, int],
        goal_xy: tuple[int, int],
    ) -> torch.Tensor:
        """Encode a 2D walkability grid into ``(H * W + 1, 22)`` token embeddings.

        Tokens ``0 .. H*W - 1`` correspond to row-major grid cells ``(y, x)``
        and token ``H * W`` is the out-of-bounds sink token.
        """
        if walkable.ndim != 2:
            raise ValueError(f"walkable must be 2D (H, W), got shape {tuple(walkable.shape)}")
        height, width = int(walkable.shape[0]), int(walkable.shape[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"walkable grid must be non-empty, got shape {(height, width)}")

        px, py = int(player_xy[0]), int(player_xy[1])
        gx, gy = int(goal_xy[0]), int(goal_xy[1])
        if not (0 <= px < width and 0 <= py < height):
            raise ValueError(f"player_xy={player_xy} out of bounds for grid {(height, width)}")
        if not (0 <= gx < width and 0 <= gy < height):
            raise ValueError(f"goal_xy={goal_xy} out of bounds for grid {(height, width)}")

        dtype = self.readout.weight.dtype
        device = self.readout.weight.device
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

        goal_idx = gy * width + gx
        player_idx = py * width + px
        h[goal_idx, CH_IS_GOAL] = 1.0
        h[player_idx, CH_IS_PLAYER] = 1.0
        # Seed initial BFS wavefront at the goal cell (t = 0 -> r=1, v=1) so after
        # T iterations v_T(cell) = max(0, T + 1 - shortest_dist(cell, goal)).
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
        goal_xy: tuple[int, int],
        num_steps: int | None = None,
        stop_when_reached: bool = False,
    ) -> BFSForwardOutput:
        """Run the looped Transformer block and read out optimal action logits.

        Loop stopping semantics:
        - ``num_steps is not None`` and ``stop_when_reached=False``:
          Executes a fixed loop of exactly ``num_steps`` iterations.
        - ``num_steps is not None`` and ``stop_when_reached=True``:
          Executes up to ``num_steps`` iterations, stopping early 2 iterations
          after the wave reaches the player (or immediately once reachability
          saturates without reaching the player).
        - ``num_steps is None`` and ``stop_when_reached=True``:
          Executes up to ``H * W`` iterations, stopping 2 iterations after the
          wave reaches the player (or immediately on reachability saturation).
        - ``num_steps is None`` and ``stop_when_reached=False``:
          Executes up to ``H * W`` iterations, stopping once the BFS wave
          saturates the entire reachable component (ensuring ``all_logits`` is
          populated at every reachable grid cell while avoiding redundant
          iterations after convergence).
        """
        if num_steps is not None and num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        height, width = int(walkable.shape[0]), int(walkable.shape[1])
        num_cells = height * width

        h = self.encode_grid(walkable, player_xy, goal_xy)
        is_player_mask = h[:num_cells, CH_IS_PLAYER]
        attn_weights = self.block.compute_attention_weights(h)

        max_steps = int(num_steps) if num_steps is not None else num_cells
        fixed_loop = num_steps is not None and not stop_when_reached

        wave_frames: list[torch.Tensor] = []
        reached_frames: list[torch.Tensor] = []

        post_reach_steps = 0
        player_reached = False

        for _ in range(max_steps):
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
                    if post_reach_steps >= 2:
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

        h_grid = h[:num_cells]
        all_logits = self.readout(h_grid).reshape(height, width, N_HEADS)
        player_vec = is_player_mask @ h_grid
        logits = self.readout(player_vec)
        action = int(torch.argmax(logits).item())
        is_reachable = bool(float((is_player_mask @ h_grid[:, CH_R]).item()) >= 0.5)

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
        )
