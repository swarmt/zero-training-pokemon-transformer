"""Zero-training, weight-space-programmed Looped ConvNet BFS (66 exact dense params).

Inspired by Yang, Moon & Bhattad's *"ConvNets Beat Transformers in
Parameter-Matched Looped Vision Models"* (Dec 2026), this module replaces the
``O((HW)^2)`` MQA spatial mixing of ``LoopedBFSTransformer`` with a minimal
weight-tied ``O(HW)`` Looped ConvNet BFS block (depthwise 3x3 + pointwise 1x1
ReLU + residual).

Every parameter is analytically constructed by hand with ``requires_grad=False``.
Produces bitwise-identical BFS wavefronts, reachability histories, and action
logits to ``LoopedBFSTransformer`` at **6x fewer parameters** and **O(HW)**
complexity.

Architecture (**66 exact dense parameters, 24 non-zero, 264 bytes float32**):
- Spatial state tensor ``x`` of shape ``(1, 4, H, W)``:
  ``[0: is_walkable, 1: is_goal, 2: r, 3: v]``.
- Single weight-tied ``LoopedConvBFSBlock`` (30 params):
  - ``dw_conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)`` (9 params, 4 nz):
    4-neighbor cross kernel ``[[0,1,0],[1,0,1],[0,1,0]]`` gathering ``Σr`` with
    exact zero-padding at grid boundaries (intrinsic OOB sink).
  - ``pw_fc1 = nn.Conv2d(4, 3, kernel_size=1, bias=True)`` (15 params, 11 nz):
    deadzone-thresholded binary BFS step ``ReLU(4z - 2) - ReLU(4z - 3)`` plus
    ``ReLU(r)`` pass-through.
  - ``pw_fc2 = nn.Conv2d(3, 2, kernel_size=1, bias=False)`` (6 params, 5 nz):
    residual updates ``r <- r_new`` and ``v <- v + r_new``.
- ``dir_readout = nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=False)`` (36 params, 4 nz):
  4 shifted 1-hot directional kernels reading ``[v_UP, v_DOWN, v_LEFT, v_RIGHT]``
  simultaneously at every grid cell (exact ``0.0`` for walls & OOB).
"""

from __future__ import annotations

import torch
from torch import nn

from models.looped_bfs_transformer import BFSForwardOutput

CH_CONV_WALKABLE = 0
CH_CONV_GOAL = 1
CH_CONV_R = 2
CH_CONV_V = 3
CONV_CHANNELS = 4


class LoopedConvBFSBlock(nn.Module):
    """Looped ConvNet BFS block (depthwise 3x3 + pointwise 1x1 ReLU + residual, 30 params).

    Inspired by Yang, Moon & Bhattad (Dec 2026).
    """

    def __init__(self) -> None:
        super().__init__()
        # Depthwise 3x3 spatial mixer gathering 4-connected neighbor reachability sum
        self.dw_conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)  #  9 params
        # Pointwise 1x1 ReLU MLP executing exact deadzone BFS update on [w, g, r, nbr_r]
        self.pw_fc1 = nn.Conv2d(4, 3, kernel_size=1, bias=True)  # 15 params
        self.pw_fc2 = nn.Conv2d(3, 2, kernel_size=1, bias=False)  #  6 params

        self._init_analytical_weights()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_analytical_weights(self) -> None:
        """Analytically construct depthwise 3x3 cross kernel and 1x1 ReLU MLP weights."""
        self.dw_conv.weight.zero_()
        self.pw_fc1.weight.zero_()
        self.pw_fc1.bias.zero_()
        self.pw_fc2.weight.zero_()

        # 4-connected von Neumann neighborhood kernel [[0,1,0],[1,0,1],[0,1,0]]
        self.dw_conv.weight[0, 0, 0, 1] = 1.0  # UP
        self.dw_conv.weight[0, 0, 2, 1] = 1.0  # DOWN
        self.dw_conv.weight[0, 0, 1, 0] = 1.0  # LEFT
        self.dw_conv.weight[0, 0, 1, 2] = 1.0  # RIGHT

        # Pointwise 1x1 MLP on [0: is_walkable, 1: is_goal, 2: r, 3: nbr_r]:
        # z = r + nbr_r + 10*is_goal - 6*(1 - is_walkable)
        #   = 6*is_walkable + 10*is_goal + r + nbr_r - 6
        # 4*z - 2 = 24*is_walkable + 40*is_goal + 4*r + 4*nbr_r - 26
        # 4*z - 3 = 24*is_walkable + 40*is_goal + 4*r + 4*nbr_r - 27
        for neuron_idx, bias_val in ((0, -26.0), (1, -27.0)):
            self.pw_fc1.weight[neuron_idx, 0, 0, 0] = 24.0  # is_walkable
            self.pw_fc1.weight[neuron_idx, 1, 0, 0] = 40.0  # is_goal
            self.pw_fc1.weight[neuron_idx, 2, 0, 0] = 4.0  # r
            self.pw_fc1.weight[neuron_idx, 3, 0, 0] = 4.0  # nbr_r
            self.pw_fc1.bias[neuron_idx] = bias_val

        # Neuron 2: pass-through ReLU(r) to reset r <- r_new via residual (-r)
        self.pw_fc1.weight[2, 2, 0, 0] = 1.0
        self.pw_fc1.bias[2] = 0.0

        # Residual pw_fc2 outputs [delta_r, delta_v]:
        #   r <- r + (n0 - n1 - n2) = r_new
        #   v <- v + (n0 - n1)      = v + r_new
        self.pw_fc2.weight[0, 0, 0, 0] = 1.0
        self.pw_fc2.weight[0, 1, 0, 0] = -1.0
        self.pw_fc2.weight[0, 2, 0, 0] = -1.0

        self.pw_fc2.weight[1, 0, 0, 0] = 1.0
        self.pw_fc2.weight[1, 1, 0, 0] = -1.0

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute one Looped ConvNet BFS propagation step on ``x: (B, 4, H, W)``."""
        nbr_r = self.dw_conv(x[:, CH_CONV_R : CH_CONV_R + 1])
        mlp_in = torch.cat([x[:, :3], nbr_r], dim=1)
        hidden = torch.relu(self.pw_fc1(mlp_in))
        delta_rv = self.pw_fc2(hidden)
        rv_next = x[:, CH_CONV_R : CH_CONV_V + 1] + delta_rv
        return torch.cat([x[:, :2], rv_next], dim=1)


class LoopedConvBFS(nn.Module):
    """Drop-in O(HW) zero-training Looped ConvNet BFS planner (66 exact dense params).

    Uses a weight-tied depthwise 3x3 + pointwise 1x1 ReLU + residual block,
    inspired by Yang, Moon & Bhattad (Dec 2026).
    """

    def __init__(self) -> None:
        super().__init__()
        self.block = LoopedConvBFSBlock()  # 30 params
        self.dir_readout = nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=False)  # 36 params

        self._init_readout()
        self.requires_grad_(False)

    @property
    def readout(self) -> nn.Conv2d:
        """Backwards-compatible alias exposing ``.weight.device`` (zero extra params)."""
        return self.dir_readout

    @torch.no_grad()
    def _init_readout(self) -> None:
        """Analytically construct 4 shifted 1-hot kernels reading [v_U, v_D, v_L, v_R]."""
        self.dir_readout.weight.zero_()
        self.dir_readout.weight[0, 0, 0, 1] = 1.0  # UP    (y - 1, x)
        self.dir_readout.weight[1, 0, 2, 1] = 1.0  # DOWN  (y + 1, x)
        self.dir_readout.weight[2, 0, 1, 0] = 1.0  # LEFT  (y, x - 1)
        self.dir_readout.weight[3, 0, 1, 2] = 1.0  # RIGHT (y, x + 1)

    def parameter_count(self) -> int:
        """Return total number of scalar parameters in the model (exact 66)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def encode_grid(
        self,
        walkable: torch.Tensor,
        player_xy: tuple[int, int],
        goal_xy: tuple[int, int] | None = None,
        goal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a 2D walkability grid into ``(1, 4, H, W)`` spatial channels."""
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

        dtype = self.dir_readout.weight.dtype
        device = self.dir_readout.weight.device

        x = torch.zeros((1, CONV_CHANNELS, height, width), dtype=dtype, device=device)
        x[0, CH_CONV_WALKABLE] = (walkable.to(device=device) != 0).to(dtype)

        if goal_mask is not None:
            gm = (goal_mask.to(device=device).to(dtype) > 0.5).to(dtype)
            x[0, CH_CONV_GOAL] = gm
            x[0, CH_CONV_R] = gm
            x[0, CH_CONV_V] = gm

        if goal_xy is not None:
            gx, gy = int(goal_xy[0]), int(goal_xy[1])
            x[0, CH_CONV_GOAL, gy, gx] = 1.0
            x[0, CH_CONV_R, gy, gx] = 1.0
            x[0, CH_CONV_V, gy, gx] = 1.0

        return x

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
        """Run the looped ConvNeXt BFS block and return ``BFSForwardOutput``.

        Matches ``LoopedBFSTransformer.forward`` semantics and output shapes
        100% identically for both single-goal (``goal_xy``) and multi-source
        (``goal_mask``) planning.
        """
        if num_steps is not None and num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        height, width = int(walkable.shape[0]), int(walkable.shape[1])
        px, py = int(player_xy[0]), int(player_xy[1])

        x = self.encode_grid(walkable, player_xy, goal_xy, goal_mask=goal_mask)

        max_steps = int(num_steps) if num_steps is not None else height * width
        fixed_loop = num_steps is not None and not stop_when_reached

        wave_frames: list[torch.Tensor] = []
        reached_frames: list[torch.Tensor] = []

        post_reach_steps = 0
        player_reached = False
        x_last_in = x

        for _ in range(max_steps):
            x_last_in = x
            prev_r = x[0, CH_CONV_R]
            x = self.block(x)
            curr_r = x[0, CH_CONV_R]
            curr_v = x[0, CH_CONV_V]

            wave_frames.append(curr_v.clone())
            reached_frames.append(curr_r.clone())

            if fixed_loop:
                continue

            if stop_when_reached:
                if not player_reached and float(curr_r[py, px].item()) >= 0.5:
                    player_reached = True
                if player_reached:
                    if post_reach_steps >= 1:
                        break
                    post_reach_steps += 1
                elif torch.equal(curr_r, prev_r):
                    break
            else:
                if torch.equal(curr_r, prev_r):
                    break

        # Simultaneous 4-direction wave readout via shifted 3x3 conv kernels
        all_logits = (
            self.dir_readout(x[:, CH_CONV_V : CH_CONV_V + 1])
            .squeeze(0)
            .permute(1, 2, 0)
            .contiguous()
        )  # (H, W, 4)
        logits = all_logits[py, px].clone()
        action = int(torch.argmax(logits).item())
        is_reachable = bool(float(x[0, CH_CONV_R, py, px].item()) >= 0.5)

        # Populate compatible live activation telemetry for the 1080p visualizer
        dtype = x.dtype
        device = x.device
        xc = float(px) - (width - 1) / 2.0
        yc = float(py) - (height - 1) / 2.0
        player_residual = torch.tensor(
            [
                xc,
                yc,
                xc * xc + yc * yc,
                1.0,
                0.0,
                float(x[0, CH_CONV_WALKABLE, py, px].item()),
                float(x[0, CH_CONV_GOAL, py, px].item()),
                float(x[0, CH_CONV_R, py, px].item()),
                float(x[0, CH_CONV_V, py, px].item()),
                0.0,
            ],
            dtype=dtype,
            device=device,
        )
        ones_grid = torch.ones((1, 1, height, width), dtype=dtype, device=device)
        in_bounds_dirs = self.dir_readout(ones_grid)[0, :, py, px]
        player_head_oob_weights = (1.0 - in_bounds_dirs).clone()

        nbr_r_last = self.block.dw_conv(x_last_in[:, CH_CONV_R : CH_CONV_R + 1])
        mlp_in_last = torch.cat([x_last_in[:, :3], nbr_r_last], dim=1)
        hidden_last = torch.relu(self.block.pw_fc1(mlp_in_last))[0, :, py, px]
        player_ffn_hidden = torch.cat(
            [hidden_last, nbr_r_last[0, 0, py, px].reshape(1)],
            dim=0,
        )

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


# Backwards-compatible aliases
LoopedConvNeXtBFSBlock = LoopedConvBFSBlock
LoopedConvNeXtBFS = LoopedConvBFS
