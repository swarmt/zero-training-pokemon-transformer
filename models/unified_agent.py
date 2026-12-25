"""Unified zero-training Pokémon Red/Blue neural agent (422 or 750 exact dense params).

Composes five analytically constructed, gradient-free PyTorch ``nn.Module``
subnetworks into a single unified model:
1. ``overworld_bfs``:
   - ``overworld_arch="conv"`` (default) / ``"convnext"`` -> ``LoopedConvBFS``
     (**66 params**, 24 nz, 3 ReLUs — depthwise 3x3 + pointwise 1x1 ReLU + residual), or
   - ``overworld_arch="transformer"`` -> ``LoopedBFSTransformer``
     (**394 params**, 69 nz, 4 ReLUs — looped MQA Transformer).
2. ``world_graph_bfs`` (``WorldGraphGNN``, **19 params**, 14 nz, 3 ReLUs):
   Looped Graph Neural Network (GNN) over the discovered cross-map warp adjacency matrix.
3. ``battle_mlp`` (``BattleMLP``, **265 params**, 105 nz, 6 ReLUs):
   Weight-shared Gen 1 type-chart & low-HP heal decision MLP.
4. ``goal_mux`` (``GoalMuxNet``, **20 params**, 17 nz, 6 ReLUs):
   Hand-written ReLU frontier detector (reusing ``dw_conv`` with 0 extra params),
   4-tier tile-goal priority multiplexer, and 2-tier world-graph goal multiplexer.
5. ``mode_gate`` (``ModeGateMLP``, **52 params**, 30 nz, 6 ReLUs):
   Hand-written 2-layer ReLU arbiter taking
   ``[in_battle, dialogue_active, is_indoor, party_empty, hp_low_and_fresh, should_interact]``
   + 4-direction overworld logits into unified **6-button Game Boy logits**
   ``[UP, DOWN, LEFT, RIGHT, A, B]`` (including starter/Pokécenter ``YES`` A-vs-B gating).

Total unified dense parameters:
- ``overworld_arch="conv"``: **422 dense params (190 non-zero, 24 ReLUs, 1.65 KB fp32 / 844 B fp16)**
- ``overworld_arch="transformer"``: **750 dense params (235 non-zero, 25 ReLUs, 2.93 KB fp32)**
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import torch
import torch.nn.functional as F
from torch import nn

from models.battle_mlp import BattleForwardOutput, BattleMLP
from models.looped_bfs_transformer import (
    DEFAULT_BETA,
    BFSForwardOutput,
    LoopedBFSTransformer,
)
from models.looped_convnext_bfs import LoopedConvBFS
from models.world_graph_bfs import WorldGraphBFSOutput, WorldGraphGNN


class GameButton(IntEnum):
    """Unified 6-button Game Boy output space."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    A = 4
    B = 5


BUTTON_NAMES: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "A", "B")

MODE_SUPPRESS_SCALE = 10000.0
MODE_BUTTON_LOGIT = 50.0
GOAL_SUPPRESS_WEIGHT = -2.0


class GoalMuxNet(nn.Module):
    """Hand-written ReLU frontier detector and goal-priority multiplexer (20 exact params).

    Sub-components (**20 dense params, 17 non-zero, 6 ReLUs**):
    - ``frontier_fc`` (`3->2+b`, 8 params, 8 nz, 2 ReLUs) + ``frontier_out`` (`2->1`, 2 params, 2 nz):
      Computes exact binary frontier ``seen & walkable & (dw_conv(1 - seen) >= 1)``
      via ``ReLU(5*seen + 5*walkable + unseen_nbr - 10) - ReLU(... - 11)``,
      reusing ``LoopedConvBFS.block.dw_conv`` with 0 extra parameters.
    - ``tile_suppress`` (`3->3`, 9 params, 6 nz, 3 ReLU tier gates):
      Strictly lower-triangular priority suppression over 4 goal tiers
      ``[0: indoor_npc, 1: frontier_and_warps, 2: gnn_exit, 3: fallback_sweep]``
      so the highest non-empty tier passes cleanly and all lower tiers are zeroed.
    - ``world_suppress`` (`1->1`, 1 param, 1 nz, 1 ReLU gate):
      2-tier priority multiplexer ``tier1 + ReLU(tier2 - 2 * sum(tier1))`` for
      ``WorldGraphGNN``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.frontier_fc = nn.Linear(3, 2, bias=True)  #  8 params (8 nz)
        self.frontier_out = nn.Linear(2, 1, bias=False)  #  2 params (2 nz)
        self.tile_suppress = nn.Linear(3, 3, bias=False)  #  9 params (6 nz)
        self.world_suppress = nn.Linear(1, 1, bias=False)  # 1 param  (1 nz)

        self._init_analytical_weights()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_analytical_weights(self) -> None:
        """Analytically construct frontier detector and priority suppression weights."""
        self.frontier_fc.weight.zero_()
        self.frontier_fc.bias.zero_()
        self.frontier_out.weight.zero_()
        self.tile_suppress.weight.zero_()
        self.world_suppress.weight.zero_()

        # Frontier detector on [seen, walkable, unseen_nbr] (unseen_nbr in {0..4}):
        #   n0 = ReLU(5*seen + 5*walkable + unseen_nbr - 10)
        #   n1 = ReLU(5*seen + 5*walkable + unseen_nbr - 11)
        # => n0 - n1 == 1.0 iff seen==1 & walkable==1 & unseen_nbr>=1, else 0.0
        for row, bias_val in ((0, -10.0), (1, -11.0)):
            self.frontier_fc.weight[row, 0] = 5.0
            self.frontier_fc.weight[row, 1] = 5.0
            self.frontier_fc.weight[row, 2] = 1.0
            self.frontier_fc.bias[row] = bias_val
        self.frontier_out.weight[0, 0] = 1.0
        self.frontier_out.weight[0, 1] = -1.0

        # Strictly lower-triangular suppression for tiers 1, 2, 3 given sums of tiers 0, 1, 2
        for out_tier_offset in range(3):
            for higher_tier in range(out_tier_offset + 1):
                self.tile_suppress.weight[out_tier_offset, higher_tier] = GOAL_SUPPRESS_WEIGHT

        # 2-tier world-graph suppression
        self.world_suppress.weight[0, 0] = GOAL_SUPPRESS_WEIGHT

    def parameter_count(self) -> int:
        """Return total number of scalar parameters (exact 20)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def detect_frontier(
        self,
        seen: torch.Tensor,
        walkable: torch.Tensor,
        dw_conv: nn.Conv2d | None = None,
    ) -> torch.Tensor:
        """Return exact binary ``(H, W)`` frontier mask of seen walkable tiles bordering fog."""
        dtype = self.frontier_fc.weight.dtype
        device = self.frontier_fc.weight.device
        seen_f = (seen.to(device=device) != 0).to(dtype)
        walk_f = (walkable.to(device=device) != 0).to(dtype)

        if dw_conv is not None:
            unseen_nbr = dw_conv((1.0 - seen_f).unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        else:
            padded = F.pad(1.0 - seen_f, (1, 1, 1, 1), mode="constant", value=0.0)
            unseen_nbr = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]

        feats = torch.stack([seen_f, walk_f, unseen_nbr], dim=-1)  # (H, W, 3)
        hidden = torch.relu(self.frontier_fc(feats))  # (H, W, 2)
        return self.frontier_out(hidden).squeeze(-1)  # (H, W) in {0, 1}

    @torch.no_grad()
    def select_tile_goals(self, tiers: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Select the highest non-empty tier from ``tiers: (4, H, W)`` strictly via ReLU weights.

        Returns ``(selected_goal_mask: (H, W), winning_tier_index: int)``, where
        ``winning_tier_index`` is in ``{0, 1, 2, 3}`` or ``-1`` if all tiers are empty.
        """
        if tiers.ndim != 3 or int(tiers.shape[0]) != 4:
            raise ValueError(f"tiers must have shape (4, H, W), got {tuple(tiers.shape)}")
        dtype = self.tile_suppress.weight.dtype
        device = self.tile_suppress.weight.device

        tiers_bin = (tiers.to(device=device).to(dtype) > 0.5).to(dtype)
        tier_sums = tiers_bin.sum(dim=(-2, -1))  # (4,)
        lower_bias = self.tile_suppress(tier_sums[:3]).unsqueeze(-1).unsqueeze(-1)  # (3, 1, 1)
        gated_lower = torch.relu(tiers_bin[1:] + lower_bias)  # (3, H, W)
        gated_tiers = torch.cat([tiers_bin[:1], gated_lower], dim=0)  # (4, H, W)

        selected_mask = gated_tiers.sum(dim=0)  # (H, W)
        active_counts = gated_tiers.sum(dim=(-2, -1))  # (4,)
        if float(active_counts.max().item()) <= 0.0:
            return selected_mask, -1
        return selected_mask, int(torch.argmax(active_counts).item())

    @torch.no_grad()
    def select_world_goals(
        self,
        tier1_maps: torch.Tensor,
        tier2_maps: torch.Tensor,
    ) -> torch.Tensor:
        """Select ``tier1_maps`` if non-empty else ``tier2_maps`` strictly via ReLU weights."""
        if tier1_maps.ndim != 1 or tier2_maps.ndim != 1 or tier1_maps.shape != tier2_maps.shape:
            raise ValueError(
                f"tier1_maps and tier2_maps must be matching 1D tensors, got "
                f"{tuple(tier1_maps.shape)} and {tuple(tier2_maps.shape)}"
            )
        dtype = self.world_suppress.weight.dtype
        device = self.world_suppress.weight.device

        t1 = (tier1_maps.to(device=device).to(dtype) > 0.5).to(dtype)
        t2 = (tier2_maps.to(device=device).to(dtype) > 0.5).to(dtype)
        t1_sum = t1.sum(dim=-1, keepdim=True)  # (1,)
        suppress_t2 = self.world_suppress(t1_sum)  # (1,)
        return t1 + torch.relu(t2 + suppress_t2)


class ModeGateMLP(nn.Module):
    """Hand-written 2-layer ReLU arbiter outputting unified 6-button logits (52 params).

    Takes 6 mode flags
    ``[0: in_battle, 1: dialogue_active, 2: is_indoor, 3: party_empty, 4: hp_low_and_fresh, 5: should_interact]``
    and 4 overworld directional logits ``[UP, DOWN, LEFT, RIGHT]`` and emits
    ``[UP, DOWN, LEFT, RIGHT, A, B]`` (**52 dense params, 30 non-zero, 6 ReLUs**):
    - Pure overworld movement (``in_battle=0, dlg=0, interact=0``): exact 4-dir BFS logits, ``A=B=0``.
    - Overworld interact (``in_battle=0, dlg=0, interact=1``): suppresses D-pad, ``A=50, B=0``.
    - Battle menu active (``in_battle=1, dlg=0``): suppresses D-pad, ``A=50, B=0``.
    - Dialogue YES prompt (``dlg=1, is_indoor=1, (party_empty | hp_low_and_fresh)``): ``A=50, B=0``.
    - Dialogue default advance (``dlg=1`` otherwise): ``A=0, B=50``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.mode_fc1 = nn.Linear(6, 5, bias=True)  # 35 params (18 nz, 5 ReLUs)
        self.mode_fc2 = nn.Linear(5, 3, bias=False)  # 15 params (10 nz)
        self.dir_gate = nn.Linear(2, 1, bias=False)  #  2 params ( 2 nz, 1 ReLU)

        self._init_analytical_weights()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_analytical_weights(self) -> None:
        """Analytically program exact 64-state truth-table gating weights."""
        self.mode_fc1.weight.zero_()
        self.mode_fc1.bias.zero_()
        self.mode_fc2.weight.zero_()
        self.dir_gate.weight.zero_()

        # mode_fc1 on [0: in_battle, 1: dlg, 2: indoor, 3: party_empty, 4: hp_low_fresh, 5: interact]:
        # n0 (yes_hi):  ReLU(2*dlg + 2*indoor + party_empty + hp_low_fresh - 4) -> in {0, 1, 2}
        # n1 (yes_sat): ReLU(2*dlg + 2*indoor + party_empty + hp_low_fresh - 5) -> in {0, 0, 1}
        # => n0 - n1 == 1 iff dlg & indoor & (party_empty | hp_low_fresh), else 0
        for row, bias_val in ((0, -4.0), (1, -5.0)):
            self.mode_fc1.weight[row, 1] = 2.0
            self.mode_fc1.weight[row, 2] = 2.0
            self.mode_fc1.weight[row, 3] = 1.0
            self.mode_fc1.weight[row, 4] = 1.0
            self.mode_fc1.bias[row] = bias_val

        # n2 (act_hi):  ReLU(in_battle + interact - 2*dlg)     -> in {0, 1, 2}
        # n3 (act_sat): ReLU(in_battle + interact - 2*dlg - 1) -> in {0, 0, 1}
        # => n2 - n3 == 1 iff !dlg & (in_battle | interact), else 0
        for row, bias_val in ((2, 0.0), (3, -1.0)):
            self.mode_fc1.weight[row, 0] = 1.0
            self.mode_fc1.weight[row, 1] = -2.0
            self.mode_fc1.weight[row, 5] = 1.0
            self.mode_fc1.bias[row] = bias_val

        # n4 (dlg_pass): ReLU(dlg) -> dlg in {0, 1}
        self.mode_fc1.weight[4, 1] = 1.0
        self.mode_fc1.bias[4] = 0.0

        # mode_fc2 -> [0: suppress_dir, 1: A_logit, 2: B_logit]
        # Let yes = n0 - n1, act = n2 - n3, b = n4 - (n0 - n1):
        #   suppress = 10000 * (yes + act + b) = 10000 * (n4 + n2 - n3)
        #   A_logit  =    50 * (yes + act)     =    50 * (n0 - n1 + n2 - n3)
        #   B_logit  =    50 * (n4 - yes)      =    50 * (-n0 + n1 + n4)
        self.mode_fc2.weight[0, 2] = MODE_SUPPRESS_SCALE
        self.mode_fc2.weight[0, 3] = -MODE_SUPPRESS_SCALE
        self.mode_fc2.weight[0, 4] = MODE_SUPPRESS_SCALE

        self.mode_fc2.weight[1, 0] = MODE_BUTTON_LOGIT
        self.mode_fc2.weight[1, 1] = -MODE_BUTTON_LOGIT
        self.mode_fc2.weight[1, 2] = MODE_BUTTON_LOGIT
        self.mode_fc2.weight[1, 3] = -MODE_BUTTON_LOGIT

        self.mode_fc2.weight[2, 0] = -MODE_BUTTON_LOGIT
        self.mode_fc2.weight[2, 1] = MODE_BUTTON_LOGIT
        self.mode_fc2.weight[2, 4] = MODE_BUTTON_LOGIT

        # Shared directional suppressor: ReLU(ov_dir - suppress_dir)
        self.dir_gate.weight[0, 0] = 1.0
        self.dir_gate.weight[0, 1] = -1.0

    def parameter_count(self) -> int:
        """Return total number of scalar parameters (exact 52)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def forward(self, mode_flags: torch.Tensor, overworld_logits: torch.Tensor) -> torch.Tensor:
        """Compute unified ``(..., 6)`` button logits ``[UP, DOWN, LEFT, RIGHT, A, B]``."""
        dtype = self.mode_fc1.weight.dtype
        device = self.mode_fc1.weight.device
        flags = mode_flags.to(dtype=dtype, device=device)
        ov = overworld_logits.to(dtype=dtype, device=device)

        mode_out = self.mode_fc2(torch.relu(self.mode_fc1(flags)))  # (..., 3)
        suppress = mode_out[..., 0:1].expand_as(ov)  # (..., 4)
        ab_logits = mode_out[..., 1:3]  # (..., 2)

        dir_pairs = torch.stack([ov, suppress], dim=-1)  # (..., 4, 2)
        gated_dirs = torch.relu(self.dir_gate(dir_pairs)).squeeze(-1)  # (..., 4)
        return torch.cat([gated_dirs, ab_logits], dim=-1)  # (..., 6)


@dataclass(frozen=True)
class UnifiedForwardOutput:
    """Structured decision output from ``UnifiedZeroTrainPokemonNet``."""

    button_logits: torch.Tensor
    button: GameButton
    button_name: str
    mode: str
    overworld_output: BFSForwardOutput | None = None
    world_graph_output: WorldGraphBFSOutput | None = None
    battle_output: BattleForwardOutput | None = None


class UnifiedZeroTrainPokemonNet(nn.Module):
    """Single unified zero-training PyTorch model for Pokémon Red/Blue (422 or 750 params).

    Supports ``overworld_arch="conv"`` (default) / ``"convnext"`` (66-param O(HW)
    ``LoopedConvBFS`` -> **422** total params / 1.65 KB fp32 / 844 B fp16) or
    ``overworld_arch="transformer"`` (394-param MQA
    ``LoopedBFSTransformer`` -> **750** total params).
    """

    def __init__(
        self,
        beta: float = DEFAULT_BETA,
        heal_threshold: float = 0.35,
        overworld_arch: str = "conv",
    ) -> None:
        super().__init__()
        arch = overworld_arch.strip().lower()
        if arch == "transformer":
            self.overworld_bfs: LoopedBFSTransformer | LoopedConvBFS = LoopedBFSTransformer(
                beta=beta
            )
        elif arch in ("conv", "convnext"):
            self.overworld_bfs = LoopedConvBFS()
        else:
            raise ValueError(
                f"overworld_arch must be 'transformer', 'conv', or 'convnext', got {overworld_arch!r}"
            )
        self.overworld_arch = arch
        self.world_graph_bfs = WorldGraphGNN()
        self.battle_mlp = BattleMLP(heal_threshold=heal_threshold)
        self.goal_mux = GoalMuxNet()
        self.mode_gate = ModeGateMLP()
        self.requires_grad_(False)

    def parameter_count(self) -> int:
        """Return total number of scalar parameters across all subnetworks (422 for conv/convnext, 750 for transformer)."""
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> dict[str, int]:
        """Return per-subnetwork dense parameter counts."""
        return {
            "overworld_bfs": self.overworld_bfs.parameter_count(),
            "world_graph_bfs": self.world_graph_bfs.parameter_count(),
            "battle_mlp": self.battle_mlp.parameter_count(),
            "goal_mux": self.goal_mux.parameter_count(),
            "mode_gate": self.mode_gate.parameter_count(),
            "total": self.parameter_count(),
        }

    @torch.no_grad()
    def detect_frontier(self, seen: torch.Tensor, walkable: torch.Tensor) -> torch.Tensor:
        """Detect Fog-of-War frontier via ``goal_mux.detect_frontier`` reusing ``dw_conv``."""
        dw_conv = (
            self.overworld_bfs.block.dw_conv
            if isinstance(self.overworld_bfs, LoopedConvBFS)
            else None
        )
        return self.goal_mux.detect_frontier(seen, walkable, dw_conv=dw_conv)

    @torch.no_grad()
    def plan_world_graph(
        self,
        adj: torch.Tensor,
        goal_map_mask: torch.Tensor,
        current_map_idx: int = 0,
        num_steps: int | None = None,
    ) -> WorldGraphBFSOutput:
        """Run cross-map neural wave propagation via ``self.world_graph_bfs``."""
        return self.world_graph_bfs(
            adj=adj,
            goal_map_mask=goal_map_mask,
            current_map_idx=current_map_idx,
            num_steps=num_steps,
        )

    @torch.no_grad()
    def forward(
        self,
        *,
        in_battle: bool = False,
        dialogue_active: bool = False,
        is_indoor: bool = False,
        party_empty: bool = False,
        hp_low_and_fresh: bool = False,
        need_yes_prompt: bool | None = None,
        should_interact: bool = False,
        walkable: torch.Tensor | None = None,
        player_xy: tuple[int, int] | None = None,
        goal_xy: tuple[int, int] | None = None,
        goal_mask: torch.Tensor | None = None,
        num_steps: int | None = None,
        stop_when_reached: bool = False,
        world_adj: torch.Tensor | None = None,
        world_goal_mask: torch.Tensor | None = None,
        current_map_idx: int = 0,
        player_types: Sequence[int | str] | None = None,
        enemy_types: Sequence[int | str] | None = None,
        move_types: Sequence[int | str] | None = None,
        move_powers: Sequence[int] | None = None,
        move_pps: Sequence[int] | None = None,
        move_names: Sequence[str] | None = None,
        move_ids: Sequence[int] | None = None,
        hp_ratio: float = 1.0,
        has_potion: bool = False,
        types_are_ram_ids: bool = False,
    ) -> UnifiedForwardOutput:
        """Run unified zero-training perception-to-action forward pass.

        Always produces 6-button logits ``[UP, DOWN, LEFT, RIGHT, A, B]`` via
        ``self.mode_gate``, plus ``overworld_output``, ``world_graph_output``,
        and ``battle_output`` whenever the corresponding inputs are supplied.

        Supports both the raw dialogue context flags
        ``(is_indoor, party_empty, hp_low_and_fresh)`` (evaluated inside
        ``ModeGateMLP``'s hand-written ReLU weights) and the legacy
        ``need_yes_prompt`` keyword argument for backwards compatibility.
        """
        dtype = self.mode_gate.mode_fc1.weight.dtype
        device = self.mode_gate.mode_fc1.weight.device

        world_graph_output: WorldGraphBFSOutput | None = None
        if world_adj is not None and world_goal_mask is not None:
            world_graph_output = self.world_graph_bfs(
                adj=world_adj,
                goal_map_mask=world_goal_mask,
                current_map_idx=current_map_idx,
            )

        battle_output: BattleForwardOutput | None = None
        if (
            in_battle
            and not dialogue_active
            and player_types is not None
            and enemy_types is not None
            and move_types is not None
            and move_powers is not None
            and move_pps is not None
        ):
            battle_output = self.battle_mlp.select_action(
                player_types=player_types,
                enemy_types=enemy_types,
                move_types=move_types,
                move_powers=move_powers,
                move_pps=move_pps,
                hp_ratio=hp_ratio,
                has_potion=has_potion,
                move_names=move_names,
                move_ids=move_ids,
                types_are_ram_ids=types_are_ram_ids,
            )

        overworld_output: BFSForwardOutput | None = None
        ov_logits = torch.zeros((4,), dtype=dtype, device=device)
        if (
            not in_battle
            and walkable is not None
            and player_xy is not None
            and (goal_xy is not None or goal_mask is not None)
        ):
            overworld_output = self.overworld_bfs(
                walkable=walkable,
                player_xy=player_xy,
                goal_xy=goal_xy,
                num_steps=num_steps,
                stop_when_reached=stop_when_reached,
                goal_mask=goal_mask,
            )
            ov_logits = overworld_output.logits

        # Map legacy need_yes_prompt=True into (is_indoor=True, party_empty=True)
        # so the exact same ModeGateMLP ReLU YES-neurons handle both interfaces.
        eff_indoor = bool(is_indoor)
        eff_party_empty = bool(party_empty)
        eff_hp_low_fresh = bool(hp_low_and_fresh)
        if need_yes_prompt is True:
            eff_indoor = True
            eff_party_empty = True
        elif need_yes_prompt is False and not (eff_indoor or eff_party_empty or eff_hp_low_fresh):
            eff_indoor = False

        mode_flags = torch.tensor(
            [
                1.0 if in_battle else 0.0,
                1.0 if dialogue_active else 0.0,
                1.0 if eff_indoor else 0.0,
                1.0 if eff_party_empty else 0.0,
                1.0 if eff_hp_low_fresh else 0.0,
                1.0 if should_interact else 0.0,
            ],
            dtype=dtype,
            device=device,
        )
        button_logits = self.mode_gate(mode_flags, ov_logits)
        button = GameButton(int(torch.argmax(button_logits).item()))
        button_name = BUTTON_NAMES[int(button)]

        if in_battle and not dialogue_active:
            mode = "BATTLE_MLP"
        elif dialogue_active:
            mode = "DIALOGUE"
        elif should_interact:
            mode = "INTERACT"
        elif self.overworld_arch == "transformer":
            mode = "OVERWORLD_TRANSFORMER"
        else:
            mode = "OVERWORLD_CONVNET"

        return UnifiedForwardOutput(
            button_logits=button_logits,
            button=button,
            button_name=button_name,
            mode=mode,
            overworld_output=overworld_output,
            world_graph_output=world_graph_output,
            battle_output=battle_output,
        )
