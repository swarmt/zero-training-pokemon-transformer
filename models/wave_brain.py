"""Tropical (Max-Plus) Value Iteration Network for Pokémon Red & Blue (Pallet -> Brock).

Architecture:
  A zero-training, hand-written PyTorch **Tropical (Max-Plus) Value Iteration Network**
  (Tamar et al. 2016 *Value Iteration Networks*; Zhang et al. 2018 *Tropical Geometry of
  Deep Neural Networks*, with ``max`` as tropical addition and ``-cost`` as tropical
  multiplication).

  - One parameter-free grid ``wave()`` operator (max of two 1-D axial max-pools:
    ``(3, 1)`` and ``(1, 3)``) drives Overworld (``H x W``), Battle Main (``2 x 2``),
    and Battle Move (``4 x 1``) value iteration.
  - A matching max-plus ``scatter_reduce_`` wave propagates the 3 Smells (unbored indoor
    NPCs, unexplored coarse fog / uncrossed doors, blackout rematch map) across the
    discovered room graph with zero self-echo.
  - Structural destination-blindness: ``obs.warps`` is never read; doorways are learned
    solely from ``obs.visible_warp_coords`` and crossed transitions.

Footprint (reported separately):
  - **Weights:** ``17`` hand-tuned ``nn.Parameter`` scalars (``34 B`` in ``fp16``,
    ``68 B`` in ``fp32``, ``0`` buffers, ``requires_grad=False``).
  - **Persistent state (``WaveMemory.nbytes()``):** ``4,688 B`` (**4.58 KB** < 8 KB
    1989 Game Boy WRAM) via ``MAX_SLOTS = 32`` dynamic map slots and integer-tick
    ``uint8`` decay (bit-exact ``fp32 == fp16`` button-stream parity on ``d=0``).
  - **Transient forward scratch (``WaveBrain.scratch_nbytes()``):** formula estimate
    ``37 * (h+2) * (w+2) * elem_bytes`` (~225 KB in ``fp16`` on ``72 x 40``; ~10.4 KB
    on ``10 x 10``; discarded immediately after ``forward()``).

Scope, Inputs, Structural Heuristics & Branchless Boundary:
  - Covers the Pallet Town -> Brock horizon (``MAX_SLOTS = 32``, ``PAD_H = 74, PAD_W = 42``;
    not full Kanto; visiting a 33rd distinct map raises ``RuntimeError``).
  - **All RAM/ROM inputs read via ``EnvObservation``:** ``map_id``, ``map_dims``,
    ``connections`` keys (``is_indoor = len(connections) == 0``), ``player_x/y``,
    ``facing_onehot``, local ``9 x 10`` walkability, ``visible_warp_coords``,
    ``visible_npcs`` (including NPC slot IDs and hidden-object flags), ``dialogue_active``,
    ``in_battle`` / menu flags / menu cursors, ``party_count``, ``party_hp_ratio``,
    ``party_fainted``, ``badges_mask``, ``bag_items``, ``player_types``, ``move_ids``,
    WRAM move PP (``0xD02D``), and ROM move power/type (``0x38000``).
  - **Structural heuristics & uncounted constants:** reverse-edge & landing-door
    inference on map transitions; outdoor doorway step-off guess from local wall layout;
    locked-door countdown (``LOCKED_DST = 253 -> LOCKED_MIN = 221``); pre-stamp
    story-NPC spawn boredom reset; collinear 2-tile counter talk; 2-step warp-fade wait
    (``R_FADE_LEFT = 2``); boredom resets on ``party/bag/badges`` signature changes;
    indoor starter YES when ``party_count == 0``; fixed-capacity table drops
    (``128`` doors/edges, ``64`` NPCs) and map-dim clamp (``72 x 40``); structural
    constants (``0.5 * step_cost``, ``4.0 * step_cost``, ``5 x 5`` coarse stamp window,
    ``8 x 8`` coarse sector grid, ``grid_iters = 128``, ``world_iters = 12``).
  - **Branchless boundary:** Exactly 5 helper functions are AST-verified zero-``If`` /
    zero-``torch.where``: ``nbr_max``, ``wave`` (fixed ``for`` loop), ``battle_wave``,
    ``spatial_wave``, and ``policy_forward``. Perception marshaling (``encode_wave_obs``),
    compact ``uint8`` table bookkeeping (``_update_memory``), and state/goal assembly
    in ``forward`` use standard Python control flow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import torch
import torch.nn.functional as F
from torch import nn

from env.ram_map import EnvObservation


class GameButton(IntEnum):
    """Raw Game Boy button indices emitted directly to PyBoy."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    A = 4
    B = 5


BUTTON_NAMES: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "A", "B")
ACTION_DELTAS: tuple[tuple[int, int], ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))

MAX_SLOTS = 32  # Dynamic map-ID slots (zero aliasing; raises on 33rd distinct map)
PAD_H, PAD_W = 74, 42  # 1-tile outer portal ring around Pallet->Brock max dims (72 x 40)
MAX_DOORS, MAX_EDGES, MAX_NPCS_MEM = 128, 128, 64
EMPTY_SLOT = 255
UNCROSSED_DST = 254
LOCKED_DST, LOCKED_MIN = 253, 221  # Locked-door countdown (253 -> 221 re-opens to 254)
BORDER_BASE = 250  # 250=N, 251=S, 252=W, 253=E

# 22 int16 scalar registers (44 B) inside WaveMemory.scalars
R_INIT, R_STEP, R_CUR_MAP, R_PREV_X, R_PREV_Y, R_PREV_BTN = 0, 1, 2, 3, 4, 5
R_EXP_ACTIVE, R_EXP_X, R_EXP_Y, R_EXP_DLG, R_DLG_STREAK = 6, 7, 8, 9, 10
R_PREV_BTL, R_PREV_FAINT, R_LAND_FROM, R_PREV_PARTY, R_PREV_BADGES = 11, 12, 13, 14, 15
R_PREV_BAG_LO, R_PREV_BAG_HI, R_FADE_LEFT, R_CUR_H, R_CUR_W = 16, 17, 18, 19, 20
R_PENDING_NPC_IDX = 21


def nbr_max(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free 4-neighbor max via two 1-D axial max-pools ``(3,1)`` and ``(1,3)``."""
    v = F.max_pool2d(x, kernel_size=(3, 1), stride=1, padding=(1, 0))
    h = F.max_pool2d(x, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.maximum(v, h)


def wave(
    src: torch.Tensor, open_mask: torch.Tensor, cost: torch.Tensor, iters: int = 128
) -> torch.Tensor:
    """Branchless max-plus Value Iteration wave (``0`` params, ``0`` Python branches)."""
    s = src
    for _ in range(iters):
        s = torch.maximum(src, open_mask * torch.relu(nbr_max(s) - cost))
    return s


@dataclass
class WaveMemory:
    """Fixed-shape persistent recurrent state (**4,688 bytes / 4.58 KB** total)."""

    cur_grid: torch.Tensor  # (74, 42) uint8: 0=unseen, 1=wall, 2..255=walkable+boredom
    coarse_seen: torch.Tensor  # (32, 8) uint8: 64-bit (8x8) explored sector bitmask/slot
    known_doors: torch.Tensor  # (128, 4) uint8: [src_slot, x_or_border, y, dst_or_cd]
    edges: torch.Tensor  # (128, 3) uint8: [src_slot, dst_slot, edge_boredom]
    known_npcs: torch.Tensor  # (64, 5) uint8: [slot, npc_id, x, y, boredom]
    map_flags: torch.Tensor  # (32,) uint8: bit0=vis, bit1=ind, bit2=frt, bit3=lost
    slot_map_id: torch.Tensor  # (32,) uint8: raw 8-bit map_id per slot (255=empty)
    scalars: torch.Tensor  # (22,) int16: transition & expectation registers

    def nbytes(self) -> int:
        return sum(
            getattr(self, f).numel() * getattr(self, f).element_size()
            for f in self.__dataclass_fields__
        )


@dataclass(frozen=True)
class WaveObs:
    """Pure perception projection of ``EnvObservation`` (never accesses ``obs.warps``)."""

    raw_map_id: int
    h_dim: int
    w_dim: int
    px: int
    py: int
    vx0: int
    vy0: int
    local_walkable: torch.Tensor  # (lh, lw) uint8 {0, 1}
    facing_onehot: torch.Tensor  # (4,) float
    move_feats: torch.Tensor  # (4, 3) float: [log2_power, is_stab, is_empty_or_0pp]
    battle_flags: torch.Tensor  # (3,) float: [in_battle, main_menu, move_menu]
    menu_pos: tuple[int, int, int]  # (main_row, main_col, move_cursor)
    is_indoor: bool
    dialogue_active: bool
    party_count: int
    party_hp_ratio: float
    party_fainted: bool
    badges_mask: int
    bag_sig16: tuple[int, int]
    connections: tuple[str, ...]
    visible_warp_coords: tuple[tuple[int, int], ...]
    visible_npcs: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class WaveStepOutput:
    """Output of one raw Game Boy button step."""

    button: GameButton
    button_name: str
    button_logits: torch.Tensor  # (6,) [UP, DOWN, LEFT, RIGHT, A, B]
    peak_scent: float


def _first(mask: torch.Tensor) -> int:
    """Return first True index in a 1-D bool tensor, or ``-1`` if none."""
    nz = torch.nonzero(mask, as_tuple=False)
    return int(nz[0].item()) if nz.numel() > 0 else -1


def _bag_sig16(obs: EnvObservation) -> tuple[int, int]:
    h_val = 0
    for item_id, qty in sorted(obs.bag_items):
        if qty > 0:
            h_val = ((h_val * 131) + int(item_id) + 1) & 0x3FFFFFFF
    return (h_val & 0x7FFF, (h_val >> 15) & 0x7FFF)


def encode_wave_obs(obs: EnvObservation, device: torch.device, dtype: torch.dtype) -> WaveObs:
    """Pure perception marshaling (zero weights, zero policy, zero ``obs.warps`` reads)."""
    h_dim = max(1, min(PAD_H - 2, int(obs.map_dims[0])))
    w_dim = max(1, min(PAD_W - 2, int(obs.map_dims[1])))
    px, py = max(0, min(w_dim - 1, int(obs.player_x))), max(0, min(h_dim - 1, int(obs.player_y)))
    ptypes = set(obs.player_types)
    feats = [
        [
            math.log2(pw) if pw > 0 else 0.0,
            1.0 if (pw > 0 and int(obs.move_types[i]) in ptypes) else 0.0,
            1.0 if (int(obs.move_ids[i]) == 0 or int(obs.move_pps[i]) <= 0) else 0.0,
        ]
        for i, pw in enumerate(int(p) for p in obs.move_powers)
    ]
    return WaveObs(
        raw_map_id=int(obs.map_id) & 0xFF,
        h_dim=h_dim,
        w_dim=w_dim,
        px=px,
        py=py,
        vx0=px - int(obs.local_player_xy[0]),
        vy0=py - int(obs.local_player_xy[1]),
        local_walkable=torch.as_tensor(obs.local_walkable, dtype=torch.uint8, device=device),
        facing_onehot=torch.as_tensor(obs.facing_onehot, dtype=dtype, device=device),
        move_feats=torch.tensor(feats, dtype=dtype, device=device),
        battle_flags=torch.tensor(
            [float(obs.in_battle), float(obs.battle_main_menu), float(obs.battle_move_menu)],
            dtype=dtype,
            device=device,
        ),
        menu_pos=(
            max(0, min(1, int(obs.battle_menu_row))),
            max(0, min(1, int(obs.battle_menu_col))),
            max(0, min(3, int(obs.battle_move_cursor))),
        ),
        is_indoor=bool(obs.is_indoor),
        dialogue_active=bool(obs.dialogue_active),
        party_count=int(obs.party_count),
        party_hp_ratio=float(obs.party_hp_ratio),
        party_fainted=bool(obs.party_fainted),
        badges_mask=int(obs.badges_mask),
        bag_sig16=_bag_sig16(obs),
        connections=tuple(obs.connections.keys()),
        visible_warp_coords=tuple((int(x), int(y)) for x, y in obs.visible_warp_coords),
        visible_npcs=tuple((int(x), int(y), int(s)) for x, y, s in obs.visible_npcs),
    )


class WaveBrain(nn.Module):
    """17-parameter Tropical Value Iteration Network (34 B fp16, 4.58 KB persistent RAM)."""

    def __init__(self, *, grid_iters: int = 128, world_iters: int = 12) -> None:
        super().__init__()
        self.grid_iters = int(grid_iters)
        self.world_iters = int(world_iters)

        # ALL 17 causally active weights (34 B fp16 / 68 B fp32; 0 buffers)
        # 1. Smells: [w_base (tied talk & explore), w_rematch]
        self.smell_w = nn.Parameter(torch.tensor([200.0, 250.0]), requires_grad=False)
        # 2. Wave propagation: [step_cost, hop_cost, pass_thresh]
        self.wave_w = nn.Parameter(torch.tensor([0.25, 12.0, 24.0]), requires_grad=False)
        # 3. Memory dynamics: [visit_b, surprise_b, pushback_b, npc_b, edge_b, tile_d, edge_d, npc_d]
        self.mem_w = nn.Parameter(
            torch.tensor([2.0, 48.0, 120.0, 254.0, 18.0, 12.0, 48.0, 96.0]), requires_grad=False
        )
        # 4. Battle move scorer: [w_log2_power, w_stab] (1.25 -> 2^(1.25/2) = 1.54x Gen 1 STAB)
        self.move_w = nn.Parameter(torch.tensor([2.0, 1.25]), requires_grad=False)
        # 5. Indoor dialogue YES gate: [hp_heal_thresh, dlg_streak_max]
        self.policy_w = nn.Parameter(torch.tensor([0.55, 25.0]), requires_grad=False)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def nonzero_parameter_count(self) -> int:
        return sum(int((p != 0).sum().item()) for p in self.parameters())

    def weight_nbytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    @staticmethod
    def scratch_nbytes(h: int = 72, w: int = 40, elem_bytes: int = 2) -> int:
        """Formula estimate of peak live transient ``(h+2, w+2)`` grids during ``forward()``."""
        return 37 * (h + 2) * (w + 2) * elem_bytes

    def init_memory(self, device: str | torch.device | None = None) -> WaveMemory:
        dev = torch.device(device) if device is not None else self.smell_w.device
        sc = torch.zeros((22,), dtype=torch.int16, device=dev)
        sc[R_PREV_BTN], sc[R_LAND_FROM], sc[R_PENDING_NPC_IDX] = -1, -1, -1
        return WaveMemory(
            cur_grid=torch.zeros((PAD_H, PAD_W), dtype=torch.uint8, device=dev),
            coarse_seen=torch.zeros((MAX_SLOTS, 8), dtype=torch.uint8, device=dev),
            known_doors=torch.full((MAX_DOORS, 4), EMPTY_SLOT, dtype=torch.uint8, device=dev),
            edges=torch.full((MAX_EDGES, 3), EMPTY_SLOT, dtype=torch.uint8, device=dev),
            known_npcs=torch.full((MAX_NPCS_MEM, 5), EMPTY_SLOT, dtype=torch.uint8, device=dev),
            map_flags=torch.zeros((MAX_SLOTS,), dtype=torch.uint8, device=dev),
            slot_map_id=torch.full((MAX_SLOTS,), EMPTY_SLOT, dtype=torch.uint8, device=dev),
            scalars=sc,
        )

    # --- Compact uint8 table helpers ---

    @staticmethod
    def _map_slot(mem: WaveMemory, raw_map_id: int) -> int:
        """Allocate collision-free slot ``0..31`` for any map ID; raise on 33rd distinct map."""
        rid = int(raw_map_id) & 0xFF
        if rid == EMPTY_SLOT:
            rid = 254
        idx = _first(mem.slot_map_id == rid)
        if idx >= 0:
            return idx
        idx = _first(mem.slot_map_id == EMPTY_SLOT)
        if idx < 0:
            raise RuntimeError(f"Exceeded MAX_SLOTS={MAX_SLOTS} distinct maps (map_id={rid})")
        mem.slot_map_id[idx] = rid
        return idx

    @staticmethod
    def _door_match(mem: WaveMemory, src: int, x: int, y: int, *, exact: bool = False) -> int:
        same = mem.known_doors[:, 0] == src
        if x >= BORDER_BASE:
            return _first(same & (mem.known_doors[:, 1] == x))
        if exact:
            return _first(same & (mem.known_doors[:, 1] == x) & (mem.known_doors[:, 2] == y))
        dist = (mem.known_doors[:, 1].to(torch.int16) - x).abs() + (
            mem.known_doors[:, 2].to(torch.int16) - y
        ).abs()
        return _first(same & (mem.known_doors[:, 1] < BORDER_BASE) & (dist <= 1))

    @staticmethod
    def _record_edge(mem: WaveMemory, u: int, v: int, add_cost: int = 0, cap: int = 254) -> None:
        if u == v or u < 0 or v < 0:
            return
        idx = _first((mem.edges[:, 0] == u) & (mem.edges[:, 1] == v))
        if idx >= 0:
            cur = int(mem.edges[idx, 2].item())
            mem.edges[idx, 2] = (
                max(cur, min(cap, cur + add_cost)) if cap < 254 else min(254, cur + add_cost)
            )
            return
        idx = _first(mem.edges[:, 0] == EMPTY_SLOT)
        if idx >= 0:
            mem.edges[idx, 0], mem.edges[idx, 1], mem.edges[idx, 2] = u, v, min(cap, add_cost)

    @classmethod
    def _record_door(cls, mem: WaveMemory, src: int, x: int, y: int, dst: int) -> None:
        if src == dst or src < 0 or dst < 0:
            return
        idx = cls._door_match(mem, src, x, y)
        if idx >= 0:
            if dst != UNCROSSED_DST or int(mem.known_doors[idx, 3].item()) == UNCROSSED_DST:
                mem.known_doors[idx, 3] = dst
            return
        idx = _first(mem.known_doors[:, 0] == EMPTY_SLOT)
        if idx >= 0:
            mem.known_doors[idx, 0], mem.known_doors[idx, 1] = src, x
            mem.known_doors[idx, 2], mem.known_doors[idx, 3] = y, dst

    @classmethod
    def _lookup_door(cls, mem: WaveMemory, src: int, x: int, y: int, *, exact: bool = False) -> int:
        """Return crossed dst slot, ``-2`` if temporarily locked, or ``-1`` if unknown/uncrossed."""
        idx = cls._door_match(mem, src, x, y, exact=exact)
        if idx < 0:
            return -1
        d_val = int(mem.known_doors[idx, 3].item())
        if LOCKED_MIN <= d_val <= LOCKED_DST:
            return -2
        return -1 if d_val >= UNCROSSED_DST else d_val

    @staticmethod
    def _edge_cost(mem: WaveMemory, u: int, v: int) -> float:
        idx = _first((mem.edges[:, 0] == u) & (mem.edges[:, 1] == v))
        return float(mem.edges[idx, 2].item()) if idx >= 0 else 0.0

    @staticmethod
    def _sector_mask(
        h: int, w: int, row: torch.Tensor, dtype: torch.dtype, dev: torch.device
    ) -> torch.Tensor:
        bits = ((row.unsqueeze(1) >> torch.arange(8, device=dev, dtype=torch.uint8)) & 1).reshape(
            8, 8
        )
        ys = (torch.arange(h, device=dev) * 8) // max(1, h)
        xs = (torch.arange(w, device=dev) * 8) // max(1, w)
        return bits[ys.unsqueeze(1), xs.unsqueeze(0)].to(dtype=dtype)

    @staticmethod
    def _emit_door_tile(
        wx: int,
        wy: int,
        ds: torch.Tensor,
        grid_s: torch.Tensor,
        ow: WaveObs,
        door_src: torch.Tensor,
        door_open: torch.Tensor,
        warp_tile: torch.Tensor,
    ) -> None:
        h_dim, w_dim = ow.h_dim, ow.w_dim
        warp_tile[wy + 1, wx + 1] = 1.0
        edx, edy = 0, 0
        if wy == 0 and (ow.is_indoor or "N" in ow.connections):
            edy = -1
        elif wy == h_dim - 1 and (ow.is_indoor or "S" in ow.connections):
            edy = 1
        elif wx == 0 and "W" in ow.connections:
            edx = -1
        elif wx == w_dim - 1 and "E" in ow.connections:
            edx = 1
        elif not ow.is_indoor and 0 < wy < h_dim - 1:
            if int(grid_s[wy + 2, wx + 1].item()) == 1 and int(grid_s[wy, wx + 1].item()) >= 2:
                edy = 1
        tx, ty = max(0, min(w_dim + 1, wx + 1 + edx)), max(0, min(h_dim + 1, wy + 1 + edy))
        door_src[ty, tx] = torch.maximum(door_src[ty, tx], ds)
        door_open[wy + 1, wx + 1] = 1.0
        door_open[ty, tx] = 1.0

    def _door_scent(self, ws_dst: torch.Tensor, ec: float, dtype: torch.dtype) -> torch.Tensor:
        """Primary smell minus hop/edge boredom, floored at low reachability when unblocked."""
        step_c, hop_c, p_thr = (self.wave_w[k].to(dtype) for k in range(3))
        pb = self.mem_w[2].to(dtype)
        c_main = torch.relu(ws_dst - hop_c - ec)
        c_floor = (
            (ws_dst > 0.0).to(dtype)
            * (ec < pb).to(dtype)
            * torch.relu(torch.minimum(ws_dst, p_thr) - step_c)
        )
        return torch.maximum(c_main, c_floor)

    # --- World-graph max-plus scatter wave ---

    @torch.no_grad()
    def _world_scent(
        self, mem: WaveMemory, cur_mid: int, dtype: torch.dtype, dev: torch.device
    ) -> torch.Tensor:
        w_base, w_rem = self.smell_w[0].to(dtype), self.smell_w[1].to(dtype)
        step_c, hop_cost, p_thr = (self.wave_w[k].to(dtype) for k in range(3))
        pb = self.mem_w[2].to(dtype)

        s1 = torch.zeros((MAX_SLOTS,), dtype=dtype, device=dev)
        vn = (mem.known_npcs[:, 0] != EMPTY_SLOT) & (mem.known_npcs[:, 2] != EMPTY_SLOT)
        if bool(vn.any().item()):
            nv = mem.known_npcs[vn]
            nm = nv[:, 0].to(torch.int64)
            is_ind = ((mem.map_flags[nm] & 2) != 0).to(dtype)
            s1.scatter_reduce_(
                0,
                nm,
                torch.relu(w_base - nv[:, 4].to(dtype)) * is_ind,
                reduce="amax",
                include_self=True,
            )

        known_any = torch.zeros((MAX_SLOTS,), dtype=dtype, device=dev)
        ve = mem.edges[:, 0] != EMPTY_SLOT
        if bool(ve.any().item()):
            ev = mem.edges[ve]
            known_any[ev[:, 0].to(torch.int64)] = 1.0
            known_any[ev[:, 1].to(torch.int64)] = 1.0

        unc_s = torch.zeros((MAX_SLOTS,), dtype=dtype, device=dev)
        ud = (mem.known_doors[:, 0] != EMPTY_SLOT) & (mem.known_doors[:, 3] == UNCROSSED_DST)
        if bool(ud.any().item()):
            uv = mem.known_doors[ud]
            u_sc = torch.relu(w_base - (uv[:, 1] >= BORDER_BASE).to(dtype) * uv[:, 2].to(dtype))
            unc_s.scatter_reduce_(
                0, uv[:, 0].to(torch.int64), u_sc, reduce="amax", include_self=True
            )

        has_frt, not_vis = (
            ((mem.map_flags & 4) != 0).to(dtype),
            ((mem.map_flags & 1) == 0).to(dtype),
        )
        s2 = torch.maximum(torch.maximum(has_frt, known_any * not_vis) * w_base, unc_s)
        s3 = ((mem.map_flags & 8) != 0).to(dtype) * w_rem

        ws = torch.maximum(torch.maximum(s1, s2), s3)
        ws[cur_mid] = (
            0.0  # zero own local smell before propagation (no self-echo; split maps still transit)
        )
        if bool(ve.any().item()):
            ev = mem.edges[ve]
            sm, dm, ec = ev[:, 0].to(torch.int64), ev[:, 1].to(torch.int64), ev[:, 2].to(dtype)
            for _ in range(self.world_iters):
                ws = ws.clone()
                c_main = torch.relu(ws[dm] - hop_cost - ec)
                c_floor = (
                    (ws[dm] > 0.0).to(dtype)
                    * (ec < pb).to(dtype)
                    * torch.relu(torch.minimum(ws[dm], p_thr) - step_c)
                )
                ws.scatter_reduce_(
                    0, sm, torch.maximum(c_main, c_floor), reduce="amax", include_self=True
                )
        return ws

    # --- AST-verified branchless tropical policy core (ZERO If / ZERO torch.where) ---

    @torch.no_grad()
    def battle_wave(
        self, move_feats: torch.Tensor, battle_flags: torch.Tensor, menu_pos: tuple[int, int, int]
    ) -> torch.Tensor:
        """Branchless unified ``wave()`` over Battle Main (2x2) & Move (4x1) menus."""
        dtype, dev = move_feats.dtype, move_feats.device
        step_cost = self.wave_w[0].to(dtype)
        z0, one = torch.zeros((), dtype=dtype, device=dev), torch.ones((), dtype=dtype, device=dev)
        r, c, cur = menu_pos

        src_m = torch.zeros((1, 1, 2, 2), dtype=dtype, device=dev)
        src_m[0, 0, 0, 0] = 4.0 * step_cost
        gm = F.pad(wave(src_m, torch.ones_like(src_m), step_cost, iters=2), (1, 1, 1, 1))[0, 0]
        main_6 = torch.stack(
            [
                gm[r, c + 1],
                gm[r + 2, c + 1],
                gm[r + 1, c],
                gm[r + 1, c + 2],
                gm[r + 1, c + 1] + 0.5 * step_cost,
                z0,
            ]
        )

        # (1 - is_empty) zeroes 0-PP/empty slots; +4*step_cost lets valid status moves beat 0-PP
        scores = (one - move_feats[:, 2]) * torch.relu(
            move_feats[:, :2] @ self.move_w.to(dtype) + 4.0 * step_cost
        )
        src_mv = scores.view(1, 1, 4, 1)
        gmv = F.pad(wave(src_mv, torch.ones_like(src_mv), step_cost, iters=4), (0, 0, 1, 1))[
            0, 0, :, 0
        ]
        move_6 = torch.stack([gmv[cur], gmv[cur + 2], z0, z0, gmv[cur + 1] + 0.5 * step_cost, z0])

        text_6 = torch.stack([z0, z0, z0, z0, z0, one])
        is_main = battle_flags[1]
        is_move = (one - is_main) * battle_flags[2]
        return is_main * main_6 + is_move * move_6 + (one - is_main) * (one - is_move) * text_6

    @torch.no_grad()
    def spatial_wave(
        self,
        npc_src: torch.Tensor,
        all_npc_f: torch.Tensor,
        wall_f: torch.Tensor,
        walk_f: torch.Tensor,
        inside_f: torch.Tensor,
        bore_f: torch.Tensor,
        frt_scent: torch.Tensor,
        door_src: torch.Tensor,
        door_open: torch.Tensor,
        warp_tile: torch.Tensor,
        is_p: torch.Tensor,
        py: int,
        px: int,
        iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Branchless spatial ``wave()``, collinear counter-talk pool & 4-dir NPC readout."""
        dtype = wall_f.dtype
        step_cost, pass_thresh = self.wave_w[0].to(dtype), self.wave_w[2].to(dtype)
        counter_f = wall_f * (1.0 - all_npc_f)

        v1 = F.max_pool2d(npc_src, (3, 1), 1, (1, 0))
        h1 = F.max_pool2d(npc_src, (1, 3), 1, (0, 1))
        v2 = F.max_pool2d(v1 * counter_f.unsqueeze(0).unsqueeze(0), (3, 1), 1, (1, 0))
        h2 = F.max_pool2d(h1 * counter_f.unsqueeze(0).unsqueeze(0), (1, 3), 1, (0, 1))
        s_talk = (
            walk_f * inside_f * torch.maximum(torch.maximum(v1, h1), torch.maximum(v2, h2))[0, 0]
        )

        ns, cf = F.pad(npc_src[0, 0], (1, 1, 1, 1)), F.pad(counter_f, (1, 1, 1, 1))
        rp, cp = py + 2, px + 2
        n1 = torch.stack([ns[rp - 1, cp], ns[rp + 1, cp], ns[rp, cp - 1], ns[rp, cp + 1]])
        c1 = torch.stack([cf[rp - 1, cp], cf[rp + 1, cp], cf[rp, cp - 1], cf[rp, cp + 1]])
        n2 = torch.stack([ns[rp - 2, cp], ns[rp + 2, cp], ns[rp, cp - 2], ns[rp, cp + 2]])
        adj_raw = (torch.maximum(n1, c1 * n2) > 0.0).to(dtype)
        adj_dir = adj_raw * (torch.cumsum(adj_raw, dim=0) == 1.0).to(dtype)
        has_adj_f = adj_dir.sum()

        opt_int = inside_f * (1.0 - wall_f)
        nbr_p = nbr_max(is_p.unsqueeze(0).unsqueeze(0))[0, 0] * opt_int
        door_eff = torch.maximum(door_src * (1.0 - is_p), nbr_p * door_src[py + 1, px + 1])
        src_full = torch.relu(torch.maximum(torch.maximum(s_talk, frt_scent), door_eff) - bore_f)
        src_frt = torch.relu(frt_scent - bore_f)

        outer_act = door_open * (src_full > 0.5).to(dtype) * (1.0 - inside_f)
        door_near = nbr_max(outer_act.unsqueeze(0).unsqueeze(0))[0, 0]
        pass_full = torch.maximum(
            torch.maximum(opt_int * (1.0 - warp_tile), is_p),
            torch.maximum(outer_act, warp_tile * (1.0 - wall_f) * door_near),
        )
        cost = step_cost + torch.relu(bore_f - pass_thresh).unsqueeze(0).unsqueeze(0)
        pair = wave(
            torch.stack([src_full, src_frt]).unsqueeze(1),
            torch.stack([pass_full, opt_int]).unsqueeze(1),
            cost,
            iters=iters,
        )[:, 0]
        scent, frt_reach = pair[0], pair[1]
        ov_4 = torch.stack(
            [scent[py, px + 1], scent[py + 2, px + 1], scent[py + 1, px], scent[py + 1, px + 2]]
        )
        return ov_4, adj_dir, has_adj_f, scent, frt_reach

    @torch.no_grad()
    def policy_forward(
        self,
        btl_logits: torch.Tensor,
        ov_4: torch.Tensor,
        adj_dir: torch.Tensor,
        has_adj_f: torch.Tensor,
        facing: torch.Tensor,
        in_btl_f: torch.Tensor,
        stamp_ok_f: torch.Tensor,
        dlg_f: torch.Tensor,
        is_indoor_f: torch.Tensor,
        has_party_f: torch.Tensor,
        party_hp_ratio_f: torch.Tensor,
        dlg_streak_f: torch.Tensor,
    ) -> torch.Tensor:
        """Branchless 6-button linear arbitration (zero ``If``, zero ``torch.where``)."""
        dtype, dev = ov_4.dtype, ov_4.device
        step_cost = self.wave_w[0].to(dtype)
        z0 = torch.zeros((), dtype=dtype, device=dev)
        e4 = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=dtype, device=dev)
        e5 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=dtype, device=dev)

        hp_low_f = (party_hp_ratio_f < self.policy_w[0].to(dtype)).to(dtype)
        fresh_f = (dlg_streak_f < self.policy_w[1].to(dtype)).to(dtype)
        want_yes_f = is_indoor_f * torch.maximum(1.0 - has_party_f, hp_low_f * fresh_f)

        ov_6 = torch.cat([ov_4, torch.stack([z0, 0.5 * step_cost])])
        hit = ((facing * adj_dir).sum() > 0.5).to(dtype)
        adj_6 = hit * e4 + (1.0 - hit) * torch.cat([adj_dir, torch.stack([z0, z0])])
        dlg_6 = want_yes_f * e4 + (1.0 - want_yes_f) * e5
        ow_6 = has_adj_f * adj_6 + (1.0 - has_adj_f) * ov_6
        non_btl = (1.0 - stamp_ok_f) * e5 + stamp_ok_f * (dlg_f * dlg_6 + (1.0 - dlg_f) * ow_6)
        return in_btl_f * btl_logits + (1.0 - in_btl_f) * non_btl

    # --- Compact 4.58 KB recurrent memory bookkeeping ---

    def _on_map_change(
        self, mem: WaveMemory, prev_mid: int, mid: int, edge_b: int, pushback_b: int
    ) -> None:
        sc = mem.scalars
        blackout = int(sc[R_PREV_BTL].item()) != 0 or int(sc[R_PREV_FAINT].item()) != 0
        if blackout:
            mem.map_flags[prev_mid] = int(mem.map_flags[prev_mid].item()) | 8
            mem.known_npcs[mem.known_npcs[:, 0] == prev_mid, 4] = 0
            mem.edges[(mem.edges[:, 0] == prev_mid) | (mem.edges[:, 1] == prev_mid), 2] = 0
        else:
            # Escalate crossing boredom up to pushback_b-1 (breaks 2-map cycles while keeping
            # the low-amplitude reachability floor active across arbitrary multi-hop chains)
            norm_cap = max(edge_b, pushback_b - 1)
            self._record_edge(mem, prev_mid, mid, add_cost=edge_b, cap=norm_cap)
            self._record_edge(mem, mid, prev_mid, add_cost=edge_b, cap=norm_cap)
            btn = int(sc[R_PREV_BTN].item())
            px0, py0 = int(sc[R_PREV_X].item()), int(sc[R_PREV_Y].item())
            ph0, pw0 = int(sc[R_CUR_H].item()), int(sc[R_CUR_W].item())
            crossed_bdr = False
            if (int(mem.map_flags[prev_mid].item()) & 2) == 0:
                for bo, bi, cond in (
                    (0, 1, btn == 0 and py0 == 0),
                    (1, 0, btn == 1 and py0 == ph0 - 1),
                    (2, 3, btn == 2 and px0 == 0),
                    (3, 2, btn == 3 and px0 == pw0 - 1),
                ):
                    if cond:
                        self._record_door(mem, prev_mid, BORDER_BASE + bo, 0, mid)
                        self._record_door(mem, mid, BORDER_BASE + bi, 0, prev_mid)
                        crossed_bdr = True
                        break
            if not crossed_bdr:
                tx, ty = px0, py0
                if 0 <= btn <= 3:
                    nx, ny = px0 + ACTION_DELTAS[btn][0], py0 + ACTION_DELTAS[btn][1]
                    if 0 <= nx < pw0 and 0 <= ny < ph0:
                        tx, ty = nx, ny
                self._record_door(mem, prev_mid, tx, ty, mid)
        mem.cur_grid.zero_()
        sc[R_CUR_MAP], sc[R_EXP_ACTIVE], sc[R_FADE_LEFT] = mid, 0, 2
        sc[R_LAND_FROM] = -1 if blackout else prev_mid

    def _apply_surprise(
        self,
        mem: WaveMemory,
        ow: WaveObs,
        mid: int,
        surprise_b: int,
        pushback_b: int,
        w_base_i: int,
    ) -> None:
        sc = mem.scalars
        if int(sc[R_EXP_ACTIVE].item()) == 0:
            return
        if ow.dialogue_active:
            sc[R_EXP_DLG] = 1
            return
        ex, ey = int(sc[R_EXP_X].item()), int(sc[R_EXP_Y].item())
        if (ow.px, ow.py) != (ex, ey):
            had_dlg = int(sc[R_EXP_DLG].item()) != 0
            add_b = pushback_b if had_dlg else surprise_b
            gy, gx = max(0, min(PAD_H - 1, ey + 1)), max(0, min(PAD_W - 1, ex + 1))
            cv = int(mem.cur_grid[gy, gx].item())
            mem.cur_grid[gy, gx] = min(255, (max(2, cv) if cv != 1 else 2) + add_b)
            dm = self._lookup_door(mem, mid, ex, ey, exact=True)
            bk = (
                0
                if ey < 0
                else (1 if ey >= ow.h_dim else (2 if ex < 0 else (3 if ex >= ow.w_dim else -1)))
            )
            if dm < 0 and bk >= 0:
                dm = self._lookup_door(mem, mid, BORDER_BASE + bk, 0)
            if dm >= 0:
                self._record_edge(mem, mid, dm, add_cost=add_b)
            elif bk >= 0:
                bi = self._door_match(mem, mid, BORDER_BASE + bk, 0)
                if bi >= 0:
                    mem.known_doors[bi, 2] = min(254, int(mem.known_doors[bi, 2].item()) + add_b)
            else:
                ui = self._door_match(mem, mid, ex, ey)
                if ui >= 0 and int(mem.known_doors[ui, 3].item()) == UNCROSSED_DST:
                    if int(mem.cur_grid[gy, gx].item()) >= w_base_i:
                        mem.known_doors[ui, 3] = LOCKED_DST
            if had_dlg and ow.is_indoor:
                mem.known_npcs[mem.known_npcs[:, 0] == mid, 4] = 0
        sc[R_EXP_ACTIVE], sc[R_EXP_DLG] = 0, 0

    def _decay_ticks(self, mem: WaveMemory, tile_d: int, edge_d: int, npc_d: int) -> None:
        step_n = int(mem.scalars[R_STEP].item()) + 1
        mem.scalars[R_STEP] = step_n & 0x7FFF
        if (step_n % tile_d) == 0:
            hi = mem.cur_grid > 2
            mem.cur_grid[hi] = mem.cur_grid[hi] - 1
        if (step_n % edge_d) == 0:
            ve = (mem.edges[:, 0] != EMPTY_SLOT) & (mem.edges[:, 2] > 0)
            mem.edges[ve, 2] = mem.edges[ve, 2] - 1
            vd = mem.known_doors[:, 0] != EMPTY_SLOT
            vb = vd & (mem.known_doors[:, 1] >= BORDER_BASE) & (mem.known_doors[:, 2] > 0)
            mem.known_doors[vb, 2] = mem.known_doors[vb, 2] - 1
            v_un = vd & (mem.known_doors[:, 3] == LOCKED_MIN)
            v_cd = vd & (mem.known_doors[:, 3] > LOCKED_MIN) & (mem.known_doors[:, 3] <= LOCKED_DST)
            mem.known_doors[v_cd, 3] = mem.known_doors[v_cd, 3] - 1
            mem.known_doors[v_un, 3] = UNCROSSED_DST
        if (step_n % npc_d) == 0:
            vn = (mem.known_npcs[:, 0] != EMPTY_SLOT) & (mem.known_npcs[:, 4] > 0)
            mem.known_npcs[vn, 4] = mem.known_npcs[vn, 4] - 1

    def _stamp_viewport(self, mem: WaveMemory, ow: WaveObs, mid: int, visit_b: int) -> None:
        sc = mem.scalars
        h_dim, w_dim, px, py = ow.h_dim, ow.w_dim, ow.px, ow.py
        land_from = int(sc[R_LAND_FROM].item())
        if land_from >= 0 and land_from != mid:
            for wx, wy in ow.visible_warp_coords:
                if abs(wx - px) + abs(wy - py) <= 1:
                    self._record_door(mem, mid, wx, wy, land_from)
            sc[R_LAND_FROM] = -1

        flags = int(mem.map_flags[mid].item()) | 1
        mem.map_flags[mid] = (flags | 2) if ow.is_indoor else (flags & (~2 & 0xFF))

        # Check pre-stamp visibility for story-NPC spawn detection BEFORE overwriting cur_grid
        lw_u8 = ow.local_walkable
        lh, lw = int(lw_u8.shape[0]), int(lw_u8.shape[1])
        was_seen_npc = [
            int(mem.cur_grid[iy + 1, ix + 1].item()) > 0
            if (0 <= ix < w_dim and 0 <= iy < h_dim)
            else False
            for ix, iy, _ in ow.visible_npcs
        ]

        r0, c0 = max(0, -ow.vy0), max(0, -ow.vx0)
        r1, c1 = min(lh, h_dim - ow.vy0), min(lw, w_dim - ow.vx0)
        if r0 < r1 and c0 < c1:
            sl = (slice(ow.vy0 + r0 + 1, ow.vy0 + r1 + 1), slice(ow.vx0 + c0 + 1, ow.vx0 + c1 + 1))
            patch = lw_u8[r0:r1, c0:c1]
            mem.cur_grid[sl] = patch * torch.clamp(mem.cur_grid[sl], min=2) + (1 - patch)
            for ry in range(max(0, py - 2), min(h_dim, py + 3)):
                sr = (ry * 8) // max(1, h_dim)
                for cx in range(max(0, px - 2), min(w_dim, px + 3)):
                    mem.coarse_seen[mid, sr] = int(mem.coarse_seen[mid, sr].item()) | (
                        1 << ((cx * 8) // max(1, w_dim))
                    )
        cv = max(2, int(mem.cur_grid[py + 1, px + 1].item()))
        mem.cur_grid[py + 1, px + 1] = min(255, cv + (0 if ow.dialogue_active else visit_b))

        for wx, wy in ow.visible_warp_coords:
            if (
                0 <= wx < w_dim
                and 0 <= wy < h_dim
                and int(mem.cur_grid[wy + 1, wx + 1].item()) != 1
            ):
                self._record_door(mem, mid, wx, wy, UNCROSSED_DST)
        if not ow.is_indoor:
            g = mem.cur_grid
            for bk, dk, line in (
                (0, "N", g[1, 1 : w_dim + 1]),
                (1, "S", g[h_dim, 1 : w_dim + 1]),
                (2, "W", g[1 : h_dim + 1, 1]),
                (3, "E", g[1 : h_dim + 1, w_dim]),
            ):
                if dk in ow.connections and bool((line >= 2).any().item()):
                    self._record_door(mem, mid, BORDER_BASE + bk, 0, UNCROSSED_DST)

        # Keep wandering indoor NPC slots & boredom across missed sightings; if an NPC's
        # remembered tile is now visible empty floor, clear coords to EMPTY_SLOT (no phantom!)
        if ow.is_indoor:
            vp_slots: set[int] = set()
            for (ix, iy, s_i), prev_seen in zip(ow.visible_npcs, was_seen_npc, strict=True):
                if not (
                    0 <= ix < w_dim
                    and 0 <= iy < h_dim
                    and ow.vx0 <= ix < ow.vx0 + lw
                    and ow.vy0 <= iy < ow.vy0 + lh
                ):
                    continue
                vp_slots.add(s_i)
                idx = _first((mem.known_npcs[:, 0] == mid) & (mem.known_npcs[:, 1] == s_i))
                if idx >= 0:
                    mem.known_npcs[idx, 2], mem.known_npcs[idx, 3] = ix, iy
                else:
                    if prev_seen:
                        mem.known_npcs[mem.known_npcs[:, 0] == mid, 4] = 0
                    idx = _first(mem.known_npcs[:, 0] == EMPTY_SLOT)
                    if idx >= 0:
                        mem.known_npcs[idx] = torch.tensor(
                            [mid, s_i, ix, iy, 0], dtype=torch.uint8, device=mem.known_npcs.device
                        )
            for idx in (
                torch.nonzero(mem.known_npcs[:, 0] == mid, as_tuple=False).flatten().tolist()
            ):
                ox, oy = int(mem.known_npcs[idx, 2].item()), int(mem.known_npcs[idx, 3].item())
                if (
                    ox < w_dim
                    and oy < h_dim
                    and int(mem.known_npcs[idx, 1].item()) not in vp_slots
                    and ow.vx0 <= ox < ow.vx0 + lw
                    and ow.vy0 <= oy < ow.vy0 + lh
                ):
                    mem.known_npcs[idx, 2], mem.known_npcs[idx, 3] = EMPTY_SLOT, EMPTY_SLOT

    @torch.no_grad()
    def _update_memory(self, ow: WaveObs, mem: WaveMemory) -> tuple[int, bool, int]:
        sc = mem.scalars
        visit_b, surprise_b, pushback_b, npc_b, edge_b = (
            int(round(float(self.mem_w[k].item()))) for k in range(5)
        )
        tile_d, edge_d, npc_d = (
            max(1, int(round(float(self.mem_w[k].item())))) for k in range(5, 8)
        )
        mid = self._map_slot(mem, ow.raw_map_id)
        in_btl = float(ow.battle_flags[0].item()) > 0.5
        bag_lo, bag_hi = ow.bag_sig16
        has_party = 1 if ow.party_count > 0 else 0

        if int(sc[R_INIT].item()) == 0:
            sc[R_INIT], sc[R_CUR_MAP] = 1, mid
            sc[R_PREV_X], sc[R_PREV_Y], sc[R_CUR_H], sc[R_CUR_W] = ow.px, ow.py, ow.h_dim, ow.w_dim
            sc[R_PREV_PARTY], sc[R_PREV_BADGES] = has_party, ow.badges_mask
            sc[R_PREV_BAG_LO], sc[R_PREV_BAG_HI] = bag_lo, bag_hi
        else:
            prev_mid, prev_btl = int(sc[R_CUR_MAP].item()), int(sc[R_PREV_BTL].item()) != 0
            sig_changed = (
                has_party != int(sc[R_PREV_PARTY].item())
                or ow.badges_mask != int(sc[R_PREV_BADGES].item())
                or bag_lo != int(sc[R_PREV_BAG_LO].item())
                or bag_hi != int(sc[R_PREV_BAG_HI].item())
            )
            if not in_btl and not prev_btl and sig_changed:
                sc[R_PREV_PARTY], sc[R_PREV_BADGES] = has_party, ow.badges_mask
                sc[R_PREV_BAG_LO], sc[R_PREV_BAG_HI] = bag_lo, bag_hi
                mem.cur_grid[mem.cur_grid >= 2] = 2
                mem.edges[mem.edges[:, 0] != EMPTY_SLOT, 2] = 0
                mem.known_npcs[mem.known_npcs[:, 0] != EMPTY_SLOT, 4] = 0
                vd = mem.known_doors[:, 0] != EMPTY_SLOT
                vl = (
                    vd
                    & (mem.known_doors[:, 3] >= LOCKED_MIN)
                    & (mem.known_doors[:, 3] <= LOCKED_DST)
                )
                mem.known_doors[vl, 3] = UNCROSSED_DST
                mem.known_doors[vd & (mem.known_doors[:, 1] >= BORDER_BASE), 2] = 0
                sc[R_EXP_ACTIVE] = 0
            elif in_btl:
                sc[R_PREV_BAG_LO], sc[R_PREV_BAG_HI] = bag_lo, bag_hi

            if mid != prev_mid:
                self._on_map_change(mem, prev_mid, mid, edge_b, pushback_b)
            elif not in_btl:
                self._apply_surprise(
                    mem, ow, mid, surprise_b, pushback_b, int(round(float(self.smell_w[0].item())))
                )
                p_nidx = int(sc[R_PENDING_NPC_IDX].item())
                if p_nidx >= 0 and int(sc[R_PREV_BTN].item()) == 4 and not prev_btl:
                    mem.known_npcs[p_nidx, 4] = min(
                        254, int(mem.known_npcs[p_nidx, 4].item()) + npc_b
                    )
                    sc[R_PENDING_NPC_IDX] = -1
                if not ow.dialogue_active:
                    self._decay_ticks(mem, tile_d, edge_d, npc_d)

        mem.map_flags[mid] = int(mem.map_flags[mid].item()) & (~8 & 0xFF)
        fade_left, stamp_ok = int(sc[R_FADE_LEFT].item()), True
        if fade_left > 0:
            same_dim = ow.h_dim == int(sc[R_CUR_H].item()) and ow.w_dim == int(sc[R_CUR_W].item())
            near_prev = (
                abs(ow.px - int(sc[R_PREV_X].item())) + abs(ow.py - int(sc[R_PREV_Y].item())) <= 1
            )
            if same_dim and near_prev:
                stamp_ok = False
                sc[R_FADE_LEFT] = fade_left - 1
            else:
                sc[R_FADE_LEFT], sc[R_CUR_H], sc[R_CUR_W] = 0, ow.h_dim, ow.w_dim
        else:
            sc[R_CUR_H], sc[R_CUR_W] = ow.h_dim, ow.w_dim

        if stamp_ok and not in_btl:
            self._stamp_viewport(mem, ow, mid, visit_b)

        dlg_streak = 0 if (in_btl or not ow.dialogue_active) else (int(sc[R_DLG_STREAK].item()) + 1)
        sc[R_DLG_STREAK] = min(30000, dlg_streak)
        return mid, stamp_ok, dlg_streak

    @torch.no_grad()
    def forward(
        self, obs: EnvObservation, mem: WaveMemory | None = None
    ) -> tuple[WaveStepOutput, WaveMemory]:
        """Run one unified tropical-wave step and emit ONE raw button ``0..5``."""
        dev, dtype = self.smell_w.device, self.smell_w.dtype
        if mem is None:
            mem = self.init_memory(device=dev)

        ow = encode_wave_obs(obs, dev, dtype)
        mid, stamp_ok, dlg_streak = self._update_memory(ow, mem)
        sc = mem.scalars
        h_dim, w_dim, px, py = ow.h_dim, ow.w_dim, ow.px, ow.py
        in_btl = float(ow.battle_flags[0].item()) > 0.5

        btl_logits = self.battle_wave(ow.move_feats, ow.battle_flags, ow.menu_pos)
        if in_btl or not stamp_ok:
            z4, z0 = (
                torch.zeros((4,), dtype=dtype, device=dev),
                torch.zeros((), dtype=dtype, device=dev),
            )
            btn_logits = self.policy_forward(
                btl_logits,
                z4,
                z4,
                z0,
                ow.facing_onehot,
                ow.battle_flags[0],
                torch.tensor(float(stamp_ok), dtype=dtype, device=dev),
                z0,
                z0,
                z0,
                z0,
                z0,
            )
            btn_idx = int(torch.argmax(btn_logits).item())
            sc[R_PREV_X], sc[R_PREV_Y], sc[R_PREV_BTN] = px, py, btn_idx
            sc[R_PREV_BTL], sc[R_PREV_FAINT] = int(in_btl), int(ow.party_fainted)
            return WaveStepOutput(GameButton(btn_idx), BUTTON_NAMES[btn_idx], btn_logits, 0.0), mem

        w_base = self.smell_w[0].to(dtype)
        ph, pw = h_dim + 2, w_dim + 2
        grid_s = mem.cur_grid[:ph, :pw]
        wall_f, walk_f = (grid_s == 1).to(dtype), (grid_s >= 2).to(dtype)
        bore_f = torch.relu(grid_s.to(dtype) - 2.0) * walk_f
        inside_f = torch.zeros((ph, pw), dtype=dtype, device=dev)
        inside_f[1 : h_dim + 1, 1 : w_dim + 1] = 1.0

        npc_src = torch.zeros((1, 1, ph, pw), dtype=dtype, device=dev)
        all_npc_f = torch.zeros((ph, pw), dtype=dtype, device=dev)
        npc_idx_grid = torch.full((ph, pw), -1, dtype=torch.int16, device=dev)
        if ow.is_indoor:
            for i in torch.nonzero(mem.known_npcs[:, 0] == mid, as_tuple=False).flatten().tolist():
                ix, iy = int(mem.known_npcs[i, 2].item()), int(mem.known_npcs[i, 3].item())
                if 0 <= ix < w_dim and 0 <= iy < h_dim:
                    all_npc_f[iy + 1, ix + 1] = 1.0
                    alive = torch.relu(w_base - mem.known_npcs[i, 4].to(dtype))
                    if float(alive.item()) > 0.0:
                        npc_src[0, 0, iy + 1, ix + 1] = torch.maximum(
                            npc_src[0, 0, iy + 1, ix + 1], alive
                        )
                        npc_idx_grid[iy + 1, ix + 1] = i

        coarse_exp = self._sector_mask(h_dim, w_dim, mem.coarse_seen[mid], dtype, dev)
        frt_scent = torch.zeros((ph, pw), dtype=dtype, device=dev)
        frt_scent[1 : h_dim + 1, 1 : w_dim + 1] = (
            (1.0 - wall_f[1 : h_dim + 1, 1 : w_dim + 1]) * (1.0 - coarse_exp) * w_base
        )

        world_scent = self._world_scent(mem, mid, dtype, dev)
        door_src = torch.zeros((ph, pw), dtype=dtype, device=dev)
        door_open = torch.zeros((ph, pw), dtype=dtype, device=dev)
        warp_tile = torch.zeros((ph, pw), dtype=dtype, device=dev)

        for wx, wy in ow.visible_warp_coords:
            if 0 <= wx < w_dim and 0 <= wy < h_dim and int(grid_s[wy + 1, wx + 1].item()) >= 2:
                dm = self._lookup_door(mem, mid, wx, wy)
                if dm == -2:
                    continue
                ds = (
                    w_base
                    if dm < 0
                    else self._door_scent(world_scent[dm], self._edge_cost(mem, mid, dm), dtype)
                )
                self._emit_door_tile(wx, wy, ds, grid_s, ow, door_src, door_open, warp_tile)

        bdr_slices = (
            ((0, slice(1, w_dim + 1)), 1.0 - wall_f[1, 1 : w_dim + 1]),
            ((h_dim + 1, slice(1, w_dim + 1)), 1.0 - wall_f[h_dim, 1 : w_dim + 1]),
            ((slice(1, h_dim + 1), 0), 1.0 - wall_f[1 : h_dim + 1, 1]),
            ((slice(1, h_dim + 1), w_dim + 1), 1.0 - wall_f[1 : h_dim + 1, w_dim]),
        )
        for i in torch.nonzero(mem.known_doors[:, 0] == mid, as_tuple=False).flatten().tolist():
            dx_c, dy_c, dm = (int(mem.known_doors[i, k].item()) for k in (1, 2, 3))
            if LOCKED_MIN <= dm <= LOCKED_DST:
                continue
            ds = (
                torch.relu(w_base - (float(dy_c) if dx_c >= BORDER_BASE else 0.0))
                if dm == UNCROSSED_DST
                else self._door_scent(world_scent[dm], self._edge_cost(mem, mid, dm), dtype)
            )
            if dx_c < BORDER_BASE and dx_c < w_dim and dy_c < h_dim:
                if int(grid_s[dy_c + 1, dx_c + 1].item()) != 1:
                    self._emit_door_tile(dx_c, dy_c, ds, grid_s, ow, door_src, door_open, warp_tile)
            elif BORDER_BASE <= dx_c <= BORDER_BASE + 3:
                sl_b, ew = bdr_slices[dx_c - BORDER_BASE]
                door_src[sl_b] = torch.maximum(door_src[sl_b], ew * ds)
                door_open[sl_b] = torch.maximum(door_open[sl_b], ew)

        is_p = torch.zeros((ph, pw), dtype=dtype, device=dev)
        is_p[py + 1, px + 1] = 1.0
        ov_4, adj_dir, has_adj_f, scent, frt_reach = self.spatial_wave(
            npc_src,
            all_npc_f,
            wall_f,
            walk_f,
            inside_f,
            bore_f,
            frt_scent,
            door_src,
            door_open,
            warp_tile,
            is_p,
            py,
            px,
            min(self.grid_iters, 3 * (h_dim + w_dim)),
        )

        has_frt = (
            float(frt_reach[py + 1, px + 1].item())
            > float(w_base.item()) - float(self.mem_w[2].item()) + 1.0
        )
        cf = int(mem.map_flags[mid].item())
        mem.map_flags[mid] = (cf | 4) if has_frt else (cf & (~4 & 0xFF))

        btn_logits = self.policy_forward(
            btl_logits,
            ov_4,
            adj_dir,
            has_adj_f,
            ow.facing_onehot,
            ow.battle_flags[0],
            torch.ones((), dtype=dtype, device=dev),
            torch.tensor(float(ow.dialogue_active), dtype=dtype, device=dev),
            torch.tensor(float(ow.is_indoor), dtype=dtype, device=dev),
            torch.tensor(float(ow.party_count > 0), dtype=dtype, device=dev),
            torch.tensor(ow.party_hp_ratio, dtype=dtype, device=dev),
            torch.tensor(float(dlg_streak), dtype=dtype, device=dev),
        )
        btn_idx = int(torch.argmax(btn_logits).item())

        if float(has_adj_f.item()) > 0.5 and not ow.dialogue_active and btn_idx == 4:
            ddx, ddy = ACTION_DELTAS[int(torch.argmax(adj_dir).item())]
            nidx = int(npc_idx_grid[py + 1 + ddy, px + 1 + ddx].item())
            if nidx < 0 and 0 <= py + 1 + 2 * ddy < ph and 0 <= px + 1 + 2 * ddx < pw:
                nidx = int(npc_idx_grid[py + 1 + 2 * ddy, px + 1 + 2 * ddx].item())
            sc[R_PENDING_NPC_IDX] = nidx
        if not ow.dialogue_active and 0 <= btn_idx <= 3:
            sc[R_EXP_ACTIVE] = 1
            sc[R_EXP_X], sc[R_EXP_Y] = (
                px + ACTION_DELTAS[btn_idx][0],
                py + ACTION_DELTAS[btn_idx][1],
            )
            sc[R_EXP_DLG] = 0

        sc[R_PREV_X], sc[R_PREV_Y], sc[R_PREV_BTN] = px, py, btn_idx
        sc[R_PREV_BTL], sc[R_PREV_FAINT] = 0, int(ow.party_fainted)
        return (
            WaveStepOutput(
                button=GameButton(btn_idx),
                button_name=BUTTON_NAMES[btn_idx],
                button_logits=btn_logits,
                peak_scent=float(scent.max().item()),
            ),
            mem,
        )
