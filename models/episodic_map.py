"""Zero-Coordinate Fog-of-War Episodic Map Memory + Cross-Map Warp-Graph Explorer.

Clean, generalized Episodic Map Memory harness driving ``UnifiedZeroTrainPokemonNet``
(**422 dense params / 190 non-zero / 24 ReLUs / 1.65 KB fp32 / 844 B fp16** default
with ``overworld_arch="conv"``, or 750 params with ``"transformer"``):
- Frontier detection & goal-tier mux: ``GoalMuxNet`` (20p, reusing ``dw_conv``)
- Spatial shortest-path BFS: ``LoopedConvBFS`` (66p) / ``LoopedBFSTransformer`` (394p)
- Cross-map warp-graph BFS: ``WorldGraphGNN`` (19p)
- Battle move & heal scoring: ``BattleMLP`` (265p)
- 6-button & starter/Pokécenter YES arbitration: ``ModeGateMLP`` (52p)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from env.ram_map import MAP_NAMES, BattleMode, BattleState, GameState, WarpEntry
from models.looped_bfs_transformer import ACTION_DELTAS, BFSForwardOutput
from models.unified_agent import (
    GoalMuxNet,
    UnifiedForwardOutput,
    UnifiedZeroTrainPokemonNet,
)
from models.world_graph_bfs import WorldGraphBFSOutput

_CONN_DELTAS: dict[str, tuple[int, int]] = {"N": (0, -1), "S": (0, 1), "W": (-1, 0), "E": (1, 0)}
_SHARED_FRONTIER_MUX = GoalMuxNet()


@dataclass
class EpisodicMapMemory:
    """Persistent per-map Fog-of-War episodic memory tensors."""

    map_id: int
    map_name: str
    height: int
    width: int
    is_indoor: bool
    seen: torch.Tensor
    walkable: torch.Tensor
    visited: torch.Tensor
    blocked: torch.Tensor
    connections: dict[str, int] = field(default_factory=dict)
    warps: dict[tuple[int, int], int] = field(default_factory=dict)
    warp_portals: dict[tuple[int, int], tuple[int, int] | None] = field(default_factory=dict)
    seen_npcs: dict[int, tuple[int, int]] = field(default_factory=dict)
    interacted_npcs: set[int] = field(default_factory=set)
    blocked_warps: set[tuple[int, int]] = field(default_factory=set)
    bump_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    pushback_tiles: set[tuple[int, int]] = field(default_factory=set)
    blackout_rematch_pending: bool = False
    frontier_exhausted_epoch: int = -1

    @classmethod
    def create(
        cls,
        map_id: int,
        map_name: str,
        height: int,
        width: int,
        *,
        is_indoor: bool,
        connections: dict[str, int] | None = None,
    ) -> EpisodicMapMemory:
        h, w = max(1, int(height)), max(1, int(width))

        def z():
            return torch.zeros((h, w), dtype=torch.bool)

        return cls(
            int(map_id),
            map_name,
            h,
            w,
            bool(is_indoor),
            z(),
            z(),
            z(),
            z(),
            dict(connections or {}),
        )

    @property
    def fog_revealed_ratio(self) -> float:
        return float(self.seen.sum().item()) / float(max(1, self.height * self.width))

    @property
    def seen_tiles_count(self) -> int:
        return int(self.seen.sum().item())

    def warp_positions(self) -> list[tuple[int, int]]:
        return sorted(self.warps.keys())


@dataclass
class ExplorerPlan:
    """Structured neural decision + visualization snapshot for one explorer step."""

    unified_output: UnifiedForwardOutput
    map_memory: EpisodicMapMemory
    frontier_mask: np.ndarray
    wave: np.ndarray
    optimal_path: list[tuple[int, int]]
    goal_xy: tuple[int, int] | None
    world_graph_viz: dict[str, Any]
    quest_label: str
    target_npc_slot: int | None = None
    target_face_action: int | None = None


def compute_frontier_mask(
    mem_map: EpisodicMapMemory, net: UnifiedZeroTrainPokemonNet | None = None
) -> torch.Tensor:
    """Detect seen walkable tiles bordering fog strictly via ``GoalMuxNet.detect_frontier``."""
    valid_w = mem_map.walkable & (~mem_map.blocked)
    fn = net.detect_frontier if net is not None else _SHARED_FRONTIER_MUX.detect_frontier
    return fn(mem_map.seen, valid_w).detach().cpu() > 0.5


def trace_policy_path_from_logits(
    output: BFSForwardOutput,
    walkable: np.ndarray,
    start_xy: tuple[int, int],
    goal_mask: np.ndarray,
) -> list[tuple[int, int]]:
    """Trace greedy path strictly from the neural network's ``all_logits``."""
    if not output.is_reachable:
        return []
    h, w = walkable.shape
    policy = output.all_logits.argmax(dim=-1).detach().cpu().numpy()
    path, seen_xy = [start_xy], {start_xy}
    cx, cy = start_xy
    for _ in range(h * w):
        if bool(goal_mask[cy, cx]):
            break
        dx, dy = ACTION_DELTAS[int(policy[cy, cx])]
        nx, ny = cx + dx, cy + dy
        oob = not (0 <= nx < w and 0 <= ny < h)
        if oob or (nx, ny) in seen_xy or (not walkable[ny, nx] and not goal_mask[ny, nx]):
            break
        path.append((nx, ny))
        seen_xy.add((nx, ny))
        cx, cy = nx, ny
    return path


def _infer_warp_exit_delta(
    wx: int,
    wy: int,
    h: int,
    w: int,
    is_indoor: bool,
    conns: dict[str, int],
    seen: torch.Tensor,
    walkable: torch.Tensor,
) -> tuple[int, int] | None:
    """Infer whether a warp requires stepping off-tile (map border or south-facing gatehouse)."""
    if wy == 0 and (is_indoor or "N" in conns):
        return (0, -1)
    if wy == h - 1 and (is_indoor or "S" in conns):
        return (0, 1)
    if wx == 0 and "W" in conns:
        return (-1, 0)
    if wx == w - 1 and "E" in conns:
        return (1, 0)
    # South-facing outdoor gatehouse: walkable ground above (wy-1), solid wall below (wy+1).
    if not is_indoor and 0 < wy < h - 1:
        below_wall = bool(seen[wy + 1, wx]) and not bool(walkable[wy + 1, wx])
        above_open = bool(seen[wy - 1, wx]) and bool(walkable[wy - 1, wx])
        if below_wall and above_open:
            return (0, 1)
    return None


def _portal_pad_xy(
    m: EpisodicMapMemory, wx: int, wy: int, delta: tuple[int, int]
) -> tuple[int, int]:
    """Map a warp exit delta onto the 1-tile-padded BFS grid coordinates."""
    return max(0, min(m.width + 1, wx + delta[0] + 1)), max(0, min(m.height + 1, wy + delta[1] + 1))


def _npc_stand_tiles(
    m: EpisodicMapMemory, nx: int, ny: int
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Return ``(stand_xy, face_xy)`` pairs reachable directly or across a 1-tile counter."""
    out: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for dx, dy in ACTION_DELTAS:
        ax, ay = nx + dx, ny + dy
        if not (0 <= ax < m.width and 0 <= ay < m.height):
            continue
        if bool(m.seen[ay, ax] and m.walkable[ay, ax] and not m.blocked[ay, ax]):
            out.append(((ax, ay), (nx, ny)))
        elif bool(m.seen[ay, ax]) and not bool(m.walkable[ay, ax]):
            bx, by = nx + 2 * dx, ny + 2 * dy
            if 0 <= bx < m.width and 0 <= by < m.height:
                if bool(m.seen[by, bx] and m.walkable[by, bx] and not m.blocked[by, bx]):
                    out.append(((bx, by), (ax, ay)))
    return out


class EpisodicMapExplorer:
    """Episodic Map Memory harness driving ``UnifiedZeroTrainPokemonNet`` (422 params default)."""

    def __init__(
        self,
        net: UnifiedZeroTrainPokemonNet | None = None,
        *,
        device: str | torch.device = "cpu",
        bump_block_threshold: int = 2,
    ) -> None:
        self.device = torch.device(device)
        self.net = (net if net is not None else UnifiedZeroTrainPokemonNet()).to(self.device)
        self.bump_block_threshold = max(1, int(bump_block_threshold))
        self.maps: dict[int, EpisodicMapMemory] = {}
        self.known_map_ids: set[int] = set()
        self.visited_map_ids: set[int] = set()
        self.discovered_edges: set[tuple[int, int]] = set()
        self._unreachable_edges_epoch: dict[tuple[int, int], int] = {}
        self._recent_map_transitions: list[tuple[int, int]] = []
        self.reset()

    @property
    def parameter_count(self) -> int:
        return self.net.parameter_count()

    def reset(self) -> None:
        self.maps.clear()
        self.known_map_ids.clear()
        self.visited_map_ids.clear()
        self.discovered_edges.clear()
        self._unreachable_edges_epoch.clear()
        self._recent_map_transitions.clear()
        self.last_map_id: int | None = None
        self._last_progress_sig: tuple[Any, ...] | None = None
        self.quest_epoch = 0
        self._blackout_count = 0
        self._last_was_in_battle = False
        self._last_party_fainted = False

    @staticmethod
    def _clear_transient_blocks(m: EpisodicMapMemory) -> bool:
        """Clear temporary collision bumps while preserving scripted pushback tiles."""
        had = bool(int(m.blocked.sum().item()) > len(m.pushback_tiles) or m.bump_counts)
        m.blocked.zero_()
        m.bump_counts.clear()
        for tx, ty in m.pushback_tiles:
            if 0 <= tx < m.width and 0 <= ty < m.height:
                m.blocked[ty, tx] = True
        return had

    def _clear_outgoing_unreachable_edges(self, map_id: int) -> int:
        m = self.maps.get(map_id)
        live = set(m.warps.values()) if m is not None else set()
        drop = [
            e
            for e in self._unreachable_edges_epoch
            if e[0] == map_id and (m is None or e[1] in live)
        ]
        for e in drop:
            del self._unreachable_edges_epoch[e]
        return len(drop)

    def _maybe_advance_quest_epoch(
        self, state: GameState, bag_items: list[tuple[int, int]] | None
    ) -> None:
        """Advance exploration epoch whenever party, bag contents, or badges change."""
        bag_sig = tuple(sorted((int(i), 1) for i, q in (bag_items or []) if q > 0))
        sig = (state.party_count > 0, bag_sig, int(state.badges_mask))
        if self._last_progress_sig is None:
            self._last_progress_sig = sig
            return
        if sig != self._last_progress_sig:
            self._last_progress_sig = sig
            self.quest_epoch += 1
            self._recent_map_transitions.clear()
            for m in self.maps.values():
                m.interacted_npcs.clear()
                m.blocked.zero_()
                m.bump_counts.clear()
                m.blocked_warps.clear()
                m.pushback_tiles.clear()
                m.frontier_exhausted_epoch = -1

    def _handle_map_transition(self, prev_id: int, map_id: int, m: EpisodicMapMemory) -> None:
        """Update warp graph edges, blackout rematch state, and ping-pong recovery."""
        if self._last_was_in_battle or self._last_party_fainted:
            self._blackout_count += 1
            if (pm := self.maps.get(prev_id)) is not None:
                pm.interacted_npcs.clear()
                pm.frontier_exhausted_epoch = -1
                pm.blackout_rematch_pending = True
                self._clear_transient_blocks(pm)
                for edge in [e for e in self._unreachable_edges_epoch if prev_id in e]:
                    del self._unreachable_edges_epoch[edge]
        else:
            self.discovered_edges.update(((prev_id, map_id), (map_id, prev_id)))
        m.blackout_rematch_pending = False

        tot_seen = sum(mm.seen_tiles_count for mm in self.maps.values())
        self._recent_map_transitions = (self._recent_map_transitions + [(map_id, tot_seen)])[-8:]
        if len(self._recent_map_transitions) < 4:
            return
        h4 = self._recent_map_transitions
        if not (
            h4[-1][0] == h4[-3][0]
            and h4[-2][0] == h4[-4][0]
            and h4[-1][0] != h4[-2][0]
            and h4[-1][1] == h4[-3][1]
        ):
            return
        pair = {h4[-1][0], h4[-2][0]}
        for mid_p in pair:
            if (mp := self.maps.get(mid_p)) is not None:
                mp.frontier_exhausted_epoch = self.quest_epoch
        for mid_all, m_all in self.maps.items():
            self._clear_transient_blocks(m_all)
            self._clear_outgoing_unreachable_edges(mid_all)
        if not any(
            any(self._map_tiers(mid_o)) for mid_o in self.visited_map_ids if mid_o not in pair
        ):
            reopened = False
            for mid_o, m_o in self.maps.items():
                if mid_o not in pair and bool(compute_frontier_mask(m_o, self.net).any()):
                    m_o.frontier_exhausted_epoch = -1
                    reopened = True
            if not reopened:
                for m_o in self.maps.values():
                    if bool(compute_frontier_mask(m_o, self.net).any()):
                        m_o.frontier_exhausted_epoch = -1
        self._recent_map_transitions.clear()

    def observe(
        self,
        state: GameState,
        warps: list[WarpEntry],
        connections: dict[str, int],
        visible_npcs: list[tuple[int, int, int]],
        map_dims: tuple[int, int],
        *,
        bag_items: list[tuple[int, int]] | None = None,
        step: int | None = None,
    ) -> EpisodicMapMemory:
        """Stamp strictly Red's current ``9x10`` viewport into episodic map tensors."""
        del step
        self._maybe_advance_quest_epoch(state, bag_items)
        local_w = np.asarray(state.local_walkable, dtype=bool)
        h_dim, w_dim = map_dims if (map_dims[0] > 0 and map_dims[1] > 0) else local_w.shape
        h_dim, w_dim = int(h_dim), int(w_dim)
        map_id, is_indoor = int(state.map_id), len(connections) == 0

        m = self.maps.get(map_id)
        if m is None or ((m.height != h_dim or m.width != w_dim) and int(m.visited.sum()) < 2):
            name = state.map_name or MAP_NAMES.get(map_id, f"Map 0x{map_id:02X}")
            m = EpisodicMapMemory.create(
                map_id, name, h_dim, w_dim, is_indoor=is_indoor, connections=connections
            )
            self.maps[map_id] = m
        elif m.height != h_dim or m.width != w_dim:
            return m
        else:
            m.connections.update(connections)
            m.is_indoor = is_indoor

        self.known_map_ids.add(map_id)
        self.visited_map_ids.add(map_id)
        in_battle_now = state.battle_mode != BattleMode.OVERWORLD
        fainted_now = bool(state.party_count > 0 and sum(p.hp for p in state.party) == 0)
        just_entered = self.last_map_id is not None and self.last_map_id != map_id
        if just_entered:
            assert self.last_map_id is not None
            self._handle_map_transition(self.last_map_id, map_id, m)
        elif self._last_was_in_battle and not in_battle_now:
            self._clear_outgoing_unreachable_edges(map_id)
            if self._clear_transient_blocks(m):
                m.frontier_exhausted_epoch = -1
        self._last_was_in_battle, self._last_party_fainted, self.last_map_id = (
            in_battle_now,
            fainted_now,
            map_id,
        )

        px, py = int(state.player_x), int(state.player_y)
        if not (0 <= px < m.width and 0 <= py < m.height):
            return m
        if just_entered and not bool(m.visited[py, px]):
            m.frontier_exhausted_epoch = -1
            self._clear_outgoing_unreachable_edges(map_id)

        # Stamp strictly Red's current 9x10 viewport into per-map episodic tensors.
        lh, lw = local_w.shape
        vx0, vy0 = px - int(state.local_player_xy[0]), py - int(state.local_player_xy[1])
        vx1, vy1 = vx0 + lw, vy0 + lh
        r0, c0 = max(0, -vy0), max(0, -vx0)
        r1, c1 = min(lh, m.height - vy0), min(lw, m.width - vx0)
        if r0 < r1 and c0 < c1:
            m.seen[vy0 + r0 : vy0 + r1, vx0 + c0 : vx0 + c1] = True
            m.walkable[vy0 + r0 : vy0 + r1, vx0 + c0 : vx0 + c1] = torch.from_numpy(
                local_w[r0:r1, c0:c1]
            )
        m.seen[py, px] = m.walkable[py, px] = m.visited[py, px] = True
        m.blocked[py, px] = False
        if (px, py) not in m.warps:
            m.bump_counts.pop((px, py), None)

        # Register seen warps and walkable map-border connections.
        for we in warps:
            wx, wy, dest = int(we.x), int(we.y), int(we.dest_map)
            in_bounds = 0 <= wx < m.width and 0 <= wy < m.height
            if (
                in_bounds
                and bool(m.seen[wy, wx])
                and dest not in (0xFF, map_id)
                and (wx, wy) not in m.blocked_warps
            ):
                m.warps[(wx, wy)] = dest
                m.warp_portals[(wx, wy)] = _infer_warp_exit_delta(
                    wx, wy, m.height, m.width, is_indoor, m.connections, m.seen, m.walkable
                )
                self.known_map_ids.add(dest)
                self.discovered_edges.add((map_id, dest))

        valid = m.seen & m.walkable & (~m.blocked)
        borders = {
            "N": (valid[0, :], lambda i: (i, 0)),
            "S": (valid[-1, :], lambda i: (i, m.height - 1)),
            "W": (valid[:, 0], lambda i: (0, i)),
            "E": (valid[:, -1], lambda i: (m.width - 1, i)),
        }
        for dk, dest in m.connections.items():
            if dest not in (0xFF, map_id) and dk in borders:
                mask, to_xy = borders[dk]
                idxs = torch.nonzero(mask, as_tuple=False).flatten().tolist()
                pts = [xy for i in idxs if (xy := to_xy(int(i))) not in m.blocked_warps]
                for xy in pts:
                    m.warps[xy], m.warp_portals[xy] = dest, _CONN_DELTAS[dk]
                if pts:
                    self.known_map_ids.add(dest)
                    self.discovered_edges.add((map_id, dest))

        # Track strictly NPCs inside the current 9x10 viewport (never peek off-screen).
        vp_npcs = [
            (int(nx), int(ny), int(s))
            for nx, ny, s in visible_npcs
            if vx0 <= int(nx) < vx1
            and vy0 <= int(ny) < vy1
            and 0 <= int(nx) < m.width
            and 0 <= int(ny) < m.height
        ]
        vp_slots = {s for _, _, s in vp_npcs}
        for old_s, (ox, oy) in list(m.seen_npcs.items()):
            if vx0 <= ox < vx1 and vy0 <= oy < vy1 and old_s not in vp_slots:
                del m.seen_npcs[old_s]
        for nx, ny, s in vp_npcs:
            m.seen_npcs[s] = (nx, ny)
        return m

    def _block_warp(self, map_id: int, m: EpisodicMapMemory, wkey: tuple[int, int]) -> None:
        dest = m.warps.pop(wkey, None)
        m.warp_portals.pop(wkey, None)
        m.blocked_warps.add(wkey)
        if dest is not None and dest not in m.warps.values():
            self.discovered_edges.discard((map_id, dest))
            if dest not in self.visited_map_ids and not any(
                v == dest for _, v in self.discovered_edges
            ):
                self.known_map_ids.discard(dest)

    def record_bump(
        self, map_id: int, attempted_xy: tuple[int, int], *, from_xy: tuple[int, int] | None = None
    ) -> None:
        if (m := self.maps.get(map_id)) is None:
            return
        tx, ty = int(attempted_xy[0]), int(attempted_xy[1])
        oob = not (0 <= tx < m.width and 0 <= ty < m.height)
        wkey = (
            from_xy if (from_xy in m.warps and oob) else ((tx, ty) if (tx, ty) in m.warps else None)
        )
        if wkey is not None:
            m.bump_counts[wkey] = m.bump_counts.get(wkey, 0) + 1
            if m.bump_counts[wkey] >= self.bump_block_threshold:
                self._block_warp(map_id, m, wkey)
        elif not oob and (tx, ty) not in m.seen_npcs.values():
            m.bump_counts[(tx, ty)] = m.bump_counts.get((tx, ty), 0) + 1
            if m.bump_counts[(tx, ty)] >= self.bump_block_threshold:
                m.blocked[ty, tx] = True

    def record_pushback(self, map_id: int, target_xy: tuple[int, int]) -> None:
        if (m := self.maps.get(map_id)) is None:
            return
        if m.is_indoor and m.seen_npcs and all(s in m.interacted_npcs for s in m.seen_npcs):
            m.interacted_npcs.clear()
        tx, ty = int(target_xy[0]), int(target_xy[1])
        if (tx, ty) in m.warps:
            self._block_warp(map_id, m, (tx, ty))
        if 0 <= tx < m.width and 0 <= ty < m.height:
            m.pushback_tiles.add((tx, ty))
            m.blocked[ty, tx] = True

    def mark_npc_interacted(self, map_id: int, sprite_slot: int) -> None:
        if map_id in self.maps:
            self.maps[map_id].interacted_npcs.add(int(sprite_slot))

    def _find_adjacent_npc(
        self, m: EpisodicMapMemory, px: int, py: int
    ) -> tuple[int, tuple[int, int], tuple[int, int]] | None:
        for s in sorted(m.seen_npcs):
            if s in m.interacted_npcs:
                continue
            nx, ny = m.seen_npcs[s]
            for stand_xy, face_xy in _npc_stand_tiles(m, nx, ny):
                if stand_xy == (px, py):
                    return s, (nx, ny), face_xy
        return None

    def _npc_approach_mask(self, m: EpisodicMapMemory) -> torch.Tensor:
        mask = torch.zeros((m.height, m.width), dtype=torch.bool)
        for s, (nx, ny) in m.seen_npcs.items():
            if s not in m.interacted_npcs:
                for (sx, sy), _ in _npc_stand_tiles(m, nx, ny):
                    mask[sy, sx] = True
        return mask

    def _map_tiers(self, mid: int) -> tuple[bool, bool]:
        if mid not in self.visited_map_ids or mid not in self.maps:
            return True, False
        m = self.maps[mid]
        unvisited_warp = any(
            d not in self.visited_map_ids
            and self._unreachable_edges_epoch.get((mid, d)) != self.quest_epoch
            for d in m.warps.values()
        )
        p1 = m.blackout_rematch_pending or (
            m.frontier_exhausted_epoch != self.quest_epoch
            and (bool(compute_frontier_mask(m, self.net).any()) or unvisited_warp)
        )
        p2 = m.is_indoor and any(s not in m.interacted_npcs for s in m.seen_npcs)
        return p1, p2

    def _build_world_graph(
        self, cur_id: int
    ) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor, int]:
        node_ids = sorted(self.known_map_ids | {cur_id})
        idx_map = {mid: i for i, mid in enumerate(node_ids)}
        n = len(node_ids)
        adj = torch.zeros((n, n), device=self.device)
        t1 = torch.zeros((n,), device=self.device)
        t2 = torch.zeros((n,), device=self.device)
        for u, v in self.discovered_edges:
            if u in idx_map and v in idx_map and u != v:
                if self._unreachable_edges_epoch.get((u, v)) != self.quest_epoch:
                    adj[idx_map[u], idx_map[v]] = 1.0
        for mid, i in idx_map.items():
            if mid != cur_id:
                p1, p2 = self._map_tiers(mid)
                t1[i], t2[i] = float(p1), float(p2)
        return node_ids, adj, t1, t2, idx_map[cur_id]

    def _world_graph_viz(
        self, node_ids: list[int], cur_id: int, wg: WorldGraphBFSOutput | None
    ) -> dict[str, Any]:
        vals = (
            wg.wave_values.detach().cpu().tolist()
            if (wg is not None and wg.wave_values.numel() == len(node_ids))
            else [0.0] * len(node_ids)
        )
        nodes = [
            (
                mid,
                self.maps[mid].map_name if mid in self.maps else MAP_NAMES.get(mid, f"0x{mid:02X}"),
                any(self._map_tiers(mid)),
                mid == cur_id,
                float(vals[i]),
            )
            for i, mid in enumerate(node_ids)
        ]
        seen_e: set[tuple[int, int]] = set()
        edges = []
        for u, v in sorted(self.discovered_edges):
            key = (min(u, v), max(u, v))
            if u != v and key not in seen_e:
                seen_e.add(key)
                edges.append((u, v))
        return {"nodes": nodes, "edges": edges}

    @staticmethod
    def _stamp_warps(tier: torch.Tensor, m: EpisodicMapMemory, pred: Any) -> None:
        for (wx, wy), dest in m.warps.items():
            if pred(dest):
                d = m.warp_portals.get((wx, wy))
                gx, gy = _portal_pad_xy(m, wx, wy, d) if d is not None else (wx + 1, wy + 1)
                tier[gy, gx] = 1.0

    def _stamp_frontier_tier(self, tier: torch.Tensor, m: EpisodicMapMemory) -> None:
        if m.frontier_exhausted_epoch != self.quest_epoch:
            frt = compute_frontier_mask(m, self.net)
            tier[1 : m.height + 1, 1 : m.width + 1] = frt.to(
                dtype=torch.float32, device=self.device
            )
        self._stamp_warps(tier, m, lambda d: d not in self.visited_map_ids)

    def _run_padded_bfs(
        self,
        m: EpisodicMapMemory,
        pxy: tuple[int, int],
        sel_pad: torch.Tensor,
        *,
        wg_args: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> tuple[UnifiedForwardOutput, np.ndarray, list[tuple[int, int]], np.ndarray]:
        h, w = m.height, m.width
        eff = (m.seen & m.walkable & (~m.blocked)).clone()
        pad_w = torch.zeros((h + 2, w + 2), dtype=torch.bool)
        sel_b = sel_pad.detach().cpu() > 0.5
        viz_g = sel_b[1 : h + 1, 1 : w + 1].numpy().copy()

        portal_opens: list[tuple[int, int, int, int]] = []
        for (wx, wy), d in m.warp_portals.items():
            gx, gy = _portal_pad_xy(m, wx, wy, d) if d is not None else (wx + 1, wy + 1)
            targeted = bool(sel_b[wy + 1, wx + 1]) or bool(sel_b[gy, gx])
            if (wx, wy) != pxy and not targeted:
                eff[wy, wx] = False
            elif d is not None and bool(sel_b[gy, gx]):
                portal_opens.append((wx, wy, gx, gy))
                viz_g[wy, wx] = True

        pad_w[1 : h + 1, 1 : w + 1] = eff
        pad_w[pxy[1] + 1, pxy[0] + 1] = True
        for wx, wy, ex, ey in portal_opens:
            pad_w[wy + 1, wx + 1] = pad_w[ey, ex] = True

        kw = (
            {"world_adj": wg_args[0], "world_goal_mask": wg_args[1], "current_map_idx": wg_args[2]}
            if wg_args
            else {}
        )
        u = self.net(
            walkable=pad_w.to(dtype=torch.float32, device=self.device),
            player_xy=(pxy[0] + 1, pxy[1] + 1),
            goal_mask=sel_b.to(dtype=torch.float32, device=self.device),
            stop_when_reached=True,
            **kw,
        )
        assert u.overworld_output is not None
        raw_path = trace_policy_path_from_logits(
            u.overworld_output, pad_w.numpy(), (pxy[0] + 1, pxy[1] + 1), sel_b.numpy()
        )
        wave = u.overworld_output.wave_history[-1].detach().cpu().numpy()[1 : h + 1, 1 : w + 1]
        path = [(x - 1, y - 1) for x, y in raw_path if 1 <= x <= w and 1 <= y <= h]
        return u, wave, path, viz_g

    def _populate_local_tiers(self, m: EpisodicMapMemory) -> tuple[torch.Tensor, torch.Tensor]:
        """Build padded 4-tier tile goal mask tensor (tiers 0, 1, 3; tier 2 populated lazily)."""
        h, w = m.height, m.width
        tiers = torch.zeros((4, h + 2, w + 2), dtype=torch.float32, device=self.device)
        if m.is_indoor:
            npc_m = self._npc_approach_mask(m)
            if bool(npc_m.any()):
                tiers[0, 1 : h + 1, 1 : w + 1] = npc_m.to(dtype=torch.float32, device=self.device)
        self._stamp_frontier_tier(tiers[1], m)
        unwalked = m.seen & m.walkable & (~m.blocked) & (~m.visited)
        if bool(unwalked.any()):
            tiers[3, 1 : h + 1, 1 : w + 1] = unwalked.to(dtype=torch.float32, device=self.device)
        else:
            self._stamp_warps(tiers[3], m, lambda _d: True)
            if float(tiers[3].sum()) == 0:
                sw = m.seen & m.walkable
                tiers[3, 1 : h + 1, 1 : w + 1] = sw.to(dtype=torch.float32, device=self.device)
        return tiers, unwalked

    def plan_action(
        self,
        state: GameState,
        *,
        battle_state: BattleState | None = None,
        at_battle_menu: bool = False,
        dialogue_active: bool = False,
        hp_low_and_fresh: bool = False,
        need_yes_prompt: bool | None = None,
        has_potion_override: bool | None = None,
    ) -> ExplorerPlan:
        """Compute the next decision strictly via ``UnifiedZeroTrainPokemonNet`` (422p)."""
        m = self.maps.get(state.map_id)
        if m is None:
            lh, lw = np.asarray(state.local_walkable).shape
            m = self.maps.setdefault(
                state.map_id,
                EpisodicMapMemory.create(state.map_id, state.map_name, lh, lw, is_indoor=True),
            )
        px = max(0, min(m.width - 1, int(state.player_x)))
        py = max(0, min(m.height - 1, int(state.player_y)))
        pxy = (px, py)

        node_ids, adj, t1, t2, cur_i = self._build_world_graph(state.map_id)
        wg_mask = self.net.goal_mux.select_world_goals(t1, t2)
        wg_prev = (
            self.net.plan_world_graph(adj, wg_mask, current_map_idx=cur_i)
            if (len(node_ids) > 1 and float(wg_mask.sum()) > 0)
            else None
        )
        if wg_prev is not None and not wg_prev.is_reachable and float(t2.sum()) > 0:
            wg_t2 = self.net.goal_mux.select_world_goals(torch.zeros_like(t1), t2)
            wg_prev = self.net.plan_world_graph(adj, wg_t2, current_map_idx=cur_i)
        wg_viz = self._world_graph_viz(node_ids, state.map_id, wg_prev)
        zw = np.zeros((m.height, m.width), dtype=np.float32)
        zm = np.zeros((m.height, m.width), dtype=bool)

        if state.battle_mode != BattleMode.OVERWORLD:
            kind = "TRAINER" if state.battle_mode == BattleMode.TRAINER else "WILD"
            can_pick = (
                at_battle_menu
                and battle_state is not None
                and battle_state.enemy_hp > 0
                and battle_state.player_max_hp > 0
            )
            if can_pick:
                assert battle_state is not None
                has_pot = (
                    battle_state.has_potion
                    if has_potion_override is None
                    else bool(has_potion_override)
                )
                u = self.net(
                    in_battle=True,
                    player_types=battle_state.player_types,
                    enemy_types=battle_state.enemy_types,
                    move_types=battle_state.player_move_types,
                    move_powers=battle_state.player_move_powers,
                    move_names=battle_state.player_move_names,
                    move_ids=battle_state.player_moves,
                    move_pps=battle_state.player_pps,
                    hp_ratio=battle_state.player_hp / battle_state.player_max_hp,
                    has_potion=has_pot,
                    types_are_ram_ids=True,
                )
                assert u.battle_output is not None
                act = u.battle_output.action_labels[int(u.battle_output.action)]
                plv, elv = battle_state.player_level, battle_state.enemy_level
                lbl = f"{kind} BATTLE (Lv.{plv} vs Lv.{elv}) — {act}"
                return ExplorerPlan(u, m, zm, zw, [], None, wg_viz, lbl)
            u = self.net(in_battle=True, dialogue_active=True)
            return ExplorerPlan(u, m, zm, zw, [], None, wg_viz, f"{kind} BATTLE — ADVANCING TEXT")

        if dialogue_active:
            u = self.net(
                dialogue_active=True,
                is_indoor=m.is_indoor,
                party_empty=(state.party_count == 0),
                hp_low_and_fresh=hp_low_and_fresh,
                need_yes_prompt=need_yes_prompt,
            )
            pct = int(round(m.fog_revealed_ratio * 100))
            lbl = f"DIALOGUE ({m.map_name.upper()} • {pct}% SEEN)"
            return ExplorerPlan(
                u, m, compute_frontier_mask(m, self.net).numpy(), zw, [], None, wg_viz, lbl
            )

        if m.is_indoor and (adj_npc := self._find_adjacent_npc(m, px, py)) is not None:
            slot, npc_xy, face_xy = adj_npc
            eff = (m.seen & m.walkable & (~m.blocked)).clone()
            eff[py, px] = True
            u = self.net(
                should_interact=True,
                walkable=eff.to(dtype=torch.float32, device=self.device),
                player_xy=pxy,
                goal_xy=face_xy,
                stop_when_reached=True,
            )
            assert u.overworld_output is not None
            g_np = np.zeros((m.height, m.width), dtype=bool)
            g_np[face_xy[1], face_xy[0]] = True
            wave = u.overworld_output.wave_history[-1].detach().cpu().numpy()
            lbl = f"INTERACT — {m.map_name.upper()} NPC #{slot}"
            face_act = int(u.overworld_output.action)
            return ExplorerPlan(u, m, g_np, wave, [pxy], npc_xy, wg_viz, lbl, slot, face_act)

        for retry in range(3):
            if retry > 0:
                node_ids, adj, t1, t2, cur_i = self._build_world_graph(state.map_id)
            tiers, unwalked = self._populate_local_tiers(m)
            wg_use_t2, gnn_next, wg_cur = False, None, wg_prev
            gm, need_retry, retried_frt = torch.zeros_like(t1), False, False

            for _ in range(len(node_ids) + 4):
                local_empty = float(tiers[0].sum() + tiers[1].sum()) == 0
                if float(tiers[2].sum()) == 0 and local_empty and len(node_ids) > 1:
                    t1_eff = torch.zeros_like(t1) if wg_use_t2 else t1
                    gm = self.net.goal_mux.select_world_goals(t1_eff, t2)
                    if float(gm.sum()) > 0:
                        wg_cur = self.net.plan_world_graph(adj, gm, current_map_idx=cur_i)
                        if wg_cur.best_neighbor is not None:
                            gnn_next = node_ids[wg_cur.best_neighbor]
                            self._stamp_warps(tiers[2], m, lambda d, tgt=gnn_next: d == tgt)
                            if float(tiers[2].sum()) == 0:
                                adj[cur_i, wg_cur.best_neighbor] = 0.0
                                self._unreachable_edges_epoch[(state.map_id, gnn_next)] = (
                                    self.quest_epoch
                                )
                                continue
                        elif not wg_use_t2 and float(t2.sum()) > 0:
                            wg_use_t2 = True
                            continue

                sel, win_tier = self.net.goal_mux.select_tile_goals(tiers)
                if win_tier < 0:
                    break
                if (
                    win_tier == 3
                    and retry == 0
                    and self._clear_outgoing_unreachable_edges(state.map_id) > 0
                ):
                    self._clear_transient_blocks(m)
                    need_retry = True
                    break

                wg_args = (adj, gm, cur_i) if (win_tier == 2 and wg_cur is not None) else None
                u, wave, path, viz_g = self._run_padded_bfs(m, pxy, sel, wg_args=wg_args)
                if u.overworld_output is not None and u.overworld_output.is_reachable:
                    pct = int(round(m.fog_revealed_ratio * 100))
                    if win_tier == 0:
                        lbl = f"POI APPROACH — {m.map_name.upper()} ({pct}% SEEN)"
                    elif win_tier == 1:
                        frt_n = int(tiers[1].sum().item())
                        lbl = f"FRONTIER MAP — {m.map_name.upper()} ({pct}% SEEN • {frt_n} FRT)"
                    elif win_tier == 2 and gnn_next is not None and wg_cur is not None:
                        tgt = MAP_NAMES.get(gnn_next, f"0x{gnn_next:02X}").upper()
                        lbl = f"WORLD GRAPH → {tgt} ({wg_cur.num_iterations} HOPS)"
                        wg_viz = self._world_graph_viz(node_ids, state.map_id, wg_cur)
                    else:
                        lbl = f"MAP {'SWEEP' if bool(unwalked.any()) else 'EXIT'} — {m.map_name.upper()}"
                    return ExplorerPlan(u, m, viz_g, wave, path, None, wg_viz, lbl)

                tiers[win_tier].zero_()
                if win_tier == 3 and bool(unwalked.any()):
                    unwalked = torch.zeros_like(unwalked)
                    self._stamp_warps(tiers[3], m, lambda _d: True)
                    continue
                if win_tier == 0:
                    m.interacted_npcs.update(m.seen_npcs.keys())
                elif win_tier == 1:
                    if not retried_frt and self._clear_transient_blocks(m):
                        retried_frt = True
                        self._stamp_frontier_tier(tiers[1], m)
                        continue
                    m.frontier_exhausted_epoch = self.quest_epoch
                    for d in set(m.warps.values()):
                        if d not in self.visited_map_ids:
                            self._unreachable_edges_epoch[(state.map_id, d)] = self.quest_epoch
                    node_ids, adj, t1, t2, cur_i = self._build_world_graph(state.map_id)
                elif win_tier == 2 and wg_cur is not None and wg_cur.best_neighbor is not None:
                    adj[cur_i, wg_cur.best_neighbor] = 0.0
                    if gnn_next is not None:
                        self._unreachable_edges_epoch[(state.map_id, gnn_next)] = self.quest_epoch
                    gnn_next = None

            if retry == 0 and (
                need_retry or self._clear_outgoing_unreachable_edges(state.map_id) > 0
            ):
                self._clear_transient_blocks(m)
                continue
            if m.pushback_tiles:
                m.pushback_tiles.clear()
                m.blocked.zero_()
                m.bump_counts.clear()
                m.frontier_exhausted_epoch = -1
                self._clear_outgoing_unreachable_edges(state.map_id)
                continue
            break

        eff = (m.seen & m.walkable).clone()
        eff[py, px] = True
        u = self.net(
            walkable=eff.to(dtype=torch.float32, device=self.device),
            player_xy=pxy,
            goal_mask=eff.to(dtype=torch.float32, device=self.device),
            stop_when_reached=True,
        )
        return ExplorerPlan(u, m, zm, zw, [], None, wg_viz, f"MAP EXIT — {m.map_name.upper()}")
