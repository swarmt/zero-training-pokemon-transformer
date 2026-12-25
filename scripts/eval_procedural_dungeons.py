"""Procedural Multi-Room Dungeon Benchmark.

Generates random connected multi-room grid worlds (6-12 rooms, varying sizes,
internal obstacles, bidirectional door warps with cycles, indoor NPC targets,
and a strictly local ``9x10`` viewport with zero peeking at door destinations).
Guarantees that every room's floor remains a single 4-connected component even
when doors and NPCs are treated as non-pass-through tiles.

Emits the exact ``EnvObservation`` dataclass from ``env.ram_map`` and accepts
raw buttons ``0..5`` (``UP, DOWN, LEFT, RIGHT, A, B``) so ``WaveBrain`` (or any
recurrent agent with signature ``agent(obs, mem) -> (out, mem)``) drops in with
zero modifications.

Baselines included:
- ``random``: Uniform random ``U/D/L/R/A`` walk.
- ``greedy``: Local single-room greedy frontier/NPC explorer (no multi-room
  door graph or cross-room wave propagation).
- ``bfs_graph``: Full-memory frontier BFS + discovered room-graph BFS planner
  (textbook Python search baseline with the same destination-blind inputs).
- ``wave``: Automatically loads ``models.wave_brain.WaveBrain`` when present.

Usage:
    .venv/bin/python scripts/eval_procedural_dungeons.py --num-dungeons 50
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from env.ram_map import BattleMode, BattleState, EnvObservation, WarpEntry

ACTION_DELTAS: tuple[tuple[int, int], ...] = (
    (0, -1),  # 0: UP
    (0, 1),  # 1: DOWN
    (-1, 0),  # 2: LEFT
    (1, 0),  # 3: RIGHT
)
BUTTON_UP = 0
BUTTON_DOWN = 1
BUTTON_LEFT = 2
BUTTON_RIGHT = 3
BUTTON_A = 4
BUTTON_B = 5

VIEW_H = 9
VIEW_W = 10
LOCAL_PLAYER_X = 4
LOCAL_PLAYER_Y = 4

_EMPTY_BATTLE_STATE = BattleState(
    battle_mode=BattleMode.OVERWORLD,
    player_species=0,
    player_level=1,
    player_hp=20,
    player_max_hp=20,
    player_types=(0, 0),
    player_moves=(0, 0, 0, 0),
    player_pps=(0, 0, 0, 0),
    enemy_species=0,
    enemy_level=1,
    enemy_hp=0,
    enemy_max_hp=0,
    enemy_types=(0, 0),
    has_potion=False,
    potion_count=0,
)


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval ``(low, high)`` in ``[0, 1]``."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lo = 0.0 if successes == 0 else max(0.0, center - half)
    hi = 1.0 if successes == total else min(1.0, center + half)
    return (lo, hi)


@dataclass
class DungeonRoom:
    """One rectangular room inside a procedurally generated dungeon."""

    room_id: int
    height: int
    width: int
    walkable: np.ndarray  # (H, W) bool — static floor (True) vs wall/obstacle (False)
    warps: dict[tuple[int, int], tuple[int, int, int]] = field(
        default_factory=dict
    )  # (x, y) -> (dest_room, dest_x, dest_y)
    npcs: dict[int, tuple[int, int]] = field(default_factory=dict)  # slot -> (x, y)


def _is_walkable_connected(
    walkable: np.ndarray,
    blocked: set[tuple[int, int]] | None = None,
    *,
    must_touch: set[tuple[int, int]] | None = None,
) -> bool:
    """Check that all unblocked walkable tiles form one 4-connected component.

    When ``must_touch`` is provided (e.g., non-pass-through doors and NPCs),
    also verifies that every tile in ``must_touch`` is 4-adjacent to that single
    connected floor component.
    """
    h, w = walkable.shape
    blocked = blocked or set()
    open_tiles = [
        (x, y) for y in range(h) for x in range(w) if bool(walkable[y, x]) and (x, y) not in blocked
    ]
    if not open_tiles:
        return False
    seen = {open_tiles[0]}
    stack = [open_tiles[0]]
    while stack:
        cx, cy = stack.pop()
        for dx, dy in ACTION_DELTAS:
            nx, ny = cx + dx, cy + dy
            if (
                0 <= nx < w
                and 0 <= ny < h
                and bool(walkable[ny, nx])
                and (nx, ny) not in blocked
                and (nx, ny) not in seen
            ):
                seen.add((nx, ny))
                stack.append((nx, ny))
    if len(seen) != len(open_tiles):
        return False
    if must_touch:
        for tx, ty in must_touch:
            if not any((tx + dx, ty + dy) in seen for dx, dy in ACTION_DELTAS):
                return False
    return True


def _generate_room(room_id: int, rng: random.Random) -> DungeonRoom:
    """Generate a single connected room with walls and random interior obstacles."""
    h = rng.randint(8, 20)
    w = rng.randint(8, 20)
    walkable = np.zeros((h, w), dtype=bool)
    walkable[1 : h - 1, 1 : w - 1] = True

    # Sprinkle random interior wall pillars/segments while preserving full connectivity
    interior_area = (h - 2) * (w - 2)
    target_obstacles = rng.randint(max(1, interior_area // 14), max(2, interior_area // 6))
    for _ in range(target_obstacles * 3):
        if target_obstacles <= 0:
            break
        ox = rng.randint(2, w - 3)
        oy = rng.randint(2, h - 3)
        if not walkable[oy, ox]:
            continue
        walkable[oy, ox] = False
        if _is_walkable_connected(walkable):
            target_obstacles -= 1
        else:
            walkable[oy, ox] = True

    return DungeonRoom(room_id=room_id, height=h, width=w, walkable=walkable)


def generate_dungeon(
    seed: int,
    *,
    min_rooms: int = 6,
    max_rooms: int = 12,
    extra_edges: int = 2,
) -> tuple[list[DungeonRoom], tuple[int, int, int]]:
    """Generate a connected multi-room dungeon with bidirectional doors and indoor NPCs.

    Guarantees that placing doors and NPCs (treated as non-pass-through) never
    splits any room into disconnected halves. Returns
    ``(rooms, (start_room, start_x, start_y))``.
    """
    rng = random.Random(seed)
    num_rooms = rng.randint(min_rooms, max_rooms)
    rooms = [_generate_room(i, rng) for i in range(num_rooms)]

    def _pick_door_tile(room: DungeonRoom) -> tuple[int, int]:
        existing = set(room.warps.keys())
        for min_sep in (2, 1):
            cands = [
                (x, y)
                for y in range(1, room.height - 1)
                for x in range(1, room.width - 1)
                if bool(room.walkable[y, x])
                and (x, y) not in existing
                and all(abs(x - wx) + abs(y - wy) >= min_sep for wx, wy in existing)
            ]
            rng.shuffle(cands)
            for cx, cy in cands:
                trial_doors = existing | {(cx, cy)}
                if _is_walkable_connected(room.walkable, trial_doors, must_touch=trial_doors):
                    return (cx, cy)
        raise RuntimeError(f"Could not place non-splitting door in room {room.room_id}")

    # 1. Spanning tree guarantees 100% room connectivity
    edges: set[tuple[int, int]] = set()
    for r in range(1, num_rooms):
        parent = rng.randrange(0, r)
        edges.add((parent, r))

    # 2. Extra cycle edges test genuine graph-routing vs tree-only traversal
    attempts = 0
    while len(edges) < (num_rooms - 1) + extra_edges and attempts < 40:
        attempts += 1
        a, b = sorted(rng.sample(range(num_rooms), 2))
        edges.add((a, b))

    for u, v in sorted(edges):
        ux, uy = _pick_door_tile(rooms[u])
        vx, vy = _pick_door_tile(rooms[v])
        rooms[u].warps[(ux, uy)] = (v, vx, vy)
        rooms[v].warps[(vx, vy)] = (u, ux, uy)

    # 3. Pick start tile in room 0 (on open floor, not on a door)
    r0 = rooms[0]
    start_candidates = [
        (x, y)
        for y in range(1, r0.height - 1)
        for x in range(1, r0.width - 1)
        if bool(r0.walkable[y, x]) and (x, y) not in r0.warps
    ]
    sx, sy = rng.choice(start_candidates)

    # 4. Place 1-2 reachable NPCs in ~65% of rooms (always >= 1 NPC in dungeon)
    total_npcs = 0
    for room in rooms:
        want = (
            rng.randint(1, 2)
            if (rng.random() < 0.65 or (room.room_id == num_rooms - 1 and total_npcs == 0))
            else 0
        )
        slot = 1
        doors = set(room.warps.keys())
        blocked = set(room.npcs.values())
        for _ in range(want):
            cands = [
                (x, y)
                for y in range(1, room.height - 1)
                for x in range(1, room.width - 1)
                if bool(room.walkable[y, x])
                and (x, y) not in doors
                and (x, y) not in blocked
                and not (room.room_id == 0 and (x, y) == (sx, sy))
                and all(abs(x - wx) + abs(y - wy) >= 2 for wx, wy in doors)
            ]
            rng.shuffle(cands)
            for cx, cy in cands:
                trial_npcs = blocked | {(cx, cy)}
                non_pass = doors | trial_npcs
                if _is_walkable_connected(room.walkable, non_pass, must_touch=non_pass):
                    room.npcs[slot] = (cx, cy)
                    blocked = trial_npcs
                    slot += 1
                    total_npcs += 1
                    break

    return rooms, (0, sx, sy)


class ProceduralDungeonEnv:
    """Pure-Python multi-room dungeon emitting exact ``EnvObservation`` snapshots."""

    def __init__(
        self,
        seed: int,
        *,
        min_rooms: int = 6,
        max_rooms: int = 12,
        extra_edges: int = 2,
        hide_walkable: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.hide_walkable = bool(hide_walkable)
        self.rooms, (self.room_id, self.player_x, self.player_y) = generate_dungeon(
            seed, min_rooms=min_rooms, max_rooms=max_rooms, extra_edges=extra_edges
        )
        self.facing: int = BUTTON_DOWN
        self.dialogue_active: bool = False
        self.steps: int = 0

        # Ground-truth evaluation trackers (never exposed to agent)
        self.visited_rooms: set[int] = {self.room_id}
        self.seen_walkable: list[np.ndarray] = [
            np.zeros((r.height, r.width), dtype=bool) for r in self.rooms
        ]
        self.talked_npcs: set[tuple[int, int]] = set()  # (room_id, slot)
        self._stamp_ground_truth_seen()

    def _stamp_ground_truth_seen(self) -> None:
        room = self.rooms[self.room_id]
        npc_positions = set(room.npcs.values())
        for r in range(VIEW_H):
            gy = self.player_y + (r - LOCAL_PLAYER_Y)
            if not (0 <= gy < room.height):
                continue
            for c in range(VIEW_W):
                gx = self.player_x + (c - LOCAL_PLAYER_X)
                if not (0 <= gx < room.width):
                    continue
                if bool(room.walkable[gy, gx]) and (gx, gy) not in npc_positions:
                    self.seen_walkable[self.room_id][gy, gx] = True

    def read_observation(self, *, hide_walkable: bool | None = None) -> EnvObservation:
        """Return a strictly local, destination-blind ``EnvObservation``."""
        room = self.rooms[self.room_id]
        px, py = self.player_x, self.player_y
        npc_positions = set(room.npcs.values())
        mask_walk = self.hide_walkable if hide_walkable is None else bool(hide_walkable)

        if mask_walk:
            local_w = np.ones((VIEW_H, VIEW_W), dtype=bool)
        else:
            local_w = np.zeros((VIEW_H, VIEW_W), dtype=bool)
            for r in range(VIEW_H):
                gy = py + (r - LOCAL_PLAYER_Y)
                if not (0 <= gy < room.height):
                    continue
                for c in range(VIEW_W):
                    gx = px + (c - LOCAL_PLAYER_X)
                    if not (0 <= gx < room.width):
                        continue
                    local_w[r, c] = bool(room.walkable[gy, gx]) and (gx, gy) not in npc_positions
            local_w[LOCAL_PLAYER_Y, LOCAL_PLAYER_X] = True

        x_min, x_max = px - LOCAL_PLAYER_X, px + (VIEW_W - 1 - LOCAL_PLAYER_X)
        y_min, y_max = py - LOCAL_PLAYER_Y, py + (VIEW_H - 1 - LOCAL_PLAYER_Y)

        visible_npcs = [
            (nx, ny, slot)
            for slot, (nx, ny) in sorted(room.npcs.items())
            if x_min <= nx <= x_max and y_min <= ny <= y_max
        ]
        visible_warps = [
            (wx, wy)
            for (wx, wy) in sorted(room.warps.keys())
            if x_min <= wx <= x_max and y_min <= wy <= y_max
        ]
        # Strictly destination-blind WarpEntry list (dest_map = -1)
        warp_entries = [
            WarpEntry(x=wx, y=wy, dest_warp=idx, dest_map=-1)
            for idx, (wx, wy) in enumerate(visible_warps)
        ]

        facing_oh = np.zeros(4, dtype=np.float32)
        facing_oh[self.facing] = 1.0

        return EnvObservation(
            map_id=self.room_id,
            map_name=f"Dungeon Room {self.room_id}",
            map_dims=(room.height, room.width),
            is_indoor=True,
            player_x=px,
            player_y=py,
            facing_onehot=facing_oh,
            local_walkable=local_w,
            local_player_xy=(LOCAL_PLAYER_X, LOCAL_PLAYER_Y),
            visible_npcs=visible_npcs,
            warps=warp_entries,
            connections={},
            battle_mode=BattleMode.OVERWORLD,
            in_battle=False,
            dialogue_active=self.dialogue_active,
            battle_main_menu=False,
            battle_move_menu=False,
            battle_bag_menu=False,
            battle_party_menu=False,
            battle_menu_row=0,
            battle_menu_col=0,
            battle_move_cursor=0,
            battle_bag_cursor=0,
            battle_potion_slot=-1,
            party_count=1,
            party=[],
            party_fainted=False,
            party_hp_ratio=1.0,
            bag_items=[],
            bag_presence_mask=np.zeros(256, dtype=bool),
            bag_hash=0,
            badges_mask=0,
            badge_count=0,
            player_hp=20,
            player_max_hp=20,
            enemy_hp=0,
            enemy_max_hp=0,
            player_types=(0, 0),
            enemy_types=(0, 0),
            move_ids=(0, 0, 0, 0),
            move_types=(0, 0, 0, 0),
            move_powers=(0, 0, 0, 0),
            move_pps=(0, 0, 0, 0),
            move_names=("", "", "", ""),
            has_potion=False,
            potion_count=0,
            battle_state=_EMPTY_BATTLE_STATE,
            visible_warp_coords=visible_warps,
        )

    def press_raw_button(self, button: int) -> None:
        """Apply one raw button ``0..5`` (``UP, DOWN, LEFT, RIGHT, A, B``)."""
        btn = int(button)
        self.steps += 1
        room = self.rooms[self.room_id]

        if self.dialogue_active:
            if btn in (BUTTON_A, BUTTON_B):
                self.dialogue_active = False
            return

        if btn in (BUTTON_UP, BUTTON_DOWN, BUTTON_LEFT, BUTTON_RIGHT):
            self.facing = btn
            dx, dy = ACTION_DELTAS[btn]
            nx, ny = self.player_x + dx, self.player_y + dy

            # Allow stepping off a boundary warp tile into the paired room
            if not (0 <= nx < room.width and 0 <= ny < room.height):
                if (self.player_x, self.player_y) in room.warps:
                    dest_room, dest_x, dest_y = room.warps[(self.player_x, self.player_y)]
                    self.room_id, self.player_x, self.player_y = dest_room, dest_x, dest_y
                    self.visited_rooms.add(dest_room)
                    self._stamp_ground_truth_seen()
                return

            npc_positions = set(room.npcs.values())
            if bool(room.walkable[ny, nx]) and (nx, ny) not in npc_positions:
                if (nx, ny) in room.warps:
                    dest_room, dest_x, dest_y = room.warps[(nx, ny)]
                    self.room_id, self.player_x, self.player_y = dest_room, dest_x, dest_y
                    self.visited_rooms.add(dest_room)
                else:
                    self.player_x, self.player_y = nx, ny
                self._stamp_ground_truth_seen()
            return

        if btn == BUTTON_A:
            dx, dy = ACTION_DELTAS[self.facing]
            tx, ty = self.player_x + dx, self.player_y + dy
            for slot, (nx, ny) in room.npcs.items():
                if (nx, ny) == (tx, ty):
                    self.talked_npcs.add((self.room_id, slot))
                    self.dialogue_active = True
                    return
                # Also support Gen-1-style 1-tile counter talk
                if (
                    0 <= tx < room.width
                    and 0 <= ty < room.height
                    and not bool(room.walkable[ty, tx])
                    and (nx, ny) == (self.player_x + 2 * dx, self.player_y + 2 * dy)
                ):
                    self.talked_npcs.add((self.room_id, slot))
                    self.dialogue_active = True
                    return

    def metrics(self) -> dict[str, Any]:
        """Compute ground-truth exploration and interaction metrics."""
        total_rooms = len(self.rooms)
        rooms_pct = len(self.visited_rooms) / max(1, total_rooms)

        total_walkable = 0
        seen_walkable = 0
        total_npcs = 0
        for r in self.rooms:
            npc_count = len(r.npcs)
            total_npcs += npc_count
            total_walkable += int(r.walkable.sum()) - npc_count
            seen_walkable += int(self.seen_walkable[r.room_id].sum())

        tile_pct = seen_walkable / max(1, total_walkable)
        npc_pct = (len(self.talked_npcs) / total_npcs) if total_npcs > 0 else 1.0
        full_clear = bool(
            len(self.visited_rooms) == total_rooms
            and len(self.talked_npcs) == total_npcs
            and tile_pct >= 0.95
        )
        return {
            "total_rooms": total_rooms,
            "rooms_visited": len(self.visited_rooms),
            "room_discovery_pct": rooms_pct,
            "tile_coverage_pct": tile_pct,
            "total_npcs": total_npcs,
            "npcs_talked": len(self.talked_npcs),
            "npc_talk_pct": npc_pct,
            "full_clear": full_clear,
            "steps": self.steps,
        }


# ---------------------------------------------------------------------------
# Baseline Agents (same (obs, mem) -> (button, mem) loop interface)
# ---------------------------------------------------------------------------


class RandomWalkAgent:
    """Baseline 1: uniform random raw button press in ``U/D/L/R/A``."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def reset(self) -> None:
        return None

    def act(self, obs: EnvObservation, state: Any) -> tuple[int, Any]:
        if obs.dialogue_active:
            return BUTTON_A, state
        return self.rng.randrange(0, 5), state


class LocalGreedyFrontierAgent:
    """Baseline 2: single-room greedy frontier/NPC walker (no multi-room graph wave).

    Maintains only the current room's seen/walkable tiles and forgets them upon
    crossing a door, choosing the greedy local direction toward the nearest
    adjacent untalked NPC, unseen frontier tile, or visible door.
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def reset(self) -> dict[str, Any]:
        return {
            "map_id": -1,
            "seen": None,
            "walkable": None,
            "bumped_walls": set(),
            "talked_slots": set(),
            "visited_counts": None,
            "last_pos": None,
            "last_btn": None,
        }

    def act(self, obs: EnvObservation, state: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if obs.dialogue_active:
            state["last_btn"] = None
            return BUTTON_A, state

        h, w = obs.map_dims
        if state["map_id"] != obs.map_id or state["seen"] is None:
            state = {
                "map_id": obs.map_id,
                "seen": np.zeros((h, w), dtype=bool),
                "walkable": np.zeros((h, w), dtype=bool),
                "bumped_walls": set(),
                "talked_slots": set(),
                "visited_counts": np.zeros((h, w), dtype=np.int32),
                "last_pos": None,
                "last_btn": None,
            }

        px, py = obs.player_x, obs.player_y
        if state["last_pos"] == (px, py) and state["last_btn"] in (0, 1, 2, 3):
            bdx, bdy = ACTION_DELTAS[state["last_btn"]]
            bx, by = px + bdx, py + bdy
            if 0 <= bx < w and 0 <= by < h:
                state["bumped_walls"].add((bx, by))
        lpx, lpy = obs.local_player_xy
        seen: np.ndarray = state["seen"]
        walk: np.ndarray = state["walkable"]
        vcounts: np.ndarray = state["visited_counts"]
        vcounts[py, px] += 1

        for r in range(obs.local_walkable.shape[0]):
            gy = py + (r - lpy)
            if not (0 <= gy < h):
                continue
            for c in range(obs.local_walkable.shape[1]):
                gx = px + (c - lpx)
                if not (0 <= gx < w):
                    continue
                seen[gy, gx] = True
                walk[gy, gx] = (
                    bool(obs.local_walkable[r, c]) and (gx, gy) not in state["bumped_walls"]
                )
        walk[py, px] = True

        # 1. Talk to adjacent untalked NPC
        for nx, ny, slot in obs.visible_npcs:
            if slot in state["talked_slots"]:
                continue
            dx, dy = nx - px, ny - py
            if abs(dx) + abs(dy) == 1:
                desired = ACTION_DELTAS.index((dx, dy))
                if int(np.argmax(obs.facing_onehot)) == desired:
                    state["talked_slots"].add(slot)
                    state["last_pos"] = (px, py)
                    state["last_btn"] = BUTTON_A
                    return BUTTON_A, state
                state["last_pos"] = (px, py)
                state["last_btn"] = desired
                return desired, state

        # 2. Pick nearest greedy target in current room: untalked NPC -> frontier -> visible door
        targets: list[tuple[int, int]] = [
            (nx, ny) for nx, ny, slot in obs.visible_npcs if slot not in state["talked_slots"]
        ]
        if not targets:
            for gy in range(h):
                for gx in range(w):
                    if not (seen[gy, gx] and walk[gy, gx]):
                        continue
                    if any(
                        0 <= gx + dx < w and 0 <= gy + dy < h and not seen[gy + dy, gx + dx]
                        for dx, dy in ACTION_DELTAS
                    ):
                        targets.append((gx, gy))
        if not targets:
            targets = list(obs.visible_warp_coords)

        best_btn = None
        best_score = float("inf")
        order = [0, 1, 2, 3]
        self.rng.shuffle(order)
        for btn in order:
            dx, dy = ACTION_DELTAS[btn]
            nx, ny = px + dx, py + dy
            if not (0 <= nx < w and 0 <= ny < h) or not walk[ny, nx]:
                continue
            if targets:
                dist = min(abs(nx - tx) + abs(ny - ty) for tx, ty in targets)
            else:
                dist = 0
            score = dist + 2.0 * float(vcounts[ny, nx])
            if score < best_score:
                best_score = score
                best_btn = btn

        chosen = best_btn if best_btn is not None else self.rng.randrange(0, 4)
        state["last_pos"] = (px, py)
        state["last_btn"] = chosen
        return chosen, state


def _grid_bfs_first_step(
    start: tuple[int, int],
    goals: set[tuple[int, int]],
    walkable: np.ndarray,
    seen: np.ndarray,
    avoid_doors: set[tuple[int, int]],
) -> int | None:
    """Standard textbook BFS returning the first button ``0..3`` toward any tile in ``goals``."""
    if not goals or start in goals:
        return None
    h, w = walkable.shape
    queue: list[tuple[int, int, int]] = []  # (x, y, first_btn)
    visited = {start}
    sx, sy = start
    for btn, (dx, dy) in enumerate(ACTION_DELTAS):
        nx, ny = sx + dx, sy + dy
        if not (0 <= nx < w and 0 <= ny < h):
            continue
        if (nx, ny) in goals:
            if bool(seen[ny, nx]) and bool(walkable[ny, nx]):
                return btn
            continue
        if (
            bool(seen[ny, nx])
            and bool(walkable[ny, nx])
            and (nx, ny) not in avoid_doors
            and (nx, ny) not in visited
        ):
            visited.add((nx, ny))
            queue.append((nx, ny, btn))

    head = 0
    while head < len(queue):
        cx, cy, first_btn = queue[head]
        head += 1
        for dx, dy in ACTION_DELTAS:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in visited:
                continue
            if (nx, ny) in goals:
                if bool(seen[ny, nx]) and bool(walkable[ny, nx]):
                    return first_btn
                continue
            if bool(seen[ny, nx]) and bool(walkable[ny, nx]) and (nx, ny) not in avoid_doors:
                visited.add((nx, ny))
                queue.append((nx, ny, first_btn))
    return None


class FullMemoryBFSGraphAgent:
    """Baseline 3: full-memory frontier BFS + discovered room-graph BFS planner.

    Uses the exact same strictly local, destination-blind ``EnvObservation``
    inputs as ``WaveBrain`` (including bump-only wall learning under
    ``--hide-walkable``), keeping full per-room tile memory and solving both
    local tile navigation and cross-room routing via textbook shortest-path BFS.
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def reset(self) -> dict[str, Any]:
        return {
            "rooms": {},  # map_id -> room memory dict
            "last_map": None,
            "last_pos": None,
            "last_btn": None,
        }

    def _get_room(self, state: dict[str, Any], map_id: int, h: int, w: int) -> dict[str, Any]:
        rm = state["rooms"].get(map_id)
        if rm is None:
            rm = {
                "h": h,
                "w": w,
                "seen": np.zeros((h, w), dtype=bool),
                "walkable": np.zeros((h, w), dtype=bool),
                "bumped": set(),
                "doors": {},  # (wx, wy) -> dest_map_id (-1 if uncrossed)
                "npcs": {},  # slot -> (nx, ny)
                "talked": set(),
            }
            state["rooms"][map_id] = rm
        return rm

    @staticmethod
    def _room_has_work(rm: dict[str, Any]) -> bool:
        if any(sl not in rm["talked"] for sl in rm["npcs"]):
            return True
        if any(dst == -1 for dst in rm["doors"].values()):
            return True
        seen, walk = rm["seen"], rm["walkable"]
        h, w = rm["h"], rm["w"]
        for gy in range(h):
            for gx in range(w):
                if seen[gy, gx] and walk[gy, gx]:
                    if any(
                        0 <= gx + dx < w and 0 <= gy + dy < h and not seen[gy + dy, gx + dx]
                        for dx, dy in ACTION_DELTAS
                    ):
                        return True
        return False

    def act(self, obs: EnvObservation, state: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if obs.dialogue_active:
            state["last_btn"] = None
            return BUTTON_A, state

        mid = obs.map_id
        h, w = obs.map_dims
        px, py = obs.player_x, obs.player_y
        rm = self._get_room(state, mid, h, w)

        # Record crossed door destination strictly upon actual map transition
        prev_map = state["last_map"]
        prev_pos = state["last_pos"]
        prev_btn = state["last_btn"]
        if (
            prev_map is not None
            and prev_map != mid
            and prev_pos is not None
            and prev_btn in (0, 1, 2, 3)
        ):
            dx, dy = ACTION_DELTAS[prev_btn]
            door_xy = (prev_pos[0] + dx, prev_pos[1] + dy)
            prev_rm = state["rooms"].get(prev_map)
            if prev_rm is not None:
                if door_xy in prev_rm["doors"]:
                    prev_rm["doors"][door_xy] = mid
                elif prev_pos in prev_rm["doors"]:
                    prev_rm["doors"][prev_pos] = mid
            rm["doors"][(px, py)] = prev_map
        elif prev_map == mid and prev_pos == (px, py) and prev_btn in (0, 1, 2, 3):
            dx, dy = ACTION_DELTAS[prev_btn]
            bx, by = px + dx, py + dy
            if 0 <= bx < w and 0 <= by < h:
                rm["bumped"].add((bx, by))

        # Stamp strictly current 9x10 viewport
        lpx, lpy = obs.local_player_xy
        for r in range(obs.local_walkable.shape[0]):
            gy = py + (r - lpy)
            if not (0 <= gy < h):
                continue
            for c in range(obs.local_walkable.shape[1]):
                gx = px + (c - lpx)
                if not (0 <= gx < w):
                    continue
                rm["seen"][gy, gx] = True
                rm["walkable"][gy, gx] = (
                    bool(obs.local_walkable[r, c]) and (gx, gy) not in rm["bumped"]
                )
        rm["walkable"][py, px] = True

        for nx, ny, slot in obs.visible_npcs:
            rm["npcs"][slot] = (nx, ny)
            rm["walkable"][ny, nx] = False
        for wx, wy in obs.visible_warp_coords:
            rm["doors"].setdefault((wx, wy), -1)

        # 1. Talk to adjacent untalked NPC
        for slot, (nx, ny) in sorted(rm["npcs"].items()):
            if slot in rm["talked"]:
                continue
            dx, dy = nx - px, ny - py
            if abs(dx) + abs(dy) == 1:
                desired = ACTION_DELTAS.index((dx, dy))
                if int(np.argmax(obs.facing_onehot)) == desired:
                    rm["talked"].add(slot)
                    state["last_map"], state["last_pos"], state["last_btn"] = (
                        mid,
                        (px, py),
                        BUTTON_A,
                    )
                    return BUTTON_A, state
                state["last_map"], state["last_pos"], state["last_btn"] = mid, (px, py), desired
                return desired, state

        all_doors = set(rm["doors"].keys()) - {(px, py)}

        # 2. BFS to adjacent tile of any untalked NPC in current room
        npc_goals: set[tuple[int, int]] = set()
        for slot, (nx, ny) in rm["npcs"].items():
            if slot in rm["talked"]:
                continue
            for dx, dy in ACTION_DELTAS:
                ax, ay = nx + dx, ny + dy
                if 0 <= ax < w and 0 <= ay < h and rm["seen"][ay, ax] and rm["walkable"][ay, ax]:
                    npc_goals.add((ax, ay))
        btn = _grid_bfs_first_step((px, py), npc_goals, rm["walkable"], rm["seen"], all_doors)

        # 3. BFS to unseen frontier or uncrossed door in current room
        if btn is None:
            local_goals: set[tuple[int, int]] = {
                xy for xy, dst in rm["doors"].items() if dst == -1 and xy != (px, py)
            }
            for gy in range(h):
                for gx in range(w):
                    if not (rm["seen"][gy, gx] and rm["walkable"][gy, gx]):
                        continue
                    if any(
                        0 <= gx + dx < w and 0 <= gy + dy < h and not rm["seen"][gy + dy, gx + dx]
                        for dx, dy in ACTION_DELTAS
                    ):
                        local_goals.add((gx, gy))
            btn = _grid_bfs_first_step(
                (px, py), local_goals, rm["walkable"], rm["seen"], all_doors - local_goals
            )

        # 4. Graph BFS across discovered rooms to nearest room with remaining work
        if btn is None:
            g_queue: list[tuple[int, int | None]] = [(mid, None)]
            g_seen = {mid}
            target_first_hop: int | None = None
            g_head = 0
            while g_head < len(g_queue):
                cur_m, first_hop = g_queue[g_head]
                g_head += 1
                cur_rm = state["rooms"].get(cur_m)
                if cur_rm is None:
                    continue
                if cur_m != mid and self._room_has_work(cur_rm):
                    target_first_hop = first_hop
                    break
                for dst in cur_rm["doors"].values():
                    if dst != -1 and dst not in g_seen:
                        g_seen.add(dst)
                        g_queue.append((dst, dst if first_hop is None else first_hop))
            if target_first_hop is not None:
                exit_doors = {
                    xy
                    for xy, dst in rm["doors"].items()
                    if dst == target_first_hop and xy != (px, py)
                }
                btn = _grid_bfs_first_step(
                    (px, py), exit_doors, rm["walkable"], rm["seen"], all_doors - exit_doors
                )

        if btn is None:
            btn = self.rng.randrange(0, 4)
        state["last_map"], state["last_pos"], state["last_btn"] = mid, (px, py), btn
        return btn, state


def _load_wave_brain_adapter(*, fp16: bool = False) -> Callable[[int], Any] | None:
    """Auto-load ``models.wave_brain.WaveBrain`` when present."""
    try:
        mod = importlib.import_module("models.wave_brain")
    except ModuleNotFoundError:
        return None
    cls = getattr(mod, "WaveBrain", None)
    if cls is None:
        return None

    class _WaveAdapter:
        def __init__(self, _seed: int = 0) -> None:
            self.brain = cls()
            if fp16:
                self.brain.half()

        def reset(self) -> Any:
            return self.brain.init_memory() if hasattr(self.brain, "init_memory") else None

        def act(self, obs: EnvObservation, state: Any) -> tuple[int, Any]:
            out, new_state = self.brain(obs, state)
            btn = int(out.button) if hasattr(out, "button") else int(out)
            return btn, new_state

    return _WaveAdapter


def evaluate_agent(
    agent_name: str,
    agent_factory: Callable[[int], Any],
    *,
    num_dungeons: int = 50,
    max_steps: int = 2500,
    seed_base: int = 5000,
    min_rooms: int = 6,
    max_rooms: int = 12,
    hide_walkable: bool = False,
) -> dict[str, Any]:
    """Run ``agent_factory`` across ``num_dungeons`` seeded procedural dungeons."""
    per_dungeon: list[dict[str, Any]] = []
    model_dtype: str | None = None
    weight_nbytes: int | None = None
    for i in range(num_dungeons):
        seed = seed_base + i
        env = ProceduralDungeonEnv(
            seed,
            min_rooms=min_rooms,
            max_rooms=max_rooms,
            hide_walkable=hide_walkable,
        )
        agent = agent_factory(seed)
        if model_dtype is None and hasattr(agent, "brain"):
            params = list(agent.brain.parameters())
            if params:
                model_dtype = str(params[0].dtype).removeprefix("torch.")
                weight_nbytes = int(sum(p.numel() * p.element_size() for p in params))
        state = agent.reset()
        for _ in range(max_steps):
            obs = env.read_observation()
            btn, state = agent.act(obs, state)
            env.press_raw_button(btn)
            m = env.metrics()
            if m["full_clear"]:
                break
        m = env.metrics()
        m["seed"] = seed
        per_dungeon.append(m)

    clears = sum(1 for d in per_dungeon if d["full_clear"])
    ci_lo, ci_hi = wilson_ci(clears, num_dungeons)
    rooms = [d["room_discovery_pct"] for d in per_dungeon]
    tiles = [d["tile_coverage_pct"] for d in per_dungeon]
    npcs = [d["npc_talk_pct"] for d in per_dungeon]
    steps = [d["steps"] for d in per_dungeon]

    out: dict[str, Any] = {
        "agent": agent_name,
        "num_dungeons": num_dungeons,
        "max_steps": max_steps,
        "seed_base": seed_base,
        "hide_walkable": hide_walkable,
    }
    if model_dtype is not None and weight_nbytes is not None:
        out["dtype"] = model_dtype
        out["weight_nbytes"] = weight_nbytes
    out.update(
        {
            "room_discovery_mean": float(np.mean(rooms)),
            "room_discovery_std": float(np.std(rooms)),
            "tile_coverage_mean": float(np.mean(tiles)),
            "tile_coverage_std": float(np.std(tiles)),
            "npc_talk_mean": float(np.mean(npcs)),
            "npc_talk_std": float(np.std(npcs)),
            "full_clear_count": clears,
            "full_clear_rate": clears / max(1, num_dungeons),
            "full_clear_wilson_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "mean_steps": float(np.mean(steps)),
            "per_dungeon": per_dungeon,
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate baselines and WaveBrain on procedural multi-room dungeons."
    )
    parser.add_argument("--num-dungeons", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--seed-base", type=int, default=5000)
    parser.add_argument("--agents", type=str, default="random,greedy,bfs_graph,wave")
    parser.add_argument("--hide-walkable", action="store_true")
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Evaluate WaveBrain in float16 (34 bytes weights) via brain.half().",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    registry: dict[str, Callable[[int], Any]] = {
        "random": RandomWalkAgent,
        "greedy": LocalGreedyFrontierAgent,
        "bfs_graph": FullMemoryBFSGraphAgent,
    }
    wave_factory = _load_wave_brain_adapter(fp16=args.fp16)
    if wave_factory is not None:
        registry["wave"] = wave_factory

    requested = [a.strip().lower() for a in args.agents.split(",") if a.strip()]
    results: dict[str, Any] = {}
    for name in requested:
        if name not in registry:
            print(f"[skip] agent '{name}' not available yet")
            continue
        res = evaluate_agent(
            name,
            registry[name],
            num_dungeons=args.num_dungeons,
            max_steps=args.max_steps,
            seed_base=args.seed_base,
            hide_walkable=args.hide_walkable,
        )
        results[name] = res
        lo, hi = res["full_clear_wilson_95"]
        print(
            f"[{name:9s}] rooms={res['room_discovery_mean'] * 100:5.1f}% "
            f"tiles={res['tile_coverage_mean'] * 100:5.1f}% "
            f"npcs={res['npc_talk_mean'] * 100:5.1f}% "
            f"full_clear={res['full_clear_count']:2d}/{res['num_dungeons']} "
            f"({res['full_clear_rate'] * 100:5.1f}%, 95% CI [{lo * 100:.1f}%, {hi * 100:.1f}%]) "
            f"mean_steps={res['mean_steps']:.0f}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
