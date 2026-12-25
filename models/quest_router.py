"""Zero-Breadcrumb Full-Map Quest Router for Pokémon Red (Pallet Town -> Brock).

This module provides a pure macro-objective table (`QuestRouter`) supplying
EXACTLY ONE destination goal per `(QuestPhase, map_id)` across the entire
Pallet Town -> Brock campaign. There are ZERO intermediate breadcrumbs, ZERO
A*/Dijkstra/Python BFS pathfinders, and ZERO directional heuristics: the
hand-written PyTorch `LoopedBFSTransformer` solves every full Pokémon Red map
(including the entire 48×34 Viridian Forest maze, 36×20 Route 1, 72×20 Route 2,
36×40 Viridian/Pewter City, and 14×10 Pewter Gym) in a single forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

from env.ram_map import (
    BADGES_ADDR,
    EVENT_FLAGS_ADDR,
    ITEM_OAKS_PARCEL,
    ITEM_POTION,
    PLAYER_STARTER_ADDR,
    GameState,
    read_bag_items,
    read_event_flag,
)

# ---------------------------------------------------------------------------
# Pokémon Red (US) Map IDs & WRAM progression constants
# ---------------------------------------------------------------------------

MAP_PALLET_TOWN = 0x00
MAP_VIRIDIAN_CITY = 0x01
MAP_PEWTER_CITY = 0x02
MAP_ROUTE_1 = 0x0C
MAP_ROUTE_2 = 0x0D
MAP_REDS_HOUSE_1F = 0x25
MAP_REDS_HOUSE_2F = 0x26
MAP_OAKS_LAB = 0x28
MAP_VIRIDIAN_POKECENTER = 0x29
MAP_VIRIDIAN_MART = 0x2A
MAP_VIRIDIAN_FOREST_NORTH_GATE = 0x2F
MAP_VIRIDIAN_FOREST_SOUTH_GATE = 0x32
MAP_VIRIDIAN_FOREST = 0x33
MAP_PEWTER_GYM = 0x36
MAP_PEWTER_POKECENTER = 0x3A

# Expected full-map `(H, W)` metatile dimensions for checkpoint settlement checks
EXPECTED_MAP_SHAPES: dict[int, tuple[int, int]] = {
    MAP_PALLET_TOWN: (18, 20),
    MAP_VIRIDIAN_CITY: (36, 40),
    MAP_PEWTER_CITY: (36, 40),
    MAP_ROUTE_1: (36, 20),
    MAP_ROUTE_2: (72, 20),
    MAP_REDS_HOUSE_1F: (8, 8),
    MAP_REDS_HOUSE_2F: (8, 8),
    MAP_OAKS_LAB: (12, 10),
    MAP_VIRIDIAN_POKECENTER: (8, 14),
    MAP_VIRIDIAN_MART: (8, 8),
    MAP_VIRIDIAN_FOREST_NORTH_GATE: (8, 10),
    MAP_VIRIDIAN_FOREST_SOUTH_GATE: (8, 10),
    MAP_VIRIDIAN_FOREST: (48, 34),
    MAP_PEWTER_GYM: (14, 10),
    MAP_PEWTER_POKECENTER: (8, 14),
}

# WRAM progression addresses (pret/pokered US)
OAKS_LAB_SCRIPT_ADDR = 0xD5F0
PALLET_TOWN_SCRIPT_ADDR = 0xD5F1
EVENT_FLAGS_BASE_ADDR = EVENT_FLAGS_ADDR

# Item & badge bit constants
ITEM_POTION_ID = ITEM_POTION
ITEM_OAKS_PARCEL_ID = ITEM_OAKS_PARCEL
BOULDER_BADGE_BIT = 0x01

# Event flag bit indices relative to wEventFlags (0xD747), empirically verified on Pokémon Red (US):
# Byte 0xD74B (+4): bit 2 = GOT_STARTER, bit 3 = BATTLED_RIVAL_IN_OAKS_LAB, bit 5 = GOT_POKEDEX
EVENT_BIT_GOT_STARTER = 4 * 8 + 2
EVENT_BIT_BATTLED_RIVAL_LAB = 4 * 8 + 3
EVENT_BIT_GOT_POKEDEX = 4 * 8 + 5
# Byte 0xD74E (+7): bit 1 = GOT_OAKS_PARCEL (set by Viridian Mart clerk when handing over Parcel)
EVENT_BIT_GOT_OAKS_PARCEL = 7 * 8 + 1

# Starter Pokéball coordinates on Oak's Lab table (0x28): (stand_xy, ball_xy, display_name)
STARTER_BALL_COORDS: dict[str, tuple[tuple[int, int], tuple[int, int], str]] = {
    "charmander": ((6, 4), (6, 3), "CHARMANDER"),
    "squirtle": ((7, 4), (7, 3), "SQUIRTLE"),
    "bulbasaur": ((8, 4), (8, 3), "BULBASAUR"),
}

# Milestone checkpoint filenames saved automatically by the full runner
MILESTONE_CHECKPOINTS: dict[str, str] = {
    "pallet_town": "01_pallet_town.state",
    "got_starter": "02_got_starter.state",
    "viridian_city": "03_viridian_city.state",
    "got_parcel": "04_got_parcel.state",
    "got_pokedex": "05_got_pokedex.state",
    "viridian_forest": "06_viridian_forest.state",
    "pewter_city": "07_pewter_city.state",
    "boulder_badge": "08_boulder_badge.state",
}


class QuestPhase(IntEnum):
    """Macro progression phase from Pallet Town to defeating Brock."""

    GET_STARTER = 0
    GET_OAKS_PARCEL = 1
    DELIVER_OAKS_PARCEL = 2
    GO_TO_BROCK = 3
    VICTORY = 4


@dataclass(frozen=True)
class QuestWaypoint:
    """Single full-map destination goal for `LoopedBFSTransformer` on one map."""

    map_id: int
    target_xy: tuple[int, int]
    label: str
    interact_xy: tuple[int, int] | None = None
    exit_delta: tuple[int, int] | None = None

    @property
    def is_exit_warp(self) -> bool:
        return self.exit_delta is not None


@dataclass(frozen=True)
class QuestFlags:
    """Pure state snapshot describing the player's macro quest progression."""

    has_starter: bool = False
    has_oaks_parcel: bool = False
    delivered_parcel: bool = False
    has_boulder_badge: bool = False
    party_hp_ratio: float = 1.0
    oak_lab_script: int = 0
    battled_rival_in_lab: bool = False

    @property
    def phase(self) -> QuestPhase:
        if self.has_boulder_badge:
            return QuestPhase.VICTORY
        if not self.has_starter:
            return QuestPhase.GET_STARTER
        if self.delivered_parcel:
            return QuestPhase.GO_TO_BROCK
        if self.has_oaks_parcel:
            return QuestPhase.DELIVER_OAKS_PARCEL
        return QuestPhase.GET_OAKS_PARCEL

    @classmethod
    def from_game_state(
        cls,
        state: GameState,
        *,
        has_oaks_parcel: bool = False,
        delivered_parcel: bool = False,
        oak_lab_script: int = 0,
        battled_rival_in_lab: bool = False,
    ) -> QuestFlags:
        """Build `QuestFlags` from a `GameState` plus optional progression booleans."""
        has_starter = state.party_count > 0 or len(state.party) > 0
        has_boulder_badge = bool(state.badges_mask & BOULDER_BADGE_BIT)
        total_max_hp = sum(max(0, mon.max_hp) for mon in state.party)
        total_hp = sum(max(0, mon.hp) for mon in state.party)
        hp_ratio = (total_hp / total_max_hp) if total_max_hp > 0 else 1.0
        return cls(
            has_starter=has_starter,
            has_oaks_parcel=has_oaks_parcel,
            delivered_parcel=delivered_parcel,
            has_boulder_badge=has_boulder_badge,
            party_hp_ratio=hp_ratio,
            oak_lab_script=oak_lab_script,
            battled_rival_in_lab=battled_rival_in_lab,
        )

    @classmethod
    def from_memory(
        cls,
        mem: Any,
        state: GameState,
        *,
        ever_held_parcel: bool = False,
    ) -> QuestFlags:
        """Read exact Pokémon Red (US) WRAM progression flags from emulator memory."""
        has_parcel = _memory_has_item(mem, ITEM_OAKS_PARCEL_ID)
        got_pokedex = _read_event_bit(mem, EVENT_BIT_GOT_POKEDEX)
        got_parcel_flag = _read_event_bit(mem, EVENT_BIT_GOT_OAKS_PARCEL)
        battled_rival = _read_event_bit(mem, EVENT_BIT_BATTLED_RIVAL_LAB)
        oak_script = int(mem[OAKS_LAB_SCRIPT_ADDR]) & 0xFF

        delivered = (not has_parcel) and (got_pokedex or got_parcel_flag or ever_held_parcel)
        badges_mask = int(mem[BADGES_ADDR]) & 0xFF
        has_boulder = bool((state.badges_mask | badges_mask) & BOULDER_BADGE_BIT)

        total_max_hp = sum(max(0, mon.max_hp) for mon in state.party)
        total_hp = sum(max(0, mon.hp) for mon in state.party)
        hp_ratio = (total_hp / total_max_hp) if total_max_hp > 0 else 1.0

        return cls(
            has_starter=(state.party_count > 0 or len(state.party) > 0),
            has_oaks_parcel=has_parcel,
            delivered_parcel=delivered,
            has_boulder_badge=has_boulder,
            party_hp_ratio=hp_ratio,
            oak_lab_script=oak_script,
            battled_rival_in_lab=battled_rival,
        )


def _read_event_bit(mem: Any, bit_index: int) -> bool:
    """Read a single bit from `wEventFlags` (`0xD747`)."""
    return read_event_flag(mem, bit_index)


def _memory_has_item(mem: Any, item_id: int) -> bool:
    """Return True if `item_id` is currently in the player's bag (`0xD31D`/`0xD31E`)."""
    return any(bag_item == item_id and qty > 0 for bag_item, qty in read_bag_items(mem))


def build_padded_full_map_inputs(
    full_walkable: np.ndarray,
    player_xy: tuple[int, int],
    goal_xy: tuple[int, int],
    exit_delta: tuple[int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int], bool]:
    """Prepare `(grid, bfs_player_xy, bfs_goal_xy, is_padded)` for `LoopedBFSTransformer`.

    When `exit_delta` is None (interior door/NPC/tile target), returns the
    unpadded `(H, W)` full map directly.

    When `exit_delta` is provided (e.g. `(0, -1)` to walk north off `y=0` onto
    an adjacent route, or `(0, 1)` to step south off an indoor exit mat), wraps
    the map in a 1-tile impassable border with a single walkable exit portal at
    `target_xy + exit_delta` so EVEN the final boundary warp step is computed
    100% strictly by `LoopedBFSTransformer.forward(...)`.
    """
    grid = np.asarray(full_walkable, dtype=bool)
    h, w = grid.shape
    px = max(0, min(w - 1, int(player_xy[0])))
    py = max(0, min(h - 1, int(player_xy[1])))
    gx = max(0, min(w - 1, int(goal_xy[0])))
    gy = max(0, min(h - 1, int(goal_xy[1])))

    if exit_delta is None:
        return grid, (px, py), (gx, gy), False

    ex = gx + int(exit_delta[0])
    ey = gy + int(exit_delta[1])
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1 : h + 1, 1 : w + 1] = grid
    # Ensure the exit tile just outside the map border (and the mat tile itself) are passable
    padded[gy + 1, gx + 1] = True
    pad_ex = max(0, min(w + 1, ex + 1))
    pad_ey = max(0, min(h + 1, ey + 1))
    padded[pad_ey, pad_ex] = True
    padded[py + 1, px + 1] = True
    return padded, (px + 1, py + 1), (pad_ex, pad_ey), True


@dataclass(frozen=True)
class RouteStepDirective:
    """Output of `QuestRouter.get_directive(...)` for one decision tick."""

    phase: QuestPhase
    waypoint: QuestWaypoint
    world_goal_xy: tuple[int, int]
    quest_label: str
    should_interact: bool = False
    interact_xy: tuple[int, int] | None = None
    exit_delta: tuple[int, int] | None = None
    is_victory: bool = False


class QuestRouter:
    """Zero-breadcrumb, state-aware quest objective router (Pallet Town -> Brock).

    Supplies EXACTLY ONE destination goal per `(phase, map_id)` so
    `LoopedBFSTransformer` solves every full map end-to-end with zero
    intermediate waypoints and zero fallback pathfinding.
    """

    def __init__(
        self,
        starter_choice: str = "squirtle",
        viridian_heal_threshold: float = 0.55,
        pewter_heal_threshold: float = 0.85,
        checkpoint_dir: str | Path = "states",
    ) -> None:
        choice = starter_choice.lower().strip()
        if choice not in STARTER_BALL_COORDS:
            raise ValueError(
                f"Unsupported starter_choice={starter_choice!r}; "
                f"choose from {tuple(STARTER_BALL_COORDS.keys())}"
            )
        self.starter_choice = choice
        self.viridian_heal_threshold = float(viridian_heal_threshold)
        self.pewter_heal_threshold = float(pewter_heal_threshold)
        self.checkpoint_dir = Path(checkpoint_dir)

        self._ever_held_parcel: bool = False
        self._saved_checkpoints: set[str] = set()

    @property
    def ever_held_parcel(self) -> bool:
        return self._ever_held_parcel

    @property
    def saved_checkpoints(self) -> frozenset[str]:
        return frozenset(self._saved_checkpoints)

    def reset(self) -> None:
        """Reset parcel and checkpoint tracking."""
        self._ever_held_parcel = False
        self._saved_checkpoints.clear()

    def build_flags(self, state: GameState, mem: Any | None = None) -> QuestFlags:
        """Construct `QuestFlags` from WRAM (if available) or `GameState`."""
        if mem is not None:
            flags = QuestFlags.from_memory(mem, state, ever_held_parcel=self._ever_held_parcel)
        else:
            flags = QuestFlags.from_game_state(state)
        if flags.has_oaks_parcel:
            self._ever_held_parcel = True
        return flags

    @staticmethod
    def _is_map_settled(state: GameState) -> bool:
        """Return True if full_map_walkable (when present) matches the map's settled dimensions."""
        full = state.full_map_walkable
        if full is None:
            return True
        expected = EXPECTED_MAP_SHAPES.get(state.map_id)
        if expected is not None and tuple(full.shape) != expected:
            return False
        h, w = full.shape
        return 0 <= state.player_x < w and 0 <= state.player_y < h

    def pending_checkpoint(self, state: GameState, flags: QuestFlags) -> Path | None:
        """Return a milestone checkpoint `Path` to save if a new milestone was cleanly reached."""
        map_settled = self._is_map_settled(state)
        starter_settled = (
            state.party_count > 0
            and len(state.party) > 0
            and state.party[0].level > 0
            and state.party[0].max_hp > 0
        )
        candidates: list[tuple[str, bool]] = [
            ("pallet_town", state.map_id == MAP_PALLET_TOWN and not flags.has_starter and map_settled),
            ("got_starter", flags.has_starter and starter_settled),
            ("viridian_city", state.map_id == MAP_VIRIDIAN_CITY and flags.has_starter and map_settled),
            ("got_parcel", flags.has_oaks_parcel and map_settled),
            ("got_pokedex", flags.delivered_parcel and map_settled),
            ("viridian_forest", state.map_id == MAP_VIRIDIAN_FOREST and map_settled),
            ("pewter_city", state.map_id == MAP_PEWTER_CITY and map_settled),
            ("boulder_badge", flags.has_boulder_badge),
        ]
        for key, achieved in candidates:
            if achieved and key not in self._saved_checkpoints:
                self._saved_checkpoints.add(key)
                return self.checkpoint_dir / MILESTONE_CHECKPOINTS[key]
        return None

    def get_map_goal(
        self,
        map_id: int,
        player_xy: tuple[int, int],
        flags: QuestFlags,
    ) -> QuestWaypoint:
        """Return the SINGLE destination goal for `(map_id, flags)` — ZERO breadcrumbs."""
        phase = flags.phase

        if phase == QuestPhase.VICTORY:
            return QuestWaypoint(
                map_id=map_id,
                target_xy=player_xy,
                label="BOULDER BADGE OBTAINED — BROCK DEFEATED!",
            )

        # ---- Player's House 2F & 1F ----
        if map_id == MAP_REDS_HOUSE_2F:
            return QuestWaypoint(MAP_REDS_HOUSE_2F, (7, 1), "RED'S HOUSE 2F — TAKE STAIRS DOWN")

        if map_id == MAP_REDS_HOUSE_1F:
            return QuestWaypoint(
                MAP_REDS_HOUSE_1F, (3, 7), "RED'S HOUSE 1F — EXIT TO PALLET TOWN", exit_delta=(0, 1)
            )

        # ---- Pallet Town ----
        if map_id == MAP_PALLET_TOWN:
            if phase == QuestPhase.GET_STARTER:
                return QuestWaypoint(MAP_PALLET_TOWN, (10, 1), "PALLET TOWN — MEET PROF. OAK")
            if phase == QuestPhase.DELIVER_OAKS_PARCEL:
                return QuestWaypoint(MAP_PALLET_TOWN, (12, 11), "PALLET TOWN — ENTER OAK'S LAB")
            return QuestWaypoint(
                MAP_PALLET_TOWN, (10, 0), "PALLET TOWN — ENTER ROUTE 1", exit_delta=(0, -1)
            )

        # ---- Oak's Lab ----
        if map_id == MAP_OAKS_LAB:
            if phase == QuestPhase.GET_STARTER:
                stand_xy, ball_xy, mon_name = STARTER_BALL_COORDS[self.starter_choice]
                return QuestWaypoint(
                    MAP_OAKS_LAB,
                    stand_xy,
                    f"OAK'S LAB — PICK {mon_name}",
                    interact_xy=ball_xy,
                )
            if phase == QuestPhase.DELIVER_OAKS_PARCEL:
                return QuestWaypoint(
                    MAP_OAKS_LAB,
                    (5, 3),
                    "OAK'S LAB — DELIVER PARCEL TO PROF. OAK",
                    interact_xy=(5, 2),
                )
            lbl = (
                "OAK'S LAB — RIVAL BATTLE & EXIT"
                if not flags.battled_rival_in_lab
                else "OAK'S LAB — EXIT TO PALLET TOWN"
            )
            return QuestWaypoint(MAP_OAKS_LAB, (5, 11), lbl, exit_delta=(0, 1))

        # ---- Route 1 (36x20) — 1 single border goal, ZERO breadcrumbs ----
        if map_id == MAP_ROUTE_1:
            if phase == QuestPhase.DELIVER_OAKS_PARCEL:
                return QuestWaypoint(
                    MAP_ROUTE_1, (10, 35), "ROUTE 1 — RETURN PARCEL TO PALLET TOWN", exit_delta=(0, 1)
                )
            return QuestWaypoint(
                MAP_ROUTE_1, (10, 0), "ROUTE 1 — NORTH TO VIRIDIAN CITY", exit_delta=(0, -1)
            )

        # ---- Viridian City (36x40) — 1 single door/border goal, ZERO breadcrumbs ----
        if map_id == MAP_VIRIDIAN_CITY:
            if phase == QuestPhase.GET_OAKS_PARCEL:
                return QuestWaypoint(MAP_VIRIDIAN_CITY, (29, 19), "VIRIDIAN CITY — ENTER VIRIDIAN MART")
            if phase == QuestPhase.DELIVER_OAKS_PARCEL:
                return QuestWaypoint(
                    MAP_VIRIDIAN_CITY, (20, 35), "VIRIDIAN CITY — RETURN SOUTH TO ROUTE 1", exit_delta=(0, 1)
                )
            if flags.party_hp_ratio < self.viridian_heal_threshold:
                return QuestWaypoint(MAP_VIRIDIAN_CITY, (23, 25), "VIRIDIAN CITY — HEAL AT POKÉCENTER")
            return QuestWaypoint(
                MAP_VIRIDIAN_CITY, (18, 0), "VIRIDIAN CITY — NORTH TO ROUTE 2", exit_delta=(0, -1)
            )

        # ---- Viridian Mart ----
        if map_id == MAP_VIRIDIAN_MART:
            if phase == QuestPhase.GET_OAKS_PARCEL:
                return QuestWaypoint(
                    MAP_VIRIDIAN_MART,
                    (2, 5),
                    "VIRIDIAN MART — COLLECT OAK'S PARCEL",
                    interact_xy=(1, 5),
                )
            return QuestWaypoint(
                MAP_VIRIDIAN_MART, (3, 7), "VIRIDIAN MART — EXIT WITH OAK'S PARCEL", exit_delta=(0, 1)
            )

        # ---- Viridian & Pewter Pokécenters ----
        if map_id in (MAP_VIRIDIAN_POKECENTER, MAP_PEWTER_POKECENTER):
            city = "VIRIDIAN" if map_id == MAP_VIRIDIAN_POKECENTER else "PEWTER"
            if flags.party_hp_ratio < 0.99:
                return QuestWaypoint(
                    map_id,
                    (3, 3),
                    f"{city} POKÉCENTER — HEAL PARTY",
                    interact_xy=(3, 2),
                )
            return QuestWaypoint(map_id, (3, 7), f"{city} POKÉCENTER — EXIT", exit_delta=(0, 1))

        # ---- Route 2 (72x20; South half y >= 36 vs North half y < 36) — 1 goal each ----
        if map_id == MAP_ROUTE_2:
            if player_xy[1] >= 36:
                return QuestWaypoint(MAP_ROUTE_2, (3, 43), "ROUTE 2 — ENTER VIRIDIAN FOREST GATE")
            return QuestWaypoint(
                MAP_ROUTE_2, (8, 0), "ROUTE 2 — NORTH TO PEWTER CITY", exit_delta=(0, -1)
            )

        # ---- Viridian Forest South & North Gates ----
        if map_id == MAP_VIRIDIAN_FOREST_SOUTH_GATE:
            return QuestWaypoint(
                map_id, (5, 0), "VIRIDIAN FOREST GATE — ENTER FOREST", exit_delta=(0, -1)
            )

        if map_id == MAP_VIRIDIAN_FOREST_NORTH_GATE:
            return QuestWaypoint(
                map_id, (5, 0), "VIRIDIAN FOREST GATE — EXIT TO ROUTE 2", exit_delta=(0, -1)
            )

        # ---- Viridian Forest (48x34, 1,632 tokens) — 1 SINGLE EXIT GOAL, ZERO BREADCRUMBS ----
        if map_id == MAP_VIRIDIAN_FOREST:
            return QuestWaypoint(
                MAP_VIRIDIAN_FOREST,
                (1, 0),
                "VIRIDIAN FOREST — SOLVE FULL 48×34 MAZE",
                exit_delta=(0, -1),
            )

        # ---- Pewter City (36x40) — 1 single door goal, ZERO breadcrumbs ----
        if map_id == MAP_PEWTER_CITY:
            if flags.party_hp_ratio < self.pewter_heal_threshold:
                return QuestWaypoint(MAP_PEWTER_CITY, (13, 25), "PEWTER CITY — HEAL AT POKÉCENTER")
            return QuestWaypoint(MAP_PEWTER_CITY, (16, 17), "PEWTER CITY — ENTER PEWTER GYM")

        # ---- Pewter Gym (14x10) — 1 SINGLE GOAL STRAIGHT TO BROCK, ZERO BYPASS BREADCRUMBS ----
        if map_id == MAP_PEWTER_GYM:
            return QuestWaypoint(
                MAP_PEWTER_GYM,
                (4, 2),
                "PEWTER GYM — CHALLENGE BROCK",
                interact_xy=(4, 1),
            )

        return QuestWaypoint(
            map_id=map_id,
            target_xy=player_xy,
            label=f"EXPLORE MAP 0x{map_id:02X}",
        )

    def get_directive(
        self,
        state: GameState,
        flags: QuestFlags | None = None,
        mem: Any | None = None,
    ) -> RouteStepDirective:
        """Return the active single-goal `RouteStepDirective` for the current state."""
        resolved_flags = flags if flags is not None else self.build_flags(state, mem=mem)
        if resolved_flags.has_oaks_parcel:
            self._ever_held_parcel = True

        player_xy = (state.player_x, state.player_y)
        wp = self.get_map_goal(state.map_id, player_xy, resolved_flags)
        is_victory = resolved_flags.phase == QuestPhase.VICTORY
        at_target = player_xy == wp.target_xy
        should_interact = bool(wp.interact_xy is not None and at_target and not is_victory)

        world_goal = wp.interact_xy if should_interact and wp.interact_xy is not None else wp.target_xy
        exit_delta = None if should_interact else wp.exit_delta

        return RouteStepDirective(
            phase=resolved_flags.phase,
            waypoint=wp,
            world_goal_xy=world_goal,
            quest_label=wp.label,
            should_interact=should_interact,
            interact_xy=wp.interact_xy if should_interact else None,
            exit_delta=exit_delta,
            is_victory=is_victory,
        )
