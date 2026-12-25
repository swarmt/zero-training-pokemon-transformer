"""Unit, synthetic multi-room episodic map, and real-ROM integration tests for Zero-Coordinate Episodic Map Memory."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from env.ram_map import BattleMode, BattleState, GameState, WarpEntry
from models import ACTION_DELTAS, GameButton, UnifiedZeroTrainPokemonNet
from models.episodic_map import EpisodicMapExplorer, compute_frontier_mask
from scripts.run_explorer import run_explorer

# ---------------------------------------------------------------------------
# Synthetic Multi-Room Fog-of-War Environment (No ROM required)
# ---------------------------------------------------------------------------


class _SyntheticMultiRoomWorld:
    """3-room Fog-of-War dungeon with warps A <-> B <-> C and a hidden goal NPC in Room C."""

    def __init__(self) -> None:
        self.rooms: dict[int, dict[str, Any]] = {}

        # Room 1 (12x12): start at (1, 1), internal dividing wall with gap, door to Room 2 at (10, 10)
        g1 = np.ones((12, 12), dtype=bool)
        g1[0, :] = g1[-1, :] = g1[:, 0] = g1[:, -1] = False
        g1[1:9, 6] = False  # vertical wall with gap at y=9..10
        self.rooms[1] = {
            "name": "Room Alpha",
            "grid": g1,
            "warps": [WarpEntry(x=10, y=10, dest_warp=0, dest_map=2)],
            "warp_dest_xy": {(10, 10): (2, (1, 5))},
            "npcs": [],
        }

        # Room 2 (12x14): arrival at (1, 5), obstacle pillar, return door at (1, 5), exit to Room 3 at (12, 2)
        g2 = np.ones((12, 14), dtype=bool)
        g2[0, :] = g2[-1, :] = g2[:, 0] = g2[:, -1] = False
        g2[3:9, 7] = False
        self.rooms[2] = {
            "name": "Room Beta",
            "grid": g2,
            "warps": [
                WarpEntry(x=1, y=5, dest_warp=0, dest_map=1),
                WarpEntry(x=12, y=2, dest_warp=0, dest_map=3),
            ],
            "warp_dest_xy": {
                (1, 5): (1, (9, 10)),
                (12, 2): (3, (1, 1)),
            },
            "npcs": [],
        }

        # Room 3 (10x10): arrival at (1, 1), hidden target NPC at (8, 8)
        g3 = np.ones((10, 10), dtype=bool)
        g3[0, :] = g3[-1, :] = g3[:, 0] = g3[:, -1] = False
        g3[8, 8] = False  # NPC occupies tile (8, 8)
        self.rooms[3] = {
            "name": "Room Gamma",
            "grid": g3,
            "warps": [WarpEntry(x=1, y=1, dest_warp=0, dest_map=2)],
            "warp_dest_xy": {(1, 1): (2, (11, 2))},
            "npcs": [(8, 8, 1)],
        }

        self.cur_map = 1
        self.pos = (1, 1)
        self.npc_interacted = False

    def get_map_dims(self) -> tuple[int, int]:
        g = self.rooms[self.cur_map]["grid"]
        return int(g.shape[0]), int(g.shape[1])

    def get_map_warps(self) -> list[WarpEntry]:
        return list(self.rooms[self.cur_map]["warps"])

    def get_map_connections(self) -> dict[str, int]:
        return {}

    def get_visible_npcs(self) -> list[tuple[int, int, int]]:
        return list(self.rooms[self.cur_map]["npcs"])

    def get_state(self) -> GameState:
        room = self.rooms[self.cur_map]
        g = room["grid"]
        h, w = g.shape
        px, py = self.pos
        # Extract strictly Red's 9x10 visible viewport centered at (4, 4)
        local = np.zeros((9, 10), dtype=bool)
        for r in range(9):
            for c in range(10):
                gx, gy = px + (c - 4), py + (r - 4)
                if 0 <= gx < w and 0 <= gy < h:
                    local[r, c] = bool(g[gy, gx])
        local[4, 4] = True
        return GameState(
            map_id=self.cur_map,
            map_name=room["name"],
            player_x=px,
            player_y=py,
            battle_mode=BattleMode.OVERWORLD,
            badges_mask=1 if self.npc_interacted else 0,
            badge_count=1 if self.npc_interacted else 0,
            party_count=1,
            party=[],
            local_walkable=local,
            local_player_xy=(4, 4),
        )

    def step_action(self, action: int) -> GameState:
        room = self.rooms[self.cur_map]
        g = room["grid"]
        dx, dy = ACTION_DELTAS[int(action)]
        nx, ny = self.pos[0] + dx, self.pos[1] + dy
        if 0 <= nx < g.shape[1] and 0 <= ny < g.shape[0] and bool(g[ny, nx]):
            self.pos = (nx, ny)
            if self.pos in room["warp_dest_xy"]:
                dest_m, dest_xy = room["warp_dest_xy"][self.pos]
                self.cur_map = dest_m
                self.pos = dest_xy
        return self.get_state()


# ---------------------------------------------------------------------------
# Unit & Synthetic Episodic Map Tests
# ---------------------------------------------------------------------------


def test_strict_9x10_fog_of_war_visibility_and_warp_discovery() -> None:
    """Explorer must ONLY reveal tiles inside Red's 9x10 viewport and hide off-screen warps/NPCs."""
    explorer = EpisodicMapExplorer(device="cpu")
    local = np.ones((9, 10), dtype=bool)
    st = GameState(
        map_id=0x33,
        map_name="Viridian Forest",
        player_x=17,
        player_y=47,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    # Warp at (1, 0) and NPC at (2, 18) are far outside Red's 9x10 viewport around (17, 47)
    warps = [
        WarpEntry(x=1, y=0, dest_warp=0, dest_map=0x2F),
        WarpEntry(x=16, y=47, dest_warp=1, dest_map=0x32),
    ]
    npcs = [(2, 18, 4), (16, 43, 1)]

    m = explorer.observe(st, warps, {}, npcs, (48, 34), step=0)

    # Viewport at (17, 47) spans y=[43..47] (5 rows) x x=[13..22] (10 cols) = 50 tiles
    assert m.seen_tiles_count == 50
    assert bool(m.seen[0, 1]) is False
    assert bool(m.seen[47, 17]) is True
    assert bool(m.seen[43, 16]) is True

    # Off-screen warp (1, 0) and NPC (2, 18) must NOT be discovered yet
    assert (1, 0) not in m.warps
    assert (16, 47) in m.warps
    assert 0x2F not in explorer.known_map_ids
    assert 0x32 in explorer.known_map_ids
    assert 4 not in m.seen_npcs
    assert 1 in m.seen_npcs

    # Frontier mask lies strictly on the revealed boundary bordering unseen Fog of War
    frontier = compute_frontier_mask(m)
    assert bool(frontier.any())
    assert bool((frontier & ~m.seen).any()) is False


def test_synthetic_multi_room_zero_coordinate_episodic_reaches_hidden_npc() -> None:
    """Zero-coordinate explorer explores 3 fogged rooms via LoopedBFS + WorldGraphBFS and talks to hidden NPC."""
    world = _SyntheticMultiRoomWorld()
    explorer = EpisodicMapExplorer(device="cpu")
    assert explorer.parameter_count == 422

    for step in range(120):
        st = world.get_state()
        explorer.observe(
            st,
            world.get_map_warps(),
            world.get_map_connections(),
            world.get_visible_npcs(),
            world.get_map_dims(),
            step=step,
        )
        plan = explorer.plan_action(st)
        u = plan.unified_output
        if u.button == GameButton.A and plan.target_npc_slot is not None:
            world.npc_interacted = True
            explorer.mark_npc_interacted(st.map_id, plan.target_npc_slot)
            break
        assert u.button in (GameButton.UP, GameButton.DOWN, GameButton.LEFT, GameButton.RIGHT)
        world.step_action(int(u.button))

    assert world.npc_interacted is True
    assert explorer.visited_map_ids == {1, 2, 3}
    assert (1, 2) in explorer.discovered_edges and (2, 3) in explorer.discovered_edges


def test_blocked_border_warp_and_scripted_pushback_epoch_reset() -> None:
    """Verify impassable ocean warps and scripted pushbacks block cleanly and clear on quest_epoch change."""
    explorer = EpisodicMapExplorer(device="cpu", bump_block_threshold=2)
    local = np.ones((9, 10), dtype=bool)
    st = GameState(
        map_id=0x00,
        map_name="Pallet Town",
        player_x=2,
        player_y=17,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=0,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    m = explorer.observe(st, [], {"S": 0x20}, [], (18, 20), step=0)
    assert (2, 17) in m.warps and 0x20 in explorer.known_map_ids

    # Two failed attempts stepping south off (2, 17) into ocean block the border exit
    explorer.record_bump(0x00, (2, 18), from_xy=(2, 17))
    explorer.record_bump(0x00, (2, 18), from_xy=(2, 17))
    assert (2, 17) in m.blocked_warps
    assert (2, 17) not in m.warps

    # Scripted pushback immediately blocks tile (10, 10) for current quest_epoch
    explorer.record_pushback(0x00, (10, 10))
    assert bool(m.blocked[10, 10]) is True

    # Advancing quest_epoch (e.g. acquiring a starter) clears pushbacks & blocked warps automatically
    st_after = GameState(
        map_id=0x00,
        map_name="Pallet Town",
        player_x=5,
        player_y=6,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    explorer.observe(st_after, [], {"S": 0x20}, [], (18, 20), step=1)
    assert explorer.quest_epoch == 1
    assert bool(m.blocked[10, 10]) is False
    assert len(m.blocked_warps) == 0


def test_post_battle_unblocks_chokepoint_and_blackout_requeues_rematch_convnext() -> None:
    """Verify Fix A (post-battle phantom bump clear), Fix C (blackout rematch), and 422-param ConvNeXt Explorer."""
    net = UnifiedZeroTrainPokemonNet(overworld_arch="convnext")
    explorer = EpisodicMapExplorer(net=net, device="cpu", bump_block_threshold=2)
    assert explorer.parameter_count == 422
    local = np.ones((9, 10), dtype=bool)

    # Enter Gym (0x36) and mark chokepoint tile (1, 2) bumped during pre-battle trainer '!' freeze
    st_gym = GameState(
        map_id=0x36,
        map_name="Pewter Gym",
        player_x=4,
        player_y=4,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    m_gym = explorer.observe(
        st_gym, [WarpEntry(x=4, y=9, dest_warp=0, dest_map=0x02)], {}, [(4, 1, 1)], (10, 10), step=0
    )
    explorer.record_bump(0x36, (4, 3), from_xy=(4, 4))
    explorer.record_bump(0x36, (4, 3), from_xy=(4, 4))
    assert bool(m_gym.blocked[3, 4]) is True

    # Transition into battle and finish battle on the same map -> phantom bump cleared (Fix A)
    st_battle = GameState(
        map_id=0x36,
        map_name="Pewter Gym",
        player_x=4,
        player_y=4,
        battle_mode=BattleMode.TRAINER,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    explorer.observe(st_battle, [], {}, [], (10, 10), step=1)
    explorer.observe(
        st_gym, [WarpEntry(x=4, y=9, dest_warp=0, dest_map=0x02)], {}, [(4, 1, 1)], (10, 10), step=2
    )
    assert bool(m_gym.blocked[3, 4]) is False

    # Mark gym NPC interacted & frontier exhausted, then black out from battle back to Pewter City (0x02)
    explorer.mark_npc_interacted(0x36, 1)
    m_gym.frontier_exhausted_epoch = explorer.quest_epoch
    explorer.observe(st_battle, [], {}, [], (10, 10), step=3)
    st_pewter = GameState(
        map_id=0x02,
        map_name="Pewter City",
        player_x=13,
        player_y=26,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    explorer.observe(
        st_pewter,
        [WarpEntry(x=16, y=17, dest_warp=0, dest_map=0x36)],
        {"S": 0x0D},
        [],
        (36, 40),
        step=4,
    )
    # Fix C: Gym re-opened for post-heal rematch and NO phantom blackout edge added
    assert explorer._blackout_count == 1
    assert m_gym.frontier_exhausted_epoch == -1
    assert len(m_gym.interacted_npcs) == 0
    assert (
        0x36,
        0x02,
    ) not in explorer.discovered_edges  # off-screen warp stays hidden and blackout adds no edge
    assert (0x02, 0x36) not in explorer.discovered_edges


def test_viridian_route22_unreachable_edge_recovery_and_strict_viewport_npcs() -> None:
    """Verify strict current-9x10 NPC viewport filtering and Viridian<->Route22 livelock recovery."""
    explorer = EpisodicMapExplorer(device="cpu", bump_block_threshold=2)
    local = np.ones((9, 10), dtype=bool)

    # 1. Strict current-9x10 NPC filtering (never track off-screen NPC movement or despawns)
    st_a = GameState(
        map_id=0x01,
        map_name="Viridian City",
        player_x=10,
        player_y=10,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    m_vir = explorer.observe(st_a, [], {"S": 0x0C, "W": 0x21}, [(11, 10, 1)], (36, 40), step=0)
    assert m_vir.seen_npcs == {1: (11, 10)}

    # Move far away (x=25, y=25) so (11, 10) is still in accumulated `seen` but OUTSIDE current 9x10 viewport:
    # Even if sprite #1 moved or despawned in RAM, episodic memory must NOT peek off-screen!
    st_far = GameState(
        map_id=0x01,
        map_name="Viridian City",
        player_x=25,
        player_y=25,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    explorer.observe(st_far, [], {"S": 0x0C, "W": 0x21}, [(12, 10, 1)], (36, 40), step=1)
    assert m_vir.seen_npcs == {1: (11, 10)}

    # 2. Livelock recovery: severed (Viridian -> Route 1) edge + ping-pong Viridian <-> Route 22
    # Add a scripted pushback (e.g. Old Man at (19, 9)) and a transient bump at (20, 20)
    explorer.record_pushback(0x01, (19, 9))
    explorer.record_bump(0x01, (20, 20), from_xy=(20, 21))
    explorer.record_bump(0x01, (20, 20), from_xy=(20, 21))
    assert bool(m_vir.blocked[9, 19]) is True and bool(m_vir.blocked[20, 20]) is True

    # Simulate Route 1 (0x0C) warp discovered and transiently severed into _unreachable_edges_epoch
    m_vir.warps[(20, 35)] = 0x0C
    explorer.discovered_edges.add((0x01, 0x0C))
    explorer.discovered_edges.add((0x01, 0x21))
    explorer.discovered_edges.add((0x21, 0x01))
    explorer._unreachable_edges_epoch[(0x01, 0x0C)] = explorer.quest_epoch

    # Bounce Viridian (0x01) <-> Route 22 (0x21) without revealing new tiles -> triggers recovery!
    st_r22 = GameState(
        map_id=0x21,
        map_name="Route 22",
        player_x=39,
        player_y=9,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    for i, st_cur in enumerate((st_r22, st_far, st_r22, st_far, st_r22, st_far), start=2):
        dims = (18, 40) if st_cur.map_id == 0x21 else (36, 40)
        conns = {"E": 0x01} if st_cur.map_id == 0x21 else {"S": 0x0C, "W": 0x21}
        explorer.observe(st_cur, [], conns, [], dims, step=i)

    # Transiently severed Route 1 edge and transient bump (20, 20) recovered, while pushback (19, 9) stayed blocked!
    assert (0x01, 0x0C) not in explorer._unreachable_edges_epoch
    assert bool(m_vir.blocked[20, 20]) is False
    assert bool(m_vir.blocked[9, 19]) is True


def test_static_zero_training_and_no_python_pathfinder_in_episodic() -> None:
    """AST check enforcing zero optimizers, zero .backward(), and zero Python BFS/A*/Dijkstra."""
    banned_imports = {"heapq", "queue"}
    banned_attrs = {"backward", "optim"}
    for path in (Path("models/episodic_map.py"), Path("scripts/run_explorer.py")):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned_imports, (
                        f"Banned import in {path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                assert mod not in banned_imports, f"Banned import-from in {path}"
                if mod == "collections":
                    for alias in node.names:
                        assert alias.name != "deque", f"deque banned in {path}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in banned_attrs, f"Banned attr .{node.attr} in {path}"


def test_pushback_deadlock_recovery_clears_pushback_tiles_when_boxed_in() -> None:
    """When pushback_tiles seal every exit in a room (Oak's Lab Blue d=362/1570), plan_action clears and escapes."""
    explorer = EpisodicMapExplorer(device="cpu")
    local = np.ones((9, 10), dtype=bool)
    st = GameState(
        map_id=0x28,
        map_name="Oak's Lab",
        player_x=4,
        player_y=4,
        battle_mode=BattleMode.OVERWORLD,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=local,
        local_player_xy=(4, 4),
    )
    m = explorer.observe(
        st, [WarpEntry(x=4, y=9, dest_warp=0, dest_map=0x00)], {}, [], (10, 10), step=0
    )
    # Mark entire 10x10 room seen & visited, with a solid wall across y=6 except doorway (4,6) and (5,6)
    m.seen[:, :] = True
    m.walkable[:, :] = True
    m.walkable[6, :] = False
    m.walkable[6, 4] = True
    m.walkable[6, 5] = True
    m.visited[:, :] = True
    m.warps[(4, 9)] = 0x00
    m.warp_portals[(4, 9)] = (0, 1)
    explorer.known_map_ids.add(0x00)
    explorer.visited_map_ids.add(0x00)
    explorer.discovered_edges.add((0x28, 0x00))

    # Seal both doorway tiles via scripted pushbacks -> player is completely boxed in
    explorer.record_pushback(0x28, (4, 6))
    explorer.record_pushback(0x28, (5, 6))
    assert (4, 6) in m.pushback_tiles and (5, 6) in m.pushback_tiles

    plan = explorer.plan_action(st)
    assert plan.unified_output.overworld_output is not None
    assert plan.unified_output.overworld_output.is_reachable is True
    assert len(m.pushback_tiles) == 0
    assert plan.unified_output.button == GameButton.DOWN


def test_battle_no_pp_fallback_presses_fight_instead_of_stalling() -> None:
    """When all moves have 0 PP and 0 Potions, run_explorer falls back to FIGHT/Struggle instead of hanging."""

    class _NoPPBattleEnv:
        def __init__(self) -> None:
            self.executed_actions: list[int] = []
            self.last_battle_action_executed = True
            self.pyboy = type("_PB", (), {"memory": bytearray(0x10000)})()
            # Match is_battle_main_menu(mem): wIsInBattle=2, top_y=14, top_x=9, battle box top-left=0x79
            self.pyboy.memory[0xD057] = 2
            self.pyboy.memory[0xCC24] = 14
            self.pyboy.memory[0xCC25] = 9
            self.pyboy.memory[0xC3A0 + 12 * 20 + 8] = 0x79

        def get_state(self) -> GameState:
            return GameState(
                map_id=0x36,
                map_name="Pewter Gym",
                player_x=4,
                player_y=2,
                battle_mode=BattleMode.TRAINER,
                badges_mask=0,
                badge_count=0,
                party_count=1,
                party=[],
                local_walkable=np.ones((9, 10), dtype=bool),
                local_player_xy=(4, 4),
            )

        def get_battle_state(self) -> BattleState:
            return BattleState(
                battle_mode=BattleMode.TRAINER,
                player_species=0xB0,
                player_hp=20,
                player_max_hp=40,
                player_level=14,
                player_types=[0x14, 0x14],  # Fire
                player_moves=[10, 52, 0, 0],
                player_pps=[0, 0, 0, 0],  # 0 PP on every move!
                enemy_species=0x22,
                enemy_hp=30,
                enemy_max_hp=36,
                enemy_level=14,
                enemy_types=[0x05, 0x04],  # Rock / Ground
                has_potion=False,
                potion_count=0,
                player_move_types=[0x00, 0x14, 0, 0],
                player_move_powers=[40, 40, 0, 0],
                player_move_names=["SCRATCH", "EMBER", "---", "---"],
            )

        def is_dialogue_or_cutscene(self) -> bool:
            return False

        def execute_battle_action(self, action: int, **kwargs: Any) -> None:
            del kwargs
            self.executed_actions.append(int(action))
            self.last_battle_action_executed = int(action) != 4

    mock_env = _NoPPBattleEnv()
    res = run_explorer(
        max_steps=1,
        headless=True,
        render_frames=False,
        quiet=True,
        env_override=mock_env,
    )
    assert res["battle_turns"] == 1
    # First attempt was HEAL_OR_SWITCH (4, since 0.0 > -1000.0), failed -> fell back to move slot 0..3!
    assert mock_env.executed_actions[0] == 4
    assert len(mock_env.executed_actions) == 2
    assert mock_env.executed_actions[1] in (0, 1, 2, 3)


# ---------------------------------------------------------------------------
# Real-ROM Integration Tests (Zero Hardcoded Coordinates)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path("roms/pokemon_red.gb").is_file() or not Path("states/reds_house_2f.state").is_file(),
    reason="Real Pokémon Red ROM or reds_house_2f.state not present",
)
def test_real_rom_zero_coordinate_episodic_escapes_house_and_gets_starter() -> None:
    """With zero hardcoded coordinates, explorer escapes Red's House 2F -> 1F -> Pallet Town -> Oak's Lab & picks starter."""
    result = run_explorer(
        rom_path="roms/pokemon_red.gb",
        state_path="states/reds_house_2f.state",
        max_steps=650,
        headless=True,
        render_frames=False,
        quiet=True,
    )

    assert result["param_count"] == 422
    assert result["overworld_arch"] == "conv"
    assert result["maps_discovered_count"] >= 4
    assert 0x26 in result["maps_visited"]  # Player's House 2F
    assert 0x25 in result["maps_visited"]  # Player's House 1F
    assert 0x00 in result["maps_visited"]  # Pallet Town
    assert 0x28 in result["maps_visited"]  # Oak's Lab
    assert "got_starter" in result["milestones"]
    assert result["party_count"] >= 1


@pytest.mark.skipif(
    not Path("roms/pokemon_red.gb").is_file() or not Path("states/pallet_town.state").is_file(),
    reason="Real Pokémon Red ROM or pallet_town.state not present",
)
def test_real_rom_episodic_1080p_fog_of_war_screenshot(tmp_path: Path) -> None:
    """Verify end-to-end 1080p Fog-of-War + Kanto Warp Graph + 6-button HUD rendering on real ROM."""
    shot = tmp_path / "episodic_preview.png"
    result = run_explorer(
        rom_path="roms/pokemon_red.gb",
        state_path="states/pallet_town.state",
        max_steps=10,
        fps=30,
        screenshot_path=shot,
        headless=True,
        render_frames=True,
        quiet=True,
    )
    assert result["param_count"] == 422
    assert result["frames_rendered"] >= 8
    assert shot.is_file() and shot.stat().st_size > 10_000
