"""Unit tests for the Procedural Multi-Room Dungeon Benchmark."""

from __future__ import annotations

import numpy as np

from env.ram_map import BattleMode, EnvObservation
from scripts.eval_procedural_dungeons import (
    ACTION_DELTAS,
    BUTTON_A,
    BUTTON_B,
    FullMemoryBFSGraphAgent,
    LocalGreedyFrontierAgent,
    ProceduralDungeonEnv,
    RandomWalkAgent,
    _is_walkable_connected,
    _load_wave_brain_adapter,
    evaluate_agent,
    generate_dungeon,
    wilson_ci,
)


def test_generated_dungeons_are_connected_with_non_passthrough_doors() -> None:
    for seed in range(30):
        rooms, (start_room, sx, sy) = generate_dungeon(seed)
        assert 6 <= len(rooms) <= 12
        assert start_room == 0
        assert bool(rooms[0].walkable[sy, sx])
        assert (sx, sy) not in rooms[0].warps

        # Every room's walkable floor minus BOTH doors AND NPCs must stay 4-connected,
        # and every door & NPC must be 4-adjacent to that connected floor component.
        adj: dict[int, set[int]] = {r.room_id: set() for r in rooms}
        total_npcs = 0
        for r in rooms:
            non_pass = set(r.npcs.values()) | set(r.warps.keys())
            assert _is_walkable_connected(r.walkable, non_pass, must_touch=non_pass)
            total_npcs += len(r.npcs)
            for (wx, wy), (dest, dx, dy) in r.warps.items():
                assert bool(r.walkable[wy, wx])
                assert (dx, dy) in rooms[dest].warps
                assert rooms[dest].warps[(dx, dy)] == (r.room_id, wx, wy)
                adj[r.room_id].add(dest)
        assert total_npcs >= 1

        # All rooms must be reachable from room 0
        visited = {0}
        stack = [0]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        assert len(visited) == len(rooms)


def test_observation_is_strictly_local_and_destination_blind() -> None:
    env = ProceduralDungeonEnv(seed=42)
    obs = env.read_observation()
    assert isinstance(obs, EnvObservation)
    assert obs.local_walkable.shape == (9, 10)
    assert obs.local_player_xy == (4, 4)
    assert obs.battle_mode == BattleMode.OVERWORLD
    assert not obs.in_battle
    assert obs.is_indoor
    assert obs.connections == {}

    # Strict 9x10 bounds and zero warp destination peeking
    px, py = obs.player_x, obs.player_y
    for nx, ny, _slot in obs.visible_npcs:
        assert -4 <= nx - px <= 5 and -4 <= ny - py <= 4
    for wx, wy in obs.visible_warp_coords:
        assert -4 <= wx - px <= 5 and -4 <= wy - py <= 4
    for w in obs.warps:
        assert w.dest_map == -1

    # Bump-only hide_walkable mode returns all-True 9x10 grid
    obs_blind = env.read_observation(hide_walkable=True)
    assert bool(np.all(obs_blind.local_walkable))


def test_warp_traversal_and_npc_dialogue_mechanics() -> None:
    env = ProceduralDungeonEnv(seed=7)
    r0 = env.rooms[0]
    (wx, wy), (dest_r, dest_x, dest_y) = next(iter(r0.warps.items()))

    # Place player adjacent to door and step onto it
    for btn, (dx, dy) in enumerate(ACTION_DELTAS):
        ax, ay = wx - dx, wy - dy
        if (
            bool(r0.walkable[ay, ax])
            and (ax, ay) not in r0.warps
            and (ax, ay) not in set(r0.npcs.values())
        ):
            env.player_x, env.player_y = ax, ay
            env.press_raw_button(btn)
            break

    assert env.room_id == dest_r
    assert (env.player_x, env.player_y) == (dest_x, dest_y)

    # Find a room with an NPC and verify face + A opens dialogue and B closes it
    npc_room = next(r for r in env.rooms if r.npcs)
    slot, (nx, ny) = next(iter(npc_room.npcs.items()))
    env.room_id = npc_room.room_id
    for btn, (dx, dy) in enumerate(ACTION_DELTAS):
        ax, ay = nx - dx, ny - dy
        if bool(npc_room.walkable[ay, ax]) and (ax, ay) not in set(npc_room.npcs.values()):
            env.player_x, env.player_y = ax, ay
            env.facing = btn
            break
    env.press_raw_button(BUTTON_A)
    assert env.dialogue_active
    assert (npc_room.room_id, slot) in env.talked_npcs
    env.press_raw_button(BUTTON_B)
    assert not env.dialogue_active


def test_baselines_and_wilson_ci() -> None:
    lo, hi = wilson_ci(0, 50)
    assert lo == 0.0 and 0.0 < hi < 0.1
    lo2, hi2 = wilson_ci(50, 50)
    assert 0.9 < lo2 < 1.0 and hi2 == 1.0

    r_res = evaluate_agent("random", RandomWalkAgent, num_dungeons=5, max_steps=400, seed_base=100)
    g_res = evaluate_agent(
        "greedy", LocalGreedyFrontierAgent, num_dungeons=5, max_steps=400, seed_base=100
    )
    b_res = evaluate_agent(
        "bfs_graph", FullMemoryBFSGraphAgent, num_dungeons=5, max_steps=1500, seed_base=100
    )
    b_blind = evaluate_agent(
        "bfs_graph",
        FullMemoryBFSGraphAgent,
        num_dungeons=3,
        max_steps=2000,
        seed_base=100,
        hide_walkable=True,
    )
    assert 0.0 <= r_res["room_discovery_mean"] <= 1.0
    assert g_res["tile_coverage_mean"] > 0.0
    assert b_res["full_clear_count"] == 5
    assert b_blind["full_clear_count"] == 3


def test_wave_brain_fp16_adapter_records_dtype_and_34_bytes() -> None:
    wave_factory = _load_wave_brain_adapter(fp16=True)
    assert wave_factory is not None
    res = evaluate_agent("wave", wave_factory, num_dungeons=1, max_steps=1500, seed_base=100)
    assert res["dtype"] == "float16"
    assert res["weight_nbytes"] == 34
    assert res["full_clear_count"] == 1
