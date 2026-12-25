"""Unit and real-ROM tests for generic WRAM warps, connections, map dims, and visible NPCs."""

from __future__ import annotations

from pathlib import Path

import pytest

from env import (
    LAST_MAP_ADDR,
    MAP_CONN_EAST_ADDR,
    MAP_CONN_NORTH_ADDR,
    MAP_CONN_SOUTH_ADDR,
    MAP_CONN_WEST_ADDR,
    MAP_CONNECTIONS_ADDR,
    MAP_HEIGHT_ADDR,
    MAP_WIDTH_ADDR,
    MISSABLE_OBJECT_FLAGS_ADDR,
    MISSABLE_OBJECT_LIST_ADDR,
    NUM_WARPS_ADDR,
    SPRITE_STATE_DATA1_ADDR,
    SPRITE_STATE_DATA2_ADDR,
    WARP_ENTRIES_ADDR,
    WARP_ENTRY_STRIDE,
    WARP_MAX_COUNT,
    PokemonRedEnv,
    WarpEntry,
    read_map_connections,
    read_map_dims,
    read_map_warps,
    read_visible_npcs,
)
from env.ram_map import SPRITE_SLOT_STRIDE
from tests.test_pyboy_env import MockPyBoy

ROM_PATH = Path("roms/pokemon_red.gb")


# ---------------------------------------------------------------------------
# Synthetic bytearray unit tests
# ---------------------------------------------------------------------------


def test_read_map_dims_synthetic() -> None:
    mem = bytearray(65536)
    assert read_map_dims(mem) == (0, 0)

    mem[MAP_HEIGHT_ADDR] = 9
    mem[MAP_WIDTH_ADDR] = 10
    assert read_map_dims(mem) == (18, 20)

    env = PokemonRedEnv(pyboy_instance=MockPyBoy(memory=mem))
    assert env.get_map_dims() == (18, 20)


def test_read_map_warps_and_0xff_last_map_resolution() -> None:
    mem = bytearray(65536)
    assert read_map_warps(mem) == []

    mem[LAST_MAP_ADDR] = 0x01  # Viridian City
    mem[NUM_WARPS_ADDR] = 3

    entries = [
        # (y, x, dest_warp, raw_dest_map)
        (11, 12, 1, 0x28),  # explicit dest_map (Oak's Lab)
        (7, 3, 1, 0xFF),  # sentinel -> resolves to wLastMap (0x01)
        (7, 4, 1, 0xFF),  # sentinel -> resolves to wLastMap (0x01)
    ]
    for idx, (y, x, dw, dm) in enumerate(entries):
        base = WARP_ENTRIES_ADDR + idx * WARP_ENTRY_STRIDE
        mem[base + 0] = y
        mem[base + 1] = x
        mem[base + 2] = dw
        mem[base + 3] = dm

    warps = read_map_warps(mem)
    assert warps == [
        WarpEntry(x=12, y=11, dest_warp=1, dest_map=0x28),
        WarpEntry(x=3, y=7, dest_warp=1, dest_map=0x01),
        WarpEntry(x=4, y=7, dest_warp=1, dest_map=0x01),
    ]

    # Clamps excessive warp count safely to WARP_MAX_COUNT
    mem[NUM_WARPS_ADDR] = 200
    assert len(read_map_warps(mem)) == WARP_MAX_COUNT

    mem[NUM_WARPS_ADDR] = 3
    env = PokemonRedEnv(pyboy_instance=MockPyBoy(memory=mem))
    assert env.get_map_warps() == warps


def test_read_map_connections_all_bit_combinations() -> None:
    mem = bytearray(65536)
    assert read_map_connections(mem) == {}

    mem[MAP_CONN_NORTH_ADDR] = 0x0D  # Route 2
    mem[MAP_CONN_SOUTH_ADDR] = 0x0C  # Route 1
    mem[MAP_CONN_WEST_ADDR] = 0x21  # Route 22
    mem[MAP_CONN_EAST_ADDR] = 0x0E  # Route 3

    # N + S + W (bits 0x08 | 0x04 | 0x02 = 0x0E)
    mem[MAP_CONNECTIONS_ADDR] = 0x0E
    assert read_map_connections(mem) == {"N": 0x0D, "S": 0x0C, "W": 0x21}

    # All four directions
    mem[MAP_CONNECTIONS_ADDR] = 0x0F
    expected = {"N": 0x0D, "S": 0x0C, "W": 0x21, "E": 0x0E}
    assert read_map_connections(mem) == expected

    env = PokemonRedEnv(pyboy_instance=MockPyBoy(memory=mem))
    assert env.get_map_connections() == expected


def test_read_visible_npcs_filters_hidden_unused_and_oob() -> None:
    mem = bytearray(65536)
    # Zero map dims -> empty list
    assert read_visible_npcs(mem) == []

    # 12x10 map (6x5 blocks)
    mem[MAP_HEIGHT_ADDR] = 6
    mem[MAP_WIDTH_ADDR] = 5

    # Slot 0 (player) must NEVER be returned even if populated
    mem[SPRITE_STATE_DATA1_ADDR + 0] = 0x01
    mem[SPRITE_STATE_DATA2_ADDR + 4] = 5 + 4
    mem[SPRITE_STATE_DATA2_ADDR + 5] = 4 + 4

    # Slot 1: active visible NPC at (5, 2)
    s1 = SPRITE_STATE_DATA1_ADDR + 1 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 1 * SPRITE_SLOT_STRIDE
    mem[s1 + 0x00] = 0x03
    mem[s1 + 0x02] = 0x20
    mem[s2 + 0x04] = 2 + 4
    mem[s2 + 0x05] = 5 + 4

    # Slot 2: active offscreen NPC (image_index=0xFF) at (8, 10) -> STILL active on full map!
    s1 = SPRITE_STATE_DATA1_ADDR + 2 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 2 * SPRITE_SLOT_STRIDE
    mem[s1 + 0x00] = 0x20
    mem[s1 + 0x02] = 0xFF
    mem[s2 + 0x04] = 10 + 4
    mem[s2 + 0x05] = 8 + 4

    # Slot 3: hidden missable object (collected Pokéball) at (7, 3) -> excluded
    s1 = SPRITE_STATE_DATA1_ADDR + 3 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 3 * SPRITE_SLOT_STRIDE
    mem[s1 + 0x00] = 0x3D
    mem[s2 + 0x04] = 3 + 4
    mem[s2 + 0x05] = 7 + 4
    mem[MISSABLE_OBJECT_LIST_ADDR + 0] = 3
    mem[MISSABLE_OBJECT_LIST_ADDR + 1] = 10
    mem[MISSABLE_OBJECT_LIST_ADDR + 2] = 0xFF
    mem[MISSABLE_OBJECT_FLAGS_ADDR + (10 // 8)] = 1 << (10 % 8)

    # Slot 4: out-of-bounds coords (x=12 >= 10) -> excluded
    s1 = SPRITE_STATE_DATA1_ADDR + 4 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 4 * SPRITE_SLOT_STRIDE
    mem[s1 + 0x00] = 0x04
    mem[s2 + 0x04] = 2 + 4
    mem[s2 + 0x05] = 12 + 4

    # Slot 5: picture_id == 0 (unused slot) -> excluded
    s2 = SPRITE_STATE_DATA2_ADDR + 5 * SPRITE_SLOT_STRIDE
    mem[s2 + 0x04] = 4 + 4
    mem[s2 + 0x05] = 4 + 4

    expected = [(5, 2, 1), (8, 10, 2)]
    assert read_visible_npcs(mem) == expected

    env = PokemonRedEnv(pyboy_instance=MockPyBoy(memory=mem))
    assert env.get_visible_npcs() == expected


# ---------------------------------------------------------------------------
# Real Pokémon Red (US) ROM verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not ROM_PATH.is_file(), reason="ROM not present")
def test_real_rom_warps_connections_dims_and_npcs() -> None:
    with PokemonRedEnv(ROM_PATH, window="null", sound=False) as env:
        # 1. Pallet Town (outdoor connections + 3 building warps)
        pallet = Path("states/01_pallet_town.state")
        if pallet.is_file():
            env.load_checkpoint(pallet)
            assert env.get_map_dims() == (18, 20)
            assert env.get_map_connections() == {"N": 0x0C, "S": 0x20}
            warps = env.get_map_warps()
            assert len(warps) == 3
            assert WarpEntry(x=5, y=5, dest_warp=0, dest_map=0x25) in warps
            assert WarpEntry(x=12, y=11, dest_warp=1, dest_map=0x28) in warps
            npcs = env.get_visible_npcs()
            assert len(npcs) >= 2
            assert all(0 <= x < 20 and 0 <= y < 18 and 1 <= slot <= 15 for x, y, slot in npcs)

        # 2. Oak's Lab after picking starter (0xFF exit warps -> Pallet Town 0x00; hidden Pokéball excluded)
        oak_lab = Path("states/02_got_starter.state")
        if oak_lab.is_file():
            env.load_checkpoint(oak_lab)
            assert env.get_map_dims() == (12, 10)
            assert env.get_map_connections() == {}
            warps = env.get_map_warps()
            assert warps == [
                WarpEntry(x=4, y=11, dest_warp=2, dest_map=0x00),
                WarpEntry(x=5, y=11, dest_warp=2, dest_map=0x00),
            ]
            npc_slots = {slot for _, _, slot in env.get_visible_npcs()}
            assert 5 in npc_slots  # Prof. Oak standing at top of lab
            assert 8 not in npc_slots  # hidden Oak door sprite excluded

        # 3. Viridian City (3 connections + 5 door warps)
        viridian = Path("states/03_viridian_city.state")
        if viridian.is_file():
            env.load_checkpoint(viridian)
            assert env.get_map_dims() == (36, 40)
            assert env.get_map_connections() == {"N": 0x0D, "S": 0x0C, "W": 0x21}
            warps = env.get_map_warps()
            assert len(warps) == 5
            dest_maps = {w.dest_map for w in warps}
            assert {0x29, 0x2A, 0x2D}.issubset(dest_maps)  # Pokécenter, Mart, Gym

        # 4. Viridian Forest (48x34, 6 gate warps, no outdoor edge connections)
        vforest = Path("states/06_viridian_forest.state")
        if vforest.is_file():
            env.load_checkpoint(vforest)
            if env.get_map_dims() != (48, 34):
                env.tick(60, render=True)
            assert env.get_map_dims() == (48, 34)
            assert env.get_map_connections() == {}
            warps = env.get_map_warps()
            assert len(warps) == 6
            assert {w.dest_map for w in warps} == {0x2F, 0x32}  # North & South Gates
            assert len(env.get_visible_npcs()) >= 5

        # 5. Pewter Gym (0xFF exit warps -> Pewter City 0x02, active Brock + Jr. Trainer + Guide)
        gym = Path("states/08_boulder_badge.state")
        if gym.is_file():
            env.load_checkpoint(gym)
            assert env.get_map_dims() == (14, 10)
            assert env.get_map_connections() == {}
            assert env.get_map_warps() == [
                WarpEntry(x=4, y=13, dest_warp=2, dest_map=0x02),
                WarpEntry(x=5, y=13, dest_warp=2, dest_map=0x02),
            ]
            assert len(env.get_visible_npcs()) == 3
