"""Deterministic ROM-less unit tests for env.ram_map and env.pyboy_env, plus optional ROM smoke test."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest

from env import (
    BADGE_NAMES,
    BADGES_ADDR,
    CUR_MAP_ADDR,
    GRASS_TILE_ADDR,
    IS_IN_BATTLE_ADDR,
    MAP_NAMES,
    PARTY_COUNT_ADDR,
    PARTY_MONS_BASE_ADDR,
    PLAYER_X_ADDR,
    PLAYER_Y_ADDR,
    SPRITE_STATE_DATA1_ADDR,
    SPRITE_STATE_DATA2_ADDR,
    TILEMAP_ADDR,
    TILESET_COLLISION_PTR_ADDR,
    TILESET_TYPE_ADDR,
    BattleMode,
    GameState,
    PartyPokemon,
    PokemonRedEnv,
    decode_badges,
    extract_walkable_from_tilemap,
    read_party,
    read_ram_state,
    read_u16_be,
)
from env.ram_map import (
    PARTY_MON_HP_OFFSET,
    PARTY_MON_LEVEL_OFFSET,
    PARTY_MON_MAX_HP_OFFSET,
    PARTY_MON_MOVES_OFFSET,
    PARTY_MON_SPECIES_OFFSET,
    PARTY_MON_STRIDE,
    SPRITE_SLOT_STRIDE,
)


class MockScreen:
    """Minimal stand-in for ``pyboy.api.screen.Screen``."""

    def __init__(self, shape: tuple[int, int, int] = (144, 160, 4)) -> None:
        self.ndarray: np.ndarray = np.zeros(shape, dtype=np.uint8)


@dataclass
class MockPyBoy:
    """Deterministic PyBoy v2.9+ mock with 64 KiB memory, screen, input log, and state I/O."""

    memory: bytearray = field(default_factory=lambda: bytearray(65536))
    screen: MockScreen = field(default_factory=MockScreen)
    _game_area: np.ndarray = field(default_factory=lambda: np.zeros((18, 20), dtype=np.uint32))
    _collision_map: np.ndarray | None = None
    button_calls: list[tuple[str, int]] = field(default_factory=list)
    tick_calls: list[tuple[int, bool]] = field(default_factory=list)
    stopped: bool = False
    stop_save_arg: bool | None = None

    def button(self, input_name: str, delay: int = 1) -> None:
        self.button_calls.append((input_name, delay))

    def tick(self, count: int = 1, render: bool = True, sound: bool = True) -> bool:
        self.tick_calls.append((count, render))
        return not self.stopped

    def game_area(self) -> np.ndarray:
        return self._game_area.copy()

    def game_area_collision(self) -> np.ndarray:
        if self._collision_map is None:
            raise AttributeError("Collision map not enabled on this mock")
        return self._collision_map.copy()

    def save_state(self, file_like: BinaryIO) -> None:
        file_like.write(bytes(self.memory))

    def load_state(self, file_like: BinaryIO) -> None:
        raw = file_like.read()
        if len(raw) != len(self.memory):
            raise ValueError(f"Expected {len(self.memory)} bytes, got {len(raw)}")
        self.memory[:] = raw

    def stop(self, save: bool = True) -> None:
        self.stopped = True
        self.stop_save_arg = save


def _write_u16_be(mem: bytearray, addr: int, value: int) -> None:
    mem[addr] = (value >> 8) & 0xFF
    mem[addr + 1] = value & 0xFF


def _write_u16_le(mem: bytearray, addr: int, value: int) -> None:
    mem[addr] = value & 0xFF
    mem[addr + 1] = (value >> 8) & 0xFF


def _write_party_mon(
    mem: bytearray,
    slot: int,
    *,
    species_id: int,
    level: int,
    hp: int,
    max_hp: int,
    moves: tuple[int, int, int, int],
) -> None:
    base = PARTY_MONS_BASE_ADDR + slot * PARTY_MON_STRIDE
    mem[base + PARTY_MON_SPECIES_OFFSET] = species_id
    _write_u16_be(mem, base + PARTY_MON_HP_OFFSET, hp)
    for i, move_id in enumerate(moves):
        mem[base + PARTY_MON_MOVES_OFFSET + i] = move_id
    mem[base + PARTY_MON_LEVEL_OFFSET] = level
    _write_u16_be(mem, base + PARTY_MON_MAX_HP_OFFSET, max_hp)


def _write_collision_table(mem: bytearray, ptr: int, passable_tiles: list[int]) -> None:
    _write_u16_le(mem, TILESET_COLLISION_PTR_ADDR, ptr)
    for i, tile_id in enumerate(passable_tiles):
        mem[ptr + i] = tile_id
    mem[ptr + len(passable_tiles)] = 0xFF


# ---------------------------------------------------------------------------
# WRAM decoding tests
# ---------------------------------------------------------------------------


def test_read_u16_be_and_badges() -> None:
    mem = bytearray(65536)
    _write_u16_be(mem, 0xD16C, 0x0138)  # 312
    assert read_u16_be(mem, 0xD16C) == 312

    assert decode_badges(0x00) == []
    assert decode_badges(0x01) == ["Boulder"]
    assert decode_badges(0b10000101) == ["Boulder", "Thunder", "Earth"]
    assert decode_badges(0xFF) == list(BADGE_NAMES)


def test_read_ram_state_overworld_and_battle_modes() -> None:
    mem = bytearray(65536)
    mem[CUR_MAP_ADDR] = 0x00  # Pallet Town
    mem[PLAYER_X_ADDR] = 5
    mem[PLAYER_Y_ADDR] = 7
    mem[BADGES_ADDR] = 0b00000011  # Boulder + Cascade

    for raw_val, expected_mode in (
        (0, BattleMode.OVERWORLD),
        (1, BattleMode.WILD),
        (2, BattleMode.TRAINER),
        (0xFF, BattleMode.OVERWORLD),  # transient lost-battle flag falls back safely
    ):
        mem[IS_IN_BATTLE_ADDR] = raw_val
        state = read_ram_state(mem)
        assert isinstance(state, GameState)
        assert state.map_id == 0x00
        assert state.map_name == "Pallet Town"
        assert state.player_x == 5
        assert state.player_y == 7
        assert state.battle_mode is expected_mode
        assert state.badges_mask == 0b00000011
        assert state.badge_count == 2
        assert state.local_walkable.shape == (9, 10)
        assert state.local_player_xy == (4, 4)

    # Check additional key maps and unknown map fallback
    for map_id, expected_name in (
        (0x01, "Viridian City"),
        (0x02, "Pewter City"),
        (0x0C, "Route 1"),
        (0x28, "Oak's Lab"),
        (0x33, "Viridian Forest"),
        (0x36, "Pewter Gym"),
        (0x3A, "Pewter Pokecenter"),
    ):
        assert MAP_NAMES[map_id] == expected_name
        mem[CUR_MAP_ADDR] = map_id
        assert read_ram_state(mem).map_name == expected_name

    mem[CUR_MAP_ADDR] = 0xFE
    assert read_ram_state(mem).map_name == "Map 0xFE"


def test_read_party_multiple_pokemon_with_big_endian_hp() -> None:
    mem = bytearray(65536)
    mem[PARTY_COUNT_ADDR] = 3
    _write_party_mon(
        mem,
        0,
        species_id=0xB0,  # Charmander
        level=12,
        hp=31,
        max_hp=35,
        moves=(0x0A, 0x2D, 0x34, 0x00),
    )
    _write_party_mon(
        mem,
        1,
        species_id=0x54,  # Pikachu
        level=50,
        hp=260,  # > 255 tests big-endian u16 decoding
        max_hp=312,
        moves=(0x54, 0x55, 0x56, 0x62),
    )
    _write_party_mon(
        mem,
        2,
        species_id=0x83,  # Mewtwo
        level=100,
        hp=416,
        max_hp=416,
        moves=(0x5E, 0x69, 0x70, 0x85),
    )

    party = read_party(mem)
    assert len(party) == 3
    assert party[0] == PartyPokemon(
        species_id=0xB0,
        level=12,
        hp=31,
        max_hp=35,
        move_ids=(0x0A, 0x2D, 0x34, 0x00),
    )
    assert party[1] == PartyPokemon(
        species_id=0x54,
        level=50,
        hp=260,
        max_hp=312,
        move_ids=(0x54, 0x55, 0x56, 0x62),
    )
    assert party[2] == PartyPokemon(
        species_id=0x83,
        level=100,
        hp=416,
        max_hp=416,
        move_ids=(0x5E, 0x69, 0x70, 0x85),
    )

    state = read_ram_state(mem)
    assert state.party_count == 3
    assert state.party == party

    # Clamps invalid party count > 6 safely
    mem[PARTY_COUNT_ADDR] = 25
    assert len(read_party(mem)) == 6


# ---------------------------------------------------------------------------
# Collision grid extraction tests
# ---------------------------------------------------------------------------


def test_extract_walkable_from_tilemap_samples_bottom_left_8x8() -> None:
    passable_tile = 0x2C
    wall_tile = 0x50
    tilemap = np.full((18, 20), wall_tile, dtype=np.uint8)

    expected = np.zeros((9, 10), dtype=bool)
    for r in range(9):
        for c in range(10):
            if (r + c) % 2 == 0:
                # ONLY set bottom-left (2*r+1, 2*c) to passable; leave other 3 quadrants as wall.
                tilemap[2 * r + 1, 2 * c] = passable_tile
                expected[r, c] = True
            else:
                # Set the OTHER 3 quadrants to passable, leaving bottom-left as wall -> must be False!
                tilemap[2 * r, 2 * c] = passable_tile
                tilemap[2 * r, 2 * c + 1] = passable_tile
                tilemap[2 * r + 1, 2 * c + 1] = passable_tile
                expected[r, c] = False

    walkable = extract_walkable_from_tilemap(tilemap, {passable_tile})
    assert walkable.shape == (9, 10)
    assert walkable.dtype == np.bool_
    np.testing.assert_array_equal(walkable, expected)

    # Empty passable set yields all False
    np.testing.assert_array_equal(
        extract_walkable_from_tilemap(tilemap, set()),
        np.zeros((9, 10), dtype=bool),
    )

    with pytest.raises(ValueError, match="Expected tilemap"):
        extract_walkable_from_tilemap(np.zeros((9, 10), dtype=np.uint8), {passable_tile})


def test_local_walkable_grid_wram_grass_and_npc_obstacles() -> None:
    mock = MockPyBoy()
    mock.memory[PLAYER_X_ADDR] = 10
    mock.memory[PLAYER_Y_ADDR] = 12
    mock.memory[TILESET_TYPE_ADDR] = 2  # outdoor
    mock.memory[GRASS_TILE_ADDR] = 0x52  # tall grass (passable outdoors)

    _write_collision_table(mock.memory, 0x1200, [0x2C])

    # Build 18x20 WRAM tilemap: mostly passable 0x2C, wall row at r=0, grass at (r=3, c=4),
    # and deliberately set player's own metatile (r=4, c=4) to an impassable tile 0x99.
    tilemap = np.full((18, 20), 0x2C, dtype=np.uint8)
    tilemap[1, 0:20:2] = 0x99  # top metatile row r=0 blocked
    tilemap[2 * 3 + 1, 2 * 4] = 0x52  # tall grass at (x=4, y=3)
    tilemap[2 * 4 + 1, 2 * 4] = 0x99  # player tile (4, 4) -> must still be forced walkable!
    mock.memory[TILEMAP_ADDR : TILEMAP_ADDR + 360] = tilemap.reshape(-1).tobytes()

    # NPC 1 (slot 1): visible, 1 tile right of player -> local (5, 4) -> must be blocked
    s1 = SPRITE_STATE_DATA1_ADDR + 1 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 1 * SPRITE_SLOT_STRIDE
    mock.memory[s1 + 0x00] = 0x05  # picture_id != 0
    mock.memory[s1 + 0x02] = 0x01  # visible (not 0xFF)
    mock.memory[s2 + 0x04] = 12 + 4  # map_y = player_y + 4
    mock.memory[s2 + 0x05] = 11 + 4  # map_x = (player_x + 1) + 4

    # NPC 2 (slot 2): hidden (image_index == 0xFF) at local (3, 4) -> must remain walkable
    s1 = SPRITE_STATE_DATA1_ADDR + 2 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 2 * SPRITE_SLOT_STRIDE
    mock.memory[s1 + 0x00] = 0x05
    mock.memory[s1 + 0x02] = 0xFF
    mock.memory[s2 + 0x04] = 12 + 4
    mock.memory[s2 + 0x05] = 9 + 4

    # NPC 3 (slot 3): visible, using screen-pixel fallback (wSpriteStateData2 zeroed) at local (2, 6)
    s1 = SPRITE_STATE_DATA1_ADDR + 3 * SPRITE_SLOT_STRIDE
    mock.memory[s1 + 0x00] = 0x09
    mock.memory[s1 + 0x02] = 0x04
    mock.memory[s1 + 0x04] = 6 * 16 - 4  # y_px = 92 -> local_y = 6
    mock.memory[s1 + 0x06] = 2 * 16  # x_px = 32 -> local_x = 2

    env = PokemonRedEnv(pyboy_instance=mock)
    walkable, player_xy = env.get_local_walkable_grid()

    assert walkable.shape == (9, 10)
    assert walkable.dtype == np.bool_
    assert player_xy == (4, 4)
    assert not np.any(walkable[0, :])  # row 0 blocked
    assert walkable[3, 4]  # tall grass passable outdoors
    assert walkable[4, 4]  # player tile always walkable
    assert not walkable[4, 5]  # visible NPC 1 blocked
    assert walkable[4, 3]  # hidden NPC 2 ignored
    assert not walkable[6, 2]  # screen-pixel NPC 3 blocked


def test_local_walkable_grid_game_area_collision_and_game_area_fallback() -> None:
    # 1. Primary path: game_area_collision() returning (18, 20) uint32 array
    mock_coll = MockPyBoy()
    coll_18x20 = np.ones((18, 20), dtype=np.uint32)
    coll_18x20[4:6, 6:8] = 0  # metatile (r=2, c=3) blocked
    coll_18x20[8:10, 8:10] = 0  # player tile (r=4, c=4) marked 0 -> must be forced True
    mock_coll._collision_map = coll_18x20

    env_coll = PokemonRedEnv(pyboy_instance=mock_coll)
    grid, pxy = env_coll.get_local_walkable_grid()
    assert pxy == (4, 4)
    assert not grid[2, 3]
    assert grid[4, 4]
    assert grid[0, 0]

    # 2. Fallback path: WRAM tilemap empty, game_area() populated with +0x100 PyBoy tile IDs
    mock_ga = MockPyBoy()
    _write_collision_table(mock_ga.memory, 0x1300, [0x10])
    ga = np.full((18, 20), 0x120, dtype=np.uint32)  # impassable
    ga[1::2, 0::2] = 0x110  # passable bottom-left (+0x100 offset)
    ga[2 * 1 + 1, 2 * 2] = 0x120  # blocked metatile (r=1, c=2)
    mock_ga._game_area = ga

    env_ga = PokemonRedEnv(pyboy_instance=mock_ga)
    grid_ga, _ = env_ga.get_local_walkable_grid()
    assert not grid_ga[1, 2]
    assert grid_ga[1, 3]
    assert grid_ga[4, 4]


# ---------------------------------------------------------------------------
# Environment actions, screen, state save/load, and lifecycle tests
# ---------------------------------------------------------------------------


def test_save_and_reset_to_state_roundtrip(tmp_path: Path) -> None:
    mock = MockPyBoy()
    mock.memory[CUR_MAP_ADDR] = 0x28  # Oak's Lab
    mock.memory[PLAYER_X_ADDR] = 4
    mock.memory[PLAYER_Y_ADDR] = 6
    mock.memory[BADGES_ADDR] = 0x01

    env = PokemonRedEnv(pyboy_instance=mock)
    state_file = tmp_path / "nested" / "oaks_lab.state"
    env.save_state(state_file)
    assert state_file.is_file()

    # Mutate emulator RAM
    mock.memory[CUR_MAP_ADDR] = 0x0C
    mock.memory[PLAYER_X_ADDR] = 99
    mock.memory[PLAYER_Y_ADDR] = 88
    mock.memory[BADGES_ADDR] = 0x00

    restored = env.reset_to_state(state_file)
    assert restored.map_id == 0x28
    assert restored.map_name == "Oak's Lab"
    assert restored.player_x == 4
    assert restored.player_y == 6
    assert restored.badges_mask == 0x01

    with pytest.raises(FileNotFoundError):
        env.reset_to_state(tmp_path / "missing.state")


def test_step_action_all_four_directions_and_invalid_action() -> None:
    mock = MockPyBoy()
    env = PokemonRedEnv(pyboy_instance=mock)

    expected_buttons = [(0, "up"), (1, "down"), (2, "left"), (3, "right")]
    for action_id, expected_btn in expected_buttons:
        state = env.step_action(action_id, hold_frames=6, settle_frames=10)
        assert isinstance(state, GameState)

    assert mock.button_calls == [
        ("up", 6),
        ("down", 6),
        ("left", 6),
        ("right", 6),
    ]
    assert mock.tick_calls == [(16, True)] * 4

    with pytest.raises(ValueError, match="Invalid action"):
        env.step_action(4)


def test_get_screen_rgba_to_rgb_and_returns_owned_copy() -> None:
    mock = MockPyBoy()
    mock.screen.ndarray[:, :, 0] = 10
    mock.screen.ndarray[:, :, 1] = 120
    mock.screen.ndarray[:, :, 2] = 240
    mock.screen.ndarray[:, :, 3] = 255

    env = PokemonRedEnv(pyboy_instance=mock)
    frame = env.get_screen()

    assert frame.shape == (144, 160, 3)
    assert frame.dtype == np.uint8
    assert frame.flags["C_CONTIGUOUS"]
    assert tuple(frame[0, 0]) == (10, 120, 240)

    # Mutating underlying PyBoy buffer must NOT mutate the returned frame copy
    mock.screen.ndarray[0, 0, 0] = 99
    assert frame[0, 0, 0] == 10


def test_missing_rom_error_and_context_manager(tmp_path: Path) -> None:
    missing_rom = tmp_path / "does_not_exist.gb"
    with pytest.raises(FileNotFoundError, match="roms/pokemon_red.gb"):
        PokemonRedEnv(rom_path=missing_rom)

    mock = MockPyBoy()
    with PokemonRedEnv(pyboy_instance=mock) as env:
        assert env.tick(2, render=False) is True
    assert mock.stopped is True
    assert mock.stop_save_arg is False


@pytest.mark.skipif(not Path("roms/pokemon_red.gb").exists(), reason="ROM not present")
def test_real_rom_smoke() -> None:
    with PokemonRedEnv("roms/pokemon_red.gb", window="null", sound=False) as env:
        assert env.tick(10, render=True) is True
        screen = env.get_screen()
        assert screen.shape == (144, 160, 3)
        assert screen.dtype == np.uint8
        state = env.get_state()
        assert isinstance(state, GameState)
        assert state.local_walkable.shape == (9, 10)
        assert state.local_player_xy == (4, 4)
