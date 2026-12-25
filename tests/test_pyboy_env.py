"""Deterministic ROM-less unit tests for env.ram_map and env.pyboy_env, plus optional ROM smoke test."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest

from env import (
    BADGE_NAMES,
    BADGES_ADDR,
    BAG_ITEMS_ADDR,
    BATTLE_MON_HP_ADDR,
    BATTLE_MON_LEVEL_ADDR,
    BATTLE_MON_MAX_HP_ADDR,
    BATTLE_MON_MOVES_ADDR,
    BATTLE_MON_PP_ADDR,
    BATTLE_MON_SPECIES_ADDR,
    BATTLE_MON_TYPE1_ADDR,
    BATTLE_MON_TYPE2_ADDR,
    CUR_MAP_ADDR,
    CUR_MENU_ITEM_ADDR,
    ENEMY_MON_HP_ADDR,
    ENEMY_MON_LEVEL_ADDR,
    ENEMY_MON_MAX_HP_ADDR,
    ENEMY_MON_SPECIES_ADDR,
    ENEMY_MON_TYPE1_ADDR,
    ENEMY_MON_TYPE2_ADDR,
    EVENT_FLAGS_ADDR,
    FONT_LOADED_ADDR,
    GEN1_RAM_TYPE_TO_INDEX,
    GEN1_RAM_TYPE_TO_NAME,
    GRASS_TILE_ADDR,
    IS_IN_BATTLE_ADDR,
    ITEM_OAKS_PARCEL,
    ITEM_POTION,
    JOY_DISABLED_ADDR,
    JOY_IGNORE_ADDR,
    MAP_CONN_NORTH_ADDR,
    MAP_CONNECTIONS_ADDR,
    MAP_HEIGHT_ADDR,
    MAP_NAMES,
    MAP_WIDTH_ADDR,
    MISSABLE_OBJECT_FLAGS_ADDR,
    MISSABLE_OBJECT_LIST_ADDR,
    NUM_BAG_ITEMS_ADDR,
    NUM_WARPS_ADDR,
    OVERWORLD_MAP_ADDR,
    PARTY_COUNT_ADDR,
    PARTY_MONS_BASE_ADDR,
    PLAYER_DIRECTION_ADDR,
    PLAYER_FACING_DOWN,
    PLAYER_FACING_LEFT,
    PLAYER_FACING_RIGHT,
    PLAYER_FACING_UP,
    PLAYER_X_ADDR,
    PLAYER_Y_ADDR,
    SPRITE_STATE_DATA1_ADDR,
    SPRITE_STATE_DATA2_ADDR,
    TEXT_BOX_ID_ADDR,
    TILEMAP_ADDR,
    TILESET_BANK_ADDR,
    TILESET_BLOCKS_PTR_ADDR,
    TILESET_COLLISION_PTR_ADDR,
    TILESET_TYPE_ADDR,
    TOP_MENU_ITEM_X_ADDR,
    TOP_MENU_ITEM_Y_ADDR,
    WARP_ENTRIES_ADDR,
    AutoCheckpointer,
    BattleMenuState,
    BattleMode,
    BattleState,
    EnvObservation,
    GameState,
    PartyPokemon,
    PokemonRedEnv,
    decode_badges,
    extract_walkable_from_tilemap,
    is_battle_main_menu,
    is_battle_move_menu,
    is_dialogue_active,
    read_bag_items,
    read_battle_menu_state,
    read_battle_state,
    read_event_flag,
    read_full_map_walkable,
    read_party,
    read_player_facing_onehot,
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
    for action_id, _expected_btn in expected_buttons:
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


# ---------------------------------------------------------------------------
# Battle state, bag items, and dialogue detection
# ---------------------------------------------------------------------------


def test_read_bag_items_and_event_flags() -> None:
    mem = bytearray(65536)
    assert read_bag_items(mem) == []

    mem[NUM_BAG_ITEMS_ADDR] = 3
    entries = [(ITEM_POTION, 5), (ITEM_OAKS_PARCEL, 1), (0x04, 10)]  # Poke Ball = 0x04
    for idx, (iid, qty) in enumerate(entries):
        mem[BAG_ITEMS_ADDR + 2 * idx] = iid
        mem[BAG_ITEMS_ADDR + 2 * idx + 1] = qty
    mem[BAG_ITEMS_ADDR + 6] = 0xFF

    assert read_bag_items(mem) == entries

    # Sentinel stops reading even if count is larger
    mem[NUM_BAG_ITEMS_ADDR] = 10
    assert read_bag_items(mem) == entries

    env = PokemonRedEnv(pyboy_instance=MockPyBoy(memory=mem))
    assert env.get_bag_items() == entries
    assert env.has_item(ITEM_POTION) is True
    assert env.has_item(ITEM_OAKS_PARCEL) is True
    assert env.has_item(0x99) is False

    # Event flags across byte boundaries
    assert read_event_flag(mem, 0) is False
    assert read_event_flag(mem, 13) is False
    mem[EVENT_FLAGS_ADDR + 0] |= 1 << 0
    mem[EVENT_FLAGS_ADDR + 1] |= 1 << 5  # bit 13 = 8 + 5
    assert read_event_flag(mem, 0) is True
    assert read_event_flag(mem, 13) is True
    assert read_event_flag(mem, 14) is False
    with pytest.raises(ValueError):
        read_event_flag(mem, -1)


def test_read_battle_state_and_type_mappings() -> None:
    mem = bytearray(65536)
    mem[IS_IN_BATTLE_ADDR] = int(BattleMode.TRAINER)

    # Player: Squirtle (Water/Water) Lv 14, HP 35/42, moves Tackle/Tail Whip/Bubble/Water Gun
    mem[BATTLE_MON_SPECIES_ADDR] = 0xB1
    _write_u16_be(mem, BATTLE_MON_HP_ADDR, 35)
    mem[BATTLE_MON_TYPE1_ADDR] = 0x15  # WATER
    mem[BATTLE_MON_TYPE2_ADDR] = 0x15  # WATER
    for i, mid in enumerate((33, 39, 145, 55)):
        mem[BATTLE_MON_MOVES_ADDR + i] = mid
    mem[BATTLE_MON_LEVEL_ADDR] = 14
    _write_u16_be(mem, BATTLE_MON_MAX_HP_ADDR, 42)
    # Include upper PP-Up bits (0xC0) on slot 2 to verify & 0x3F masking
    for i, raw_pp in enumerate((35, 30, 0xC0 | 28, 25)):
        mem[BATTLE_MON_PP_ADDR + i] = raw_pp

    # Enemy: Brock's Onix (Rock/Ground) Lv 14, HP 280/300 (tests >255 BE)
    mem[ENEMY_MON_SPECIES_ADDR] = 0x22
    _write_u16_be(mem, ENEMY_MON_HP_ADDR, 280)
    mem[ENEMY_MON_TYPE1_ADDR] = 0x05  # ROCK
    mem[ENEMY_MON_TYPE2_ADDR] = 0x04  # GROUND
    mem[ENEMY_MON_LEVEL_ADDR] = 14
    _write_u16_be(mem, ENEMY_MON_MAX_HP_ADDR, 300)

    # Bag with 2 Potions
    mem[NUM_BAG_ITEMS_ADDR] = 1
    mem[BAG_ITEMS_ADDR] = ITEM_POTION
    mem[BAG_ITEMS_ADDR + 1] = 2

    bstate = read_battle_state(mem)
    assert isinstance(bstate, BattleState)
    assert bstate.battle_mode is BattleMode.TRAINER
    assert bstate.player_species == 0xB1
    assert bstate.player_level == 14
    assert bstate.player_hp == 35
    assert bstate.player_max_hp == 42
    assert bstate.player_types == (0x15, 0x15)
    assert bstate.player_moves == (33, 39, 145, 55)
    assert bstate.player_pps == (35, 30, 28, 25)
    assert bstate.enemy_species == 0x22
    assert bstate.enemy_level == 14
    assert bstate.enemy_hp == 280
    assert bstate.enemy_max_hp == 300
    assert bstate.enemy_types == (0x05, 0x04)
    assert bstate.has_potion is True
    assert bstate.potion_count == 2

    # Check Gen 1 RAM type mappings (all 15 types)
    assert len(GEN1_RAM_TYPE_TO_NAME) == 15
    assert len(GEN1_RAM_TYPE_TO_INDEX) == 15
    assert GEN1_RAM_TYPE_TO_NAME[0x15] == "WATER"
    assert GEN1_RAM_TYPE_TO_INDEX[0x15] == 9
    assert GEN1_RAM_TYPE_TO_NAME[0x05] == "ROCK"
    assert GEN1_RAM_TYPE_TO_NAME[0x04] == "GROUND"
    assert GEN1_RAM_TYPE_TO_NAME[0x1A] == "DRAGON"
    assert GEN1_RAM_TYPE_TO_INDEX[0x1A] == 14


def test_is_dialogue_or_cutscene_detection() -> None:
    mock = MockPyBoy()
    env = PokemonRedEnv(pyboy_instance=mock)

    # Free overworld even with stale wTextBoxID=1 and wd730 fast-text bit 0x40 -> False!
    mock.memory[TEXT_BOX_ID_ADDR] = 0x01
    mock.memory[JOY_DISABLED_ADDR] = 0x40
    assert is_dialogue_active(mock.memory) is False
    assert env.is_dialogue_or_cutscene() is False

    # 1. wJoyIgnore nonzero -> True
    mock.memory[JOY_IGNORE_ADDR] = 0xFC
    assert env.is_dialogue_or_cutscene() is True
    mock.memory[JOY_IGNORE_ADDR] = 0x00

    # 2. wd730 scripted movement / joypad lock bits (0x01, 0x20, 0x80) -> True
    for bit in (0x01, 0x20, 0x80):
        mock.memory[JOY_DISABLED_ADDR] = bit
        assert env.is_dialogue_or_cutscene() is True
    mock.memory[JOY_DISABLED_ADDR] = 0x00

    # 3. wFontLoaded bit 0 -> True
    mock.memory[FONT_LOADED_ADDR] = 0x01
    assert env.is_dialogue_or_cutscene() is True
    mock.memory[FONT_LOADED_ADDR] = 0x00

    # 4. Bottom text box border tiles in wTileMap -> True
    mock.memory[TILEMAP_ADDR + 12 * 20 + 0] = 0x79
    mock.memory[TILEMAP_ADDR + 12 * 20 + 19] = 0x7B
    mock.memory[TILEMAP_ADDR + 17 * 20 + 0] = 0x7D
    mock.memory[TILEMAP_ADDR + 17 * 20 + 19] = 0x7E
    assert env.is_dialogue_or_cutscene() is True


def test_advance_dialogue_and_interact() -> None:
    mock = MockPyBoy()
    env = PokemonRedEnv(pyboy_instance=mock)

    ticks_seen: list[int] = []
    state = env.advance_dialogue(taps=3, on_tick=lambda: ticks_seen.append(1))
    assert isinstance(state, GameState)
    assert [btn for btn, _ in mock.button_calls] == ["b", "b", "b"]
    assert "start" not in [btn for btn, _ in mock.button_calls]
    assert len(ticks_seen) == 3

    mock.button_calls.clear()
    env.interact()
    assert [btn for btn, _ in mock.button_calls] == ["a"]

    with pytest.raises(ValueError, match="taps"):
        env.advance_dialogue(taps=0)


@pytest.mark.skipif(
    not (Path("roms/pokemon_red.gb").exists() and Path("states/pallet_town.state").exists()),
    reason="ROM or pallet_town.state not present",
)
def test_real_rom_overworld_no_false_dialogue() -> None:
    with PokemonRedEnv("roms/pokemon_red.gb", window="null", sound=False) as env:
        state = env.reset_to_state("states/pallet_town.state")
        assert state.map_id == 0x00
        assert state.battle_mode is BattleMode.OVERWORLD
        assert env.is_dialogue_or_cutscene() is False


# ---------------------------------------------------------------------------
# Deterministic Checkpointing & AutoCheckpointer tests
# ---------------------------------------------------------------------------


def test_save_and_load_checkpoint_and_manual_checkpoint(tmp_path: Path) -> None:
    mock = MockPyBoy()
    mock.memory[CUR_MAP_ADDR] = 0x0C  # Route 1
    mock.memory[PLAYER_X_ADDR] = 11
    mock.memory[PLAYER_Y_ADDR] = 23
    mock.memory[BADGES_ADDR] = 0x05

    env = PokemonRedEnv(pyboy_instance=mock)
    ckpt_path = env.save_checkpoint(tmp_path / "deep" / "route1.state")
    assert ckpt_path == tmp_path / "deep" / "route1.state"
    assert ckpt_path.is_file()

    # Manual timestamped checkpoint
    manual_dir = tmp_path / "manual"
    m1 = env.save_manual_checkpoint(manual_dir)
    assert m1.is_file()
    assert m1.parent == manual_dir
    assert re.fullmatch(r"manual_\d{8}_\d{6}_map_0C\.state", m1.name)

    # Rapid second call in the same second produces a distinct file without overwriting
    m2 = env.save_manual_checkpoint(manual_dir)
    assert m2.is_file()
    assert m2 != m1

    # Mutate RAM and restore via load_checkpoint
    mock.memory[CUR_MAP_ADDR] = 0x00
    mock.memory[PLAYER_X_ADDR] = 0
    mock.memory[PLAYER_Y_ADDR] = 0
    mock.memory[BADGES_ADDR] = 0x00

    restored = env.load_checkpoint(ckpt_path)
    assert restored.map_id == 0x0C
    assert restored.player_x == 11
    assert restored.player_y == 23
    assert restored.badges_mask == 0x05

    with pytest.raises(FileNotFoundError):
        env.load_checkpoint(tmp_path / "nonexistent.state")


def test_auto_checkpointer_map_battle_stuck_and_disabled(tmp_path: Path) -> None:
    mock = MockPyBoy()
    mock.memory[CUR_MAP_ADDR] = 0x00
    mock.memory[PLAYER_X_ADDR] = 5
    mock.memory[PLAYER_Y_ADDR] = 6
    mock.memory[IS_IN_BATTLE_ADDR] = int(BattleMode.OVERWORLD)
    env = PokemonRedEnv(pyboy_instance=mock)

    auto_dir = tmp_path / "auto"
    ck = AutoCheckpointer(output_dir=auto_dir, stuck_threshold=25, enabled=True)

    # Step 0: baseline observation -> no checkpoint
    assert ck.check_and_save(env, env.get_state(), step=0) == []

    # Step 1: map change 0 -> 12 (Route 1)
    mock.memory[CUR_MAP_ADDR] = 0x0C
    mock.memory[PLAYER_X_ADDR] = 10
    mock.memory[PLAYER_Y_ADDR] = 35
    saved_map = ck.check_and_save(env, env.get_state(), step=1)
    assert saved_map == [auto_dir / "map_12_1.state"]
    assert saved_map[0].is_file()

    # Step 2: wild battle transition 0 -> 1
    mock.memory[IS_IN_BATTLE_ADDR] = int(BattleMode.WILD)
    saved_wild = ck.check_and_save(env, env.get_state(), step=2)
    assert saved_wild == [auto_dir / "battle_1_map_12_2.state"]
    assert saved_wild[0].is_file()

    # Ongoing battle (1 -> 1) does NOT trigger battle or stuck checkpoints even over 30 steps
    for step in range(3, 33):
        assert ck.check_and_save(env, env.get_state(), step=step) == []

    # Back to overworld at step 33, then trainer battle 0 -> 2 at step 34
    mock.memory[IS_IN_BATTLE_ADDR] = int(BattleMode.OVERWORLD)
    assert ck.check_and_save(env, env.get_state(), step=33) == []
    mock.memory[IS_IN_BATTLE_ADDR] = int(BattleMode.TRAINER)
    saved_trainer = ck.check_and_save(env, env.get_state(), step=34)
    assert saved_trainer == [auto_dir / "battle_2_map_12_34.state"]
    assert saved_trainer[0].is_file()

    # Return to overworld at step 35 (baseline for stuck counter), stay at (10, 35) for 25 steps
    mock.memory[IS_IN_BATTLE_ADDR] = int(BattleMode.OVERWORLD)
    assert ck.check_and_save(env, env.get_state(), step=35) == []
    for step in range(36, 60):  # 24 unchanged steps -> not yet
        assert ck.check_and_save(env, env.get_state(), step=step) == []

    # 25th unchanged step (step=60) triggers stuck checkpoint and resets counter
    saved_stuck = ck.check_and_save(env, env.get_state(), step=60)
    assert saved_stuck == [auto_dir / "stuck_map_12_60.state"]
    assert saved_stuck[0].is_file()

    # Next step (step=61) does NOT spam
    assert ck.check_and_save(env, env.get_state(), step=61) == []

    # Disabled AutoCheckpointer never writes anything
    disabled_dir = tmp_path / "disabled"
    ck_off = AutoCheckpointer(output_dir=disabled_dir, stuck_threshold=2, enabled=False)
    assert ck_off.check_and_save(env, env.get_state(), step=0) == []
    mock.memory[CUR_MAP_ADDR] = 0x01
    mock.memory[IS_IN_BATTLE_ADDR] = int(BattleMode.WILD)
    assert ck_off.check_and_save(env, env.get_state(), step=1) == []
    assert not disabled_dir.exists()

    with pytest.raises(ValueError, match="stuck_threshold"):
        AutoCheckpointer(stuck_threshold=0)


@pytest.mark.skipif(
    not (Path("roms/pokemon_red.gb").exists() and Path("states/pallet_town.state").exists()),
    reason="ROM or pallet_town.state not present",
)
def test_real_rom_checkpoint_roundtrip(tmp_path: Path) -> None:
    with PokemonRedEnv("roms/pokemon_red.gb", window="null", sound=False) as env:
        start = env.load_checkpoint("states/pallet_town.state")
        saved = env.save_checkpoint(tmp_path / "pallet_roundtrip.state")
        assert saved.is_file() and saved.stat().st_size > 0

        # Walk right 2 steps so coordinates change
        env.step_action(3)
        moved = env.step_action(3)
        assert (moved.player_x, moved.player_y) != (start.player_x, start.player_y)

        # Reload saved checkpoint and confirm exact restoration
        restored = env.load_checkpoint(saved)
        assert restored.map_id == start.map_id
        assert (restored.player_x, restored.player_y) == (start.player_x, start.player_y)


# ---------------------------------------------------------------------------
# Full-Map WRAM Walkability tests
# ---------------------------------------------------------------------------


def _bfs_shortest_path(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> int:
    h, w = grid.shape
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        (x, y), dist = queue.popleft()
        if (x, y) == goal:
            return dist
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in seen:
                if grid[ny, nx] or (nx, ny) == goal:
                    seen.add((nx, ny))
                    queue.append(((nx, ny), dist + 1))
    return -1


def test_read_full_map_walkable_mock_and_fallback() -> None:
    # Minimal mock with zero dimensions falls back gracefully to local_walkable
    empty_mock = MockPyBoy()
    assert read_full_map_walkable(empty_mock.memory).shape == (0, 0)
    empty_env = PokemonRedEnv(pyboy_instance=empty_mock)
    fallback_grid = empty_env.get_full_map_walkable()
    assert fallback_grid.shape == (9, 10)
    assert empty_env.get_state().full_map_walkable.shape == (9, 10)

    # Full-map mock: 2x3 blocks -> (4, 6) metatile grid
    mock = MockPyBoy()
    h_blk, w_blk = 2, 3
    padded_w = w_blk + 6
    mock.memory[MAP_HEIGHT_ADDR] = h_blk
    mock.memory[MAP_WIDTH_ADDR] = w_blk
    mock.memory[TILESET_BANK_ADDR] = 0x19
    blocks_ptr = 0x4000
    _write_u16_le(mock.memory, TILESET_BLOCKS_PTR_ADDR, blocks_ptr)
    _write_collision_table(mock.memory, 0x1200, [0x2C])

    # Block 0: all 4 metatiles walkable (only indices 4, 6, 12, 14 set to passable 0x2C)
    for i in range(16):
        mock.memory[blocks_ptr + 0 * 16 + i] = 0x99
    for off in (4, 6, 12, 14):
        mock.memory[blocks_ptr + 0 * 16 + off] = 0x2C

    # Block 1: top-left (4) and bottom-right (14) blocked; top-right (6) and bottom-left (12) walkable
    for i in range(16):
        mock.memory[blocks_ptr + 1 * 16 + i] = 0x2C
    mock.memory[blocks_ptr + 1 * 16 + 4] = 0x99
    mock.memory[blocks_ptr + 1 * 16 + 14] = 0x99

    # Fill interior blocks of wOverworldMap (with 3-block padding)
    for by in range(h_blk):
        for bx in range(w_blk):
            mock.memory[OVERWORLD_MAP_ADDR + (by + 3) * padded_w + (bx + 3)] = (
                1 if (by == 0 and bx == 1) else 0
            )

    # Active NPC (even with image_index=0xFF offscreen!) at map (5, 3) -> blocked
    s1 = SPRITE_STATE_DATA1_ADDR + 1 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 1 * SPRITE_SLOT_STRIDE
    mock.memory[s1 + 0x00] = 0x04
    mock.memory[s1 + 0x02] = 0xFF
    mock.memory[s2 + 0x04] = 3 + 4
    mock.memory[s2 + 0x05] = 5 + 4

    # Hidden missable object (slot 2, obj_idx=3) at map (0, 3) -> NOT blocked
    s1 = SPRITE_STATE_DATA1_ADDR + 2 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 2 * SPRITE_SLOT_STRIDE
    mock.memory[s1 + 0x00] = 0x3D
    mock.memory[s2 + 0x04] = 3 + 4
    mock.memory[s2 + 0x05] = 0 + 4
    mock.memory[MISSABLE_OBJECT_LIST_ADDR + 0] = 2
    mock.memory[MISSABLE_OBJECT_LIST_ADDR + 1] = 3
    mock.memory[MISSABLE_OBJECT_LIST_ADDR + 2] = 0xFF
    mock.memory[MISSABLE_OBJECT_FLAGS_ADDR + 0] = 1 << 3

    # Place player on block 1's blocked top-left tile (2, 0) -> must be forced True!
    mock.memory[PLAYER_X_ADDR] = 2
    mock.memory[PLAYER_Y_ADDR] = 0

    env = PokemonRedEnv(pyboy_instance=mock)
    full = env.get_full_map_walkable()
    assert full.shape == (4, 6)
    assert full.dtype == np.bool_
    assert full[0, 2]  # player tile forced walkable
    assert full[0, 3]  # block 1 top-right (6) walkable
    assert full[1, 2]  # block 1 bottom-left (12) walkable
    assert not full[1, 3]  # block 1 bottom-right (14) blocked
    assert not full[3, 5]  # active offscreen NPC blocked
    assert full[3, 0]  # hidden missable object NOT blocked
    assert np.array_equal(env.get_state().full_map_walkable, full)


@pytest.mark.skipif(
    not (
        Path("roms/pokemon_red.gb").exists()
        and Path("states/01_pallet_town.state").exists()
        and Path("states/06_viridian_forest.state").exists()
        and Path("states/08_boulder_badge.state").exists()
    ),
    reason="ROM or milestone states not present",
)
def test_real_rom_full_map_walkable_and_connectivity() -> None:
    with PokemonRedEnv("roms/pokemon_red.gb", window="null", sound=False) as env:
        # 1. Pallet Town (18x20)
        st_pallet = env.load_checkpoint("states/01_pallet_town.state")
        assert st_pallet.full_map_walkable is not None
        assert st_pallet.full_map_walkable.shape == (18, 20)
        assert st_pallet.full_map_walkable[st_pallet.player_y, st_pallet.player_x]
        assert (
            _bfs_shortest_path(
                st_pallet.full_map_walkable, (st_pallet.player_x, st_pallet.player_y), (10, 0)
            )
            > 0
        )

        # 2. Viridian Forest (48x34) — settle warp transition if checkpoint was saved on entry frame
        st_vf = env.load_checkpoint("states/06_viridian_forest.state")
        if st_vf.full_map_walkable.shape != (48, 34):
            env.tick(60, render=True)
            st_vf = env.get_state()
        assert st_vf.map_id == 0x33
        assert st_vf.full_map_walkable.shape == (48, 34)
        vf_dist = _bfs_shortest_path(st_vf.full_map_walkable, (17, 47), (1, 0))
        assert vf_dist > 100

        # 3. Pewter Gym (14x10)
        st_gym = env.load_checkpoint("states/08_boulder_badge.state")
        assert st_gym.map_id == 0x36
        assert st_gym.full_map_walkable.shape == (14, 10)
        assert _bfs_shortest_path(st_gym.full_map_walkable, (4, 13), (4, 2)) > 0

        # 4. Route 1 (36x20) — step south from Viridian City and confirm bidirectional connectivity
        if Path("states/03_viridian_city.state").exists():
            env.load_checkpoint("states/03_viridian_city.state")
            env.step_action(1)
            env.tick(30, render=True)
            st_r1 = env.get_state()
            assert st_r1.map_id == 0x0C
            assert st_r1.full_map_walkable.shape == (36, 20)
            assert _bfs_shortest_path(st_r1.full_map_walkable, (10, 35), (10, 0)) > 0
            assert _bfs_shortest_path(st_r1.full_map_walkable, (10, 0), (10, 35)) > 0


# ---------------------------------------------------------------------------
# Option B: Pure-perception read_observation() + press_raw_button() tests
# ---------------------------------------------------------------------------


def test_read_player_facing_onehot_and_battle_menu_state_synthetic() -> None:
    mem = bytearray(65536)

    for raw, expected in (
        (PLAYER_FACING_UP, [1.0, 0.0, 0.0, 0.0]),
        (PLAYER_FACING_DOWN, [0.0, 1.0, 0.0, 0.0]),
        (PLAYER_FACING_LEFT, [0.0, 0.0, 1.0, 0.0]),
        (PLAYER_FACING_RIGHT, [0.0, 0.0, 0.0, 1.0]),
    ):
        mem[PLAYER_DIRECTION_ADDR] = raw
        vec = read_player_facing_onehot(mem)
        assert vec.shape == (4,)
        assert vec.dtype == np.float32
        np.testing.assert_array_equal(vec, np.array(expected, dtype=np.float32))

    # Out of battle -> all menu flags False
    ms_ow = read_battle_menu_state(mem)
    assert isinstance(ms_ow, BattleMenuState)
    assert not (ms_ow.main_menu or ms_ow.move_menu or ms_ow.bag_menu or ms_ow.party_menu)

    # Main Battle Menu across all 4 quadrants: FIGHT(0,0), PKMN(0,1), ITEM(1,0), RUN(1,1)
    mem[IS_IN_BATTLE_ADDR] = int(BattleMode.WILD)
    mem[TOP_MENU_ITEM_Y_ADDR] = 14
    mem[TILEMAP_ADDR + 12 * 20 + 8] = 0x79
    for top_x, cur, exp_row, exp_col in (
        (9, 0, 0, 0),
        (15, 0, 0, 1),
        (9, 1, 1, 0),
        (15, 1, 1, 1),
    ):
        mem[TOP_MENU_ITEM_X_ADDR] = top_x
        mem[CUR_MENU_ITEM_ADDR] = cur
        assert is_battle_main_menu(mem) is True
        assert is_battle_move_menu(mem) is False
        ms = read_battle_menu_state(mem)
        assert ms.main_menu is True
        assert ms.move_menu is False
        assert (ms.menu_row, ms.menu_col) == (exp_row, exp_col)

    # Move Select Menu: requires topY=12, topX=5, 1<=cur<=4, AND 0xED at (12+cur, 5)
    mem[TILEMAP_ADDR + 12 * 20 + 8] = 0x7A
    mem[TOP_MENU_ITEM_Y_ADDR] = 12
    mem[TOP_MENU_ITEM_X_ADDR] = 5
    for slot in range(4):
        mem[CUR_MENU_ITEM_ADDR] = slot + 1
        # Clear 0xED first -> simulates mid-attack animation where WRAM retains topY=12, cur=1..4
        for r in range(13, 17):
            mem[TILEMAP_ADDR + r * 20 + 5] = 0x7F
        assert is_battle_move_menu(mem) is False
        assert read_battle_menu_state(mem).move_menu is False

        # Draw 0xED cursor at (13 + slot, 5) -> live Move Select Menu!
        mem[TILEMAP_ADDR + (13 + slot) * 20 + 5] = 0xED
        assert is_battle_move_menu(mem) is True
        ms = read_battle_menu_state(mem)
        assert ms.move_menu is True
        assert ms.main_menu is False
        assert ms.move_cursor == slot


def test_read_observation_and_press_raw_button_synthetic() -> None:
    mock = MockPyBoy()
    mem = mock.memory
    mem[CUR_MAP_ADDR] = 0x00  # Pallet Town
    mem[MAP_HEIGHT_ADDR] = 9
    mem[MAP_WIDTH_ADDR] = 10
    mem[MAP_CONNECTIONS_ADDR] = 0x08  # North connection -> outdoor
    mem[MAP_CONN_NORTH_ADDR] = 0x0C
    mem[PLAYER_X_ADDR] = 5
    mem[PLAYER_Y_ADDR] = 6
    mem[PLAYER_DIRECTION_ADDR] = PLAYER_FACING_RIGHT
    mem[BADGES_ADDR] = 0x01

    # Party: 1 injured Squirtle (hp 8 / 20 -> injured=True, fainted=False)
    mem[PARTY_COUNT_ADDR] = 1
    _write_party_mon(mem, 0, species_id=0xB1, level=5, hp=8, max_hp=20, moves=(33, 39, 145, 0))

    # Bag: Potion x2
    mem[NUM_BAG_ITEMS_ADDR] = 1
    mem[BAG_ITEMS_ADDR + 0] = ITEM_POTION
    mem[BAG_ITEMS_ADDR + 1] = 2

    # NPC slot 1 inside 9x10 viewport (6, 6); slot 2 outside viewport (18, 16)
    s1 = SPRITE_STATE_DATA1_ADDR + 1 * SPRITE_SLOT_STRIDE
    s2 = SPRITE_STATE_DATA2_ADDR + 1 * SPRITE_SLOT_STRIDE
    mem[s1] = 0x04
    mem[s2 + 4] = 6 + 4
    mem[s2 + 5] = 6 + 4

    s1_far = SPRITE_STATE_DATA1_ADDR + 2 * SPRITE_SLOT_STRIDE
    s2_far = SPRITE_STATE_DATA2_ADDR + 2 * SPRITE_SLOT_STRIDE
    mem[s1_far] = 0x04
    mem[s2_far + 4] = 16 + 4
    mem[s2_far + 5] = 18 + 4

    env = PokemonRedEnv(pyboy_instance=mock)
    obs = env.read_observation()
    assert isinstance(obs, EnvObservation)
    assert obs.map_id == 0x00
    assert obs.map_dims == (18, 20)
    assert obs.is_indoor is False
    assert (obs.player_x, obs.player_y) == (5, 6)
    np.testing.assert_array_equal(obs.facing_onehot, np.array([0, 0, 0, 1], dtype=np.float32))
    assert obs.local_walkable.shape == (9, 10)
    assert obs.visible_npcs == [(6, 6, 1)]  # offscreen NPC strictly excluded
    assert obs.connections == {"N": 0x0C}
    assert obs.in_battle is False
    assert obs.party_count == 1
    assert obs.party_fainted is False
    assert not hasattr(obs, "party_injured")
    assert not hasattr(PokemonRedEnv, "execute_battle_action")
    assert obs.party_hp_ratio == pytest.approx(0.4)
    assert obs.has_potion is True
    assert obs.potion_count == 2
    assert obs.battle_potion_slot == 0
    assert bool(obs.bag_presence_mask[ITEM_POTION]) is True
    assert obs.bag_hash != 0
    assert obs.badges_mask == 0x01
    assert obs.badge_count == 1

    # Raw button presses 0..5 -> up, down, left, right, a, b
    for idx in range(6):
        env.press_raw_button(idx, hold_frames=6, settle_frames=16)
    assert mock.button_calls == [
        ("up", 6),
        ("down", 6),
        ("left", 6),
        ("right", 6),
        ("a", 6),
        ("b", 6),
    ]
    assert mock.tick_calls == [(22, True)] * 6
    with pytest.raises(ValueError, match="Invalid raw button_idx"):
        env.press_raw_button(6)


def test_read_observation_ablation_hide_walkable_and_hide_warp_dest() -> None:
    mock = MockPyBoy()
    mem = mock.memory
    mem[CUR_MAP_ADDR] = 0x00
    mem[MAP_HEIGHT_ADDR] = 9
    mem[MAP_WIDTH_ADDR] = 10
    mem[MAP_CONNECTIONS_ADDR] = 0x08  # North connection -> 0x0C
    mem[MAP_CONN_NORTH_ADDR] = 0x0C
    mem[PLAYER_X_ADDR] = 5
    mem[PLAYER_Y_ADDR] = 6

    # Make entire collision map solid walls (all 0)
    mock._collision_map = np.zeros((18, 20), dtype=np.uint32)

    # 2 warps: one inside 9x10 viewport (5, 5 -> 0x25), one outside viewport (12, 11 -> 0x28)
    mem[NUM_WARPS_ADDR] = 2
    mem[WARP_ENTRIES_ADDR + 0] = 5  # y
    mem[WARP_ENTRIES_ADDR + 1] = 5  # x
    mem[WARP_ENTRIES_ADDR + 2] = 0
    mem[WARP_ENTRIES_ADDR + 3] = 0x25
    mem[WARP_ENTRIES_ADDR + 4] = 11  # y
    mem[WARP_ENTRIES_ADDR + 5] = 12  # x
    mem[WARP_ENTRIES_ADDR + 6] = 1
    mem[WARP_ENTRIES_ADDR + 7] = 0x28

    # Party with 2 mons to verify raw party_hp_ratio
    mem[PARTY_COUNT_ADDR] = 2
    _write_party_mon(mem, 0, species_id=0xB1, level=5, hp=4, max_hp=20, moves=(33, 0, 0, 0))
    _write_party_mon(mem, 1, species_id=0x24, level=5, hp=20, max_hp=20, moves=(33, 0, 0, 0))

    # Default env sees walls and dest_map, plus strictly local visible_warp_coords
    env_default = PokemonRedEnv(pyboy_instance=mock)
    obs_norm = env_default.read_observation()
    assert int(obs_norm.local_walkable.sum()) == 1  # only player's own (4, 4) tile
    assert obs_norm.visible_warp_coords == [(5, 5)]
    assert [w.dest_map for w in obs_norm.warps] == [0x25, 0x28]
    assert obs_norm.connections == {"N": 0x0C}
    assert obs_norm.party_hp_ratio == pytest.approx(0.6)

    # Per-call hide_walkable + hide_warp_dest ablation
    obs_blind = env_default.read_observation(hide_walkable=True, hide_warp_dest=True)
    assert bool(obs_blind.local_walkable.all()) is True
    assert obs_blind.local_walkable.shape == (9, 10)
    assert [w.dest_map for w in obs_blind.warps] == [-1, -1]
    assert obs_blind.connections == {"N": -1}
    assert obs_blind.is_indoor is False
    assert obs_blind.visible_warp_coords == [(5, 5)]

    # Constructor-level hide_walkable + hide_warp_dest ablation
    env_blind = PokemonRedEnv(pyboy_instance=mock, hide_walkable=True, hide_warp_dest=True)
    obs_blind2 = env_blind.read_observation()
    assert bool(obs_blind2.local_walkable.all()) is True
    assert [w.dest_map for w in obs_blind2.warps] == [-1, -1]
    assert obs_blind2.connections == {"N": -1}
    assert obs_blind2.is_indoor is False
    assert obs_blind2.visible_warp_coords == [(5, 5)]


@pytest.mark.parametrize(
    ("rom_path", "state_path"),
    [
        (Path("roms/pokemon_red.gb"), Path("states/reds_house_2f.state")),
        (Path("roms/pokemon_blue.gb"), Path("states/blue_reds_house_2f.state")),
    ],
)
def test_real_rom_read_observation_and_press_raw_button_battle(
    rom_path: Path,
    state_path: Path,
) -> None:
    if not (rom_path.is_file() and state_path.is_file()):
        pytest.skip(f"ROM or state missing: {rom_path} / {state_path}")

    with PokemonRedEnv(rom_path, window="null", sound=False) as env:
        env.load_checkpoint(state_path)

        # 1. Overworld facing direction 0xC109 via press_raw_button(0..3)
        for btn_idx in range(4):
            env.press_raw_button(btn_idx)
            obs_dir = env.read_observation()
            assert obs_dir.facing_onehot[btn_idx] == 1.0
            assert float(obs_dir.facing_onehot.sum()) == 1.0

        # 2. Live wild battle driven 100% via read_observation() + press_raw_button()
        env.pyboy.game_wrapper.add_pokemon(
            "SQUIRTLE",
            level=5,
            hp=10,
            max_hp=20,
            moves=["TACKLE", "TAIL_WHIP", "BUBBLE", "WATER_GUN"],
        )
        env.pyboy.game_wrapper.set_inventory({"POTION": 2})
        env.pyboy.game_wrapper.start_wild_battle("PIDGEY", level=3)
        env.tick(10, render=True)

        # Advance intro text using ONLY raw B (5) until battle_main_menu is True
        obs = env.read_observation()
        for _ in range(60):
            if obs.battle_main_menu:
                break
            env.press_raw_button(5)
            obs = env.read_observation()

        assert obs.in_battle is True
        assert obs.battle_main_menu is True
        assert obs.battle_move_menu is False
        assert (obs.battle_menu_row, obs.battle_menu_col) == (0, 0)  # FIGHT
        assert obs.move_names == ("TACKLE", "TAIL WHIP", "BUBBLE", "WATER GUN")
        assert obs.move_powers == (35, 0, 20, 40)
        assert obs.move_types == (0x00, 0x00, 0x15, 0x15)
        assert obs.has_potion is True
        assert obs.battle_potion_slot == 0

        # Navigate all 4 main battle menu slots via raw D-pad: RIGHT->PKMN, DOWN->RUN, LEFT->ITEM, UP->FIGHT
        for raw_btn, exp_rc in ((3, (0, 1)), (1, (1, 1)), (2, (1, 0)), (0, (0, 0))):
            env.press_raw_button(raw_btn)
            obs = env.read_observation()
            assert obs.battle_main_menu is True
            assert (obs.battle_menu_row, obs.battle_menu_col) == exp_rc

        # Enter Move Select Menu with raw A (4) and walk cursor 0 -> 1 -> 2 -> 3
        env.press_raw_button(4)
        obs = env.read_observation()
        assert obs.battle_main_menu is False
        assert obs.battle_move_menu is True
        assert obs.battle_move_cursor == 0

        for expected_slot in (1, 2, 3):
            env.press_raw_button(1)  # raw DOWN
            obs = env.read_observation()
            assert obs.battle_move_menu is True
            assert obs.battle_move_cursor == expected_slot

        # Select Move 3 (WATER GUN) with raw A (4); immediately verify move_menu becomes False!
        env.press_raw_button(4)
        obs_anim = env.read_observation()
        assert obs_anim.battle_move_menu is False

        # Finish turn with raw B (5) until back at main menu or battle won
        for _ in range(60):
            obs = env.read_observation()
            if (not obs.in_battle) or obs.battle_main_menu:
                break
            env.press_raw_button(5)

        assert obs.move_pps[3] == 34  # WATER GUN used once
        assert obs.enemy_hp < obs.enemy_max_hp
