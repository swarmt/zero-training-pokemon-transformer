"""Pokémon Red (US) WRAM address map and pure state-extraction helpers.

All addresses follow the official ``pret/pokered`` disassembly for Pokémon Red (US).
Every helper accepts any indexable ``memory`` object (``mem[addr] -> int``), including
PyBoy v2.9+ ``PyBoyMemoryView`` and plain ``bytearray``/``bytes`` buffers for unit tests.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Core Pokémon Red (US) WRAM addresses
# ---------------------------------------------------------------------------

CUR_MAP_ADDR = 0xD35E  # wCurMap
PLAYER_Y_ADDR = 0xD361  # wYCoord (metatile Y in current map)
PLAYER_X_ADDR = 0xD362  # wXCoord (metatile X in current map)
IS_IN_BATTLE_ADDR = 0xD057  # wIsInBattle: 0=overworld, 1=wild, 2=trainer
BADGES_ADDR = 0xD356  # wObtainedBadges bitmask (bit 0=Boulder .. bit 7=Earth)

PARTY_COUNT_ADDR = 0xD163  # wPartyCount (0..6)
PARTY_SPECIES_ADDR = 0xD164  # wPartySpecies (6 bytes + 0xFF sentinel)
PARTY_MONS_BASE_ADDR = 0xD16B  # wPartyMon1 (6 structs, stride 0x2C = 44 bytes)
PARTY_MAX_COUNT = 6
PARTY_MON_STRIDE = 0x2C
PARTY_MON_SPECIES_OFFSET = 0x00
PARTY_MON_HP_OFFSET = 0x01  # u16 big-endian (+0x01..+0x02)
PARTY_MON_MOVES_OFFSET = 0x08  # 4 move IDs (+0x08..+0x0B)
PARTY_MON_LEVEL_OFFSET = 0x21  # u8 actual party level
PARTY_MON_MAX_HP_OFFSET = 0x22  # u16 big-endian (+0x22..+0x23)

# Map, tileset, tilemap, sprite, and UI addresses
MAP_TILESET_ADDR = 0xD367  # wCurMapTileset
MAP_HEIGHT_ADDR = 0xD368  # wCurMapHeight (in 2x2-metatile blocks)
MAP_WIDTH_ADDR = 0xD369  # wCurMapWidth (in 2x2-metatile blocks)
TILESET_BANK_ADDR = 0xD52B  # wTilesetBank
TILESET_COLLISION_PTR_ADDR = 0xD530  # wTilesetCollisionPtr (u16 LE pointer into ROM0)
GRASS_TILE_ADDR = 0xD535  # wGrassTile (0xFF if none)
TILESET_TYPE_ADDR = 0xFFD7  # hTilesetType (0=indoor, 1=cave, 2=outdoor)

TILEMAP_ADDR = 0xC3A0  # wTileMap (18x20 = 360 bytes of 8x8 screen tiles)
TILEMAP_ROWS = 18
TILEMAP_COLS = 20

SPRITE_STATE_DATA1_ADDR = 0xC100  # wSpriteStateData1 (16 slots x 0x10 bytes)
SPRITE_STATE_DATA2_ADDR = 0xC200  # wSpriteStateData2 (16 slots x 0x10 bytes)
SPRITE_SLOT_STRIDE = 0x10
SPRITE_COUNT = 16
PLAYER_DIRECTION_ADDR = 0xC109  # Player sprite facing direction (0=D, 4=U, 8=L, 12=R)

TEXT_BOX_ID_ADDR = 0xD125  # wTextBoxID
JOY_DISABLED_ADDR = 0xD730  # wd730 (bit 5 = simulated joypad / input lock)

# ---------------------------------------------------------------------------
# Named constants
# ---------------------------------------------------------------------------

MAP_NAMES: dict[int, str] = {
    0x00: "Pallet Town",
    0x01: "Viridian City",
    0x02: "Pewter City",
    0x03: "Cerulean City",
    0x04: "Lavender Town",
    0x05: "Vermilion City",
    0x06: "Celadon City",
    0x07: "Fuchsia City",
    0x08: "Cinnabar Island",
    0x09: "Indigo Plateau",
    0x0A: "Saffron City",
    0x0C: "Route 1",
    0x0D: "Route 2",
    0x0E: "Route 3",
    0x0F: "Route 4",
    0x10: "Route 5",
    0x11: "Route 6",
    0x12: "Route 7",
    0x13: "Route 8",
    0x14: "Route 9",
    0x15: "Route 10",
    0x16: "Route 11",
    0x17: "Route 12",
    0x18: "Route 13",
    0x19: "Route 14",
    0x1A: "Route 15",
    0x1B: "Route 16",
    0x1C: "Route 17",
    0x1D: "Route 18",
    0x1E: "Route 19",
    0x1F: "Route 20",
    0x20: "Route 21",
    0x21: "Route 22",
    0x22: "Route 23",
    0x23: "Route 24",
    0x24: "Route 25",
    0x25: "Player's House 1F",
    0x26: "Player's House 2F",
    0x27: "Rival's House",
    0x28: "Oak's Lab",
    0x29: "Viridian Pokecenter",
    0x2A: "Viridian Mart",
    0x2B: "Viridian School House",
    0x2C: "Viridian Nickname House",
    0x2D: "Viridian Gym",
    0x2E: "Diglett's Cave (Route 2)",
    0x2F: "Viridian Forest North Gate",
    0x30: "Route 2 Trade House",
    0x31: "Route 2 Gate",
    0x32: "Viridian Forest South Gate",
    0x33: "Viridian Forest",
    0x34: "Pewter Museum 1F",
    0x35: "Pewter Museum 2F",
    0x36: "Pewter Gym",
    0x37: "Pewter Nidoran House",
    0x38: "Pewter Mart",
    0x39: "Pewter Speech House",
    0x3A: "Pewter Pokecenter",
    0x3B: "Mt. Moon 1F",
    0x3C: "Mt. Moon B1F",
    0x3D: "Mt. Moon B2F",
    0x40: "Cerulean Pokecenter",
    0x41: "Cerulean Gym",
    0x42: "Bike Shop",
    0x43: "Cerulean Mart",
    0x44: "Mt. Moon Pokecenter",
}

BADGE_NAMES: tuple[str, ...] = (
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)


class BattleMode(IntEnum):
    """Pokémon Red battle state encoded in ``wIsInBattle`` (0xD057)."""

    OVERWORLD = 0
    WILD = 1
    TRAINER = 2


@dataclass(frozen=True)
class PartyPokemon:
    """Decoded party member entry from ``wPartyMon1``..``wPartyMon6``."""

    species_id: int
    level: int
    hp: int
    max_hp: int
    move_ids: tuple[int, int, int, int]


@dataclass
class GameState:
    """Structured snapshot of Pokémon Red WRAM + local metatile collision grid."""

    map_id: int
    map_name: str
    player_x: int
    player_y: int
    battle_mode: BattleMode
    badges_mask: int
    badge_count: int
    party_count: int
    party: list[PartyPokemon]
    local_walkable: np.ndarray
    local_player_xy: tuple[int, int]


# ---------------------------------------------------------------------------
# Pure memory readers & decoding helpers
# ---------------------------------------------------------------------------


def read_u16_be(mem: Any, addr: int) -> int:
    """Read an unsigned 16-bit big-endian integer from ``mem[addr:addr+2]``."""
    hi = int(mem[addr]) & 0xFF
    lo = int(mem[addr + 1]) & 0xFF
    return (hi << 8) | lo


def read_u16_le(mem: Any, addr: int) -> int:
    """Read an unsigned 16-bit little-endian integer from ``mem[addr:addr+2]``."""
    lo = int(mem[addr]) & 0xFF
    hi = int(mem[addr + 1]) & 0xFF
    return (hi << 8) | lo


def decode_badges(mask: int) -> list[str]:
    """Return ordered list of obtained Kanto badge names from the 8-bit bitmask."""
    mask_u8 = int(mask) & 0xFF
    return [name for bit, name in enumerate(BADGE_NAMES) if mask_u8 & (1 << bit)]


def read_party(mem: Any) -> list[PartyPokemon]:
    """Decode active party Pokémon from ``wPartyCount`` and ``wPartyMon1..6``."""
    raw_count = int(mem[PARTY_COUNT_ADDR]) & 0xFF
    count = min(raw_count, PARTY_MAX_COUNT)
    party: list[PartyPokemon] = []
    for idx in range(count):
        base = PARTY_MONS_BASE_ADDR + idx * PARTY_MON_STRIDE
        species_id = int(mem[base + PARTY_MON_SPECIES_OFFSET]) & 0xFF
        hp = read_u16_be(mem, base + PARTY_MON_HP_OFFSET)
        move_ids = (
            int(mem[base + PARTY_MON_MOVES_OFFSET]) & 0xFF,
            int(mem[base + PARTY_MON_MOVES_OFFSET + 1]) & 0xFF,
            int(mem[base + PARTY_MON_MOVES_OFFSET + 2]) & 0xFF,
            int(mem[base + PARTY_MON_MOVES_OFFSET + 3]) & 0xFF,
        )
        level = int(mem[base + PARTY_MON_LEVEL_OFFSET]) & 0xFF
        max_hp = read_u16_be(mem, base + PARTY_MON_MAX_HP_OFFSET)
        party.append(
            PartyPokemon(
                species_id=species_id,
                level=level,
                hp=hp,
                max_hp=max_hp,
                move_ids=move_ids,
            )
        )
    return party


def read_passable_tiles(mem: Any, max_entries: int = 0x180) -> set[int]:
    """Read the active tileset's passable 8x8 tile IDs from ``wTilesetCollisionPtr``.

    Pokémon Red stores the passable tile list as a ``0xFF``-terminated byte array
    in ROM0 pointed to by ``wTilesetCollisionPtr`` (``0xD530`` little-endian).
    When outdoors/caves (``hTilesetType > 0``), ``wGrassTile`` (``0xD535``) is also
    passable unless set to ``0xFF``.
    """
    passable: set[int] = set()
    collision_ptr = read_u16_le(mem, TILESET_COLLISION_PTR_ADDR)
    if collision_ptr == 0:
        return passable

    tileset_type = int(mem[TILESET_TYPE_ADDR]) & 0xFF
    if tileset_type > 0:
        grass_tile = int(mem[GRASS_TILE_ADDR]) & 0xFF
        if grass_tile != 0xFF:
            passable.add(grass_tile)

    for offset in range(max_entries):
        addr = collision_ptr + offset
        if addr > 0xFFFF:
            break
        tile_id = int(mem[addr]) & 0xFF
        if tile_id == 0xFF:
            break
        passable.add(tile_id)
    return passable


def read_wram_tilemap(mem: Any) -> np.ndarray:
    """Read the 18x20 screen tilemap from WRAM ``wTileMap`` (``0xC3A0``)."""
    data = mem[TILEMAP_ADDR : TILEMAP_ADDR + TILEMAP_ROWS * TILEMAP_COLS]
    return np.asarray(data, dtype=np.uint8).reshape(TILEMAP_ROWS, TILEMAP_COLS)


def extract_walkable_from_tilemap(
    tilemap_18x20: np.ndarray,
    passable_tiles: Iterable[int],
) -> np.ndarray:
    """Convert an ``(18, 20)`` 8x8-tile screen map into a ``(9, 10)`` bool walkable grid.

    Matches Pokémon Red's Gen 1 ``CheckTilePassable`` routine by sampling the
    bottom-left 8x8 tile ``(2 * r + 1, 2 * c)`` of every 16x16 metatile cell.
    """
    tilemap = np.asarray(tilemap_18x20)
    if tilemap.shape != (TILEMAP_ROWS, TILEMAP_COLS):
        raise ValueError(
            f"Expected tilemap of shape ({TILEMAP_ROWS}, {TILEMAP_COLS}), got {tilemap.shape}"
        )
    passable_set = {int(t) for t in passable_tiles}
    if not passable_set:
        return np.zeros((TILEMAP_ROWS // 2, TILEMAP_COLS // 2), dtype=bool)

    bottom_left = tilemap[1:TILEMAP_ROWS:2, 0:TILEMAP_COLS:2]
    return np.isin(bottom_left, list(passable_set)).astype(bool, copy=False)


def read_npc_local_positions(
    mem: Any,
    player_x: int,
    player_y: int,
    local_player_xy: tuple[int, int] = (4, 4),
    grid_shape: tuple[int, int] = (9, 10),
) -> list[tuple[int, int]]:
    """Return ``(local_x, local_y)`` grid coordinates of active visible NPCs.

    Inspects ``wSpriteStateData1`` (``0xC100``) and ``wSpriteStateData2`` (``0xC200``)
    for sprite slots ``1..15`` (slot ``0`` is the player). A sprite slot is treated
    as an active visible obstacle when ``picture_id != 0`` and ``image_index != 0xFF``.
    """
    grid_h, grid_w = grid_shape
    px_local, py_local = local_player_xy
    positions: list[tuple[int, int]] = []

    for slot in range(1, SPRITE_COUNT):
        base1 = SPRITE_STATE_DATA1_ADDR + slot * SPRITE_SLOT_STRIDE
        picture_id = int(mem[base1 + 0x00]) & 0xFF
        if picture_id == 0:
            continue
        image_index = int(mem[base1 + 0x02]) & 0xFF
        if image_index == 0xFF:
            continue

        base2 = SPRITE_STATE_DATA2_ADDR + slot * SPRITE_SLOT_STRIDE
        map_y = int(mem[base2 + 0x04]) & 0xFF
        map_x = int(mem[base2 + 0x05]) & 0xFF

        if map_y != 0 or map_x != 0:
            # wSpriteStateData2 stores map coords with a +4 border offset relative to wYCoord/wXCoord.
            local_y = py_local + (map_y - 4 - player_y)
            local_x = px_local + (map_x - 4 - player_x)
        else:
            # Fallback to wSpriteStateData1 screen pixel coordinates (Y has a -4px sprite offset).
            y_px = int(mem[base1 + 0x04]) & 0xFF
            x_px = int(mem[base1 + 0x06]) & 0xFF
            local_y = ((y_px + 4) & 0xFF) // 16
            local_x = x_px // 16

        if 0 <= local_y < grid_h and 0 <= local_x < grid_w and (local_x, local_y) != local_player_xy:
            positions.append((local_x, local_y))

    return positions


def read_ram_state(
    mem: Any,
    local_walkable: np.ndarray | None = None,
    local_player_xy: tuple[int, int] = (4, 4),
) -> GameState:
    """Extract a complete ``GameState`` snapshot from WRAM."""
    map_id = int(mem[CUR_MAP_ADDR]) & 0xFF
    map_name = MAP_NAMES.get(map_id, f"Map 0x{map_id:02X}")
    player_y = int(mem[PLAYER_Y_ADDR]) & 0xFF
    player_x = int(mem[PLAYER_X_ADDR]) & 0xFF

    raw_battle = int(mem[IS_IN_BATTLE_ADDR]) & 0xFF
    if raw_battle == int(BattleMode.WILD):
        battle_mode = BattleMode.WILD
    elif raw_battle == int(BattleMode.TRAINER):
        battle_mode = BattleMode.TRAINER
    else:
        battle_mode = BattleMode.OVERWORLD

    badges_mask = int(mem[BADGES_ADDR]) & 0xFF
    badge_count = badges_mask.bit_count()

    party = read_party(mem)
    party_count = len(party)

    if local_walkable is None:
        walkable = np.ones((TILEMAP_ROWS // 2, TILEMAP_COLS // 2), dtype=bool)
    else:
        walkable = np.asarray(local_walkable, dtype=bool)

    return GameState(
        map_id=map_id,
        map_name=map_name,
        player_x=player_x,
        player_y=player_y,
        battle_mode=battle_mode,
        badges_mask=badges_mask,
        badge_count=badge_count,
        party_count=party_count,
        party=party,
        local_walkable=walkable,
        local_player_xy=local_player_xy,
    )
