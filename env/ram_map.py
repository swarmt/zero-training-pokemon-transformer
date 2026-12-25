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
OVERWORLD_MAP_ADDR = 0xC6E8  # wOverworldMap: (H_blocks + 6) x (W_blocks + 6) padded block IDs
TILESET_BANK_ADDR = 0xD52B  # wTilesetBank
TILESET_BLOCKS_PTR_ADDR = 0xD52C  # wTilesetBlocksPtr (u16 LE pointer into wTilesetBank)
TILESET_COLLISION_PTR_ADDR = 0xD530  # wTilesetCollisionPtr (u16 LE pointer into ROM0)
GRASS_TILE_ADDR = 0xD535  # wGrassTile (0xFF if none)
TILESET_TYPE_ADDR = 0xFFD7  # hTilesetType (0=indoor, 1=cave, 2=outdoor)
MISSABLE_OBJECT_FLAGS_ADDR = 0xD5A6  # wMissableObjectFlags bitfield (1=hidden/collected)
MISSABLE_OBJECT_LIST_ADDR = 0xD5CE  # wMissableObjectList: (sprite_id, obj_idx) pairs + 0xFF

TILEMAP_ADDR = 0xC3A0  # wTileMap (18x20 = 360 bytes of 8x8 screen tiles)
TILEMAP_ROWS = 18
TILEMAP_COLS = 20

SPRITE_STATE_DATA1_ADDR = 0xC100  # wSpriteStateData1 (16 slots x 0x10 bytes)
SPRITE_STATE_DATA2_ADDR = 0xC200  # wSpriteStateData2 (16 slots x 0x10 bytes)
SPRITE_SLOT_STRIDE = 0x10
SPRITE_COUNT = 16
PLAYER_DIRECTION_ADDR = 0xC109  # Player sprite facing direction (0=D, 4=U, 8=L, 12=R)

TEXT_BOX_ID_ADDR = 0xD125  # wTextBoxID (retains last drawn ID; not cleared on close)
JOY_DISABLED_ADDR = 0xD730  # wd730 (bit 0=NPC move, bit 5=joy lock, bit 6=fast text, bit 7=sim joy)
JOY_IGNORE_ADDR = 0xCD6B  # wJoyIgnore (nonzero when joypad input is ignored during text/cutscene)
FONT_LOADED_ADDR = 0xCFC4  # wFontLoaded (bit 0 = text font loaded over overworld tiles)

TOP_MENU_ITEM_Y_ADDR = 0xCC24  # wTopMenuItemY
TOP_MENU_ITEM_X_ADDR = 0xCC25  # wTopMenuItemX
CUR_MENU_ITEM_ADDR = 0xCC26  # wCurrentMenuItem
PLAYER_MON_NUMBER_ADDR = 0xCC2F  # wPlayerMonNumber (active party index in battle, 0..5)

PLAYER_STARTER_ADDR = 0xD717  # wPlayerStarter
EVENT_FLAGS_ADDR = 0xD747  # wEventFlags bitfield

# Bag items
NUM_BAG_ITEMS_ADDR = 0xD31D  # wNumBagItems
BAG_ITEMS_ADDR = 0xD31E  # wBagItems: (item_id, qty) pairs terminated by 0xFF
BAG_MAX_ITEMS = 20
ITEM_SUPER_POTION = 0x13
ITEM_POTION = 0x14
ITEM_OAKS_PARCEL = 0x46

# Active player battle mon (wBattleMon)
BATTLE_MON_SPECIES_ADDR = 0xD014
BATTLE_MON_HP_ADDR = 0xD015  # u16 big-endian
BATTLE_MON_TYPE1_ADDR = 0xD019
BATTLE_MON_TYPE2_ADDR = 0xD01A
BATTLE_MON_MOVES_ADDR = 0xD01C  # 4 move IDs
BATTLE_MON_LEVEL_ADDR = 0xD022
BATTLE_MON_MAX_HP_ADDR = 0xD023  # u16 big-endian
BATTLE_MON_PP_ADDR = 0xD02D  # 4 PP bytes (low 6 bits: & 0x3F)

# Active enemy battle mon (wEnemyMon)
ENEMY_MON_SPECIES_ADDR = 0xCFE5
ENEMY_MON_HP_ADDR = 0xCFE6  # u16 big-endian
ENEMY_MON_TYPE1_ADDR = 0xCFEA
ENEMY_MON_TYPE2_ADDR = 0xCFEB
ENEMY_MON_LEVEL_ADDR = 0xCFF3
ENEMY_MON_MAX_HP_ADDR = 0xCFF4  # u16 big-endian

# Gen 1 UI text box border tile IDs in wTileMap (0xC3A0)
_TEXTBOX_TL = 0x79
_TEXTBOX_TR = 0x7B
_TEXTBOX_BL = 0x7D
_TEXTBOX_BR = 0x7E

# Gen 1 internal RAM type IDs -> canonical name and compact 0..14 index (matches BattleMLP)
GEN1_RAM_TYPE_TO_NAME: dict[int, str] = {
    0x00: "NORMAL",
    0x01: "FIGHTING",
    0x02: "FLYING",
    0x03: "POISON",
    0x04: "GROUND",
    0x05: "ROCK",
    0x07: "BUG",
    0x08: "GHOST",
    0x14: "FIRE",
    0x15: "WATER",
    0x16: "GRASS",
    0x17: "ELECTRIC",
    0x18: "PSYCHIC",
    0x19: "ICE",
    0x1A: "DRAGON",
}

GEN1_RAM_TYPE_TO_INDEX: dict[int, int] = {
    0x00: 0,  # NORMAL
    0x01: 1,  # FIGHTING
    0x02: 2,  # FLYING
    0x03: 3,  # POISON
    0x04: 4,  # GROUND
    0x05: 5,  # ROCK
    0x07: 6,  # BUG
    0x08: 7,  # GHOST
    0x14: 8,  # FIRE
    0x15: 9,  # WATER
    0x16: 10,  # GRASS
    0x17: 11,  # ELECTRIC
    0x18: 12,  # PSYCHIC
    0x19: 13,  # ICE
    0x1A: 14,  # DRAGON
}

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
    """Structured snapshot of Pokémon Red WRAM + local/full metatile collision grids."""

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
    full_map_walkable: np.ndarray | None = None


@dataclass(frozen=True)
class BattleState:
    """Active Pokémon Red battle state decoded from ``wBattleMon`` / ``wEnemyMon`` / bag WRAM."""

    battle_mode: BattleMode
    player_species: int
    player_level: int
    player_hp: int
    player_max_hp: int
    player_types: tuple[int, int]
    player_moves: tuple[int, int, int, int]
    player_pps: tuple[int, int, int, int]
    enemy_species: int
    enemy_level: int
    enemy_hp: int
    enemy_max_hp: int
    enemy_types: tuple[int, int]
    has_potion: bool
    potion_count: int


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


def read_event_flag(mem: Any, flag_bit: int) -> bool:
    """Return True if story event flag ``flag_bit`` is set in ``wEventFlags`` (``0xD747``)."""
    if flag_bit < 0:
        raise ValueError(f"flag_bit must be non-negative, got {flag_bit}")
    byte_val = int(mem[EVENT_FLAGS_ADDR + flag_bit // 8]) & 0xFF
    return bool(byte_val & (1 << (flag_bit % 8)))


def read_bag_items(mem: Any) -> list[tuple[int, int]]:
    """Return ``[(item_id, quantity), ...]`` currently in the player's bag."""
    raw_count = int(mem[NUM_BAG_ITEMS_ADDR]) & 0xFF
    count = min(raw_count, BAG_MAX_ITEMS)
    items: list[tuple[int, int]] = []
    for idx in range(count):
        addr = BAG_ITEMS_ADDR + 2 * idx
        item_id = int(mem[addr]) & 0xFF
        if item_id in (0x00, 0xFF):
            break
        qty = int(mem[addr + 1]) & 0xFF
        items.append((item_id, qty))
    return items


def read_battle_mode(mem: Any) -> BattleMode:
    """Decode ``wIsInBattle`` (``0xD057``) into ``BattleMode`` safely."""
    raw_battle = int(mem[IS_IN_BATTLE_ADDR]) & 0xFF
    if raw_battle == int(BattleMode.WILD):
        return BattleMode.WILD
    if raw_battle == int(BattleMode.TRAINER):
        return BattleMode.TRAINER
    return BattleMode.OVERWORLD


def read_battle_state(mem: Any) -> BattleState:
    """Decode active player/enemy battle mon WRAM and bag potion availability."""
    battle_mode = read_battle_mode(mem)

    player_species = int(mem[BATTLE_MON_SPECIES_ADDR]) & 0xFF
    player_hp = read_u16_be(mem, BATTLE_MON_HP_ADDR)
    player_types = (
        int(mem[BATTLE_MON_TYPE1_ADDR]) & 0xFF,
        int(mem[BATTLE_MON_TYPE2_ADDR]) & 0xFF,
    )
    player_moves = (
        int(mem[BATTLE_MON_MOVES_ADDR]) & 0xFF,
        int(mem[BATTLE_MON_MOVES_ADDR + 1]) & 0xFF,
        int(mem[BATTLE_MON_MOVES_ADDR + 2]) & 0xFF,
        int(mem[BATTLE_MON_MOVES_ADDR + 3]) & 0xFF,
    )
    player_level = int(mem[BATTLE_MON_LEVEL_ADDR]) & 0xFF
    player_max_hp = read_u16_be(mem, BATTLE_MON_MAX_HP_ADDR)
    player_pps = (
        int(mem[BATTLE_MON_PP_ADDR]) & 0x3F,
        int(mem[BATTLE_MON_PP_ADDR + 1]) & 0x3F,
        int(mem[BATTLE_MON_PP_ADDR + 2]) & 0x3F,
        int(mem[BATTLE_MON_PP_ADDR + 3]) & 0x3F,
    )

    enemy_species = int(mem[ENEMY_MON_SPECIES_ADDR]) & 0xFF
    enemy_hp = read_u16_be(mem, ENEMY_MON_HP_ADDR)
    enemy_types = (
        int(mem[ENEMY_MON_TYPE1_ADDR]) & 0xFF,
        int(mem[ENEMY_MON_TYPE2_ADDR]) & 0xFF,
    )
    enemy_level = int(mem[ENEMY_MON_LEVEL_ADDR]) & 0xFF
    enemy_max_hp = read_u16_be(mem, ENEMY_MON_MAX_HP_ADDR)

    bag = read_bag_items(mem)
    potion_count = sum(qty for item_id, qty in bag if item_id == ITEM_POTION)

    return BattleState(
        battle_mode=battle_mode,
        player_species=player_species,
        player_level=player_level,
        player_hp=player_hp,
        player_max_hp=player_max_hp,
        player_types=player_types,
        player_moves=player_moves,
        player_pps=player_pps,
        enemy_species=enemy_species,
        enemy_level=enemy_level,
        enemy_hp=enemy_hp,
        enemy_max_hp=enemy_max_hp,
        enemy_types=enemy_types,
        has_potion=potion_count > 0,
        potion_count=potion_count,
    )


def is_dialogue_active(mem: Any) -> bool:
    """Return True when a dialogue box, menu overlay, or scripted cutscene is active.

    Verified empirically on Pokémon Red (US):
    - ``wJoyIgnore`` (``0xCD6B``) is nonzero during text boxes and cutscenes.
    - ``wd730`` (``0xD730``) bits 0 (NPC script move), 5 (joypad lock), or 7 (simulated
      joypad) are set during scripted movement/cutscenes (bit 6 is fast-text and ignored).
    - ``wFontLoaded`` (``0xCFC4``) bit 0 is set while the text font is loaded.
    - ``wTileMap`` (``0xC3A0``) bottom text box has corners ``0x79/0x7B`` on row 12 and
      ``0x7D/0x7E`` on row 17.
    Note: ``wTextBoxID`` (``0xD125``) retains its last value in free overworld and is
    intentionally not treated as a standalone active-dialogue indicator.
    """
    if (int(mem[JOY_IGNORE_ADDR]) & 0xFF) != 0:
        return True
    if (int(mem[JOY_DISABLED_ADDR]) & 0xA1) != 0:
        return True
    if (int(mem[FONT_LOADED_ADDR]) & 0x01) != 0:
        return True

    # Bottom 6-row dialogue box corners at (12,0), (12,19), (17,0), (17,19)
    tl = int(mem[TILEMAP_ADDR + 12 * TILEMAP_COLS + 0]) & 0xFF
    tr = int(mem[TILEMAP_ADDR + 12 * TILEMAP_COLS + 19]) & 0xFF
    bl = int(mem[TILEMAP_ADDR + 17 * TILEMAP_COLS + 0]) & 0xFF
    br = int(mem[TILEMAP_ADDR + 17 * TILEMAP_COLS + 19]) & 0xFF
    return tl == _TEXTBOX_TL and tr == _TEXTBOX_TR and bl == _TEXTBOX_BL and br == _TEXTBOX_BR


def is_battle_main_menu(mem: Any) -> bool:
    """Return True when the ``FIGHT / PKMN / ITEM / RUN`` battle action menu is awaiting input."""
    if read_battle_mode(mem) == BattleMode.OVERWORLD:
        return False
    top_y = int(mem[TOP_MENU_ITEM_Y_ADDR]) & 0xFF
    top_x = int(mem[TOP_MENU_ITEM_X_ADDR]) & 0xFF
    box_tl = int(mem[TILEMAP_ADDR + 12 * TILEMAP_COLS + 8]) & 0xFF
    return top_y == 14 and top_x == 9 and box_tl == _TEXTBOX_TL


def _read_banked_byte(mem: Any, bank: int, addr: int) -> int:
    """Read one byte from ``(bank, addr)`` on PyBoyMemoryView, or flat ``mem[addr]`` on bytearrays."""
    try:
        return int(mem[bank, addr]) & 0xFF
    except TypeError:
        return int(mem[addr]) & 0xFF


def read_hidden_sprite_slots(mem: Any) -> set[int]:
    """Return sprite slot IDs (``1..15``) currently hidden in ``wMissableObjectFlags``."""
    hidden: set[int] = set()
    for idx in range(32):
        sprite_id = int(mem[MISSABLE_OBJECT_LIST_ADDR + 2 * idx]) & 0xFF
        if sprite_id in (0x00, 0xFF):
            break
        obj_idx = int(mem[MISSABLE_OBJECT_LIST_ADDR + 2 * idx + 1]) & 0xFF
        flag_byte = int(mem[MISSABLE_OBJECT_FLAGS_ADDR + (obj_idx // 8)]) & 0xFF
        if flag_byte & (1 << (obj_idx % 8)):
            hidden.add(sprite_id)
    return hidden


def read_full_map_walkable(mem: Any) -> np.ndarray:
    """Extract the full-map ``(2 * H_blocks, 2 * W_blocks)`` bool walkability grid from WRAM + ROM.

    Reads ``wOverworldMap`` (``0xC6E8``, padded by 3 blocks on all four sides), expands
    each 4x4-tile block via ``wTilesetBank`` (``0xD52B``) and ``wTilesetBlocksPtr``
    (``0xD52C``), samples the bottom-left 8x8 tile (block byte offsets ``4, 6, 12, 14``)
    of each 2x2 metatile against ``read_passable_tiles(mem)``, overlays all active
    non-hidden NPC sprites from ``wSpriteStateData1``/``2``, and forces the player's
    current tile ``(player_x, player_y)`` to ``True``.

    Returns an empty ``(0, 0)`` bool array if map dimensions or tileset pointers are
    uninitialized (e.g., on minimal mocks or title screens).
    """
    h_blocks = int(mem[MAP_HEIGHT_ADDR]) & 0xFF
    w_blocks = int(mem[MAP_WIDTH_ADDR]) & 0xFF
    if h_blocks == 0 or w_blocks == 0:
        return np.zeros((0, 0), dtype=bool)

    blocks_ptr = read_u16_le(mem, TILESET_BLOCKS_PTR_ADDR)
    passable_tiles = read_passable_tiles(mem)
    if blocks_ptr == 0 or not passable_tiles:
        return np.zeros((0, 0), dtype=bool)

    bank = int(mem[TILESET_BANK_ADDR]) & 0xFF
    padded_w = w_blocks + 6
    grid_h = 2 * h_blocks
    grid_w = 2 * w_blocks
    grid = np.zeros((grid_h, grid_w), dtype=bool)

    block_cache: dict[int, tuple[bool, bool, bool, bool]] = {}
    for by in range(h_blocks):
        row_base = OVERWORLD_MAP_ADDR + (by + 3) * padded_w + 3
        gy = 2 * by
        for bx in range(w_blocks):
            block_id = int(mem[row_base + bx]) & 0xFF
            quad = block_cache.get(block_id)
            if quad is None:
                baddr = blocks_ptr + block_id * 16
                quad = (
                    _read_banked_byte(mem, bank, baddr + 4) in passable_tiles,
                    _read_banked_byte(mem, bank, baddr + 6) in passable_tiles,
                    _read_banked_byte(mem, bank, baddr + 12) in passable_tiles,
                    _read_banked_byte(mem, bank, baddr + 14) in passable_tiles,
                )
                block_cache[block_id] = quad
            gx = 2 * bx
            grid[gy, gx] = quad[0]
            grid[gy, gx + 1] = quad[1]
            grid[gy + 1, gx] = quad[2]
            grid[gy + 1, gx + 1] = quad[3]

    # Overlay all active (non-hidden) NPC sprites across the entire map.
    hidden_slots = read_hidden_sprite_slots(mem)
    for slot in range(1, SPRITE_COUNT):
        if slot in hidden_slots:
            continue
        base1 = SPRITE_STATE_DATA1_ADDR + slot * SPRITE_SLOT_STRIDE
        if (int(mem[base1 + 0x00]) & 0xFF) == 0:
            continue
        base2 = SPRITE_STATE_DATA2_ADDR + slot * SPRITE_SLOT_STRIDE
        map_y = int(mem[base2 + 0x04]) & 0xFF
        map_x = int(mem[base2 + 0x05]) & 0xFF
        if map_y == 0 and map_x == 0:
            continue
        npc_y = map_y - 4
        npc_x = map_x - 4
        if 0 <= npc_y < grid_h and 0 <= npc_x < grid_w:
            grid[npc_y, npc_x] = False

    # Always keep the player's own tile walkable.
    player_x = int(mem[PLAYER_X_ADDR]) & 0xFF
    player_y = int(mem[PLAYER_Y_ADDR]) & 0xFF
    if 0 <= player_y < grid_h and 0 <= player_x < grid_w:
        grid[player_y, player_x] = True

    return grid


def read_ram_state(
    mem: Any,
    local_walkable: np.ndarray | None = None,
    local_player_xy: tuple[int, int] = (4, 4),
    full_map_walkable: np.ndarray | None = None,
) -> GameState:
    """Extract a complete ``GameState`` snapshot from WRAM."""
    map_id = int(mem[CUR_MAP_ADDR]) & 0xFF
    map_name = MAP_NAMES.get(map_id, f"Map 0x{map_id:02X}")
    player_y = int(mem[PLAYER_Y_ADDR]) & 0xFF
    player_x = int(mem[PLAYER_X_ADDR]) & 0xFF
    battle_mode = read_battle_mode(mem)

    badges_mask = int(mem[BADGES_ADDR]) & 0xFF
    badge_count = badges_mask.bit_count()

    party = read_party(mem)
    party_count = len(party)

    if local_walkable is None:
        walkable = np.ones((TILEMAP_ROWS // 2, TILEMAP_COLS // 2), dtype=bool)
    else:
        walkable = np.asarray(local_walkable, dtype=bool)

    full_walkable = (
        None if full_map_walkable is None else np.asarray(full_map_walkable, dtype=bool)
    )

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
        full_map_walkable=full_walkable,
    )
