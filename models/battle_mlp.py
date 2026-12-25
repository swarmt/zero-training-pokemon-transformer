"""Zero-training, weight-space-programmed Gen 1 Battle MLP (265 parameters).

Every weight in this module is analytically constructed by hand with
``requires_grad=False``. No optimizers, gradients, or learned parameters are
used anywhere.

Compact weight-shared architecture (**265 dense parameters**):
- ``type_chart = nn.Linear(15, 15, bias=False)`` (225 params): exact Gen 1
  ``log2(multiplier)`` matrix (``2.0 -> +1.0``, ``1.0 -> 0.0``, ``0.5 -> -1.0``,
  ``0.0 -> -50.0``), so multi-hot dual-type defenders naturally stack to ``4x``
  (``+2.0``), ``0.25x`` (``-2.0``), and ``0x`` immunity (``<= -49.0``).
- Shared per-move 2-layer ReLU scorer applied in parallel across all 4 slots:
  - ``move_fc1 = nn.Linear(6, 4, bias=True)`` (28 params) on
    ``[type_eff, stab, log2_power, is_damaging, is_valid, is_status]``.
  - ``move_fc2 = nn.Linear(4, 1, bias=False)`` (4 params) combining damaging
    log2-power score, status fallback, ``0-PP`` ``-1000`` mask, and ``0x``
    immunity penalty.
- Heal 2-layer ReLU head on ``[hp_ratio, has_potion]``:
  - ``heal_fc1 = nn.Linear(2, 2, bias=True)`` (6 params): saturated ReLU
    threshold firing when ``hp_ratio < heal_threshold`` AND ``has_potion == 1``.
  - ``heal_fc2 = nn.Linear(2, 1, bias=False)`` (2 params): outputs ``+30.0``
    when triggered (above all possible attacking moves) and ``0.0`` otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import torch
import torch.nn as nn


class BattleAction(IntEnum):
    """Action indices produced by ``BattleMLP``."""

    MOVE_1 = 0
    MOVE_2 = 1
    MOVE_3 = 2
    MOVE_4 = 3
    HEAL_OR_SWITCH = 4


class Gen1Type(IntEnum):
    """Compact 0..14 Gen 1 elemental type indices."""

    NORMAL = 0
    FIGHTING = 1
    FLYING = 2
    POISON = 3
    GROUND = 4
    ROCK = 5
    BUG = 6
    GHOST = 7
    FIRE = 8
    WATER = 9
    GRASS = 10
    ELECTRIC = 11
    PSYCHIC = 12
    ICE = 13
    DRAGON = 14


NUM_TYPES = 15
NUM_MOVES = 4
NUM_ACTIONS = 5

TYPE_NAMES: tuple[str, ...] = (
    "NORMAL",
    "FIGHTING",
    "FLYING",
    "POISON",
    "GROUND",
    "ROCK",
    "BUG",
    "GHOST",
    "FIRE",
    "WATER",
    "GRASS",
    "ELECTRIC",
    "PSYCHIC",
    "ICE",
    "DRAGON",
)

GEN1_TYPE_IDS: dict[str, int] = {name: idx for idx, name in enumerate(TYPE_NAMES)}

# Mapping from Pokémon Red WRAM internal type bytes (0xD019/0xD01A, 0xCFEA/0xCFEB)
# to compact 0..14 Gen1Type indices.
GEN1_RAM_TYPE_TO_INDEX: dict[int, int] = {
    0x00: int(Gen1Type.NORMAL),
    0x01: int(Gen1Type.FIGHTING),
    0x02: int(Gen1Type.FLYING),
    0x03: int(Gen1Type.POISON),
    0x04: int(Gen1Type.GROUND),
    0x05: int(Gen1Type.ROCK),
    0x07: int(Gen1Type.BUG),
    0x08: int(Gen1Type.GHOST),
    0x14: int(Gen1Type.FIRE),
    0x15: int(Gen1Type.WATER),
    0x16: int(Gen1Type.GRASS),
    0x17: int(Gen1Type.ELECTRIC),
    0x18: int(Gen1Type.PSYCHIC),
    0x19: int(Gen1Type.ICE),
    0x1A: int(Gen1Type.DRAGON),
}

# ---------------------------------------------------------------------------
# Authentic Gen 1 (Pokémon Red) 15x15 type effectiveness table
# Key Gen 1 specifics vs later generations:
#   - Bug is 2x vs Poison, and Poison is 2x vs Bug
#   - Ghost is 0x (immune) vs Psychic
#   - Ice is 1x (neutral) vs Fire
# ---------------------------------------------------------------------------

_SUPER_EFFECTIVE: dict[Gen1Type, tuple[Gen1Type, ...]] = {
    Gen1Type.NORMAL: (),
    Gen1Type.FIGHTING: (Gen1Type.NORMAL, Gen1Type.ICE, Gen1Type.ROCK),
    Gen1Type.FLYING: (Gen1Type.GRASS, Gen1Type.FIGHTING, Gen1Type.BUG),
    Gen1Type.POISON: (Gen1Type.GRASS, Gen1Type.BUG),
    Gen1Type.GROUND: (Gen1Type.FIRE, Gen1Type.ELECTRIC, Gen1Type.POISON, Gen1Type.ROCK),
    Gen1Type.ROCK: (Gen1Type.FIRE, Gen1Type.ICE, Gen1Type.FLYING, Gen1Type.BUG),
    Gen1Type.BUG: (Gen1Type.GRASS, Gen1Type.POISON, Gen1Type.PSYCHIC),
    Gen1Type.GHOST: (Gen1Type.GHOST,),
    Gen1Type.FIRE: (Gen1Type.GRASS, Gen1Type.ICE, Gen1Type.BUG),
    Gen1Type.WATER: (Gen1Type.FIRE, Gen1Type.GROUND, Gen1Type.ROCK),
    Gen1Type.GRASS: (Gen1Type.WATER, Gen1Type.GROUND, Gen1Type.ROCK),
    Gen1Type.ELECTRIC: (Gen1Type.WATER, Gen1Type.FLYING),
    Gen1Type.PSYCHIC: (Gen1Type.FIGHTING, Gen1Type.POISON),
    Gen1Type.ICE: (Gen1Type.GRASS, Gen1Type.GROUND, Gen1Type.FLYING, Gen1Type.DRAGON),
    Gen1Type.DRAGON: (Gen1Type.DRAGON,),
}

_NOT_VERY_EFFECTIVE: dict[Gen1Type, tuple[Gen1Type, ...]] = {
    Gen1Type.NORMAL: (Gen1Type.ROCK,),
    Gen1Type.FIGHTING: (Gen1Type.POISON, Gen1Type.FLYING, Gen1Type.PSYCHIC, Gen1Type.BUG),
    Gen1Type.FLYING: (Gen1Type.ELECTRIC, Gen1Type.ROCK),
    Gen1Type.POISON: (Gen1Type.POISON, Gen1Type.GROUND, Gen1Type.ROCK, Gen1Type.GHOST),
    Gen1Type.GROUND: (Gen1Type.GRASS, Gen1Type.BUG),
    Gen1Type.ROCK: (Gen1Type.FIGHTING, Gen1Type.GROUND),
    Gen1Type.BUG: (Gen1Type.FIRE, Gen1Type.FIGHTING, Gen1Type.FLYING, Gen1Type.GHOST),
    Gen1Type.GHOST: (),
    Gen1Type.FIRE: (Gen1Type.FIRE, Gen1Type.WATER, Gen1Type.ROCK, Gen1Type.DRAGON),
    Gen1Type.WATER: (Gen1Type.WATER, Gen1Type.GRASS, Gen1Type.DRAGON),
    Gen1Type.GRASS: (
        Gen1Type.FIRE,
        Gen1Type.GRASS,
        Gen1Type.POISON,
        Gen1Type.FLYING,
        Gen1Type.BUG,
        Gen1Type.DRAGON,
    ),
    Gen1Type.ELECTRIC: (Gen1Type.ELECTRIC, Gen1Type.GRASS, Gen1Type.DRAGON),
    Gen1Type.PSYCHIC: (Gen1Type.PSYCHIC,),
    Gen1Type.ICE: (Gen1Type.WATER, Gen1Type.ICE),
    Gen1Type.DRAGON: (),
}

_NO_EFFECT: dict[Gen1Type, tuple[Gen1Type, ...]] = {
    Gen1Type.NORMAL: (Gen1Type.GHOST,),
    Gen1Type.FIGHTING: (Gen1Type.GHOST,),
    Gen1Type.FLYING: (),
    Gen1Type.POISON: (),
    Gen1Type.GROUND: (Gen1Type.FLYING,),
    Gen1Type.ROCK: (),
    Gen1Type.BUG: (),
    Gen1Type.GHOST: (Gen1Type.NORMAL, Gen1Type.PSYCHIC),
    Gen1Type.FIRE: (),
    Gen1Type.WATER: (),
    Gen1Type.GRASS: (),
    Gen1Type.ELECTRIC: (Gen1Type.GROUND,),
    Gen1Type.PSYCHIC: (),
    Gen1Type.ICE: (),
    Gen1Type.DRAGON: (),
}


def build_gen1_type_chart() -> torch.Tensor:
    """Return the exact ``(15, 15)`` Gen 1 type effectiveness multiplier matrix."""
    chart = torch.ones((NUM_TYPES, NUM_TYPES), dtype=torch.float32)
    for atk_type, defs in _SUPER_EFFECTIVE.items():
        for def_type in defs:
            chart[int(atk_type), int(def_type)] = 2.0
    for atk_type, defs in _NOT_VERY_EFFECTIVE.items():
        for def_type in defs:
            chart[int(atk_type), int(def_type)] = 0.5
    for atk_type, defs in _NO_EFFECT.items():
        for def_type in defs:
            chart[int(atk_type), int(def_type)] = 0.0
    return chart


GEN1_TYPE_CHART: torch.Tensor = build_gen1_type_chart()


@dataclass(frozen=True)
class MoveInfo:
    """Gen 1 move metadata verified against Pokémon Red (US) ROM move table."""

    move_id: int
    name: str
    type_id: Gen1Type
    power: int

    @property
    def is_damaging(self) -> bool:
        return self.power > 0


# Authentic Pokémon Red (US) move table (IDs, types, and powers verified against ROM 0x38000).
# Note Gen 1 specifics: Gust (16), Sand-Attack (28), Bite (44), and Karate Chop (2) are NORMAL.
GEN1_MOVES: dict[int, MoveInfo] = {
    1: MoveInfo(1, "POUND", Gen1Type.NORMAL, 40),
    2: MoveInfo(2, "KARATE CHOP", Gen1Type.NORMAL, 50),
    5: MoveInfo(5, "MEGA PUNCH", Gen1Type.NORMAL, 80),
    10: MoveInfo(10, "SCRATCH", Gen1Type.NORMAL, 40),
    16: MoveInfo(16, "GUST", Gen1Type.NORMAL, 40),
    17: MoveInfo(17, "WING ATTACK", Gen1Type.FLYING, 35),
    20: MoveInfo(20, "BIND", Gen1Type.NORMAL, 15),
    22: MoveInfo(22, "VINE WHIP", Gen1Type.GRASS, 35),
    24: MoveInfo(24, "DOUBLE KICK", Gen1Type.FIGHTING, 60),  # 30 x 2 hits
    28: MoveInfo(28, "SAND-ATTACK", Gen1Type.NORMAL, 0),
    29: MoveInfo(29, "HEADBUTT", Gen1Type.NORMAL, 70),
    30: MoveInfo(30, "HORN ATTACK", Gen1Type.NORMAL, 65),
    31: MoveInfo(31, "FURY ATTACK", Gen1Type.NORMAL, 30),
    33: MoveInfo(33, "TACKLE", Gen1Type.NORMAL, 35),
    34: MoveInfo(34, "BODY SLAM", Gen1Type.NORMAL, 85),
    39: MoveInfo(39, "TAIL WHIP", Gen1Type.NORMAL, 0),
    40: MoveInfo(40, "POISON STING", Gen1Type.POISON, 15),
    43: MoveInfo(43, "LEER", Gen1Type.NORMAL, 0),
    44: MoveInfo(44, "BITE", Gen1Type.NORMAL, 60),
    45: MoveInfo(45, "GROWL", Gen1Type.NORMAL, 0),
    48: MoveInfo(48, "SUPERSONIC", Gen1Type.NORMAL, 0),
    49: MoveInfo(49, "SONIC BOOM", Gen1Type.NORMAL, 20),
    51: MoveInfo(51, "ACID", Gen1Type.POISON, 40),
    52: MoveInfo(52, "EMBER", Gen1Type.FIRE, 40),
    53: MoveInfo(53, "FLAMETHROWER", Gen1Type.FIRE, 95),
    55: MoveInfo(55, "WATER GUN", Gen1Type.WATER, 40),
    56: MoveInfo(56, "HYDRO PUMP", Gen1Type.WATER, 120),
    57: MoveInfo(57, "SURF", Gen1Type.WATER, 95),
    58: MoveInfo(58, "ICE BEAM", Gen1Type.ICE, 95),
    64: MoveInfo(64, "PECK", Gen1Type.FLYING, 35),
    67: MoveInfo(67, "LOW KICK", Gen1Type.FIGHTING, 50),
    69: MoveInfo(69, "SEISMIC TOSS", Gen1Type.FIGHTING, 20),
    71: MoveInfo(71, "ABSORB", Gen1Type.GRASS, 20),
    72: MoveInfo(72, "MEGA DRAIN", Gen1Type.GRASS, 40),
    73: MoveInfo(73, "LEECH SEED", Gen1Type.GRASS, 0),
    75: MoveInfo(75, "RAZOR LEAF", Gen1Type.GRASS, 55),
    77: MoveInfo(77, "POISONPOWDER", Gen1Type.POISON, 0),
    79: MoveInfo(79, "SLEEP POWDER", Gen1Type.GRASS, 0),
    81: MoveInfo(81, "STRING SHOT", Gen1Type.BUG, 0),
    82: MoveInfo(82, "DRAGON RAGE", Gen1Type.DRAGON, 40),
    84: MoveInfo(84, "THUNDERSHOCK", Gen1Type.ELECTRIC, 40),
    85: MoveInfo(85, "THUNDERBOLT", Gen1Type.ELECTRIC, 95),
    86: MoveInfo(86, "THUNDER WAVE", Gen1Type.ELECTRIC, 0),
    88: MoveInfo(88, "ROCK THROW", Gen1Type.ROCK, 50),
    89: MoveInfo(89, "EARTHQUAKE", Gen1Type.GROUND, 100),
    91: MoveInfo(91, "DIG", Gen1Type.GROUND, 100),
    93: MoveInfo(93, "CONFUSION", Gen1Type.PSYCHIC, 50),
    94: MoveInfo(94, "PSYCHIC", Gen1Type.PSYCHIC, 90),
    97: MoveInfo(97, "AGILITY", Gen1Type.PSYCHIC, 0),
    98: MoveInfo(98, "QUICK ATTACK", Gen1Type.NORMAL, 40),
    101: MoveInfo(101, "NIGHT SHADE", Gen1Type.GHOST, 20),
    103: MoveInfo(103, "SCREECH", Gen1Type.NORMAL, 0),
    106: MoveInfo(106, "HARDEN", Gen1Type.NORMAL, 0),
    108: MoveInfo(108, "SMOKESCREEN", Gen1Type.NORMAL, 0),
    110: MoveInfo(110, "WITHDRAW", Gen1Type.WATER, 0),
    111: MoveInfo(111, "DEFENSE CURL", Gen1Type.NORMAL, 0),
    116: MoveInfo(116, "FOCUS ENERGY", Gen1Type.NORMAL, 0),
    117: MoveInfo(117, "BIDE", Gen1Type.NORMAL, 0),
    122: MoveInfo(122, "LICK", Gen1Type.GHOST, 20),
    145: MoveInfo(145, "BUBBLE", Gen1Type.WATER, 20),
    154: MoveInfo(154, "FURY SWIPES", Gen1Type.NORMAL, 36),
    158: MoveInfo(158, "HYPER FANG", Gen1Type.NORMAL, 80),
    163: MoveInfo(163, "SLASH", Gen1Type.NORMAL, 70),
    165: MoveInfo(165, "STRUGGLE", Gen1Type.NORMAL, 50),
}


def ram_type_to_index(type_value: int | str, *, types_are_ram_ids: bool = False) -> int:
    """Resolve a type identifier into a compact ``0..14`` ``Gen1Type`` index."""
    if isinstance(type_value, str):
        key = type_value.strip().upper()
        if key not in GEN1_TYPE_IDS:
            raise ValueError(f"Unknown Gen 1 type name: {type_value!r}")
        return GEN1_TYPE_IDS[key]

    raw = int(type_value)
    if types_are_ram_ids:
        if raw not in GEN1_RAM_TYPE_TO_INDEX:
            raise ValueError(f"Unknown Gen 1 RAM type byte: 0x{raw:02X}")
        return GEN1_RAM_TYPE_TO_INDEX[raw]

    if 0 <= raw < NUM_TYPES:
        return raw
    if raw in GEN1_RAM_TYPE_TO_INDEX:
        return GEN1_RAM_TYPE_TO_INDEX[raw]
    raise ValueError(f"Unknown Gen 1 type id: {raw}")


def get_move_info(move_id: int) -> MoveInfo | None:
    """Look up Gen 1 move metadata; returns ``None`` for empty slot ``0``."""
    mid = int(move_id)
    if mid <= 0:
        return None
    if mid in GEN1_MOVES:
        return GEN1_MOVES[mid]
    return MoveInfo(mid, f"MOVE {mid}", Gen1Type.NORMAL, 35)


# ---------------------------------------------------------------------------
# Flat encoded input feature layout (d_in = 108)
# ---------------------------------------------------------------------------

PLAYER_TYPE_OFFSET = 0                                   # [0..14]
ENEMY_TYPE_OFFSET = PLAYER_TYPE_OFFSET + NUM_TYPES       # [15..29]
MOVES_OFFSET = ENEMY_TYPE_OFFSET + NUM_TYPES             # [30..105]
MOVE_STRIDE = NUM_TYPES + 4                              # 19 dims per move slot
MOVE_LOG_POWER_REL = NUM_TYPES + 0                       # +15
MOVE_IS_DAMAGING_REL = NUM_TYPES + 1                     # +16
MOVE_IS_STATUS_REL = NUM_TYPES + 2                       # +17
MOVE_ZERO_PP_REL = NUM_TYPES + 3                         # +18
HP_RATIO_IDX = MOVES_OFFSET + NUM_MOVES * MOVE_STRIDE    # 106
HAS_POTION_IDX = HP_RATIO_IDX + 1                        # 107
INPUT_DIM = HAS_POTION_IDX + 1                           # 108

# Analytical scoring weights programmed into type_chart, move_fc1/2, heal_fc1/2
DAMAGING_BASE_BONUS = 10.0
DAMAGING_GATE_PENALTY = 100.0
STATUS_BASE_BONUS = 1.0
STAB_LOG2_BONUS = math.log2(1.5)  # +0.5849625007211562
SUPER_EFFECTIVE_LOG2 = 1.0        # +1.0 per 2x type (+2.0 for 4x)
NOT_VERY_EFFECTIVE_LOG2 = -1.0    # -1.0 per 0.5x type (-2.0 for 0.25x)
IMMUNITY_LOG2 = -50.0             # 0x immunity marker in type_chart
IMMUNITY_THRESHOLD = 10.0         # triggers ReLU(-type_eff - 10) for 0x immunity
ZERO_PP_PENALTY = -1000.0         # masks 0-PP and empty move slots
HEAL_ACTIVE_SCORE = 30.0          # exceeds max possible move logit (~21)
HEAL_RAMP_SLOPE = 1000.0          # sharp ReLU threshold at heal_threshold


@dataclass(frozen=True)
class BattleForwardOutput:
    """Structured decision output from ``BattleMLP.select_action``."""

    logits: torch.Tensor
    action: BattleAction
    move_scores: torch.Tensor
    heal_score: float
    action_labels: tuple[str, ...]
    type_chart_weights: torch.Tensor | None = None
    enemy_type_vec: torch.Tensor | None = None
    move_type_onehot: torch.Tensor | None = None
    enemy_type_eff: torch.Tensor | None = None
    move_hidden: torch.Tensor | None = None
    heal_hidden: torch.Tensor | None = None
    hp_ratio: float = 1.0
    has_potion: bool = False


class BattleMLP(nn.Module):
    """Hand-written, weight-shared zero-training Battle MLP (265 exact dense params)."""

    def __init__(self, heal_threshold: float = 0.35) -> None:
        super().__init__()
        self.heal_threshold = float(heal_threshold)
        self.input_dim = INPUT_DIM
        self.output_dim = NUM_ACTIONS

        # Exact Gen 1 15x15 log2 type effectiveness matrix (225 params)
        self.type_chart = nn.Linear(NUM_TYPES, NUM_TYPES, bias=False)

        # Shared per-move 2-layer ReLU scorer applied across all 4 slots (28 + 4 = 32 params)
        # Input per move: [type_eff, stab, log2_power, is_damaging, is_valid, is_status]
        self.move_fc1 = nn.Linear(6, 4, bias=True)
        self.move_fc2 = nn.Linear(4, 1, bias=False)

        # Low-HP + Potion 2-layer ReLU threshold head (6 + 2 = 8 params)
        # Input: [hp_ratio, has_potion]
        self.heal_fc1 = nn.Linear(2, 2, bias=True)
        self.heal_fc2 = nn.Linear(2, 1, bias=False)

        self._init_analytical_weights()
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_analytical_weights(self) -> None:
        """Analytically program Gen 1 type chart, move scorer, and HP heal threshold."""
        self.type_chart.weight.zero_()
        self.move_fc1.weight.zero_()
        self.move_fc1.bias.zero_()
        self.move_fc2.weight.zero_()
        self.heal_fc1.weight.zero_()
        self.heal_fc1.bias.zero_()
        self.heal_fc2.weight.zero_()

        # 1. Exact Gen 1 15x15 log2(multiplier) matrix
        for atk_type, defs in _SUPER_EFFECTIVE.items():
            for def_type in defs:
                self.type_chart.weight[int(atk_type), int(def_type)] = SUPER_EFFECTIVE_LOG2
        for atk_type, defs in _NOT_VERY_EFFECTIVE.items():
            for def_type in defs:
                self.type_chart.weight[int(atk_type), int(def_type)] = NOT_VERY_EFFECTIVE_LOG2
        for atk_type, defs in _NO_EFFECT.items():
            for def_type in defs:
                self.type_chart.weight[int(atk_type), int(def_type)] = IMMUNITY_LOG2

        # 2. Shared per-move 2-layer ReLU scorer on:
        #    [0: type_eff, 1: stab, 2: log2_power, 3: is_damaging, 4: is_valid, 5: is_status]
        # Neuron 0: ReLU(10 + type_eff + log2(1.5)*stab + log2_power - 100*(1 - is_damaging))
        self.move_fc1.weight[0, 0] = 1.0
        self.move_fc1.weight[0, 1] = STAB_LOG2_BONUS
        self.move_fc1.weight[0, 2] = 1.0
        self.move_fc1.weight[0, 3] = DAMAGING_GATE_PENALTY
        self.move_fc1.bias[0] = DAMAGING_BASE_BONUS - DAMAGING_GATE_PENALTY

        # Neuron 1: ReLU(is_status)
        self.move_fc1.weight[1, 5] = 1.0
        self.move_fc1.bias[1] = 0.0

        # Neuron 2: ReLU(1 - is_valid) -> fires (1.0) on 0-PP or empty move slots
        self.move_fc1.weight[2, 4] = -1.0
        self.move_fc1.bias[2] = 1.0

        # Neuron 3: ReLU(-type_eff - 10 - 100*(1 - is_damaging)) -> penalizes 0x immunity
        self.move_fc1.weight[3, 0] = -1.0
        self.move_fc1.weight[3, 3] = DAMAGING_GATE_PENALTY
        self.move_fc1.bias[3] = -IMMUNITY_THRESHOLD - DAMAGING_GATE_PENALTY

        # move_fc2 combines [damaging, status, 0-PP mask, 0x immunity penalty]
        self.move_fc2.weight[0, 0] = 1.0
        self.move_fc2.weight[0, 1] = STATUS_BASE_BONUS
        self.move_fc2.weight[0, 2] = ZERO_PP_PENALTY
        self.move_fc2.weight[0, 3] = -1.0

        # 3. Saturated ReLU threshold for HEAL_OR_SWITCH on [hp_ratio, has_potion]:
        #    margin = heal_threshold - hp_ratio + has_potion - 1.0
        #    heal_logit = 30 * (ReLU(1000*margin) - ReLU(1000*margin - 1))
        base_bias = HEAL_RAMP_SLOPE * (self.heal_threshold - 1.0)
        self.heal_fc1.weight[0, 0] = -HEAL_RAMP_SLOPE
        self.heal_fc1.weight[0, 1] = HEAL_RAMP_SLOPE
        self.heal_fc1.bias[0] = base_bias

        self.heal_fc1.weight[1, 0] = -HEAL_RAMP_SLOPE
        self.heal_fc1.weight[1, 1] = HEAL_RAMP_SLOPE
        self.heal_fc1.bias[1] = base_bias - 1.0

        self.heal_fc2.weight[0, 0] = HEAL_ACTIVE_SCORE
        self.heal_fc2.weight[0, 1] = -HEAL_ACTIVE_SCORE

    def parameter_count(self) -> int:
        """Return total number of scalar parameters in the model (exact 265)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def encode_battle_features(
        self,
        player_types: Sequence[int | str],
        enemy_types: Sequence[int | str],
        move_ids: Sequence[int],
        move_pps: Sequence[int],
        hp_ratio: float,
        has_potion: bool | int | float,
        *,
        types_are_ram_ids: bool = False,
    ) -> torch.Tensor:
        """Encode raw Gen 1 battle state into the flat ``(108,)`` feature tensor."""
        dtype = self.type_chart.weight.dtype
        device = self.type_chart.weight.device
        feats = torch.zeros((INPUT_DIM,), dtype=dtype, device=device)

        # Deduplicate dual types into multi-hot vectors (Gen 1 stores single-type
        # Pokemon as (type, type), so deduplication avoids double-counting).
        for pt in player_types:
            t_idx = ram_type_to_index(pt, types_are_ram_ids=types_are_ram_ids)
            feats[PLAYER_TYPE_OFFSET + t_idx] = 1.0

        for et in enemy_types:
            t_idx = ram_type_to_index(et, types_are_ram_ids=types_are_ram_ids)
            feats[ENEMY_TYPE_OFFSET + t_idx] = 1.0

        for slot in range(NUM_MOVES):
            slot_base = MOVES_OFFSET + slot * MOVE_STRIDE
            mid = int(move_ids[slot]) if slot < len(move_ids) else 0
            pp = int(move_pps[slot]) if slot < len(move_pps) else 0
            info = get_move_info(mid)

            if info is None:
                feats[slot_base + MOVE_ZERO_PP_REL] = 1.0
                continue

            if pp <= 0:
                feats[slot_base + MOVE_ZERO_PP_REL] = 1.0

            if info.is_damaging:
                feats[slot_base + int(info.type_id)] = 1.0
                feats[slot_base + MOVE_LOG_POWER_REL] = math.log2(max(1, info.power))
                feats[slot_base + MOVE_IS_DAMAGING_REL] = 1.0
            else:
                feats[slot_base + MOVE_IS_STATUS_REL] = 1.0

        clamped_hp = min(1.0, max(0.0, float(hp_ratio)))
        feats[HP_RATIO_IDX] = clamped_hp
        feats[HAS_POTION_IDX] = 1.0 if bool(has_potion) else 0.0
        return feats

    @torch.no_grad()
    def _forward_with_activations(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run all hand-written layers and return ``(logits, internal_activations)``."""
        x = features.to(dtype=self.type_chart.weight.dtype, device=self.type_chart.weight.device)
        prefix = x.shape[:-1]

        player_types = x[..., PLAYER_TYPE_OFFSET:ENEMY_TYPE_OFFSET]
        enemy_types = x[..., ENEMY_TYPE_OFFSET:MOVES_OFFSET]
        moves_raw = x[..., MOVES_OFFSET:HP_RATIO_IDX].view(*prefix, NUM_MOVES, MOVE_STRIDE)
        hp_and_pot = x[..., HP_RATIO_IDX:INPUT_DIM]

        move_types = moves_raw[..., :NUM_TYPES]
        log2_power = moves_raw[..., MOVE_LOG_POWER_REL]
        is_damaging = moves_raw[..., MOVE_IS_DAMAGING_REL]
        is_status = moves_raw[..., MOVE_IS_STATUS_REL]
        is_valid = 1.0 - moves_raw[..., MOVE_ZERO_PP_REL]

        # Exact Gen 1 type effectiveness and STAB via linear/matmul projections
        enemy_eff_by_type = self.type_chart(enemy_types)
        type_eff = torch.matmul(move_types, enemy_eff_by_type.unsqueeze(-1)).squeeze(-1)
        stab = torch.matmul(move_types, player_types.unsqueeze(-1)).squeeze(-1)

        # Weight-shared 2-layer ReLU scorer across all 4 move slots in parallel
        move_in = torch.stack(
            [type_eff, stab, log2_power, is_damaging, is_valid, is_status],
            dim=-1,
        )
        move_hidden = torch.relu(self.move_fc1(move_in))
        move_logits = self.move_fc2(move_hidden).squeeze(-1)

        # Low-HP + Potion ReLU threshold head
        heal_hidden = torch.relu(self.heal_fc1(hp_and_pot))
        heal_logit = self.heal_fc2(heal_hidden)

        logits = torch.cat([move_logits, heal_logit], dim=-1)
        activations = {
            "type_chart_weights": self.type_chart.weight.detach(),
            "enemy_type_vec": enemy_types,
            "move_type_onehot": move_types,
            "enemy_type_eff": enemy_eff_by_type,
            "move_hidden": move_hidden,
            "heal_hidden": heal_hidden,
        }
        return logits, activations

    @torch.no_grad()
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute ``(5,)`` (or ``(B, 5)``) action logits strictly via hand-written layers."""
        logits, _ = self._forward_with_activations(features)
        return logits

    @torch.no_grad()
    def select_action(
        self,
        player_types: Sequence[int | str],
        enemy_types: Sequence[int | str],
        move_ids: Sequence[int],
        move_pps: Sequence[int],
        hp_ratio: float,
        has_potion: bool | int | float,
        *,
        types_are_ram_ids: bool = False,
    ) -> BattleForwardOutput:
        """Encode battle state, run the compact Battle MLP, and return structured output."""
        features = self.encode_battle_features(
            player_types=player_types,
            enemy_types=enemy_types,
            move_ids=move_ids,
            move_pps=move_pps,
            hp_ratio=hp_ratio,
            has_potion=has_potion,
            types_are_ram_ids=types_are_ram_ids,
        )
        logits, acts = self._forward_with_activations(features)
        action = BattleAction(int(torch.argmax(logits).item()))

        labels: list[str] = []
        for slot in range(NUM_MOVES):
            mid = int(move_ids[slot]) if slot < len(move_ids) else 0
            info = get_move_info(mid)
            labels.append(info.name if info is not None else "---")
        labels.append("HEAL/SW")

        clamped_hp = min(1.0, max(0.0, float(hp_ratio)))
        return BattleForwardOutput(
            logits=logits,
            action=action,
            move_scores=logits[:NUM_MOVES],
            heal_score=float(logits[int(BattleAction.HEAL_OR_SWITCH)].item()),
            action_labels=tuple(labels),
            type_chart_weights=acts["type_chart_weights"],
            enemy_type_vec=acts["enemy_type_vec"],
            move_type_onehot=acts["move_type_onehot"],
            enemy_type_eff=acts["enemy_type_eff"],
            move_hidden=acts["move_hidden"],
            heal_hidden=acts["heal_hidden"],
            hp_ratio=clamped_hp,
            has_potion=bool(has_potion),
        )
