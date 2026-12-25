"""Unit tests for the zero-training, weight-space-programmed Gen 1 Battle MLP."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from models import (
    GEN1_MOVES,
    GEN1_RAM_TYPE_TO_INDEX,
    GEN1_TYPE_CHART,
    GEN1_TYPE_IDS,
    TYPE_NAMES,
    BattleAction,
    BattleForwardOutput,
    BattleMLP,
    Gen1Type,
    MoveInfo,
    ram_type_to_index,
)


@pytest.fixture(scope="module")
def mlp() -> BattleMLP:
    return BattleMLP(heal_threshold=0.35)


def test_api_constants_and_param_count(mlp: BattleMLP) -> None:
    assert int(BattleAction.MOVE_1) == 0
    assert int(BattleAction.MOVE_2) == 1
    assert int(BattleAction.MOVE_3) == 2
    assert int(BattleAction.MOVE_4) == 3
    assert int(BattleAction.HEAL_OR_SWITCH) == 4

    assert len(TYPE_NAMES) == 15
    assert len(GEN1_TYPE_IDS) == 15
    assert GEN1_TYPE_IDS["NORMAL"] == 0
    assert GEN1_TYPE_IDS["DRAGON"] == 14
    assert GEN1_TYPE_CHART.shape == (15, 15)

    # Verify key Gen 1 moves match authentic pokered IDs
    assert GEN1_MOVES[33] == MoveInfo(33, "TACKLE", Gen1Type.NORMAL, 35)
    assert GEN1_MOVES[10] == MoveInfo(10, "SCRATCH", Gen1Type.NORMAL, 40)
    assert GEN1_MOVES[22] == MoveInfo(22, "VINE WHIP", Gen1Type.GRASS, 35)
    assert GEN1_MOVES[145] == MoveInfo(145, "BUBBLE", Gen1Type.WATER, 20)
    assert GEN1_MOVES[55] == MoveInfo(55, "WATER GUN", Gen1Type.WATER, 40)
    assert GEN1_MOVES[52] == MoveInfo(52, "EMBER", Gen1Type.FIRE, 40)
    assert GEN1_MOVES[88] == MoveInfo(88, "ROCK THROW", Gen1Type.ROCK, 50)

    assert mlp.parameter_count() == sum(p.numel() for p in mlp.parameters())
    assert mlp.parameter_count() == 265


def test_squirtle_vs_brock_onix_picks_bubble_and_water_gun(mlp: BattleMLP) -> None:
    """Squirtle (WATER) vs Brock's Onix (ROCK/GROUND): 4x + STAB beats Tackle."""
    # With Bubble (slot 2) vs Tackle (slot 0) and Tail Whip (slot 1)
    out = mlp.select_action(
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(33, 39, 145, 0),  # Tackle, Tail Whip, Bubble, empty
        move_pps=(35, 30, 30, 0),
        hp_ratio=1.0,
        has_potion=True,
    )
    assert isinstance(out, BattleForwardOutput)
    assert out.logits.shape == (5,)
    assert out.move_scores.shape == (4,)
    assert out.action == BattleAction.MOVE_3
    assert out.action_labels == ("TACKLE", "TAIL WHIP", "BUBBLE", "---", "HEAL/SW")
    assert out.heal_score == pytest.approx(0.0)
    # Bubble (4x + STAB) >> Tackle (0.5x vs Rock) >> Tail Whip (status) >> empty (-1000)
    assert out.move_scores[2] > out.move_scores[0] > out.move_scores[1] > out.move_scores[3]

    # When Squirtle also has Water Gun (power 40), it beats Bubble (power 20) by +1.0 (log2(40/20))
    out_wg = mlp.select_action(
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(33, 39, 145, 55),  # Tackle, Tail Whip, Bubble, Water Gun
        move_pps=(35, 30, 30, 25),
        hp_ratio=1.0,
        has_potion=False,
    )
    assert out_wg.action == BattleAction.MOVE_4
    assert float(out_wg.move_scores[3] - out_wg.move_scores[2]) == pytest.approx(1.0, abs=1e-4)


def test_bulbasaur_vs_brock_geodude_picks_vine_whip(mlp: BattleMLP) -> None:
    """Bulbasaur (GRASS/POISON) vs Geodude (ROCK/GROUND): Vine Whip (4x + STAB) beats Tackle."""
    out = mlp.select_action(
        player_types=(Gen1Type.GRASS, Gen1Type.POISON),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(33, 45, 73, 22),  # Tackle, Growl, Leech Seed, Vine Whip
        move_pps=(35, 40, 10, 10),
        hp_ratio=0.9,
        has_potion=True,
    )
    assert out.action == BattleAction.MOVE_4
    assert out.action_labels == ("TACKLE", "GROWL", "LEECH SEED", "VINE WHIP", "HEAL/SW")
    # Exact log2 ratio check: Vine Whip (35 * 1.5 * 4) vs Tackle (35 * 0.5) => ratio = 12 => log2(12)
    diff = float(out.move_scores[3] - out.move_scores[0])
    assert diff == pytest.approx(math.log2(12.0), abs=1e-4)


def test_charmander_vs_caterpie_picks_ember(mlp: BattleMLP) -> None:
    """Charmander (FIRE) vs Caterpie (BUG): Ember (2x + STAB) beats Scratch."""
    out = mlp.select_action(
        player_types=(Gen1Type.FIRE, Gen1Type.FIRE),
        enemy_types=(Gen1Type.BUG, Gen1Type.BUG),
        move_ids=(10, 45, 52, 0),  # Scratch, Growl, Ember, empty
        move_pps=(35, 40, 25, 0),
        hp_ratio=0.85,
        has_potion=True,
    )
    assert out.action == BattleAction.MOVE_3
    assert out.action_labels == ("SCRATCH", "GROWL", "EMBER", "---", "HEAL/SW")
    # Charmander (FIRE) vs Caterpie (BUG): Ember (2x + STAB) beats Scratch
    diff = float(out.move_scores[2] - out.move_scores[0])
    assert diff == pytest.approx(math.log2(3.0), abs=1e-4)


def test_quadruple_resistance_025x_vs_neutral(mlp: BattleMLP) -> None:
    """Dual-type 0.25x resistance stacks cleanly (-2.0 in log2 space)."""
    # Bulbasaur (GRASS/POISON) vs Charizard-like (FIRE/FLYING) or Bug/Fire:
    # Grass vs FIRE (0.5x) + FLYING (0.5x) = 0.25x (-2.0), even with STAB (+log2(1.5))
    # Vine Whip (35 * 1.5 * 0.25 = 13.125) < Tackle (35 * 1.0 = 35.0)
    out = mlp.select_action(
        player_types=(Gen1Type.GRASS, Gen1Type.POISON),
        enemy_types=(Gen1Type.FIRE, Gen1Type.FLYING),
        move_ids=(22, 33, 45, 0),  # Vine Whip (0.25x + STAB), Tackle (1x), Growl
        move_pps=(10, 35, 40, 0),
        hp_ratio=1.0,
        has_potion=False,
    )
    assert out.action == BattleAction.MOVE_2
    # Exact log2 ratio: Tackle (35) vs Vine Whip (35 * 1.5 * 0.25) -> log2(8/3)
    diff = float(out.move_scores[1] - out.move_scores[0])
    assert diff == pytest.approx(math.log2(8.0 / 3.0), abs=1e-4)


def test_zero_pp_move_never_picked(mlp: BattleMLP) -> None:
    """A 0-PP move receives -1000 masking and is never chosen over any valid move."""
    out = mlp.select_action(
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(55, 33, 39, 0),  # Water Gun (0 PP!), Tackle (35 PP), Tail Whip, empty
        move_pps=(0, 35, 30, 0),
        hp_ratio=1.0,
        has_potion=False,
    )
    assert out.action == BattleAction.MOVE_2
    assert float(out.move_scores[0].item()) < -900.0
    assert float(out.move_scores[3].item()) <= -1000.0

    # Even if only a status move has PP remaining, it beats 0-PP attacking moves
    out_status = mlp.select_action(
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(55, 33, 39, 0),
        move_pps=(0, 0, 10, 0),
        hp_ratio=1.0,
        has_potion=False,
    )
    assert out_status.action == BattleAction.MOVE_3


def test_low_hp_heal_threshold_with_and_without_potion(mlp: BattleMLP) -> None:
    """Low HP + potion triggers HEAL_OR_SWITCH; low HP without potion still attacks."""
    # Below 0.35 threshold WITH potion -> HEAL_OR_SWITCH
    out_heal = mlp.select_action(
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(55, 33, 39, 0),
        move_pps=(25, 35, 30, 0),
        hp_ratio=0.25,
        has_potion=True,
    )
    assert out_heal.action == BattleAction.HEAL_OR_SWITCH
    assert out_heal.heal_score > float(out_heal.move_scores.max().item())

    # Below 0.35 threshold WITHOUT potion -> still attacks with Water Gun
    out_no_pot = mlp.select_action(
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(55, 33, 39, 0),
        move_pps=(25, 35, 30, 0),
        hp_ratio=0.10,
        has_potion=False,
    )
    assert out_no_pot.action == BattleAction.MOVE_1
    assert out_no_pot.heal_score == pytest.approx(0.0)

    # Healthy (>= 0.35) WITH potion -> attacks normally
    out_healthy = mlp.select_action(
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(55, 33, 39, 0),
        move_pps=(25, 35, 30, 0),
        hp_ratio=0.35,
        has_potion=True,
    )
    assert out_healthy.action == BattleAction.MOVE_1
    assert out_healthy.heal_score == pytest.approx(0.0)


def test_immunities_are_avoided(mlp: BattleMLP) -> None:
    """0x immunities (Normal vs Ghost, Ground vs Flying, Electric vs Ground, Ghost vs Psychic)."""
    # Normal vs Ghost (0x): pick Water Gun over Tackle
    out_ghost = mlp.select_action(
        player_types=(Gen1Type.NORMAL, Gen1Type.NORMAL),
        enemy_types=(Gen1Type.GHOST, Gen1Type.POISON),
        move_ids=(33, 55, 39, 0),  # Tackle (immune), Water Gun (1x), Tail Whip
        move_pps=(35, 25, 30, 0),
        hp_ratio=1.0,
        has_potion=False,
    )
    assert out_ghost.action == BattleAction.MOVE_2
    assert float(out_ghost.move_scores[0].item()) < 0.0

    # Ground vs Flying (0x): even Earthquake (power 100) loses to Tackle vs Pidgey
    out_fly = mlp.select_action(
        player_types=(Gen1Type.GROUND, Gen1Type.GROUND),
        enemy_types=(Gen1Type.NORMAL, Gen1Type.FLYING),
        move_ids=(89, 33, 0, 0),  # Earthquake (immune), Tackle (1x)
        move_pps=(10, 35, 0, 0),
        hp_ratio=1.0,
        has_potion=False,
    )
    assert out_fly.action == BattleAction.MOVE_2
    assert float(out_fly.move_scores[0].item()) < 0.0

    # Electric vs Ground (0x): Pikachu picks Quick Attack over ThunderShock vs Onix
    out_ground = mlp.select_action(
        player_types=(Gen1Type.ELECTRIC, Gen1Type.ELECTRIC),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(84, 98, 45, 0),  # ThunderShock (immune), Quick Attack (0.5x), Growl
        move_pps=(30, 30, 40, 0),
        hp_ratio=1.0,
        has_potion=False,
    )
    assert out_ground.action == BattleAction.MOVE_2
    assert float(out_ground.move_scores[0].item()) < 0.0

    # Gen 1 quirk: Ghost (Lick) is 0x vs Psychic!
    out_psychic = mlp.select_action(
        player_types=(Gen1Type.GHOST, Gen1Type.POISON),
        enemy_types=(Gen1Type.PSYCHIC, Gen1Type.PSYCHIC),
        move_ids=(122, 33, 0, 0),  # Lick (0x in Gen 1), Tackle (1x)
        move_pps=(30, 35, 0, 0),
        hp_ratio=1.0,
        has_potion=False,
    )
    assert out_psychic.action == BattleAction.MOVE_2
    assert float(out_psychic.move_scores[0].item()) < 0.0


def test_gen1_ram_type_id_conversion_and_batched_forward(mlp: BattleMLP) -> None:
    """Verify raw Pokémon Red WRAM type bytes (0x00..0x1A) and batched MLP forward."""
    assert ram_type_to_index(0x07, types_are_ram_ids=True) == int(Gen1Type.BUG)
    assert ram_type_to_index(0x08, types_are_ram_ids=True) == int(Gen1Type.GHOST)
    assert ram_type_to_index(0x14, types_are_ram_ids=True) == int(Gen1Type.FIRE)
    assert ram_type_to_index(0x15, types_are_ram_ids=True) == int(Gen1Type.WATER)
    assert ram_type_to_index(0x16, types_are_ram_ids=True) == int(Gen1Type.GRASS)
    assert len(GEN1_RAM_TYPE_TO_INDEX) == 15

    # Charmander (0x14, 0x14) vs Caterpie (0x07, 0x07) using raw RAM type bytes
    out = mlp.select_action(
        player_types=(0x14, 0x14),
        enemy_types=(0x07, 0x07),
        move_ids=(10, 52, 45, 0),  # Scratch, Ember, Growl
        move_pps=(35, 25, 40, 0),
        hp_ratio=1.0,
        has_potion=False,
        types_are_ram_ids=True,
    )
    assert out.action == BattleAction.MOVE_2

    # Direct forward() works for both 1D (108,) and batched 2D (2, 108)
    f1 = mlp.encode_battle_features(
        (Gen1Type.WATER, Gen1Type.WATER),
        (Gen1Type.ROCK, Gen1Type.GROUND),
        (33, 55, 0, 0),
        (35, 25, 0, 0),
        1.0,
        False,
    )
    f2 = mlp.encode_battle_features(
        (Gen1Type.WATER, Gen1Type.WATER),
        (Gen1Type.ROCK, Gen1Type.GROUND),
        (33, 55, 0, 0),
        (35, 25, 0, 0),
        0.2,
        True,
    )
    logits_batch = mlp(torch.stack([f1, f2], dim=0))
    assert logits_batch.shape == (2, 5)
    assert int(torch.argmax(logits_batch[0]).item()) == int(BattleAction.MOVE_2)
    assert int(torch.argmax(logits_batch[1]).item()) == int(BattleAction.HEAL_OR_SWITCH)


def test_live_battle_activation_tensors(mlp: BattleMLP) -> None:
    """Verify live internal activation shapes/values on BattleForwardOutput (265 params)."""
    assert mlp.parameter_count() == 265

    # Squirtle vs Brock's Onix (ROCK/GROUND) at low HP with Potion
    out = mlp.select_action(
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(145, 33, 39, 0),  # Bubble, Tackle, Tail Whip, empty
        move_pps=(30, 35, 30, 0),
        hp_ratio=0.20,
        has_potion=True,
    )
    assert out.type_chart_weights is not None
    assert out.type_chart_weights.shape == (15, 15)
    assert float(out.type_chart_weights[int(Gen1Type.WATER), int(Gen1Type.ROCK)].item()) == 1.0
    assert float(out.type_chart_weights[int(Gen1Type.WATER), int(Gen1Type.GROUND)].item()) == 1.0
    assert float(out.type_chart_weights[int(Gen1Type.NORMAL), int(Gen1Type.GHOST)].item()) == -50.0

    assert out.enemy_type_vec is not None
    assert out.enemy_type_vec.shape == (15,)
    assert float(out.enemy_type_vec[int(Gen1Type.ROCK)].item()) == 1.0
    assert float(out.enemy_type_vec[int(Gen1Type.GROUND)].item()) == 1.0
    assert float(out.enemy_type_vec.sum().item()) == 2.0

    assert out.move_type_onehot is not None
    assert out.move_type_onehot.shape == (4, 15)
    assert float(out.move_type_onehot[0, int(Gen1Type.WATER)].item()) == 1.0
    assert float(out.move_type_onehot[1, int(Gen1Type.NORMAL)].item()) == 1.0
    assert float(out.move_type_onehot[2].sum().item()) == 0.0  # status move
    assert float(out.move_type_onehot[3].sum().item()) == 0.0  # empty slot

    assert out.enemy_type_eff is not None
    assert out.enemy_type_eff.shape == (15,)
    assert float(out.enemy_type_eff[int(Gen1Type.WATER)].item()) == 2.0   # 4x
    assert float(out.enemy_type_eff[int(Gen1Type.GRASS)].item()) == 2.0   # 4x
    assert float(out.enemy_type_eff[int(Gen1Type.NORMAL)].item()) == -1.0 # 0.5x
    assert float(out.enemy_type_eff[int(Gen1Type.ELECTRIC)].item()) == -50.0  # 0x

    assert out.move_hidden is not None
    assert out.move_hidden.shape == (4, 4)
    # Slot 0 (Bubble): DMG > 16, STAT=0, INV=0, IMM=0
    assert float(out.move_hidden[0, 0].item()) > 16.0
    assert float(out.move_hidden[0, 1:].abs().sum().item()) == 0.0
    # Slot 2 (Tail Whip): STAT == 1.0
    assert float(out.move_hidden[2, 1].item()) == 1.0
    # Slot 3 (empty): INV == 1.0
    assert float(out.move_hidden[3, 2].item()) == 1.0

    assert out.heal_hidden is not None
    assert out.heal_hidden.shape == (2,)
    # Low HP (0.20 < 0.35) + Potion -> both heal neurons fire with diff == 1.0
    assert float((out.heal_hidden[0] - out.heal_hidden[1]).item()) == pytest.approx(1.0)
    assert out.hp_ratio == pytest.approx(0.20)
    assert out.has_potion is True

    # Immunity check: ThunderShock vs Onix fires move_hidden[0, 3] (IMM) == 40.0
    out_imm = mlp.select_action(
        player_types=(Gen1Type.ELECTRIC, Gen1Type.ELECTRIC),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_ids=(84, 98, 0, 0),
        move_pps=(30, 30, 0, 0),
        hp_ratio=0.90,
        has_potion=False,
    )
    assert out_imm.move_hidden is not None
    assert float(out_imm.move_hidden[0, 3].item()) == pytest.approx(40.0)
    assert out_imm.heal_hidden is not None
    assert torch.equal(out_imm.heal_hidden, torch.zeros(2))
    assert out_imm.has_potion is False


def test_zero_training_weights_and_static_checks(mlp: BattleMLP) -> None:
    """Confirm requires_grad=False on all parameters and zero training code."""
    params = list(mlp.parameters())
    assert len(params) > 0
    assert all(not p.requires_grad for p in params)

    feats = mlp.encode_battle_features(
        (Gen1Type.WATER,), (Gen1Type.FIRE,), (55, 33, 0, 0), (25, 35, 0, 0), 1.0, False
    )
    logits = mlp(feats)
    assert not logits.requires_grad
    assert logits.grad_fn is None

    battle_path = Path(__file__).resolve().parent.parent / "models" / "battle_mlp.py"
    src = battle_path.read_text(encoding="utf-8")
    assert ".backward" not in src
    assert "torch.optim" not in src

    tree = ast.parse(src, filename=str(battle_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch.optim")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("torch.optim")
        elif isinstance(node, ast.Attribute):
            assert node.attr != "backward"
