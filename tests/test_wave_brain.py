"""Unit, AST, causal swap-weights, and real-ROM smoke tests for WaveBrain v3."""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from env.pyboy_env import PokemonRedEnv
from env.ram_map import EnvObservation, WarpEntry
from models.wave_brain import (
    EMPTY_SLOT,
    LOCKED_DST,
    LOCKED_MIN,
    MAX_SLOTS,
    R_STEP,
    UNCROSSED_DST,
    GameButton,
    WaveBrain,
    nbr_max,
    wave,
)

RED_ROM = Path("roms/pokemon_red.gb")
RED_STATE = Path("states/reds_house_2f.state")
BLUE_ROM = Path("roms/pokemon_blue.gb")
BLUE_STATE = Path("states/blue_reds_house_2f.state")


def _compile_alternate_wave_weights(brain: WaveBrain) -> dict[str, torch.Tensor]:
    """Return an alternate ``state_dict`` flipping 4 real causal weights on ONE instance."""
    sd = {k: v.clone() for k, v in brain.state_dict().items()}
    sd["smell_w"][0] = 0.0  # disable tied NPC/exploration base smell
    sd["move_w"] = torch.tensor([-2.0, -1.25], dtype=sd["move_w"].dtype, device=sd["move_w"].device)
    sd["policy_w"][0] = 0.0  # disable low-HP indoor YES threshold
    return sd


def _make_obs(
    *,
    map_id: int = 40,
    x: int = 4,
    y: int = 4,
    h: int = 10,
    w: int = 10,
    walkable: np.ndarray | None = None,
    is_indoor: bool = True,
    dialogue_active: bool = False,
    in_battle: bool = False,
    battle_main_menu: bool = False,
    battle_move_menu: bool = False,
    battle_menu_row: int = 0,
    battle_menu_col: int = 0,
    battle_move_cursor: int = 0,
    move_ids: tuple[int, int, int, int] = (10, 52, 45, 0),
    move_powers: tuple[int, int, int, int] = (40, 40, 0, 0),
    move_pps: tuple[int, int, int, int] = (35, 25, 40, 0),
    move_types: tuple[int, int, int, int] = (0, 20, 0, 0),
    player_types: tuple[int, int] = (20, 20),
    facing_onehot: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0),
    party_count: int = 1,
    player_hp: int = 10,
    player_max_hp: int = 20,
    visible_npcs: tuple[tuple[int, int, int], ...] = (),
    visible_warp_coords: tuple[tuple[int, int], ...] = (),
    warps: tuple[WarpEntry, ...] = (),
    connections: dict[str, int] | None = None,
) -> EnvObservation:
    if walkable is None:
        walkable = np.ones((9, 10), dtype=bool)
    ratio = float(player_hp) / float(player_max_hp) if player_max_hp > 0 else 1.0
    return EnvObservation(
        map_id=map_id,
        map_name=f"MAP_{map_id}",
        map_dims=(h, w),
        is_indoor=is_indoor,
        player_x=x,
        player_y=y,
        facing_onehot=facing_onehot,
        local_walkable=walkable,
        local_player_xy=(4, 4),
        visible_npcs=visible_npcs,
        warps=warps,
        connections={} if connections is None else connections,
        battle_mode=1 if in_battle else 0,
        in_battle=in_battle,
        dialogue_active=dialogue_active,
        battle_main_menu=battle_main_menu,
        battle_move_menu=battle_move_menu,
        battle_bag_menu=False,
        battle_party_menu=False,
        battle_menu_row=battle_menu_row,
        battle_menu_col=battle_menu_col,
        battle_move_cursor=battle_move_cursor,
        battle_bag_cursor=0,
        battle_potion_slot=-1,
        party_count=party_count,
        party=(),
        party_fainted=party_count > 0 and player_hp == 0,
        party_hp_ratio=ratio,
        bag_items=(),
        bag_presence_mask=np.zeros((256,), dtype=np.float32),
        bag_hash=0,
        badges_mask=0,
        badge_count=0,
        player_hp=player_hp,
        player_max_hp=player_max_hp,
        enemy_hp=20 if in_battle else 0,
        enemy_max_hp=20 if in_battle else 0,
        player_types=player_types,
        enemy_types=(5, 4),
        move_ids=move_ids,
        move_types=move_types,
        move_powers=move_powers,
        move_pps=move_pps,
        move_names=("M0", "M1", "M2", "M3"),
        has_potion=False,
        potion_count=0,
        battle_state=None,
        visible_warp_coords=visible_warp_coords,
    )


def test_footprint_and_zero_training_contract() -> None:
    brain = WaveBrain()
    mem = brain.init_memory()
    assert brain.parameter_count() == 17
    assert brain.nonzero_parameter_count() == 17
    assert brain.weight_nbytes() == 68
    assert list(brain.buffers()) == []
    assert all(not p.requires_grad for p in brain.parameters())
    assert mem.nbytes() == 4688
    assert mem.nbytes() < 8192  # strictly smaller than Game Boy 8 KB WRAM
    assert brain.scratch_nbytes() == 37 * 74 * 42 * 2

    brain_fp16 = WaveBrain().half()
    assert brain_fp16.weight_nbytes() == 34


def test_ast_zero_training_and_branchless_policy_core() -> None:
    src = Path("models/wave_brain.py").read_text(encoding="utf-8")
    mod_tree = ast.parse(src)
    assert "torch.optim" not in src
    assert "unified_agent" not in src
    assert "peek_warp_dest" not in src
    for node in ast.walk(mod_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "backward", "Found .backward() call in wave_brain.py"
            assert node.func.attr != "where", "Found torch.where() call in wave_brain.py"
        if isinstance(node, ast.Attribute):
            assert node.attr != "warps", "obs.warps must never be accessed in wave_brain.py"

    forbidden = (ast.If, ast.IfExp, ast.While, ast.Match)
    for fn in (
        nbr_max,
        wave,
        WaveBrain.battle_wave,
        WaveBrain.spatial_wave,
        WaveBrain.policy_forward,
    ):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        bad = [type(n).__name__ for n in ast.walk(tree) if isinstance(n, forbidden)]
        assert bad == [], f"{fn.__qualname__} contains forbidden branches: {bad}"


def test_destination_blind_never_reads_warps() -> None:
    brain = WaveBrain()
    obs_blind = _make_obs(
        map_id=0, is_indoor=False, visible_warp_coords=((5, 5),), warps=(), connections={"N": -1}
    )
    obs_with_warps = _make_obs(
        map_id=0,
        is_indoor=False,
        visible_warp_coords=((5, 5),),
        warps=(
            WarpEntry(x=5, y=5, dest_map=37, dest_warp=0),
            WarpEntry(x=9, y=9, dest_map=40, dest_warp=0),
        ),
        connections={"N": 12},
    )
    out1, mem1 = brain(obs_blind, brain.init_memory())
    out2, mem2 = brain(obs_with_warps, brain.init_memory())
    assert out1.button == out2.button
    assert torch.equal(out1.button_logits, out2.button_logits)
    assert torch.equal(mem1.known_doors, mem2.known_doors)


def test_unified_wave_battle_main_move_stab_and_zero_pp_status_fallback() -> None:
    brain = WaveBrain()
    for (r, c), exp in {
        (0, 0): GameButton.A,
        (0, 1): GameButton.LEFT,
        (1, 0): GameButton.UP,
        (1, 1): GameButton.UP,
    }.items():
        obs = _make_obs(in_battle=True, battle_main_menu=True, battle_menu_row=r, battle_menu_col=c)
        assert brain(obs)[0].button == exp

    # ~1.54x fp16 approximation of Gen 1's 1.5x STAB: Fire power=40 (score ~12.89) > Normal power=40 (11.64),
    # while Normal power=80 (13.64) > STAB Fire power=40 (12.89)!
    assert (
        brain(_make_obs(in_battle=True, battle_move_menu=True, battle_move_cursor=0))[0].button
        == GameButton.DOWN
    )
    assert (
        brain(_make_obs(in_battle=True, battle_move_menu=True, battle_move_cursor=1))[0].button
        == GameButton.A
    )
    obs_strong_nonstab = _make_obs(
        in_battle=True,
        battle_move_menu=True,
        battle_move_cursor=1,
        move_powers=(80, 40, 0, 0),
    )
    assert brain(obs_strong_nonstab)[0].button == GameButton.UP

    # Regression (#269): 0-PP damaging move at slot 0 + valid 0-power status move at slot 2
    obs_status = _make_obs(
        in_battle=True,
        battle_move_menu=True,
        battle_move_cursor=0,
        move_ids=(10, 0, 45, 0),
        move_powers=(40, 0, 0, 0),
        move_pps=(0, 0, 40, 0),
    )
    assert brain(obs_status)[0].button == GameButton.DOWN
    obs_status_at_2 = _make_obs(
        in_battle=True,
        battle_move_menu=True,
        battle_move_cursor=2,
        move_ids=(10, 0, 45, 0),
        move_powers=(40, 0, 0, 0),
        move_pps=(0, 0, 40, 0),
    )
    assert brain(obs_status_at_2)[0].button == GameButton.A


def test_dynamic_map_slots_no_aliasing_and_overflow_raises() -> None:
    """Regression (#270, #276): Route 22 Gate (0xC1) never aliases 0x01; 33rd map raises."""
    brain = WaveBrain()
    mem = brain.init_memory()
    _, mem = brain(_make_obs(map_id=0x01, is_indoor=False, x=5, y=5), mem)
    slot_viridian = brain._map_slot(mem, 0x01)
    _, mem = brain(_make_obs(map_id=0xC1, is_indoor=True, x=4, y=4), mem)
    slot_r22_gate = brain._map_slot(mem, 0xC1)
    assert slot_viridian != slot_r22_gate
    assert (int(mem.map_flags[slot_viridian].item()) & 2) == 0
    assert (int(mem.map_flags[slot_r22_gate].item()) & 2) != 0

    mem_full = brain.init_memory()
    for mid in range(MAX_SLOTS):
        assert brain._map_slot(mem_full, mid) == mid
    with pytest.raises(RuntimeError, match="MAX_SLOTS"):
        brain._map_slot(mem_full, MAX_SLOTS)


def test_wandering_npc_not_evicted_and_prestamp_spawn_check() -> None:
    """Regression (#276 Blocker #1): missed sighting keeps NPC boredom; first-sighting != spawn."""
    brain = WaveBrain()
    mem = brain.init_memory()
    # First sighting of NPCs on unseen tiles must NOT reset boredom of an existing room NPC
    s40 = brain._map_slot(mem, 40)
    mem.known_npcs[0] = torch.tensor([s40, 9, 2, 2, 250], dtype=torch.uint8)
    _, mem = brain(_make_obs(map_id=40, x=4, y=4, visible_npcs=((6, 4, 1),)), mem)
    assert (
        int(mem.known_npcs[0, 4].item()) == 250
    )  # slot 9 kept its boredom (not evicted or reset!)

    # Missed sighting clears stale tile coords (no phantom NPC!) while preserving slot & boredom
    mem.known_npcs[1, 4] = 240
    _, mem = brain(_make_obs(map_id=40, x=4, y=4, visible_npcs=()), mem)
    assert int(mem.known_npcs[1, 0].item()) == s40
    assert int(mem.known_npcs[1, 2].item()) == EMPTY_SLOT
    assert int(mem.known_npcs[1, 4].item()) == 240
    # When the wandering NPC walks back into view, its preserved boredom stays 240
    _, mem = brain(_make_obs(map_id=40, x=4, y=4, visible_npcs=((7, 4, 1),)), mem)
    assert int(mem.known_npcs[1, 2].item()) == 7
    assert int(mem.known_npcs[1, 4].item()) == 240


def test_locked_visible_door_suppressed_in_viewport() -> None:
    """Regression (#275, #276 Blocker #2): locked door inside viewport emits zero scent."""
    brain = WaveBrain()
    mem = brain.init_memory()
    s1 = brain._map_slot(mem, 1)
    mem.coarse_seen[s1, :] = 0xFF
    mem.known_doors[0] = torch.tensor([s1, 6, 4, LOCKED_DST], dtype=torch.uint8)
    assert brain._lookup_door(mem, s1, 6, 4) == -2
    out, _ = brain(
        _make_obs(map_id=1, is_indoor=False, x=4, y=4, visible_warp_coords=((6, 4),)), mem
    )
    assert out.button == GameButton.B
    assert out.peak_scent == 0.0


def test_multihop_edge_boredom_never_collapses_scent_to_zero() -> None:
    """Regression (#276 Blocker #3): 6-hop chain crossed 10x still propagates positive scent."""
    brain = WaveBrain()
    mem = brain.init_memory()
    edge_b = int(round(float(brain.mem_w[4].item())))
    norm_cap = int(round(float(brain.mem_w[2].item()))) - 1
    for u in range(6):
        mem.map_flags[u] = 1
        for _ in range(10):
            brain._record_edge(mem, u, u + 1, add_cost=edge_b, cap=norm_cap)
            brain._record_edge(mem, u + 1, u, add_cost=edge_b, cap=norm_cap)
    mem.map_flags[6] = 1 | 4  # frontier at 6 hops away
    ws = brain._world_scent(mem, cur_mid=0, dtype=torch.float32, dev=torch.device("cpu"))
    assert float(ws[1]) > 0.0


def test_split_map_route2_transit_after_blackout() -> None:
    """Regression (#286): external smell transits split map Route 2 (cur_mid) to South Gate."""
    brain = WaveBrain()
    mem = brain.init_memory()
    # Topology: SouthGate(1) <-> Forest(2) <-> NorthGate(3) <-> Route2(0) <-> Pewter(4) <-> Gym(5)
    for u, v in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5)):
        mem.map_flags[u] = 1
        mem.map_flags[v] = 1
        brain._record_edge(mem, u, v, 0)
        brain._record_edge(mem, v, u, 0)
    mem.map_flags[5] = 1 | 8  # blackout rematch on Gym(5)
    ws = brain._world_scent(mem, cur_mid=0, dtype=torch.float32, dev=torch.device("cpu"))
    assert float(ws[1]) > 150.0  # South Gate carries strong scent from Gym via Route 2 North!


def test_world_scent_zero_self_echo() -> None:
    brain = WaveBrain()
    mem = brain.init_memory()
    mem.map_flags[0] = 1 | 4
    mem.map_flags[1] = 1
    brain._record_edge(mem, 0, 1, 0)
    brain._record_edge(mem, 1, 0, 0)
    ws_from_0 = brain._world_scent(mem, cur_mid=0, dtype=torch.float32, dev=torch.device("cpu"))
    ws_from_1 = brain._world_scent(mem, cur_mid=1, dtype=torch.float32, dev=torch.device("cpu"))
    assert float(ws_from_0[0]) == 0.0
    assert float(ws_from_0[1]) == 0.0
    assert float(ws_from_1[0]) == pytest.approx(200.0)


def test_integer_tick_decay_and_locked_door_reopen_in_fp16() -> None:
    brain = WaveBrain().half()
    mem = brain.init_memory()
    obs = _make_obs(map_id=0, is_indoor=False, x=4, y=4)
    _, mem = brain(obs, mem)
    mem.cur_grid[1, 1] = 200
    s1, s40 = brain._map_slot(mem, 1), brain._map_slot(mem, 40)
    brain._record_edge(mem, 0, s1, 100)
    mem.known_npcs[0] = torch.tensor([s40, 1, 2, 2, 200], dtype=torch.uint8)
    mem.known_doors[0] = torch.tensor([s1, 5, 5, LOCKED_DST], dtype=torch.uint8)
    mem.known_doors[1] = torch.tensor([s1, 8, 8, LOCKED_MIN], dtype=torch.uint8)

    mem.scalars[R_STEP] = 95
    _, mem = brain(obs, mem)
    assert int(mem.cur_grid[1, 1].item()) == 199
    assert int(mem.edges[0, 2].item()) == 99
    assert int(mem.known_npcs[0, 4].item()) == 199
    assert int(mem.known_doors[0, 3].item()) == LOCKED_DST - 1
    assert int(mem.known_doors[1, 3].item()) == UNCROSSED_DST


def test_collinear_counter_talk_no_bored_npc_bleed() -> None:
    brain = WaveBrain()
    lw = np.ones((9, 10), dtype=bool)
    lw[3, 4] = False
    obs = _make_obs(
        x=4, y=4, walkable=lw, facing_onehot=(1.0, 0.0, 0.0, 0.0), visible_npcs=((4, 2, 1),)
    )
    assert brain(obs)[0].button == GameButton.A

    mem = brain.init_memory()
    s40 = brain._map_slot(mem, 40)
    mem.known_npcs[0] = torch.tensor([s40, 1, 4, 2, 0], dtype=torch.uint8)
    mem.known_npcs[1] = torch.tensor([s40, 2, 4, 3, 254], dtype=torch.uint8)
    obs2 = _make_obs(
        x=4,
        y=4,
        walkable=lw,
        facing_onehot=(1.0, 0.0, 0.0, 0.0),
        visible_npcs=((4, 2, 1), (4, 3, 2)),
    )
    assert brain(obs2, mem)[0].button != GameButton.A


def test_fp32_fp16_parity_overworld_and_battle() -> None:
    """Verify exact fp32 vs fp16 action & tight logit parity in overworld and battle."""
    b32, b16 = WaveBrain(), WaveBrain().half()
    cases = [
        _make_obs(map_id=0, is_indoor=False, x=2, y=4),
        _make_obs(in_battle=True, battle_main_menu=True, battle_menu_row=1, battle_menu_col=1),
        _make_obs(in_battle=True, battle_move_menu=True, battle_move_cursor=0),
        _make_obs(dialogue_active=True, is_indoor=True, player_hp=5, player_max_hp=20),
    ]
    for obs in cases:
        o32, _ = b32(obs)
        o16, _ = b16(obs)
        assert o32.button == o16.button
        assert torch.allclose(o32.button_logits, o16.button_logits.float(), atol=5e-2)


def test_swap_the_weights_causal_on_single_instance() -> None:
    """Causal Swap-The-Weights test on ONE WaveBrain instance (real params only)."""
    brain = WaveBrain()

    obs_ow = _make_obs(map_id=0, is_indoor=False, x=2, y=4, h=10, w=10)
    mem_a = brain.init_memory()
    mem_a.coarse_seen[brain._map_slot(mem_a, 0), :] = 0b00001111
    assert brain(obs_ow, mem_a)[0].button == GameButton.RIGHT

    obs_dlg = _make_obs(dialogue_active=True, is_indoor=True, player_hp=5, player_max_hp=20)
    assert brain(obs_dlg)[0].button == GameButton.A

    obs_mv = _make_obs(in_battle=True, battle_move_menu=True, battle_move_cursor=1)
    assert brain(obs_mv)[0].button == GameButton.A

    mem_npc_a = brain.init_memory()
    mem_npc_a.coarse_seen[brain._map_slot(mem_npc_a, 40), :] = 0xFF
    obs_npc = _make_obs(map_id=40, is_indoor=True, x=4, y=4, visible_npcs=((7, 4, 1),))
    assert brain(obs_npc, mem_npc_a)[0].button == GameButton.RIGHT

    brain.load_state_dict(_compile_alternate_wave_weights(brain))

    mem_b = brain.init_memory()
    mem_b.coarse_seen[brain._map_slot(mem_b, 0), :] = 0b00001111
    assert brain(obs_ow, mem_b)[0].button == GameButton.B
    assert brain(obs_dlg)[0].button == GameButton.B
    assert brain(obs_mv)[0].button == GameButton.DOWN
    mem_npc_b = brain.init_memory()
    mem_npc_b.coarse_seen[brain._map_slot(mem_npc_b, 40), :] = 0xFF
    assert brain(obs_npc, mem_npc_b)[0].button == GameButton.B


@pytest.mark.parametrize(("rom", "state"), [(RED_ROM, RED_STATE), (BLUE_ROM, BLUE_STATE)])
def test_real_rom_hide_warp_dest_starter_fp32_fp16_parity(rom: Path, state: Path) -> None:
    if not (rom.exists() and state.exists()):
        pytest.skip(f"ROM/state missing: {rom}, {state}")
    torch.set_num_threads(1)

    steps_hit: list[int] = []
    for half in (False, True):
        brain = WaveBrain().half() if half else WaveBrain()
        mem = brain.init_memory()
        with PokemonRedEnv(rom_path=rom, hide_warp_dest=True) as env:
            env.load_checkpoint(state)
            got_step = -1
            for step in range(900):
                obs = env.read_observation()
                if obs.party_count >= 1:
                    got_step = step
                    break
                out, mem = brain(obs, mem)
                env.press_raw_button(int(out.button))
            assert got_step > 0, f"Failed to obtain starter on {rom.name} (half={half})"
            assert mem.nbytes() == 4688
            assert int((mem.known_doors[:, 0] != EMPTY_SLOT).sum().item()) > 0
            steps_hit.append(got_step)

    assert steps_hit[0] == steps_hit[1], f"fp32/fp16 divergence: {steps_hit}"
