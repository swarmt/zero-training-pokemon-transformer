"""Unit tests for the 1080p WaveBrain dashboard renderer and video recorder."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from env.ram_map import BattleMode, BattleState, EnvObservation
from models import WaveBrain
from viz import WaveDashboardRenderer, compute_wave_diagnostics


def _make_obs(
    *,
    map_id: int = 0x33,
    map_name: str = "Viridian Forest",
    map_dims: tuple[int, int] = (24, 20),
    player_xy: tuple[int, int] = (8, 12),
    in_battle: bool = False,
    battle_main_menu: bool = False,
    battle_move_menu: bool = False,
    dialogue_active: bool = False,
    is_indoor: bool = False,
    visible_warp_coords: list[tuple[int, int]] | None = None,
    visible_npcs: list[tuple[int, int, int]] | None = None,
) -> EnvObservation:
    local = np.ones((9, 10), dtype=bool)
    local[0, :] = False
    local[:, 0] = False
    bs = BattleState(
        battle_mode=BattleMode.TRAINER if in_battle else BattleMode.OVERWORLD,
        player_species=176,
        player_level=14,
        player_hp=32,
        player_max_hp=39,
        player_types=(20, 20),
        player_moves=(10, 45, 52, 0),
        player_pps=(35, 40, 25, 0),
        enemy_species=169,
        enemy_level=12,
        enemy_hp=28 if in_battle else 0,
        enemy_max_hp=34 if in_battle else 0,
        enemy_types=(4, 5),
        has_potion=False,
        potion_count=0,
        player_move_types=[0, 0, 20, 0],
        player_move_powers=[40, 0, 40, 0],
        player_move_names=["SCRATCH", "GROWL", "EMBER", "---"],
    )
    return EnvObservation(
        map_id=map_id,
        map_name=map_name,
        map_dims=map_dims,
        is_indoor=is_indoor,
        player_x=player_xy[0],
        player_y=player_xy[1],
        facing_onehot=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        local_walkable=local,
        local_player_xy=(4, 4),
        visible_npcs=visible_npcs or [],
        warps=[],
        connections={} if is_indoor else {"north": 1},
        battle_mode=bs.battle_mode,
        in_battle=in_battle,
        dialogue_active=dialogue_active,
        battle_main_menu=battle_main_menu,
        battle_move_menu=battle_move_menu,
        battle_bag_menu=False,
        battle_party_menu=False,
        battle_menu_row=0,
        battle_menu_col=1 if battle_main_menu else 0,
        battle_move_cursor=0,
        battle_bag_cursor=0,
        battle_potion_slot=-1,
        party_count=1,
        party=[],
        party_fainted=False,
        party_hp_ratio=32.0 / 39.0,
        bag_items=[],
        bag_presence_mask=np.zeros((256,), dtype=bool),
        bag_hash=0,
        badges_mask=0,
        badge_count=0,
        player_hp=32,
        player_max_hp=39,
        enemy_hp=bs.enemy_hp,
        enemy_max_hp=bs.enemy_max_hp,
        player_types=bs.player_types,
        enemy_types=bs.enemy_types,
        move_ids=bs.player_moves,
        move_types=(0, 0, 20, 0),
        move_powers=(40, 0, 40, 0),
        move_pps=bs.player_pps,
        move_names=("SCRATCH", "GROWL", "EMBER", "---"),
        has_potion=False,
        potion_count=0,
        battle_state=bs,
        visible_warp_coords=visible_warp_coords or [(10, 10)],
    )


def _synthetic_gb_screen(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    palette = np.array(
        [[224, 248, 208], [136, 192, 112], [52, 104, 86], [8, 24, 32]], dtype=np.uint8
    )
    tiles = rng.integers(0, 4, size=(18, 20))
    return palette[np.repeat(np.repeat(tiles, 8, axis=0), 8, axis=1)]


@pytest.mark.parametrize("use_fp16", [False, True])
@pytest.mark.parametrize("mode", ["overworld", "battle_main", "battle_move", "dialogue"])
def test_render_wave_dashboard_all_modes_and_dtypes(use_fp16: bool, mode: str) -> None:
    brain = WaveBrain().half() if use_fp16 else WaveBrain()
    mem = brain.init_memory()
    obs = _make_obs(
        in_battle=mode in ("battle_main", "battle_move"),
        battle_main_menu=mode == "battle_main",
        battle_move_menu=mode == "battle_move",
        dialogue_active=mode == "dialogue",
        visible_npcs=[(9, 12, 1)] if mode == "overworld" else [],
        is_indoor=mode == "dialogue",
    )
    out, mem = brain(obs, mem)
    mem_before = mem.cur_grid.clone()

    renderer = WaveDashboardRenderer(width=1920, height=1080)
    frame = renderer.render_frame(_synthetic_gb_screen(1), obs, out, mem, step=1234, brain=brain)

    assert frame.shape == (1080, 1920, 3)
    assert frame.dtype == np.uint8
    assert float(frame.std()) > 15.0
    assert (mem.cur_grid == mem_before).all(), "render_frame must never mutate WaveMemory"

    diag = compute_wave_diagnostics(brain, obs, mem)
    assert diag.param_count == 17
    assert diag.weight_bytes == (34 if use_fp16 else 68)
    assert diag.persistent_bytes == 4688


def test_modes_are_visually_distinct_and_rgba_supported() -> None:
    brain = WaveBrain()
    mem = brain.init_memory()
    obs_ov = _make_obs()
    out_ov, mem = brain(obs_ov, mem)

    obs_btl = _make_obs(in_battle=True, battle_move_menu=True)
    out_btl, mem = brain(obs_btl, mem)

    gb_rgba = np.concatenate(
        [_synthetic_gb_screen(2), np.full((144, 160, 1), 255, dtype=np.uint8)], axis=2
    )
    renderer = WaveDashboardRenderer()
    f_ov = renderer.render_frame(gb_rgba, obs_ov, out_ov, mem, step=10, brain=brain)
    f_btl = renderer.render_frame(gb_rgba, obs_btl, out_btl, mem, step=11, brain=brain)

    assert not np.array_equal(f_ov, f_btl)


def test_save_screenshot_and_mp4_recording(tmp_path: Path) -> None:
    brain = WaveBrain().half()
    mem = brain.init_memory()
    obs = _make_obs()
    out, mem = brain(obs, mem)
    gb = _synthetic_gb_screen(3)

    mp4_path = tmp_path / "wave_test.mp4"
    png_path = tmp_path / "wave_shot.png"

    with WaveDashboardRenderer(fps=30, output_video_path=mp4_path) as renderer:
        frame = renderer.render_frame(gb, obs, out, mem, step=1, brain=brain)
        renderer.render_frame(gb, obs, out, mem, step=2, brain=brain)
        renderer.save_screenshot(frame, png_path)

    assert png_path.is_file() and png_path.stat().st_size > 10_000
    assert mp4_path.is_file() and mp4_path.stat().st_size > 5_000

    cap = cv2.VideoCapture(str(mp4_path))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1920
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 1080
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 2
    finally:
        cap.release()


def test_render_performance_fast() -> None:
    import torch

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        brain = WaveBrain()
        mem = brain.init_memory()
        obs = _make_obs(map_dims=(24, 20))
        out, mem = brain(obs, mem)
        gb = _synthetic_gb_screen(4)
        renderer = WaveDashboardRenderer()
        # Warmup
        renderer.render_frame(gb, obs, out, mem, step=0, brain=brain)

        t0 = time.perf_counter()
        for i in range(10):
            renderer.render_frame(gb, obs, out, mem, step=i + 1, brain=brain)
        ms_per_frame = (time.perf_counter() - t0) * 1000.0 / 10.0
        assert ms_per_frame < 120.0, f"Too slow: {ms_per_frame:.1f} ms/frame"
    finally:
        torch.set_num_threads(prev_threads)
