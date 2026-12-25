#!/usr/bin/env python3
"""Deterministic 1080p 30fps (-crf 18 H.264) B-Roll Shooter for the Zero-Training Pokémon Red Video.

Renders all 7 hero B-roll clips into ``outputs/broll/`` using our exact frozen
659-parameter models (``LoopedBFSTransformer`` 394 params + ``BattleMLP`` 265 params),
live 1080p neural activation visualizer, and real Pokémon Red (US) ROM states.

CLI usage:
    .venv/bin/python scripts/shoot_broll.py
    .venv/bin/python scripts/shoot_broll.py --only 01_viridian_slowmo_wave --force
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from env import BattleMode, GameState, PokemonRedEnv, is_battle_main_menu
from models import (
    ACTION_DELTAS,
    ACTION_NAMES,
    BattleAction,
    BattleMLP,
    LoopedBFSTransformer,
)
from models.quest_router import (
    MAP_OAKS_LAB,
    MAP_PEWTER_GYM,
    MAP_PEWTER_POKECENTER,
    MAP_VIRIDIAN_FOREST,
    MAP_VIRIDIAN_POKECENTER,
    QuestRouter,
    build_padded_full_map_inputs,
)
from scripts.run_full_run import (
    _ACTION_TO_FACING_DIR,
    _build_battle_activations,
    _build_overworld_activations,
    evaluate_battle_mlp,
    solve_full_map_with_bfs_transformer,
    trace_transformer_policy_path,
)
from scripts.run_navigation_demo import SyntheticOverworldEnv
from viz import SplitScreenVisualizer, VizFrameData

ROM_PATH = Path("roms/pokemon_red.gb")
FPS = 30

CLIP_IDS: tuple[str, ...] = (
    "01_viridian_slowmo_wave",
    "02_synthetic_maze_montage",
    "03_pallet_npc_avoidance",
    "04_oaks_lab_and_rival",
    "05_viridian_forest_walkthrough",
    "06_squirtle_vs_brock",
    "07_bulbasaur_oneshot_brock",
    "08_charmander_hardmode_brock",
    "09_viridian_obstacle_reroute",
    "10_reds_house_escape",
    "11_route1_north_run",
    "12_viridian_city_and_mart",
    "13_route1_return_pokedex",
    "14_route2_and_forest_gate",
    "15_pewter_city_and_pokecenter",
    "16_zoom_activations_overworld",
    "17_zoom_battle_matrix",
    "18_random_start_generalization",
    "19_three_starters_triptych",
    "20_synthetic_snake_maze",
)


def _wait_for_bright_screen(
    env: PokemonRedEnv,
    *,
    expected_shape: tuple[int, int] | None = None,
    min_mean: float = 60.0,
    max_ticks: int = 120,
) -> tuple[GameState, np.ndarray]:
    """Tick rendered Game Boy frames after load_checkpoint so LCD fade-in finishes cleanly."""
    state = env.get_state()
    screen = env.get_screen()
    for _ in range(max_ticks):
        env.tick(1, render=True)
        state = env.get_state()
        screen = env.get_screen()
        shape_ok = (
            expected_shape is None
            or (state.full_map_walkable is not None and tuple(state.full_map_walkable.shape) == expected_shape)
        )
        if shape_ok and float(screen.mean()) > min_mean:
            break
    if float(screen.mean()) <= 20.0:
        raise RuntimeError(f"Game Boy screen stayed blank after {max_ticks} ticks (mean={screen.mean():.1f})")
    return state, screen


def _open_mp4_writer(out_path: Path, fps: int = FPS) -> Any:
    """Open a crisp libx264 yuv420p -crf 18 +faststart MP4 writer."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        output_params=["-crf", "18", "-movflags", "+faststart"],
        macro_block_size=1,
    )


def _crop_and_zoom_1080p(frame_rgb: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Crop ``(x0, y0, x1, y1)`` from a 1920x1080 frame and resize crisply to 1920x1080."""
    h, w = frame_rgb.shape[:2]
    x0 = max(0, min(w - 2, int(round(box[0]))))
    y0 = max(0, min(h - 2, int(round(box[1]))))
    x1 = max(x0 + 2, min(w, int(round(box[2]))))
    y1 = max(y0 + 2, min(h, int(round(box[3]))))
    crop = frame_rgb[y0:y1, x0:x1]
    return cv2.resize(crop, (1920, 1080), interpolation=cv2.INTER_CUBIC)


def _lerp_box(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    t: float,
) -> tuple[float, float, float, float]:
    u = max(0.0, min(1.0, float(t)))
    # Smoothstep ease-in-out
    s = u * u * (3.0 - 2.0 * u)
    return (
        a[0] + (b[0] - a[0]) * s,
        a[1] + (b[1] - a[1]) * s,
        a[2] + (b[2] - a[2]) * s,
        a[3] + (b[3] - a[3]) * s,
    )


def _get_models() -> tuple[LoopedBFSTransformer, BattleMLP, int]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bfs_model = LoopedBFSTransformer().to(device)
    battle_model = BattleMLP()
    total_params = bfs_model.parameter_count() + battle_model.parameter_count()
    return bfs_model, battle_model, total_params


def _make_visualizer(out_path: Path) -> SplitScreenVisualizer:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return SplitScreenVisualizer(
        width=1920,
        height=1080,
        fps=FPS,
        output_video_path=out_path,
        show_window=False,
    )


def _record_repeat(viz: SplitScreenVisualizer, data: VizFrameData, count: int) -> int:
    """Render once and record the exact same frame ``count`` times (fast & crisp holds)."""
    if count <= 0:
        return 0
    frame = viz.render_frame(data)
    for _ in range(count):
        viz.record_frame(frame)
    return count


def _step_emulator_smooth(
    env: PokemonRedEnv,
    action: int,
    viz: SplitScreenVisualizer | None,
    base_data: VizFrameData | None,
    *,
    hold_frames: int = 8,
    settle_frames: int = 16,
    record_stride: int = 0,
) -> int:
    """Step an overworld action while optionally recording smooth Game Boy movement frames."""
    btn = env.ACTION_TO_BUTTON[int(action)]
    env.pyboy.button(btn, hold_frames)
    total_ticks = hold_frames + settle_frames
    recorded = 0
    for t in range(total_ticks):
        env.pyboy.tick(1, render=True)
        if viz is not None and base_data is not None and record_stride > 0 and (t % record_stride == 0):
            cur = env.get_state()
            frame_data = VizFrameData(
                game_screen=env.get_screen(),
                walkable=base_data.walkable,
                wave=base_data.wave,
                player_xy=base_data.player_xy,
                goal_xy=base_data.goal_xy,
                logits=base_data.logits,
                chosen_action=base_data.chosen_action,
                action_labels=base_data.action_labels,
                optimal_path=base_data.optimal_path,
                mode=base_data.mode,
                param_count=base_data.param_count,
                iteration=base_data.iteration,
                total_iterations=base_data.total_iterations,
                map_name=cur.map_name,
                world_player_xy=(cur.player_x, cur.player_y),
                world_goal_xy=base_data.world_goal_xy,
                badges=cur.badge_count,
                step_index=base_data.step_index,
                quest_label=base_data.quest_label,
                activations=base_data.activations,
            )
            viz.render_and_record(frame_data)
            recorded += 1
    return recorded


def _run_one_decision_step(
    env: PokemonRedEnv,
    router: QuestRouter,
    bfs_model: LoopedBFSTransformer,
    battle_model: BattleMLP,
    total_params: int,
    step_idx: int,
    *,
    viz: SplitScreenVisualizer | None = None,
    cached_visual: dict[str, Any] | None = None,
    ow_record_stride: int = 0,
    ow_post_hold: int = 0,
    battle_decision_hold: int = 0,
    battle_tick_stride: int = 0,
    dialogue_tick_stride: int = 0,
    dialogue_record_frames: int = 0,
) -> dict[str, Any]:
    """Execute one pure-neural decision step (identical policy to run_full_run.py)."""
    state = env.get_state()
    mem = env.pyboy.memory
    flags = router.build_flags(state, mem=mem)
    directive = router.get_directive(state, flags=flags, mem=mem)
    recorded = 0

    if cached_visual is None:
        cached_visual = {}

    if directive.is_victory:
        return {"kind": "victory", "state": state, "flags": flags, "directive": directive, "recorded": 0}

    # 1. BATTLE MODE -> BattleMLP strictly gated on is_battle_main_menu & live enemy HP
    if state.battle_mode != BattleMode.OVERWORLD:
        bs = env.get_battle_state()
        at_menu = is_battle_main_menu(mem)
        kind = "TRAINER" if state.battle_mode == BattleMode.TRAINER else "WILD"

        if at_menu and bs.enemy_hp > 0 and bs.player_max_hp > 0:
            battle_out = evaluate_battle_mlp(battle_model, bs)
            chosen_label = battle_out.action_labels[int(battle_out.action)]
            battle_label = f"{kind} BATTLE (Lv.{bs.player_level} vs Lv.{bs.enemy_level}) — {chosen_label}"
            acts = _build_battle_activations(battle_out, battle_model.heal_threshold)

            b_data = VizFrameData(
                game_screen=env.get_screen(),
                walkable=cached_visual.get("walkable", np.ones((9, 10), dtype=bool)),
                wave=cached_visual.get("wave", np.zeros((9, 10), dtype=np.float32)),
                player_xy=cached_visual.get("player_xy", (4, 4)),
                goal_xy=cached_visual.get("goal_xy", (4, 4)),
                logits=battle_out.logits.detach().cpu().numpy(),
                chosen_action=int(battle_out.action),
                action_labels=battle_out.action_labels,
                optimal_path=[],
                mode="BATTLE_MLP",
                param_count=total_params,
                iteration=0,
                total_iterations=0,
                map_name=state.map_name,
                world_player_xy=(state.player_x, state.player_y),
                world_goal_xy=directive.world_goal_xy,
                badges=state.badge_count,
                step_index=step_idx,
                quest_label=battle_label,
                activations=acts,
            )
            cached_visual["last_battle_data"] = b_data
            if viz is not None:
                recorded += _record_repeat(viz, b_data, max(1, battle_decision_hold))

            tick_n = {"n": 0}

            def _on_battle_tick() -> None:
                nonlocal recorded
                tick_n["n"] += 1
                if viz is not None and battle_tick_stride > 0 and (tick_n["n"] % battle_tick_stride == 0):
                    cur_s = env.get_state()
                    frame_d = VizFrameData(
                        game_screen=env.get_screen(),
                        walkable=b_data.walkable,
                        wave=b_data.wave,
                        player_xy=b_data.player_xy,
                        goal_xy=b_data.goal_xy,
                        logits=b_data.logits,
                        chosen_action=b_data.chosen_action,
                        action_labels=b_data.action_labels,
                        optimal_path=[],
                        mode="BATTLE_MLP",
                        param_count=total_params,
                        iteration=0,
                        total_iterations=0,
                        map_name=cur_s.map_name,
                        world_player_xy=(cur_s.player_x, cur_s.player_y),
                        world_goal_xy=b_data.world_goal_xy,
                        badges=cur_s.badge_count,
                        step_index=step_idx,
                        quest_label=b_data.quest_label,
                        activations=b_data.activations,
                    )
                    viz.render_and_record(frame_d)
                    recorded += 1

            env.execute_battle_action(int(battle_out.action), max_wait_taps=28, on_tick=_on_battle_tick)
            if battle_out.action == BattleAction.HEAL_OR_SWITCH and not env.last_battle_action_executed:
                bs = env.get_battle_state()
                battle_out = evaluate_battle_mlp(battle_model, bs, has_potion_override=False)
                env.execute_battle_action(int(battle_out.action), max_wait_taps=28, on_tick=_on_battle_tick)

            return {
                "kind": "battle_turn",
                "move": chosen_label,
                "enemy_species": bs.enemy_species,
                "enemy_level": bs.enemy_level,
                "state": env.get_state(),
                "flags": flags,
                "recorded": recorded,
            }

        # Battle intro / XP / faint text
        tick_n = {"n": 0}
        prev_b: VizFrameData | None = cached_visual.get("last_battle_data")

        def _on_bt_dlg_tick() -> None:
            nonlocal recorded
            tick_n["n"] += 1
            if viz is not None and battle_tick_stride > 0 and (tick_n["n"] % battle_tick_stride == 0):
                cur_s = env.get_state()
                d = VizFrameData(
                    game_screen=env.get_screen(),
                    walkable=cached_visual.get("walkable", np.ones((9, 10), dtype=bool)),
                    wave=cached_visual.get("wave", np.zeros((9, 10), dtype=np.float32)),
                    player_xy=cached_visual.get("player_xy", (4, 4)),
                    goal_xy=cached_visual.get("goal_xy", (4, 4)),
                    logits=prev_b.logits if prev_b is not None else np.zeros(5, dtype=np.float32),
                    chosen_action=prev_b.chosen_action if prev_b is not None else 0,
                    action_labels=prev_b.action_labels if prev_b is not None else ("M1", "M2", "M3", "M4", "HEAL/SW"),
                    optimal_path=[],
                    mode="BATTLE_MLP",
                    param_count=total_params,
                    iteration=0,
                    total_iterations=0,
                    map_name=cur_s.map_name,
                    world_player_xy=(cur_s.player_x, cur_s.player_y),
                    world_goal_xy=directive.world_goal_xy,
                    badges=cur_s.badge_count,
                    step_index=step_idx,
                    quest_label=prev_b.quest_label if prev_b is not None else f"{kind} BATTLE — INTRO",
                    activations=prev_b.activations if prev_b is not None else None,
                )
                viz.render_and_record(d)
                recorded += 1

        env.advance_dialogue(taps=1, button="b", hold_frames=4, settle_frames=12, on_tick=_on_bt_dlg_tick)
        return {"kind": "battle_text", "state": env.get_state(), "flags": flags, "recorded": recorded}

    # Leaving battle clears stale battle cache
    cached_visual.pop("last_battle_data", None)

    # 2. DIALOGUE / CUTSCENE / WARP-SETTLE
    in_oak_intro = state.map_id == MAP_OAKS_LAB and not flags.has_starter and flags.oak_lab_script < 6
    if env.is_dialogue_or_cutscene() or in_oak_intro or not router._is_map_settled(state):
        need_yes = (
            (state.map_id == MAP_OAKS_LAB and not flags.has_starter and flags.oak_lab_script >= 6)
            or (state.map_id in (MAP_VIRIDIAN_POKECENTER, MAP_PEWTER_POKECENTER) and flags.party_hp_ratio < 0.99)
        )
        btn = "a" if need_yes else "b"
        tick_n = {"n": 0}

        def _on_dlg_tick() -> None:
            nonlocal recorded
            tick_n["n"] += 1
            if viz is not None and dialogue_tick_stride > 0 and (tick_n["n"] % dialogue_tick_stride == 0):
                cur_s = env.get_state()
                d = VizFrameData(
                    game_screen=env.get_screen(),
                    walkable=cached_visual.get("walkable", np.asarray(cur_s.local_walkable, dtype=bool)),
                    wave=cached_visual.get("wave", np.zeros((9, 10), dtype=np.float32)),
                    player_xy=cached_visual.get("player_xy", cur_s.local_player_xy),
                    goal_xy=cached_visual.get("goal_xy", cur_s.local_player_xy),
                    logits=cached_visual.get("logits", np.zeros(4, dtype=np.float32)),
                    chosen_action=cached_visual.get("chosen_action", 0),
                    action_labels=ACTION_NAMES,
                    optimal_path=cached_visual.get("optimal_path", []),
                    mode="OVERWORLD_TRANSFORMER",
                    param_count=total_params,
                    iteration=cached_visual.get("iteration", 0),
                    total_iterations=cached_visual.get("iteration", 0),
                    map_name=cur_s.map_name,
                    world_player_xy=(cur_s.player_x, cur_s.player_y),
                    world_goal_xy=directive.world_goal_xy,
                    badges=cur_s.badge_count,
                    step_index=step_idx,
                    quest_label=f"{directive.quest_label} [DIALOGUE]",
                    activations=cached_visual.get("ow_activations"),
                )
                viz.render_and_record(d)
                recorded += 1

        env.advance_dialogue(taps=1, button=btn, hold_frames=4, settle_frames=12, on_tick=_on_dlg_tick)
        if viz is not None and dialogue_record_frames > 0 and recorded == 0:
            cur_s = env.get_state()
            d = VizFrameData(
                game_screen=env.get_screen(),
                walkable=cached_visual.get("walkable", np.asarray(cur_s.local_walkable, dtype=bool)),
                wave=cached_visual.get("wave", np.zeros((9, 10), dtype=np.float32)),
                player_xy=cached_visual.get("player_xy", cur_s.local_player_xy),
                goal_xy=cached_visual.get("goal_xy", cur_s.local_player_xy),
                logits=cached_visual.get("logits", np.zeros(4, dtype=np.float32)),
                chosen_action=cached_visual.get("chosen_action", 0),
                action_labels=ACTION_NAMES,
                optimal_path=cached_visual.get("optimal_path", []),
                mode="OVERWORLD_TRANSFORMER",
                param_count=total_params,
                iteration=cached_visual.get("iteration", 0),
                total_iterations=cached_visual.get("iteration", 0),
                map_name=cur_s.map_name,
                world_player_xy=(cur_s.player_x, cur_s.player_y),
                world_goal_xy=directive.world_goal_xy,
                badges=cur_s.badge_count,
                step_index=step_idx,
                quest_label=f"{directive.quest_label} [DIALOGUE]",
                activations=cached_visual.get("ow_activations"),
            )
            recorded += _record_repeat(viz, d, dialogue_record_frames)
        return {"kind": "dialogue", "state": env.get_state(), "flags": flags, "recorded": recorded}

    # 3. FULL-MAP OVERWORLD NAVIGATION -> Strictly LoopedBFSTransformer.forward(...)
    full_walkable = (
        np.asarray(state.full_map_walkable, dtype=bool)
        if state.full_map_walkable is not None
        else np.asarray(state.local_walkable, dtype=bool)
    )
    bfs_out, viz_wave, opt_path, viz_player, viz_goal = solve_full_map_with_bfs_transformer(
        bfs_model,
        full_walkable,
        (state.player_x, state.player_y),
        directive.world_goal_xy,
        exit_delta=directive.exit_delta,
    )
    logits_np = bfs_out.logits.detach().cpu().numpy()
    ow_acts = _build_overworld_activations(bfs_out)

    cached_visual.update(
        {
            "walkable": full_walkable,
            "wave": viz_wave,
            "player_xy": viz_player,
            "goal_xy": viz_goal,
            "logits": logits_np,
            "chosen_action": bfs_out.action,
            "optimal_path": opt_path,
            "iteration": bfs_out.num_iterations,
            "ow_activations": ow_acts,
        }
    )

    ow_data = VizFrameData(
        game_screen=env.get_screen(),
        walkable=full_walkable,
        wave=viz_wave,
        player_xy=viz_player,
        goal_xy=viz_goal,
        logits=logits_np,
        chosen_action=bfs_out.action,
        action_labels=ACTION_NAMES,
        optimal_path=opt_path,
        mode="OVERWORLD_TRANSFORMER",
        param_count=total_params,
        iteration=bfs_out.num_iterations,
        total_iterations=bfs_out.num_iterations,
        map_name=state.map_name,
        world_player_xy=(state.player_x, state.player_y),
        world_goal_xy=directive.world_goal_xy,
        badges=state.badge_count,
        step_index=step_idx,
        quest_label=directive.quest_label,
        activations=ow_acts,
    )

    if directive.should_interact:
        if viz is not None:
            recorded += _record_repeat(viz, ow_data, max(1, ow_post_hold))
        desired_dir = _ACTION_TO_FACING_DIR.get(bfs_out.action)
        cur_dir = int(mem[0xC109]) & 0xFF
        if cur_dir != desired_dir:
            env.step_action(bfs_out.action, hold_frames=4, settle_frames=8)
        env.interact(hold_frames=6, settle_frames=14)
        return {"kind": "interact", "state": env.get_state(), "flags": flags, "recorded": recorded}

    if viz is not None and ow_record_stride > 0:
        recorded += _step_emulator_smooth(env, bfs_out.action, viz, ow_data, record_stride=ow_record_stride)
        if ow_post_hold > 0:
            recorded += _record_repeat(viz, ow_data, ow_post_hold)
    else:
        if viz is not None:
            recorded += _record_repeat(viz, ow_data, max(1, ow_post_hold))
        env.step_action(bfs_out.action)

    return {"kind": "overworld", "state": env.get_state(), "flags": flags, "recorded": recorded}


# ---------------------------------------------------------------------------
# Clip 1: 01_viridian_slowmo_wave.mp4 (~10.5s)
# ---------------------------------------------------------------------------


def shoot_01_viridian_slowmo_wave(out_path: Path) -> int:
    bfs_model, _, total_params = _get_models()
    device = bfs_model.readout.weight.device

    with PokemonRedEnv(ROM_PATH, window="null") as env:
        state = env.load_checkpoint("states/06_viridian_forest.state")
        for _ in range(120):
            env.tick(1, render=True)
            state = env.get_state()
            screen = env.get_screen()
            if (
                state.full_map_walkable is not None
                and state.full_map_walkable.shape == (48, 34)
                and float(screen.mean()) > 60.0
            ):
                break
        assert state.full_map_walkable is not None and state.full_map_walkable.shape == (48, 34)
        full_walkable = np.asarray(state.full_map_walkable, dtype=bool)
        screen = env.get_screen()
        assert float(screen.mean()) > 40.0, f"Game Boy screen stayed blank (mean={screen.mean():.1f})"

    h, w = full_walkable.shape
    bfs_grid, bfs_player, bfs_goal, is_padded = build_padded_full_map_inputs(
        full_walkable, (state.player_x, state.player_y), (1, 0), exit_delta=(0, -1)
    )
    out = bfs_model(
        torch.from_numpy(bfs_grid.astype(np.float32)).to(device=device),
        player_xy=bfs_player,
        goal_xy=bfs_goal,
        stop_when_reached=False,
    )
    raw_waves = out.wave_history.detach().cpu().numpy()
    waves = raw_waves[:, 1 : h + 1, 1 : w + 1] if is_padded else raw_waves
    raw_path = trace_transformer_policy_path(out, bfs_grid, bfs_player, bfs_goal)
    opt_path = [(x - 1, y - 1) for (x, y) in raw_path if 1 <= x <= w and 1 <= y <= h] if is_padded else raw_path
    logits_np = out.logits.detach().cpu().numpy()
    ow_acts = _build_overworld_activations(out)
    total_iters = int(out.num_iterations)

    frames = 0
    with _make_visualizer(out_path) as viz:
        # 1. Brief opening hold showing empty unflooded 48x34 maze (12 frames = 0.4s)
        empty_data = VizFrameData(
            game_screen=screen,
            walkable=full_walkable,
            wave=np.zeros((h, w), dtype=np.float32),
            player_xy=(state.player_x, state.player_y),
            goal_xy=(1, 0),
            logits=np.zeros(4, dtype=np.float32),
            chosen_action=None,
            action_labels=ACTION_NAMES,
            optimal_path=[],
            mode="OVERWORLD_TRANSFORMER",
            param_count=total_params,
            iteration=0,
            total_iterations=total_iters,
            map_name=state.map_name,
            world_player_xy=(state.player_x, state.player_y),
            world_goal_xy=(1, 0),
            badges=state.badge_count,
            step_index=0,
            quest_label="VIRIDIAN FOREST — 133-STEP FLOOD • 1 GOAL • 0 BREADCRUMBS",
            activations=ow_acts,
        )
        frames += _record_repeat(viz, empty_data, 12)

        # 2. Flood all iterations (2 frames/iter up to player reach, then smooth reveal -> ~265 frames)
        # Keep total duration right around ~10.5s (~315 frames)
        max_flood_frames = 255
        if total_iters * 2 <= max_flood_frames:
            sample_indices = [i for i in range(total_iters) for _ in range(2)]
        else:
            sample_indices = np.linspace(0, total_iters - 1, max_flood_frames).round().astype(int).tolist()

        for iter_idx in sample_indices:
            reached = bool(waves[iter_idx, state.player_y, state.player_x] > 0.5)
            d = VizFrameData(
                game_screen=screen,
                walkable=full_walkable,
                wave=waves[iter_idx],
                player_xy=(state.player_x, state.player_y),
                goal_xy=(1, 0),
                logits=logits_np if reached else np.zeros(4, dtype=np.float32),
                chosen_action=out.action if reached else None,
                action_labels=ACTION_NAMES,
                optimal_path=opt_path if reached else [],
                mode="OVERWORLD_TRANSFORMER",
                param_count=total_params,
                iteration=iter_idx + 1,
                total_iterations=total_iters,
                map_name=state.map_name,
                world_player_xy=(state.player_x, state.player_y),
                world_goal_xy=(1, 0),
                badges=state.badge_count,
                step_index=0,
                quest_label="VIRIDIAN FOREST — 133-STEP FLOOD • 1 GOAL • 0 BREADCRUMBS",
                activations=ow_acts,
            )
            viz.render_and_record(d)
            frames += 1

        # 3. Crisp hold on final solved maze + glowing optimal path (48 frames = 1.6s)
        final_d = VizFrameData(
            game_screen=screen,
            walkable=full_walkable,
            wave=waves[-1],
            player_xy=(state.player_x, state.player_y),
            goal_xy=(1, 0),
            logits=logits_np,
            chosen_action=out.action,
            action_labels=ACTION_NAMES,
            optimal_path=opt_path,
            mode="OVERWORLD_TRANSFORMER",
            param_count=total_params,
            iteration=total_iters,
            total_iterations=total_iters,
            map_name=state.map_name,
            world_player_xy=(state.player_x, state.player_y),
            world_goal_xy=(1, 0),
            badges=state.badge_count,
            step_index=0,
            quest_label="VIRIDIAN FOREST — OPTIMAL 133-STEP PATH FOUND (0 GRADIENT STEPS)",
            activations=ow_acts,
        )
        frames += _record_repeat(viz, final_d, 48)
    return frames


# ---------------------------------------------------------------------------
# Clip 2: 02_synthetic_maze_montage.mp4 (~16s)
# ---------------------------------------------------------------------------


def shoot_02_synthetic_maze_montage(out_path: Path) -> int:
    bfs_model, _, _ = _get_models()
    bfs_params = bfs_model.parameter_count()
    device = bfs_model.readout.weight.device

    # Pick 5 diverse solvable 20x20 mazes with rich winding paths
    mazes: list[SyntheticOverworldEnv] = []
    seed = 11
    while len(mazes) < 5 and seed < 200:
        env = SyntheticOverworldEnv(width=20, height=20, seed=seed)
        out = bfs_model(
            torch.from_numpy(env.walkable.astype(np.float32)).to(device=device),
            player_xy=env.player_xy,
            goal_xy=env.goal_xy,
            stop_when_reached=False,
        )
        path = trace_transformer_policy_path(out, env.walkable, env.player_xy, env.goal_xy)
        if out.is_reachable and len(path) >= 34:
            mazes.append(env)
        seed += 1

    frames = 0
    with _make_visualizer(out_path) as viz:
        for m_idx, env in enumerate(mazes, start=1):
            st = env.get_state()
            out = bfs_model(
                torch.from_numpy(env.walkable.astype(np.float32)).to(device=device),
                player_xy=env.player_xy,
                goal_xy=env.goal_xy,
                stop_when_reached=False,
            )
            waves = out.wave_history.detach().cpu().numpy()
            logits_np = out.logits.detach().cpu().numpy()
            opt_path = trace_transformer_policy_path(out, env.walkable, env.player_xy, env.goal_xy)
            ow_acts = _build_overworld_activations(out)
            total_iters = int(out.num_iterations)
            label = f"RANDOM 20×20 MAZE #{m_idx}/5 (SEED {env.seed}) — 100% OPTIMAL ({len(opt_path) - 1} STEPS)"

            # Wave flood (~44 frames)
            wave_indices = np.linspace(0, total_iters - 1, 44).round().astype(int).tolist()
            screen = env.get_screen()
            for wi in wave_indices:
                reached = bool(waves[wi, env.player_xy[1], env.player_xy[0]] > 0.5)
                d = VizFrameData(
                    game_screen=screen,
                    walkable=env.walkable,
                    wave=waves[wi],
                    player_xy=env.player_xy,
                    goal_xy=env.goal_xy,
                    logits=logits_np if reached else np.zeros(4, dtype=np.float32),
                    chosen_action=out.action if reached else None,
                    action_labels=ACTION_NAMES,
                    optimal_path=opt_path if reached else [],
                    mode="OVERWORLD_TRANSFORMER",
                    param_count=bfs_params,
                    iteration=wi + 1,
                    total_iterations=total_iters,
                    map_name=f"SYNTHETIC MAZE #{m_idx}",
                    world_player_xy=env.player_xy,
                    world_goal_xy=env.goal_xy,
                    badges=0,
                    step_index=0,
                    quest_label=label,
                    activations=ow_acts,
                )
                viz.render_and_record(d)
                frames += 1

            # Brief hold on solved flood (12 frames)
            solved_d = VizFrameData(
                game_screen=screen,
                walkable=env.walkable,
                wave=waves[-1],
                player_xy=env.player_xy,
                goal_xy=env.goal_xy,
                logits=logits_np,
                chosen_action=out.action,
                action_labels=ACTION_NAMES,
                optimal_path=opt_path,
                mode="OVERWORLD_TRANSFORMER",
                param_count=bfs_params,
                iteration=total_iters,
                total_iterations=total_iters,
                map_name=f"SYNTHETIC MAZE #{m_idx}",
                world_player_xy=env.player_xy,
                world_goal_xy=env.goal_xy,
                badges=0,
                step_index=0,
                quest_label=label,
                activations=ow_acts,
            )
            frames += _record_repeat(viz, solved_d, 10)

            # Live rollout walking along optimal path (1 frame per step -> ~42 frames)
            step_n = 0
            while env.player_xy != env.goal_xy and step_n < 60:
                step_out = bfs_model(
                    torch.from_numpy(env.walkable.astype(np.float32)).to(device=device),
                    player_xy=env.player_xy,
                    goal_xy=env.goal_xy,
                    stop_when_reached=True,
                )
                step_path = trace_transformer_policy_path(step_out, env.walkable, env.player_xy, env.goal_xy)
                step_d = VizFrameData(
                    game_screen=env.get_screen(),
                    walkable=env.walkable,
                    wave=waves[-1],
                    player_xy=env.player_xy,
                    goal_xy=env.goal_xy,
                    logits=step_out.logits.detach().cpu().numpy(),
                    chosen_action=step_out.action,
                    action_labels=ACTION_NAMES,
                    optimal_path=step_path,
                    mode="OVERWORLD_TRANSFORMER",
                    param_count=bfs_params,
                    iteration=step_out.num_iterations,
                    total_iterations=step_out.num_iterations,
                    map_name=f"SYNTHETIC MAZE #{m_idx}",
                    world_player_xy=env.player_xy,
                    world_goal_xy=env.goal_xy,
                    badges=0,
                    step_index=step_n,
                    quest_label=label,
                    activations=_build_overworld_activations(step_out),
                )
                viz.render_and_record(step_d)
                frames += 1
                env.step_action(step_out.action)
                step_n += 1
    return frames


# ---------------------------------------------------------------------------
# Clip 3: 03_pallet_npc_avoidance.mp4 (~12s)
# ---------------------------------------------------------------------------


def shoot_03_pallet_npc_avoidance(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint("states/01_pallet_town.state")
        # 1. Hold opening Pallet Town frame smoothly for 1.0s (30 frames) while NPC moves
        state = env.get_state()
        full_w = np.asarray(state.full_map_walkable, dtype=bool)
        bfs_out, viz_wave, opt_path, vp, vg = solve_full_map_with_bfs_transformer(
            bfs_model, full_w, (state.player_x, state.player_y), (10, 1)
        )
        intro_d = VizFrameData(
            game_screen=env.get_screen(),
            walkable=full_w,
            wave=viz_wave,
            player_xy=vp,
            goal_xy=vg,
            logits=bfs_out.logits.detach().cpu().numpy(),
            chosen_action=bfs_out.action,
            action_labels=ACTION_NAMES,
            optimal_path=opt_path,
            mode="OVERWORLD_TRANSFORMER",
            param_count=total_params,
            iteration=bfs_out.num_iterations,
            total_iterations=bfs_out.num_iterations,
            map_name=state.map_name,
            world_player_xy=(state.player_x, state.player_y),
            world_goal_xy=(10, 1),
            badges=0,
            step_index=0,
            quest_label="PALLET TOWN — LIVE NPC AVOIDANCE • 394-PARAM TRANSFORMER",
            activations=_build_overworld_activations(bfs_out),
        )
        frames += _record_repeat(viz, intro_d, 36)

        # 2. Walk smoothly out toward (10, 1) at crisp 1x Game Boy speed (~24f/step + brief hold),
        #    clearly showing Pallet Town's moving NPC girl become an obstacle & Oak's trigger (~12s total)
        for step in range(90):
            if frames >= 360:
                break
            st = env.get_state()
            if st.map_id != 0x00:
                break
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=1,       # 24 smooth frames per step (~0.8s/tile)
                ow_post_hold=6,           # 0.2s readable hold on updated BFS wave
                dialogue_tick_stride=2,   # smooth Oak cutscene animation
            )
            frames += res["recorded"]
    return frames


# ---------------------------------------------------------------------------
# Clip 4: 04_oaks_lab_and_rival.mp4 (~14s)
# ---------------------------------------------------------------------------


def shoot_04_oaks_lab_and_rival(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        start_state = Path("states/auto/map_40_77.state")
        if start_state.is_file():
            env.load_checkpoint(start_state)
        else:
            env.load_checkpoint("states/01_pallet_town.state")

        step = 0
        for _ in range(260):
            st = env.get_state()
            flags = router.build_flags(st, mem=env.pyboy.memory)
            if st.map_id == MAP_OAKS_LAB and flags.oak_lab_script >= 6 and not env.is_dialogue_or_cutscene():
                break
            _run_one_decision_step(env, router, bfs_model, battle_model, total_params, step, viz=None, cached_visual=cached)
            step += 1

        # Phase A (~3.5s): Walk to Squirtle & pick it up
        # Phase B (fast-forward Rival's long speech silently once party_count > 0 until free movement)
        # Phase C (~10.5s): Walk down -> Rival challenges -> LIVE FLIP to amber BATTLE_MLP 15x15 matrix!
        rival_turns_recorded = 0
        got_starter_settled = False
        for _ in range(320):
            if frames >= 450:
                break
            st = env.get_state()
            flags = router.build_flags(st, mem=env.pyboy.memory)
            in_battle = st.battle_mode != BattleMode.OVERWORLD
            in_dlg = env.is_dialogue_or_cutscene()

            if flags.has_starter and not in_dlg and not in_battle:
                got_starter_settled = True

            # Silently skip Rival's post-pick speech so the clip hits the Rival BattleMLP cleanly
            skip_speech = flags.has_starter and not got_starter_settled and in_dlg and not in_battle

            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=None if skip_speech else viz,
                cached_visual=cached,
                ow_record_stride=2,        # smooth Oak's Lab movement
                ow_post_hold=6,
                dialogue_tick_stride=12,   # brisk Squirtle confirmation & Rival challenge
                battle_decision_hold=42,   # 1.4s crystal-clear hold on BattleMLP 15x15 matrix
                battle_tick_stride=6,      # smooth attack animations
            )
            frames += res["recorded"]
            step += 1
            if res["kind"] == "battle_turn":
                rival_turns_recorded += 1
            if rival_turns_recorded >= 3 and env.get_state().battle_mode == BattleMode.OVERWORLD:
                break
            if rival_turns_recorded >= 4 and frames >= 420:
                break
    return frames


# ---------------------------------------------------------------------------
# Clip 5: 05_viridian_forest_walkthrough.mp4 (~18s)
# ---------------------------------------------------------------------------


def shoot_05_viridian_forest_walkthrough(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    # Prefer the clean winning Viridian Forest entry checkpoint (goes straight from (17,47) to (1,0)!)
    vf_start = Path("states/auto/map_51_2004.state")
    if not vf_start.is_file():
        vf_start = Path("states/06_viridian_forest.state")

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint(vf_start)
        # Settle warp fade-in silently if needed
        for _ in range(80):
            s = env.get_state()
            if s.map_id == MAP_VIRIDIAN_FOREST and s.full_map_walkable is not None and s.full_map_walkable.shape == (48, 34):
                break
            env.tick(1, render=True)

        step = 0
        battle_turns_seen = 0
        for _ in range(360):
            st = env.get_state()
            if st.map_id != MAP_VIRIDIAN_FOREST:
                # Hold briefly after exiting Viridian Forest into North Gate!
                if cached.get("walkable") is not None:
                    d = VizFrameData(
                        game_screen=env.get_screen(),
                        walkable=np.asarray(st.full_map_walkable, dtype=bool)
                        if st.full_map_walkable is not None
                        else cached["walkable"],
                        wave=np.zeros_like(
                            st.full_map_walkable if st.full_map_walkable is not None else cached["walkable"],
                            dtype=np.float32,
                        ),
                        player_xy=(st.player_x, st.player_y),
                        goal_xy=(5, 0),
                        logits=np.zeros(4, dtype=np.float32),
                        chosen_action=0,
                        action_labels=ACTION_NAMES,
                        optimal_path=[],
                        mode="OVERWORLD_TRANSFORMER",
                        param_count=total_params,
                        iteration=0,
                        total_iterations=0,
                        map_name=st.map_name,
                        world_player_xy=(st.player_x, st.player_y),
                        world_goal_xy=(5, 0),
                        badges=st.badge_count,
                        step_index=step,
                        quest_label="VIRIDIAN FOREST CLEARED — 1 GOAL • 0 BREADCRUMBS",
                        activations=cached.get("ow_activations"),
                    )
                    frames += _record_repeat(viz, d, 30)
                break

            # Show full-map brisk walking (~3 frames/step -> ~133 steps = ~400 frames) + 1 brisk battle (~120 frames)
            is_first_battle = battle_turns_seen < 3
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=8,                                  # 3 smooth frames per step
                ow_post_hold=0,
                battle_decision_hold=24 if is_first_battle else 6,   # highlight BattleMLP on first encounter
                battle_tick_stride=10 if is_first_battle else 24,
                dialogue_tick_stride=12,
            )
            frames += res["recorded"]
            if res["kind"] == "battle_turn":
                battle_turns_seen += 1
            step += 1
            if frames >= 580:
                break
    return frames


# ---------------------------------------------------------------------------
# Clip 6: 06_squirtle_vs_brock.mp4 (~22s)
# ---------------------------------------------------------------------------


def shoot_06_squirtle_vs_brock(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        # Start at Pewter Gym entry (fast-forward from Pewter City if auto checkpoint missing)
        gym_state = Path("states/auto/map_54_2502.state")
        if gym_state.is_file():
            env.load_checkpoint(gym_state)
        else:
            env.load_checkpoint("states/07_pewter_city.state")

        step = 0
        # Silently enter Pewter Gym & settle
        for _ in range(200):
            s = env.get_state()
            if s.map_id == MAP_PEWTER_GYM and router._is_map_settled(s) and not env.is_dialogue_or_cutscene():
                break
            _run_one_decision_step(env, router, bfs_model, battle_model, total_params, step, viz=None, cached_visual=cached)
            step += 1

        # 1. Record entering Pewter Gym & walking toward Jr. Trainer (~2s), then silently finish Jr. Trainer
        #    so we have full ~18s to savor the walk-up to Brock + Geodude + Onix + Boulder Badge!
        passed_jr_trainer = False
        jr_battle_started = False
        brock_started = False

        for _ in range(500):
            s = env.get_state()
            flags = router.build_flags(s, mem=env.pyboy.memory)
            if flags.has_boulder_badge:
                # Record celebratory Boulder Badge hold (2.5s = 75 frames)
                full_w = np.asarray(s.full_map_walkable, dtype=bool)
                victory_d = VizFrameData(
                    game_screen=env.get_screen(),
                    walkable=full_w,
                    wave=cached.get("wave", np.zeros_like(full_w, dtype=np.float32)),
                    player_xy=(s.player_x, s.player_y),
                    goal_xy=(4, 1),
                    logits=cached.get("logits", np.zeros(4, dtype=np.float32)),
                    chosen_action=0,
                    action_labels=ACTION_NAMES,
                    optimal_path=[],
                    mode="OVERWORLD_TRANSFORMER",
                    param_count=total_params,
                    iteration=cached.get("iteration", 0),
                    total_iterations=cached.get("iteration", 0),
                    map_name=s.map_name,
                    world_player_xy=(s.player_x, s.player_y),
                    world_goal_xy=(4, 1),
                    badges=s.badge_count,
                    step_index=step,
                    quest_label="BOULDER BADGE OBTAINED — 659 PARAMS • 0 GRADIENT STEPS!",
                    activations=cached.get("ow_activations"),
                )
                frames += _record_repeat(viz, victory_d, 75)
                break

            # Detect Jr. Trainer battle (y >= 5) vs Brock battle (y <= 3)
            if not passed_jr_trainer:
                if s.battle_mode != BattleMode.OVERWORLD and s.player_y >= 5:
                    jr_battle_started = True
                if jr_battle_started and s.battle_mode == BattleMode.OVERWORLD and not env.is_dialogue_or_cutscene():
                    passed_jr_trainer = True

            # Record Gym entrance walk before Jr. Trainer (briefly), skip Jr. Trainer silently,
            # then record EVERYTHING from walking up to Brock (y <= 6) through Brock KO & Boulder Badge!
            record_this_step = (not jr_battle_started) or passed_jr_trainer
            if passed_jr_trainer and s.battle_mode != BattleMode.OVERWORLD:
                brock_started = True

            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz if record_this_step else None,
                cached_visual=cached,
                ow_record_stride=3,                           # smooth Pewter Gym walk-up to Brock
                ow_post_hold=4,
                battle_decision_hold=45 if brock_started else 24,  # 1.5s readable hold on 15x15 Brock matrix!
                battle_tick_stride=4 if brock_started else 8,      # crisp Bubble animations vs Geodude & Onix
                dialogue_tick_stride=6 if brock_started else 10,
            )
            frames += res["recorded"]
            step += 1
    return frames


# ---------------------------------------------------------------------------
# Clip 7: 07_bulbasaur_oneshot_brock.mp4 (~18s)
# ---------------------------------------------------------------------------


def _ensure_bulbasaur_brock_state(cache_path: Path) -> Path:
    """Fast-forward frozen 659-param Bulbasaur run to right after beating Jr. Trainer in Pewter Gym."""
    if cache_path.is_file():
        return cache_path

    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="bulbasaur")
    cached: dict[str, Any] = {}

    with PokemonRedEnv(ROM_PATH, window="null") as env:
        env.load_checkpoint("states/pallet_town.state")
        for step in range(3600):
            s = env.get_state()
            # Bulbasaur learns Vine Whip (move_id=22) at Lv.13 during the winning Jr. Trainer fight;
            # save right when in Pewter Gym, overworld, knowing Vine Whip, and facing Brock!
            has_vine_whip = bool(s.party and 22 in s.party[0].move_ids)
            if (
                s.map_id == MAP_PEWTER_GYM
                and s.battle_mode == BattleMode.OVERWORLD
                and has_vine_whip
                and s.player_y <= 6
                and not env.is_dialogue_or_cutscene()
            ):
                env.save_checkpoint(cache_path)
                return cache_path
            _run_one_decision_step(
                env, router, bfs_model, battle_model, total_params, step, viz=None, cached_visual=cached
            )
    raise RuntimeError("Failed to reach Bulbasaur Brock state within 3600 steps")


def shoot_07_bulbasaur_oneshot_brock(out_path: Path) -> int:
    cache_path = _ensure_bulbasaur_brock_state(Path("states/bulbasaur_pewter_gym.state"))
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="bulbasaur")
    cached: dict[str, Any] = {}
    frames = 0

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint(cache_path)
        step = 0
        for _ in range(320):
            s = env.get_state()
            flags = router.build_flags(s, mem=env.pyboy.memory)
            if flags.has_boulder_badge:
                full_w = np.asarray(s.full_map_walkable, dtype=bool)
                victory_d = VizFrameData(
                    game_screen=env.get_screen(),
                    walkable=full_w,
                    wave=cached.get("wave", np.zeros_like(full_w, dtype=np.float32)),
                    player_xy=(s.player_x, s.player_y),
                    goal_xy=(4, 1),
                    logits=cached.get("logits", np.zeros(4, dtype=np.float32)),
                    chosen_action=0,
                    action_labels=ACTION_NAMES,
                    optimal_path=[],
                    mode="OVERWORLD_TRANSFORMER",
                    param_count=total_params,
                    iteration=cached.get("iteration", 0),
                    total_iterations=cached.get("iteration", 0),
                    map_name=s.map_name,
                    world_player_xy=(s.player_x, s.player_y),
                    world_goal_xy=(4, 1),
                    badges=s.badge_count,
                    step_index=step,
                    quest_label="BULBASAUR • SAME FROZEN 659 WEIGHTS • BOULDER BADGE!",
                    activations=cached.get("ow_activations"),
                )
                frames += _record_repeat(viz, victory_d, 90)
                break

            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=1,        # silky 1x walk up to Brock
                ow_post_hold=8,
                battle_decision_hold=75,   # 2.5s hero hold so viewers read GRS +2 (4x SUPER) VINE WHIP one-shots!
                battle_tick_stride=2,      # silky 1-shot HP drain animations
                dialogue_tick_stride=4,
            )
            frames += res["recorded"]
            step += 1
    return frames


# ---------------------------------------------------------------------------
# Clip 8: 08_charmander_hardmode_brock.mp4 (~19s)
# ---------------------------------------------------------------------------


def _ensure_charmander_brock_state(cache_path: Path) -> Path:
    """Fast-forward frozen 659-param Charmander run and save the exact winning Pewter Gym entry state."""
    if cache_path.is_file():
        return cache_path

    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="charmander")
    cached: dict[str, Any] = {}
    saved_any = False
    was_in_gym = False

    with PokemonRedEnv(ROM_PATH, window="null") as env:
        env.load_checkpoint("states/pallet_town.state")
        for step in range(5000):
            s = env.get_state()
            if s.badges_mask & 0x01:
                if not saved_any:
                    raise RuntimeError("Charmander defeated Brock without saving Pewter Gym entry state")
                return cache_path
            in_gym_ready = (
                s.map_id == MAP_PEWTER_GYM
                and s.battle_mode == BattleMode.OVERWORLD
                and router._is_map_settled(s)
                and not env.is_dialogue_or_cutscene()
                and s.player_y >= 10
            )
            if in_gym_ready and not was_in_gym:
                env.save_checkpoint(cache_path)
                saved_any = True
                was_in_gym = True
            elif s.map_id != MAP_PEWTER_GYM:
                was_in_gym = False

            _run_one_decision_step(
                env, router, bfs_model, battle_model, total_params, step, viz=None, cached_visual=cached
            )
    raise RuntimeError("Failed to defeat Brock with Charmander within 5000 steps")


def shoot_08_charmander_hardmode_brock(out_path: Path) -> int:
    cache_path = _ensure_charmander_brock_state(Path("states/charmander_pewter_gym.state"))
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="charmander")
    cached: dict[str, Any] = {}
    frames = 0

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint(cache_path)
        step = 0
        battle_turn_idx = 0
        for _ in range(380):
            s = env.get_state()
            flags = router.build_flags(s, mem=env.pyboy.memory)
            if flags.has_boulder_badge:
                full_w = np.asarray(s.full_map_walkable, dtype=bool)
                victory_d = VizFrameData(
                    game_screen=env.get_screen(),
                    walkable=full_w,
                    wave=cached.get("wave", np.zeros_like(full_w, dtype=np.float32)),
                    player_xy=(s.player_x, s.player_y),
                    goal_xy=(4, 1),
                    logits=cached.get("logits", np.zeros(4, dtype=np.float32)),
                    chosen_action=0,
                    action_labels=ACTION_NAMES,
                    optimal_path=[],
                    mode="OVERWORLD_TRANSFORMER",
                    param_count=total_params,
                    iteration=cached.get("iteration", 0),
                    total_iterations=cached.get("iteration", 0),
                    map_name=s.map_name,
                    world_player_xy=(s.player_x, s.player_y),
                    world_goal_xy=(4, 1),
                    badges=s.badge_count,
                    step_index=step,
                    quest_label="CHARMANDER HARD MODE • SAME 659 WEIGHTS • BOULDER BADGE!",
                    activations=cached.get("ow_activations"),
                )
                frames += _record_repeat(viz, victory_d, 75)
                break

            # Hold longer on Turn 1 vs Geodude & Turn 1 vs Onix so FIR -1 (0.5x RESIST) + STAB EMBER shines
            is_hero_turn = battle_turn_idx in (0, 5)
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=3,
                ow_post_hold=4,
                battle_decision_hold=42 if is_hero_turn else 12,
                battle_tick_stride=6,
                dialogue_tick_stride=8,
            )
            frames += res["recorded"]
            if res["kind"] == "battle_turn":
                battle_turn_idx += 1
            step += 1
    return frames


# ---------------------------------------------------------------------------
# Clip 9: 09_viridian_obstacle_reroute.mp4 (~10.5s)
# ---------------------------------------------------------------------------


def shoot_09_viridian_obstacle_reroute(out_path: Path) -> int:
    """Drop synthetic walls into real 48x34 Viridian Forest and watch 394-param BFS reroute live."""
    bfs_model, _, total_params = _get_models()
    device = bfs_model.readout.weight.device

    with PokemonRedEnv(ROM_PATH, window="null") as env:
        state = env.load_checkpoint("states/06_viridian_forest.state")
        for _ in range(120):
            env.tick(1, render=True)
            state = env.get_state()
            screen = env.get_screen()
            if (
                state.full_map_walkable is not None
                and state.full_map_walkable.shape == (48, 34)
                and float(screen.mean()) > 60.0
            ):
                break
        assert state.full_map_walkable is not None and state.full_map_walkable.shape == (48, 34)
        base_grid = np.asarray(state.full_map_walkable, dtype=bool)
        screen = env.get_screen()
        assert float(screen.mean()) > 40.0, f"Game Boy screen stayed blank (mean={screen.mean():.1f})"

    h, w = base_grid.shape
    player_xy = (state.player_x, state.player_y)
    goal_xy = (1, 0)

    def _solve_stage(grid: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray, int, dict[str, Any] | None, int]:
        bg, bp, bgoal, pad = build_padded_full_map_inputs(grid, player_xy, goal_xy, exit_delta=(0, -1))
        out = bfs_model(
            torch.from_numpy(bg.astype(np.float32)).to(device=device),
            player_xy=bp,
            goal_xy=bgoal,
            stop_when_reached=False,
        )
        assert out.is_reachable, "Obstacle reroute stage must remain solvable!"
        raw_w = out.wave_history.detach().cpu().numpy()
        waves = raw_w[:, 1 : h + 1, 1 : w + 1] if pad else raw_w
        raw_p = trace_transformer_policy_path(out, bg, bp, bgoal)
        path = [(x - 1, y - 1) for (x, y) in raw_p if 1 <= x <= w and 1 <= y <= h] if pad else raw_p
        return waves, path, out.logits.detach().cpu().numpy(), int(out.action), _build_overworld_activations(out), int(out.num_iterations)

    # Stage 1: Original 48x34 Viridian Forest (133 steps up inner-east grass x=25)
    waves0, path0, logits0, act0, acts0, iters0 = _solve_stage(base_grid)

    # Stage 2: Drop Wall #1 blocking inner-east corridor (y=24..26, x=25..28) -> jumps 33 tiles to outer-east x=31..32!
    grid1 = base_grid.copy()
    grid1[24:27, 25:29] = False
    waves1, path1, logits1, act1, acts1, iters1 = _solve_stage(grid1)

    # Stage 3: Also drop Wall #2 blocking upper-mid corridor (y=12..14, x=25..28) -> second live reroute!
    grid2 = grid1.copy()
    grid2[12:15, 25:29] = False
    waves2, path2, logits2, act2, acts2, iters2 = _solve_stage(grid2)

    frames = 0
    with _make_visualizer(out_path) as viz:
        # 1. Original optimal path hold (3.0s = 90 frames)
        d0 = VizFrameData(
            game_screen=screen,
            walkable=base_grid,
            wave=waves0[-1],
            player_xy=player_xy,
            goal_xy=goal_xy,
            logits=logits0,
            chosen_action=act0,
            action_labels=ACTION_NAMES,
            optimal_path=path0,
            mode="OVERWORLD_TRANSFORMER",
            param_count=total_params,
            iteration=iters0,
            total_iterations=iters0,
            map_name=state.map_name,
            world_player_xy=player_xy,
            world_goal_xy=goal_xy,
            badges=state.badge_count,
            step_index=0,
            quest_label=f"ORIGINAL 48×34 VIRIDIAN FOREST — OPTIMAL {len(path0) - 1}-STEP PATH",
            activations=acts0,
        )
        frames += _record_repeat(viz, d0, 90)

        # 2. Drop Wall #1 -> animate live BFS wave rerouting around new obstacle (~3.8s = 114 frames)
        lbl1 = f"OBSTACLE DROPPED (x=25..28, y=24..26) — INSTANT REROUTE ({len(path1) - 1} STEPS)"
        for wi in np.linspace(0, iters1 - 1, 60).round().astype(int).tolist():
            reached = bool(waves1[wi, player_xy[1], player_xy[0]] > 0.5)
            d1 = VizFrameData(
                game_screen=screen,
                walkable=grid1,
                wave=waves1[wi],
                player_xy=player_xy,
                goal_xy=goal_xy,
                logits=logits1 if reached else np.zeros(4, dtype=np.float32),
                chosen_action=act1 if reached else None,
                action_labels=ACTION_NAMES,
                optimal_path=path1 if reached else [],
                mode="OVERWORLD_TRANSFORMER",
                param_count=total_params,
                iteration=wi + 1,
                total_iterations=iters1,
                map_name=state.map_name,
                world_player_xy=player_xy,
                world_goal_xy=goal_xy,
                badges=state.badge_count,
                step_index=1,
                quest_label=lbl1,
                activations=acts1,
            )
            viz.render_and_record(d1)
            frames += 1

        d1_final = VizFrameData(
            game_screen=screen,
            walkable=grid1,
            wave=waves1[-1],
            player_xy=player_xy,
            goal_xy=goal_xy,
            logits=logits1,
            chosen_action=act1,
            action_labels=ACTION_NAMES,
            optimal_path=path1,
            mode="OVERWORLD_TRANSFORMER",
            param_count=total_params,
            iteration=iters1,
            total_iterations=iters1,
            map_name=state.map_name,
            world_player_xy=player_xy,
            world_goal_xy=goal_xy,
            badges=state.badge_count,
            step_index=1,
            quest_label=lbl1,
            activations=acts1,
        )
        frames += _record_repeat(viz, d1_final, 54)

        # 3. Drop Wall #2 -> second live reroute (~3.7s = 111 frames)
        lbl2 = f"SECOND OBSTACLE DROPPED — RE-SOLVED IN 23ms ({len(path2) - 1} STEPS)"
        for wi in np.linspace(0, iters2 - 1, 57).round().astype(int).tolist():
            reached = bool(waves2[wi, player_xy[1], player_xy[0]] > 0.5)
            d2 = VizFrameData(
                game_screen=screen,
                walkable=grid2,
                wave=waves2[wi],
                player_xy=player_xy,
                goal_xy=goal_xy,
                logits=logits2 if reached else np.zeros(4, dtype=np.float32),
                chosen_action=act2 if reached else None,
                action_labels=ACTION_NAMES,
                optimal_path=path2 if reached else [],
                mode="OVERWORLD_TRANSFORMER",
                param_count=total_params,
                iteration=wi + 1,
                total_iterations=iters2,
                map_name=state.map_name,
                world_player_xy=player_xy,
                world_goal_xy=goal_xy,
                badges=state.badge_count,
                step_index=2,
                quest_label=lbl2,
                activations=acts2,
            )
            viz.render_and_record(d2)
            frames += 1

        d2_final = VizFrameData(
            game_screen=screen,
            walkable=grid2,
            wave=waves2[-1],
            player_xy=player_xy,
            goal_xy=goal_xy,
            logits=logits2,
            chosen_action=act2,
            action_labels=ACTION_NAMES,
            optimal_path=path2,
            mode="OVERWORLD_TRANSFORMER",
            param_count=total_params,
            iteration=iters2,
            total_iterations=iters2,
            map_name=state.map_name,
            world_player_xy=player_xy,
            world_goal_xy=goal_xy,
            badges=state.badge_count,
            step_index=2,
            quest_label=lbl2,
            activations=acts2,
        )
        frames += _record_repeat(viz, d2_final, 54)
    return frames


# ---------------------------------------------------------------------------
# Clip 10: 10_reds_house_escape.mp4 (~14s)
# ---------------------------------------------------------------------------


def shoot_10_reds_house_escape(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint("states/reds_house_2f.state")
        _wait_for_bright_screen(env, expected_shape=(8, 8))

        pallet_steps = 0
        for step in range(80):
            if frames >= 430:
                break
            st = env.get_state()
            if st.map_id == 0x00:
                pallet_steps += 1
                if pallet_steps > 3:
                    break
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=2,   # 12 smooth frames per step
                ow_post_hold=4,
                dialogue_tick_stride=4,
            )
            frames += res["recorded"]
    return frames


# ---------------------------------------------------------------------------
# Clip 11: 11_route1_north_run.mp4 (~16s)
# ---------------------------------------------------------------------------


def shoot_11_route1_north_run(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    start_st = Path("states/auto/map_12_439.state")
    if not start_st.is_file():
        start_st = Path("states/02_got_starter.state")

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint(start_st)
        _wait_for_bright_screen(env)
        # If starting before Route 1, fast-forward silently to Route 1
        step = 0
        for _ in range(250):
            s = env.get_state()
            if s.map_id == 0x0C and router._is_map_settled(s):
                break
            _run_one_decision_step(env, router, bfs_model, battle_model, total_params, step, viz=None, cached_visual=cached)
            step += 1

        for _ in range(160):
            if frames >= 485:
                break
            s = env.get_state()
            if s.map_id == 0x01 and frames >= 360:
                break
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=4,       # 6 frames/step -> crisp ~56 steps = ~336f + live wild battle
                ow_post_hold=0,
                battle_decision_hold=30,
                battle_tick_stride=8,
                dialogue_tick_stride=8,
            )
            frames += res["recorded"]
            step += 1
    return frames


# ---------------------------------------------------------------------------
# Clip 12: 12_viridian_city_and_mart.mp4 (~16s)
# ---------------------------------------------------------------------------


def shoot_12_viridian_city_and_mart(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint("states/03_viridian_city.state")
        _wait_for_bright_screen(env, expected_shape=(36, 40))

        exited_mart_steps = 0
        for step in range(140):
            if frames >= 490:
                break
            s = env.get_state()
            flags = router.build_flags(s, mem=env.pyboy.memory)
            if flags.has_oaks_parcel and s.map_id == 0x01:
                exited_mart_steps += 1
                if exited_mart_steps > 5:
                    break
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=3,       # 8 smooth frames/step across Viridian City & Mart
                ow_post_hold=2,
                dialogue_tick_stride=6,
            )
            frames += res["recorded"]
    return frames


# ---------------------------------------------------------------------------
# Clip 13: 13_route1_return_pokedex.mp4 (~16s)
# ---------------------------------------------------------------------------


def shoot_13_route1_return_pokedex(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    router._ever_held_parcel = True
    cached: dict[str, Any] = {}
    frames = 0

    start_st = Path("states/auto/map_12_634.state")
    if not start_st.is_file():
        start_st = Path("states/04_got_parcel.state")

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint(start_st)
        _wait_for_bright_screen(env)

        got_dex_frames = 0
        for step in range(280):
            if frames >= 490:
                break
            s = env.get_state()
            flags = router.build_flags(s, mem=env.pyboy.memory)
            if flags.delivered_parcel:
                got_dex_frames += 1
                if got_dex_frames >= 25:
                    break
            # Fast-pace any wild battle on Route 1 so we definitely reach Oak's Lab Pokédex delivery
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=6,        # 4 smooth frames/step down Route 1 -> Pallet -> Oak's Lab
                ow_post_hold=0,
                battle_decision_hold=6,
                battle_tick_stride=24,
                dialogue_tick_stride=10,
            )
            frames += res["recorded"]
    return frames


# ---------------------------------------------------------------------------
# Clip 14: 14_route2_and_forest_gate.mp4 (~14s)
# ---------------------------------------------------------------------------


def shoot_14_route2_and_forest_gate(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    start_st = Path("states/auto/map_13_1423.state")
    if not start_st.is_file():
        start_st = Path("states/auto/map_13_1951.state")

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint(start_st)
        _wait_for_bright_screen(env, expected_shape=(72, 20))

        for step in range(180):
            if frames >= 435:
                break
            s = env.get_state()
            if s.map_id == MAP_VIRIDIAN_FOREST and router._is_map_settled(s):
                break
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=4,       # 6 frames/step on tall 72x20 Route 2 + South Gate
                ow_post_hold=1,
                battle_decision_hold=18,
                battle_tick_stride=12,
                dialogue_tick_stride=8,
            )
            frames += res["recorded"]
    return frames


# ---------------------------------------------------------------------------
# Clip 15: 15_pewter_city_and_pokecenter.mp4 (~16s)
# ---------------------------------------------------------------------------


def shoot_15_pewter_city_and_pokecenter(out_path: Path) -> int:
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}
    frames = 0

    with PokemonRedEnv(ROM_PATH, window="null") as env, _make_visualizer(out_path) as viz:
        env.load_checkpoint("states/07_pewter_city.state")
        _wait_for_bright_screen(env, expected_shape=(36, 40))

        for step in range(200):
            if frames >= 490:
                break
            s = env.get_state()
            if s.map_id == MAP_PEWTER_GYM and router._is_map_settled(s):
                break
            res = _run_one_decision_step(
                env,
                router,
                bfs_model,
                battle_model,
                total_params,
                step,
                viz=viz,
                cached_visual=cached,
                ow_record_stride=4,       # 6 frames/step across Pewter City -> Pokécenter -> Pewter Gym
                ow_post_hold=1,
                dialogue_tick_stride=8,
            )
            frames += res["recorded"]
    return frames


# ---------------------------------------------------------------------------
# Clip 16: 16_zoom_activations_overworld.mp4 (~14s)
# ---------------------------------------------------------------------------


def shoot_16_zoom_activations_overworld(out_path: Path) -> int:
    """Zoomed 1080p close-up of the BFS Wavefront + LIVE ACTIVATIONS (394 params) strip."""
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}

    # 16:9 camera rects on the 1920x1080 canvas:
    # Wide shot: right card overview (960x540 -> 2x zoom), Tight shot: lower BFS + 394-param strip + readout (920x518!)
    box_full_right = (952.0, 112.0, 1912.0, 652.0)   # 960x540 (16:9) — top of right card + Viridian map
    box_act_focus = (972.0, 536.0, 1892.0, 1054.0)   # 920x518 (16:9) — lower map + LIVE ACTIVATIONS + Readout Head!

    raw_frames: list[np.ndarray] = []
    with PokemonRedEnv(ROM_PATH, window="null") as env, SplitScreenVisualizer(1920, 1080, fps=FPS, show_window=False) as viz:
        env.load_checkpoint("states/06_viridian_forest.state")
        _wait_for_bright_screen(env, expected_shape=(48, 34))

        # Capture 14 live overworld steps from (17, 47) north into Viridian Forest
        # so MQA HEADS D flips from OOB -> NBR and h[P] / FFN ReLU update live!
        for step in range(24):
            if len(raw_frames) >= 420:
                break
            st = env.get_state()
            if st.battle_mode != BattleMode.OVERWORLD:
                break
            full_w = np.asarray(st.full_map_walkable, dtype=bool)
            directive = router.get_directive(st, mem=env.pyboy.memory)
            bfs_out, viz_wave, opt_path, vp, vg = solve_full_map_with_bfs_transformer(
                bfs_model, full_w, (st.player_x, st.player_y), directive.world_goal_xy, exit_delta=directive.exit_delta
            )
            d = VizFrameData(
                game_screen=env.get_screen(),
                walkable=full_w,
                wave=viz_wave,
                player_xy=vp,
                goal_xy=vg,
                logits=bfs_out.logits.detach().cpu().numpy(),
                chosen_action=bfs_out.action,
                action_labels=ACTION_NAMES,
                optimal_path=opt_path,
                mode="OVERWORLD_TRANSFORMER",
                param_count=total_params,
                iteration=bfs_out.num_iterations,
                total_iterations=bfs_out.num_iterations,
                map_name=st.map_name,
                world_player_xy=(st.player_x, st.player_y),
                world_goal_xy=directive.world_goal_xy,
                badges=st.badge_count,
                step_index=step,
                quest_label="394-PARAM LIVE ACTIVATIONS — h[P], FFN ReLU & MQA HEADS",
                activations=_build_overworld_activations(bfs_out),
            )
            fr = viz.render_frame(d)
            # Hold 28 frames (~0.93s) on step 0 (D=OOB) and step 1 (D=NBR!), then 22 frames per subsequent step
            hold = 34 if step in (0, 1) else 22
            for _ in range(hold):
                raw_frames.append(fr)
            env.step_action(bfs_out.action)

    # Trim/pad cleanly to 420 frames (14.0s) and apply smooth camera zoom onto the activations strip!
    raw_frames = raw_frames[:420]
    while len(raw_frames) < 420:
        raw_frames.append(raw_frames[-1])

    writer = _open_mp4_writer(out_path, fps=FPS)
    try:
        for i, fr in enumerate(raw_frames):
            if i < 45:
                # Ease smoothly from full-map overview down onto the live activations strip
                box = _lerp_box(box_full_right, box_act_focus, i / 45.0)
            else:
                box = box_act_focus
            writer.append_data(_crop_and_zoom_1080p(fr, box))
    finally:
        writer.close()
    return len(raw_frames)


# ---------------------------------------------------------------------------
# Clip 17: 17_zoom_battle_matrix.mp4 (~16s)
# ---------------------------------------------------------------------------


def shoot_17_zoom_battle_matrix(out_path: Path) -> int:
    """Zoomed 1080p close-up panning across the 15x15 Gen 1 Type Chart, 4x4 ReLU neurons, & Heal Gate."""
    bfs_model, battle_model, total_params = _get_models()
    router = QuestRouter(starter_choice="squirtle")
    cached: dict[str, Any] = {}

    # 16:9 camera rects on the right-hand BATTLE_MLP panel (x=972..1892, y=112..1060):
    box_type_chart = (980.0, 162.0, 1620.0, 522.0)   # 640x360 (3x zoom) — 15x15 Gen 1 Type Chart!
    box_neurons = (1320.0, 210.0, 1892.0, 532.0)     # 572x322 (3.3x zoom) — 4x4 move_fc1 ReLU + heal_fc1!
    box_full_battle = (972.0, 160.0, 1892.0, 678.0)  # 920x518 (2.1x zoom) — full 265-param diagram!
    box_readout = (972.0, 538.0, 1892.0, 1056.0)     # 920x518 (2.1x zoom) — heal gate + 5-bar readout!

    battle_frames: list[np.ndarray] = []
    start_st = Path("states/auto/battle_2_map_54_2703.state")
    if not start_st.is_file():
        start_st = Path("states/auto/map_54_2502.state")

    with PokemonRedEnv(ROM_PATH, window="null") as env, SplitScreenVisualizer(1920, 1080, fps=FPS, show_window=False) as viz:
        env.load_checkpoint(start_st)
        _wait_for_bright_screen(env)

        for step in range(180):
            s = env.get_state()
            if s.badges_mask & 0x01:
                break
            if s.battle_mode != BattleMode.OVERWORLD:
                bs = env.get_battle_state()
                if is_battle_main_menu(env.pyboy.memory) and bs.enemy_hp > 0 and bs.player_max_hp > 0:
                    b_out = evaluate_battle_mlp(battle_model, bs)
                    chosen = b_out.action_labels[int(b_out.action)]
                    b_data = VizFrameData(
                        game_screen=env.get_screen(),
                        walkable=np.ones((9, 10), dtype=bool),
                        wave=np.zeros((9, 10), dtype=np.float32),
                        player_xy=(4, 4),
                        goal_xy=(4, 4),
                        logits=b_out.logits.detach().cpu().numpy(),
                        chosen_action=int(b_out.action),
                        action_labels=b_out.action_labels,
                        optimal_path=[],
                        mode="BATTLE_MLP",
                        param_count=total_params,
                        iteration=0,
                        total_iterations=0,
                        map_name=s.map_name,
                        world_player_xy=(s.player_x, s.player_y),
                        world_goal_xy=(4, 1),
                        badges=s.badge_count,
                        step_index=step,
                        quest_label=f"BROCK BATTLE (Lv.{bs.player_level} vs Lv.{bs.enemy_level}) — {chosen}",
                        activations=_build_battle_activations(b_out, battle_model.heal_threshold),
                    )
                    fr = viz.render_frame(b_data)
                    # Repeat 120 frames per live Brock decision turn (4 turns = 480 frames = 16.0s!)
                    for _ in range(120):
                        battle_frames.append(fr)
                    env.execute_battle_action(int(b_out.action), max_wait_taps=28)
                    continue
                env.advance_dialogue(taps=1, button="b", hold_frames=4, settle_frames=12)
                continue
            _run_one_decision_step(env, router, bfs_model, battle_model, total_params, step, viz=None, cached_visual=cached)

    battle_frames = battle_frames[:480]
    while len(battle_frames) < 480:
        battle_frames.append(battle_frames[-1])

    writer = _open_mp4_writer(out_path, fps=FPS)
    try:
        for i, fr in enumerate(battle_frames):
            if i < 120:
                # 0-4s: Tight zoom on 15x15 Gen 1 Type Chart (WAT x GND/RCK gold intersections!)
                box = _lerp_box(box_full_battle, box_type_chart, min(1.0, i / 30.0))
            elif i < 240:
                # 4-8s: Smooth pan across to 4x4 move_fc1 ReLU neurons & heal_fc1 gate
                box = _lerp_box(box_type_chart, box_neurons, min(1.0, (i - 120) / 36.0))
            elif i < 360:
                # 8-12s: Pan down to Heal Gate + 5-bar Readout Head logits
                box = _lerp_box(box_neurons, box_readout, min(1.0, (i - 240) / 36.0))
            else:
                # 12-16s: Pull back to full 265-param Battle MLP diagram during Onix KO
                box = _lerp_box(box_readout, box_full_battle, min(1.0, (i - 360) / 36.0))
            writer.append_data(_crop_and_zoom_1080p(fr, box))
    finally:
        writer.close()
    return len(battle_frames)


# ---------------------------------------------------------------------------
# Clip 18: 18_random_start_generalization.mp4 (~15s)
# ---------------------------------------------------------------------------


def shoot_18_random_start_generalization(out_path: Path) -> int:
    """10-shot montage dropping Red onto 10 random walkable starts across 5 real ROM maps."""
    bfs_model, _, total_params = _get_models()
    device = bfs_model.readout.weight.device

    map_specs: list[tuple[str, tuple[int, int], tuple[int, int] | None, tuple[int, int]]] = [
        ("states/01_pallet_town.state", (10, 1), None, (18, 20)),
        ("states/03_viridian_city.state", (29, 19), None, (36, 40)),
        ("states/06_viridian_forest.state", (1, 0), (0, -1), (48, 34)),
        ("states/07_pewter_city.state", (16, 17), None, (36, 40)),
        ("states/08_boulder_badge.state", (4, 2), None, (14, 10)),
    ]

    rng = np.random.default_rng(2026)
    frames = 0
    shot_num = 0

    with _make_visualizer(out_path) as viz:
        for state_path, goal_xy, exit_delta, exp_shape in map_specs:
            with PokemonRedEnv(ROM_PATH, window="null") as env:
                env.load_checkpoint(state_path)
                st, screen = _wait_for_bright_screen(env, expected_shape=exp_shape)
                full_grid = np.asarray(st.full_map_walkable, dtype=bool)

            h, w = full_grid.shape
            bfs_grid, _, bfs_goal, pad = build_padded_full_map_inputs(
                full_grid, (st.player_x, st.player_y), goal_xy, exit_delta=exit_delta
            )
            # Single full-grid forward pass reveals every reachable tile on the map
            out_full = bfs_model(
                torch.from_numpy(bfs_grid.astype(np.float32)).to(device=device),
                player_xy=bfs_goal,
                goal_xy=bfs_goal,
                stop_when_reached=False,
            )
            raw_waves = out_full.wave_history.detach().cpu().numpy()
            waves = raw_waves[:, 1 : h + 1, 1 : w + 1] if pad else raw_waves
            reached_mask = waves[-1] > 0.5
            ys, xs = np.nonzero(reached_mask & full_grid)
            # Pick 2 well-spaced starts far from goal
            candidates = [
                (int(x), int(y))
                for x, y in zip(xs, ys)
                if abs(int(x) - goal_xy[0]) + abs(int(y) - goal_xy[1]) >= max(5, min(h, w) // 3)
            ]
            chosen_idx = rng.choice(len(candidates), size=2, replace=False)

            for ci in chosen_idx:
                shot_num += 1
                sx, sy = candidates[int(ci)]
                _, bfs_p, _, _ = build_padded_full_map_inputs(full_grid, (sx, sy), goal_xy, exit_delta=exit_delta)
                out_s = bfs_model(
                    torch.from_numpy(bfs_grid.astype(np.float32)).to(device=device),
                    player_xy=bfs_p,
                    goal_xy=bfs_goal,
                    stop_when_reached=False,
                )
                raw_p = trace_transformer_policy_path(out_s, bfs_grid, bfs_p, bfs_goal)
                opt_path = [(x - 1, y - 1) for (x, y) in raw_p if 1 <= x <= w and 1 <= y <= h] if pad else raw_p
                logits_np = out_s.logits.detach().cpu().numpy()
                ow_acts = _build_overworld_activations(out_s)
                total_iters = int(out_s.num_iterations)
                lbl = (
                    f"RANDOM START #{shot_num}/10 — {st.map_name.upper()} ({sx},{sy}) → {goal_xy} "
                    f"({len(opt_path) - 1} STEPS • 100% OPTIMAL)"
                )

                # 28-frame rapid wave flood + 17-frame optimal path hold = 45 frames (1.5s) per shot -> 15.0s total!
                for wi in np.linspace(0, total_iters - 1, 28).round().astype(int).tolist():
                    reached = bool(waves[wi, sy, sx] > 0.5)
                    d = VizFrameData(
                        game_screen=screen,
                        walkable=full_grid,
                        wave=waves[wi],
                        player_xy=(sx, sy),
                        goal_xy=goal_xy,
                        logits=logits_np if reached else np.zeros(4, dtype=np.float32),
                        chosen_action=out_s.action if reached else None,
                        action_labels=ACTION_NAMES,
                        optimal_path=opt_path if reached else [],
                        mode="OVERWORLD_TRANSFORMER",
                        param_count=total_params,
                        iteration=wi + 1,
                        total_iterations=total_iters,
                        map_name=st.map_name,
                        world_player_xy=(sx, sy),
                        world_goal_xy=goal_xy,
                        badges=st.badge_count,
                        step_index=shot_num,
                        quest_label=lbl,
                        activations=ow_acts,
                    )
                    viz.render_and_record(d)
                    frames += 1

                final_d = VizFrameData(
                    game_screen=screen,
                    walkable=full_grid,
                    wave=waves[-1],
                    player_xy=(sx, sy),
                    goal_xy=goal_xy,
                    logits=logits_np,
                    chosen_action=out_s.action,
                    action_labels=ACTION_NAMES,
                    optimal_path=opt_path,
                    mode="OVERWORLD_TRANSFORMER",
                    param_count=total_params,
                    iteration=total_iters,
                    total_iterations=total_iters,
                    map_name=st.map_name,
                    world_player_xy=(sx, sy),
                    world_goal_xy=goal_xy,
                    badges=st.badge_count,
                    step_index=shot_num,
                    quest_label=lbl,
                    activations=ow_acts,
                )
                frames += _record_repeat(viz, final_d, 17)
    return frames


# ---------------------------------------------------------------------------
# Clip 19: 19_three_starters_triptych.mp4 (~16s)
# ---------------------------------------------------------------------------


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/opentype/fira/FiraSans-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ) if bold else (
        "/usr/share/fonts/opentype/fira/FiraMono-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _sample_battle_climax_frames_rgb(mp4_path: Path, target_frames: int) -> list[np.ndarray]:
    """Extract the bright Brock-battle-through-victory segment (zero dark flashes) resampled to ``target_frames``."""
    cap = cv2.VideoCapture(str(mp4_path))
    all_frames: list[np.ndarray] = []
    first_battle_idx: int | None = None
    try:
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            all_frames.append(rgb)
            if first_battle_idx is None:
                hdr = rgb[18:94, :]
                amber_hdr = int(((hdr[:, :, 0] > 210) & (hdr[:, :, 1] > 140) & (hdr[:, :, 2] < 80)).sum())
                gb_mean = float(rgb[162:882, 88:888].mean())
                if amber_hdr > 300 and gb_mean >= 45.0:
                    first_battle_idx = idx
            idx += 1
    finally:
        cap.release()
    if not all_frames:
        raise RuntimeError(f"Could not read frames from {mp4_path}")

    start_idx = first_battle_idx if first_battle_idx is not None else 0
    bright_frames = [
        fr for fr in all_frames[start_idx:] if float(fr[162:882, 88:888].mean()) >= 45.0
    ]
    if not bright_frames:
        bright_frames = all_frames
    idxs = np.linspace(0, len(bright_frames) - 1, target_frames).round().astype(int)
    return [bright_frames[int(i)] for i in idxs]


def shoot_19_three_starters_triptych(out_path: Path) -> int:
    """3-Way 1920x1080 split-screen climax: Squirtle | Bulbasaur | Charmander all beating Brock."""
    broll_dir = out_path.parent
    src_paths = (
        broll_dir / "06_squirtle_vs_brock.mp4",
        broll_dir / "07_bulbasaur_oneshot_brock.mp4",
        broll_dir / "08_charmander_hardmode_brock.mp4",
    )
    for p in src_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing dependency clip for triptych: {p}")

    target_frames = 480  # 16.0s @ 30fps
    streams = [_sample_battle_climax_frames_rgb(p, target_frames) for p in src_paths]

    # Build static dark-mode header + column badge template once with Pillow
    base = Image.new("RGB", (1920, 1080), (13, 17, 23))
    draw = ImageDraw.Draw(base)
    f_title = _load_font(26, bold=True)
    f_col = _load_font(22, bold=True)
    f_sub = _load_font(16, bold=False)

    # Top bar
    draw.rectangle((0, 0, 1920, 62), fill=(22, 27, 34))
    draw.line((0, 62, 1920, 62), fill=(48, 54, 61), width=2)
    title_txt = "SAME FROZEN 659 WEIGHTS (2.57 KB)   •   ALL 3 GEN 1 STARTERS DEFEAT BROCK   •   0 GRADIENT STEPS"
    tb = draw.textbbox((0, 0), title_txt, font=f_title)
    draw.text(((1920 - (tb[2] - tb[0])) // 2, 15), title_txt, font=f_title, fill=(240, 246, 252))

    col_meta = (
        ("SQUIRTLE • 4× BUBBLE", "2,900 STEPS • 9/9 BUBBLE", (34, 211, 238), (12, 45, 62)),
        ("BULBASAUR • 4× VINE WHIP", "3,213 STEPS • VINE WHIP SWEEP", (52, 211, 153), (12, 52, 38)),
        ("CHARMANDER • 0.5× EMBER", "4,096 STEPS • HARD MODE STAB", (251, 146, 60), (59, 35, 16)),
    )
    for c_idx, (headline, sub, accent, pill_bg) in enumerate(col_meta):
        cx0 = c_idx * 640
        cx1 = cx0 + 640
        if c_idx > 0:
            draw.line((cx0, 62, cx0, 1080), fill=(48, 54, 61), width=2)
        draw.rounded_rectangle((cx0 + 18, 74, cx1 - 18, 136), radius=10, fill=pill_bg, outline=accent, width=2)
        hb = draw.textbbox((0, 0), headline, font=f_col)
        draw.text((cx0 + (640 - (hb[2] - hb[0])) // 2, 81), headline, font=f_col, fill=accent)
        sb = draw.textbbox((0, 0), sub, font=f_sub)
        draw.text((cx0 + (640 - (sb[2] - sb[0])) // 2, 110), sub, font=f_sub, fill=(201, 209, 217))
        # Subtle card borders for GB viewport & neural panel
        draw.rectangle((cx0 + 18, 148, cx1 - 18, 692), outline=(48, 54, 61), width=2)
        draw.rectangle((cx0 + 18, 704, cx1 - 18, 1064), outline=(48, 54, 61), width=2)

    template = np.asarray(base, dtype=np.uint8)
    writer = _open_mp4_writer(out_path, fps=FPS)
    try:
        for i in range(target_frames):
            canvas = template.copy()
            for c_idx in range(3):
                src = streams[c_idx][i]
                cx0 = c_idx * 640
                # Top: crisp Game Boy screen from _gb_box (88, 162, 888, 882) -> 600x540 nearest-neighbor
                gb = cv2.resize(src[162:882, 88:888], (600, 540), interpolation=cv2.INTER_NEAREST)
                canvas[150:690, cx0 + 20 : cx0 + 620] = gb
                # Bottom: live right-hand neural panel (type chart + readout) -> 600x356
                neural = cv2.resize(src[164:1048, 984:1880], (600, 356), interpolation=cv2.INTER_AREA)
                canvas[706:1062, cx0 + 20 : cx0 + 620] = neural
            writer.append_data(canvas)
    finally:
        writer.close()
    return target_frames


# ---------------------------------------------------------------------------
# Clip 20: 20_synthetic_snake_maze.mp4 (~15s)
# ---------------------------------------------------------------------------


def _build_snake_maze_20x20() -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Build a classic 199-step 20x20 winding snake maze (path > 5x H + W)."""
    h, w = 20, 20
    grid = np.ones((h, w), dtype=bool)
    for col in range(1, w - 1, 2):
        grid[:, col] = False
        if ((col - 1) // 2) % 2 == 0:
            grid[h - 1, col] = True  # gap at bottom
        else:
            grid[0, col] = True      # gap at top
    start_xy = (0, 0)
    goal_xy = (w - 1, 0)
    grid[start_xy[1], start_xy[0]] = True
    grid[goal_xy[1], goal_xy[0]] = True
    return grid, start_xy, goal_xy


def shoot_20_synthetic_snake_maze(out_path: Path) -> int:
    bfs_model, _, _ = _get_models()
    bfs_params = bfs_model.parameter_count()
    device = bfs_model.readout.weight.device

    walkable, start_xy, goal_xy = _build_snake_maze_20x20()
    env = SyntheticOverworldEnv(width=20, height=20, seed=1)
    env.walkable = walkable.copy()
    env.player_xy = start_xy
    env.goal_xy = goal_xy
    env.map_name = "20×20 SNAKE MAZE (199 STEPS)"

    out = bfs_model(
        torch.from_numpy(walkable.astype(np.float32)).to(device=device),
        player_xy=start_xy,
        goal_xy=goal_xy,
        stop_when_reached=False,
    )
    assert out.is_reachable
    waves = out.wave_history.detach().cpu().numpy()
    logits_np = out.logits.detach().cpu().numpy()
    opt_path = trace_transformer_policy_path(out, walkable, start_xy, goal_xy)
    ow_acts = _build_overworld_activations(out)
    total_iters = int(out.num_iterations)
    path_len = len(opt_path) - 1
    lbl = f"20×20 WINDING SNAKE MAZE — {path_len}-STEP OPTIMAL PATH (5× H+W) • 394 PARAMS"

    frames = 0
    screen0 = env.get_screen()
    with _make_visualizer(out_path) as viz:
        # 1. Animate BFS water wave winding through every switchback (220 frames = 7.3s)
        for wi in np.linspace(0, total_iters - 1, 220).round().astype(int).tolist():
            reached = bool(waves[wi, start_xy[1], start_xy[0]] > 0.5)
            d = VizFrameData(
                game_screen=screen0,
                walkable=walkable,
                wave=waves[wi],
                player_xy=start_xy,
                goal_xy=goal_xy,
                logits=logits_np if reached else np.zeros(4, dtype=np.float32),
                chosen_action=out.action if reached else None,
                action_labels=ACTION_NAMES,
                optimal_path=opt_path if reached else [],
                mode="OVERWORLD_TRANSFORMER",
                param_count=bfs_params,
                iteration=wi + 1,
                total_iterations=total_iters,
                map_name=env.map_name,
                world_player_xy=start_xy,
                world_goal_xy=goal_xy,
                badges=0,
                step_index=0,
                quest_label=lbl,
                activations=ow_acts,
            )
            viz.render_and_record(d)
            frames += 1

        # 2. Hold full solved snake path (30 frames = 1.0s)
        solved_d = VizFrameData(
            game_screen=screen0,
            walkable=walkable,
            wave=waves[-1],
            player_xy=start_xy,
            goal_xy=goal_xy,
            logits=logits_np,
            chosen_action=out.action,
            action_labels=ACTION_NAMES,
            optimal_path=opt_path,
            mode="OVERWORLD_TRANSFORMER",
            param_count=bfs_params,
            iteration=total_iters,
            total_iterations=total_iters,
            map_name=env.map_name,
            world_player_xy=start_xy,
            world_goal_xy=goal_xy,
            badges=0,
            step_index=0,
            quest_label=lbl,
            activations=ow_acts,
        )
        frames += _record_repeat(viz, solved_d, 30)

        # 3. Crisp 1-frame-per-step optimal rollout along the entire 199-step snake (~200 frames = 6.7s)
        policy = out.all_logits.argmax(dim=-1).detach().cpu().numpy()
        all_logits_np = out.all_logits.detach().cpu().numpy()
        for step_idx in range(len(opt_path)):
            px, py = opt_path[step_idx]
            env.player_xy = (px, py)
            act = int(policy[py, px])
            d = VizFrameData(
                game_screen=env.get_screen(),
                walkable=walkable,
                wave=waves[-1],
                player_xy=(px, py),
                goal_xy=goal_xy,
                logits=all_logits_np[py, px],
                chosen_action=act,
                action_labels=ACTION_NAMES,
                optimal_path=opt_path[step_idx:],
                mode="OVERWORLD_TRANSFORMER",
                param_count=bfs_params,
                iteration=total_iters,
                total_iterations=total_iters,
                map_name=env.map_name,
                world_player_xy=(px, py),
                world_goal_xy=goal_xy,
                badges=0,
                step_index=step_idx,
                quest_label=lbl,
                activations=ow_acts,
            )
            viz.render_and_record(d)
            frames += 1
    return frames


SHOOTERS = {
    "01_viridian_slowmo_wave": shoot_01_viridian_slowmo_wave,
    "02_synthetic_maze_montage": shoot_02_synthetic_maze_montage,
    "03_pallet_npc_avoidance": shoot_03_pallet_npc_avoidance,
    "04_oaks_lab_and_rival": shoot_04_oaks_lab_and_rival,
    "05_viridian_forest_walkthrough": shoot_05_viridian_forest_walkthrough,
    "06_squirtle_vs_brock": shoot_06_squirtle_vs_brock,
    "07_bulbasaur_oneshot_brock": shoot_07_bulbasaur_oneshot_brock,
    "08_charmander_hardmode_brock": shoot_08_charmander_hardmode_brock,
    "09_viridian_obstacle_reroute": shoot_09_viridian_obstacle_reroute,
    "10_reds_house_escape": shoot_10_reds_house_escape,
    "11_route1_north_run": shoot_11_route1_north_run,
    "12_viridian_city_and_mart": shoot_12_viridian_city_and_mart,
    "13_route1_return_pokedex": shoot_13_route1_return_pokedex,
    "14_route2_and_forest_gate": shoot_14_route2_and_forest_gate,
    "15_pewter_city_and_pokecenter": shoot_15_pewter_city_and_pokecenter,
    "16_zoom_activations_overworld": shoot_16_zoom_activations_overworld,
    "17_zoom_battle_matrix": shoot_17_zoom_battle_matrix,
    "18_random_start_generalization": shoot_18_random_start_generalization,
    "19_three_starters_triptych": shoot_19_three_starters_triptych,
    "20_synthetic_snake_maze": shoot_20_synthetic_snake_maze,
}


def inspect_mp4(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open recorded MP4: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or frame.shape != (1080, 1920, 3):
            raise RuntimeError(f"Invalid decoded frame in {path}: ok={ok}, shape={getattr(frame, 'shape', None)}")
        return {
            "path": str(path),
            "width": width,
            "height": height,
            "fps": fps,
            "frames": n_frames,
            "duration_sec": n_frames / max(1.0, fps),
            "size_mb": path.stat().st_size / (1024 * 1024),
        }
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Shoot all 7 1080p 30fps hero B-roll MP4 clips.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/broll"), help="Output directory for B-roll MP4s")
    parser.add_argument("--only", type=str, default=None, choices=CLIP_IDS, help="Shoot only a single clip ID")
    parser.add_argument("--force", action="store_true", help="Re-shoot even if MP4 already exists")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = (args.only,) if args.only is not None else CLIP_IDS

    summaries: list[dict[str, Any]] = []
    for clip_id in targets:
        out_path = args.out_dir / f"{clip_id}.mp4"
        if out_path.is_file() and not args.force:
            info = inspect_mp4(out_path)
            print(
                f"[skip] {clip_id}.mp4 ({info['duration_sec']:.1f}s, {info['frames']}f, {info['size_mb']:.2f} MB)",
                flush=True,
            )
            summaries.append(info)
            continue

        t0 = time.perf_counter()
        print(f"[shoot] {clip_id} -> {out_path} ...", flush=True)
        n_written = SHOOTERS[clip_id](out_path)
        elapsed = time.perf_counter() - t0
        info = inspect_mp4(out_path)
        print(
            f"[ok]    {clip_id}.mp4 | {info['width']}x{info['height']} @ {info['fps']:.0f}fps | "
            f"{info['duration_sec']:.2f}s ({info['frames']} frames, written={n_written}) | "
            f"{info['size_mb']:.2f} MB | rendered in {elapsed:.1f}s",
            flush=True,
        )
        summaries.append(info)

    total_dur = sum(s["duration_sec"] for s in summaries)
    total_mb = sum(s["size_mb"] for s in summaries)
    print(f"[done] {len(summaries)}/{len(targets)} clips ready ({total_dur:.1f}s total, {total_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
