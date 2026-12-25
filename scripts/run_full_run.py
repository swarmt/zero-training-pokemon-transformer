#!/usr/bin/env python3
"""Milestone 3 Full Live Progression Runner: Full-Map Zero-Breadcrumb Pallet Town -> Brock.

Drives Pokémon Red (US) end-to-end strictly from two hand-written, zero-training
PyTorch neural networks (0 gradient steps, 0 optimizers, 0 fallback pathfinders,
0 intermediate breadcrumbs):
- Overworld movement: ``LoopedBFSTransformer.forward(...)`` (394 params, 1.54 KB) solving
  the ENTIRE current WRAM map in one forward pass (up to 48×34 = 1,632 tokens in
  Viridian Forest and 72×20 = 1,440 tokens on Route 2) toward a single map goal.
- Battle decisions:   ``BattleMLP.select_action(...)`` / ``BattleMLP.forward(...)``
  (265 params, 1.04 KB), strictly gated on ``is_battle_main_menu(mem)`` and live enemy HP.
- Combined network:   659 analytically programmed parameters (2.57 KB), 0 gradient steps.
"""

from __future__ import annotations

import argparse
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from env import (
    AutoCheckpointer,
    BattleMode,
    BattleState,
    GameState,
    PokemonRedEnv,
    is_battle_main_menu,
)
from models import (
    ACTION_DELTAS,
    ACTION_NAMES,
    BFSForwardOutput,
    BattleAction,
    BattleForwardOutput,
    BattleMLP,
    LoopedBFSTransformer,
)
from models.quest_router import (
    MAP_OAKS_LAB,
    MAP_PEWTER_POKECENTER,
    MAP_VIRIDIAN_POKECENTER,
    QuestFlags,
    QuestRouter,
    build_padded_full_map_inputs,
)
from viz import LiveStreamServer, SplitScreenVisualizer, VizFrameData

# Facing direction codes in Pokémon Red wSpriteStateData1 + 0x09 (0xC109)
_ACTION_TO_FACING_DIR: dict[int, int] = {
    0: 4,   # UP
    1: 0,   # DOWN
    2: 8,   # LEFT
    3: 12,  # RIGHT
}


def detect_lan_ip() -> str:
    """Return the primary non-loopback LAN IPv4 address if available, else 127.0.0.1."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip:
                return str(ip)
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def trace_transformer_policy_path(
    output: BFSForwardOutput,
    walkable: np.ndarray,
    start_xy: tuple[int, int],
    goal_xy: tuple[int, int],
) -> list[tuple[int, int]]:
    """Trace the greedy path implied strictly by ``LoopedBFSTransformer``'s ``all_logits``."""
    if not output.is_reachable:
        return []
    h, w = walkable.shape
    policy_actions = output.all_logits.argmax(dim=-1).cpu().numpy()
    path: list[tuple[int, int]] = [start_xy]
    visited = {start_xy}
    cx, cy = start_xy
    for _ in range(h * w):
        if (cx, cy) == goal_xy:
            break
        act = int(policy_actions[cy, cx])
        dx, dy = ACTION_DELTAS[act]
        nx, ny = cx + dx, cy + dy
        if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in visited:
            break
        if not bool(walkable[ny, nx]) and (nx, ny) != goal_xy:
            break
        path.append((nx, ny))
        visited.add((nx, ny))
        cx, cy = nx, ny
    return path


def solve_full_map_with_bfs_transformer(
    bfs_model: LoopedBFSTransformer,
    full_walkable: np.ndarray,
    player_xy: tuple[int, int],
    goal_xy: tuple[int, int],
    exit_delta: tuple[int, int] | None = None,
) -> tuple[BFSForwardOutput, np.ndarray, list[tuple[int, int]], tuple[int, int], tuple[int, int]]:
    """Solve the entire map strictly via a single ``LoopedBFSTransformer.forward(...)`` call.

    Returns ``(output, unpadded_wave, unpadded_opt_path, clamped_player_xy, clamped_goal_xy)``
    ready for both action execution and 1080p full-map visualization.
    """
    bfs_grid, bfs_player, bfs_goal, is_padded = build_padded_full_map_inputs(
        full_walkable, player_xy, goal_xy, exit_delta=exit_delta
    )
    device = bfs_model.readout.weight.device
    walkable_t = torch.from_numpy(bfs_grid.astype(np.float32)).to(device=device)

    out = bfs_model(
        walkable_t,
        player_xy=bfs_player,
        goal_xy=bfs_goal,
        stop_when_reached=True,
    )

    full_wave = out.wave_history[-1].detach().cpu().numpy()
    raw_path = trace_transformer_policy_path(out, bfs_grid, bfs_player, bfs_goal)

    h, w = full_walkable.shape
    clamped_player = (
        max(0, min(w - 1, int(player_xy[0]))),
        max(0, min(h - 1, int(player_xy[1]))),
    )
    clamped_goal = (
        max(0, min(w - 1, int(goal_xy[0]))),
        max(0, min(h - 1, int(goal_xy[1]))),
    )

    if is_padded:
        viz_wave = full_wave[1 : h + 1, 1 : w + 1]
        viz_path = [
            (px - 1, py - 1)
            for (px, py) in raw_path
            if 1 <= px <= w and 1 <= py <= h
        ]
    else:
        viz_wave = full_wave
        viz_path = raw_path

    return out, viz_wave, viz_path, clamped_player, clamped_goal


def _build_overworld_activations(output: BFSForwardOutput) -> dict[str, Any] | None:
    """Extract numpy activation arrays from ``BFSForwardOutput`` for 1080p visualization."""
    if (
        output.player_residual is None
        or output.player_ffn_hidden is None
        or output.player_head_oob_weights is None
    ):
        return None
    return {
        "player_residual": output.player_residual.detach().cpu().numpy(),
        "player_ffn_hidden": output.player_ffn_hidden.detach().cpu().numpy(),
        "player_head_oob_weights": output.player_head_oob_weights.detach().cpu().numpy(),
    }


def _build_battle_activations(
    output: BattleForwardOutput,
    heal_threshold: float,
) -> dict[str, Any] | None:
    """Extract numpy activation arrays from ``BattleForwardOutput`` for 1080p visualization."""
    if (
        output.type_chart_weights is None
        or output.enemy_type_vec is None
        or output.move_type_onehot is None
        or output.enemy_type_eff is None
        or output.move_hidden is None
        or output.heal_hidden is None
    ):
        return None
    return {
        "type_chart_weights": output.type_chart_weights.detach().cpu().numpy(),
        "enemy_type_vec": output.enemy_type_vec.detach().cpu().numpy(),
        "move_type_onehot": output.move_type_onehot.detach().cpu().numpy(),
        "enemy_type_eff": output.enemy_type_eff.detach().cpu().numpy(),
        "move_hidden": output.move_hidden.detach().cpu().numpy(),
        "heal_hidden": output.heal_hidden.detach().cpu().numpy(),
        "hp_ratio": float(output.hp_ratio),
        "has_potion": bool(output.has_potion),
        "heal_threshold": float(heal_threshold),
    }


def evaluate_battle_mlp(
    battle_model: BattleMLP,
    battle_state: BattleState,
    *,
    has_potion_override: bool | None = None,
) -> BattleForwardOutput:
    """Compute battle action strictly via ``BattleMLP.select_action(...)``."""
    hp_ratio = (
        battle_state.player_hp / battle_state.player_max_hp
        if battle_state.player_max_hp > 0
        else 1.0
    )
    has_potion = battle_state.has_potion if has_potion_override is None else bool(has_potion_override)
    return battle_model.select_action(
        player_types=battle_state.player_types,
        enemy_types=battle_state.enemy_types,
        move_ids=battle_state.player_moves,
        move_pps=battle_state.player_pps,
        hp_ratio=hp_ratio,
        has_potion=has_potion,
        types_are_ram_ids=True,
    )


def _install_sigterm_handler() -> Any | None:
    """Convert SIGTERM to KeyboardInterrupt on the main thread so MP4 writers finalize cleanly."""
    if threading.current_thread() is not threading.main_thread():
        return None

    def _handle_sigterm(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)
    return prev


def _restore_sigterm_handler(prev: Any | None) -> None:
    if prev is not None and threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, prev)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def run_full_progression(
    *,
    rom_path: str | Path = "roms/pokemon_red.gb",
    state_path: str | Path | None = "states/pallet_town.state",
    starter: str = "squirtle",
    max_steps: int = 0,
    fps: int = 30,
    record_path: str | Path | None = None,
    screenshot_path: str | Path | None = None,
    checkpoint_dir: str | Path = "states",
    save_checkpoints: bool = True,
    auto_checkpoint: bool = True,
    auto_checkpoint_dir: str | Path = "states/auto",
    manual_checkpoint_dir: str | Path = "states/manual",
    stuck_threshold: int = 25,
    serve: bool = False,
    host: str = "0.0.0.0",
    port: int = 8080,
    window: str = "null",
    headless: bool = False,
    show_window: bool = False,
    loop_forever: bool = False,
    victory_hold_seconds: float = 5.0,
    device: str = "auto",
    quiet: bool = False,
    env_override: Any | None = None,
    visualizer_override: Any | None = None,
    render_frames: bool = True,
) -> dict[str, Any]:
    """Execute the full-map, zero-breadcrumb Pallet Town -> Brock progression loop."""
    effective_window = "null" if headless else window
    effective_show_window = False if headless else show_window

    torch_device = _resolve_device(device)
    bfs_model = LoopedBFSTransformer().to(torch_device)
    battle_model = BattleMLP()
    total_params = bfs_model.parameter_count() + battle_model.parameter_count()
    router = QuestRouter(starter_choice=starter, checkpoint_dir=checkpoint_dir)
    env_lock = threading.RLock()

    if env_override is not None:
        env = env_override
        if state_path is not None and hasattr(env, "load_checkpoint"):
            with env_lock:
                env.load_checkpoint(state_path)
    else:
        env = PokemonRedEnv(rom_path=rom_path, window=effective_window)
        if state_path is not None:
            with env_lock:
                env.load_checkpoint(state_path)

    can_checkpoint = hasattr(env, "save_checkpoint")
    can_manual_checkpoint = hasattr(env, "save_manual_checkpoint")
    auto_checkpointer = AutoCheckpointer(
        output_dir=auto_checkpoint_dir,
        stuck_threshold=stuck_threshold,
        enabled=auto_checkpoint and can_checkpoint,
    )
    auto_checkpoints: list[Path] = []
    manual_checkpoints: list[Path] = []

    def _trigger_manual_checkpoint() -> Path | None:
        if not can_manual_checkpoint:
            return None
        with env_lock:
            saved = env.save_manual_checkpoint(manual_checkpoint_dir)
        manual_checkpoints.append(saved)
        if not quiet:
            print(f"[checkpoint] Manual state saved: {saved}", flush=True)
        return saved

    need_viz = (
        render_frames
        or serve
        or effective_show_window
        or (record_path is not None)
        or (screenshot_path is not None)
        or (visualizer_override is not None)
    )
    visualizer: SplitScreenVisualizer | None = None
    if visualizer_override is not None:
        visualizer = visualizer_override
    elif need_viz:
        visualizer = SplitScreenVisualizer(
            width=1920,
            height=1080,
            fps=fps,
            output_video_path=record_path,
            show_window=effective_show_window,
        )

    server: LiveStreamServer | None = None
    if serve:
        server = LiveStreamServer(
            host=host,
            port=port,
            max_fps=float(fps),
            on_checkpoint=_trigger_manual_checkpoint if can_manual_checkpoint else None,
        )
        server.start()
        if not quiet:
            lan_ip = detect_lan_ip()
            print(
                f"[web] Live 1080p stream ready ({total_params:,} params, 0 gradient steps, device={torch_device}):\n"
                f"      LAN:   http://{lan_ip}:{server.port}/\n"
                f"      Local: http://127.0.0.1:{server.port}/",
                flush=True,
            )

    frame_interval = 1.0 / max(1, fps)
    last_push_ts = 0.0
    frames_rendered = 0
    steps_taken = 0
    overworld_steps = 0
    battle_turns = 0
    dialogue_taps = 0
    milestones_reached: list[str] = []
    battle_log: list[dict[str, Any]] = []
    restarts = 0
    screenshot_saved = False
    interrupted = False

    # Cached visuals so intermediate tick callbacks during dialogue/battle never flicker or freeze
    last_walkable = np.ones((9, 10), dtype=bool)
    last_wave = np.zeros((9, 10), dtype=np.float32)
    last_player_xy = (4, 4)
    last_goal_xy = (4, 4)
    last_opt_path: list[tuple[int, int]] = []
    last_logits: np.ndarray | None = np.zeros(4, dtype=np.float32)
    last_chosen_action: int | None = 0
    last_action_labels: tuple[str, ...] | None = ACTION_NAMES
    last_mode = "OVERWORLD_TRANSFORMER"
    last_iter = 0
    last_quest_label = "INITIALIZING..."
    last_world_goal: tuple[int, int] | None = None
    last_activations: dict[str, Any] | None = None
    tick_counter = 0
    _UNSET = object()

    def _emit_frame(
        state: GameState,
        *,
        mode: str | None = None,
        walkable: np.ndarray | None = None,
        wave: np.ndarray | None = None,
        player_xy: tuple[int, int] | None = None,
        goal_xy: tuple[int, int] | None = None,
        logits: np.ndarray | None = None,
        chosen_action: int | None = None,
        action_labels: tuple[str, ...] | None = None,
        optimal_path: list[tuple[int, int]] | None = None,
        iteration: int | None = None,
        quest_label: str | None = None,
        world_goal: tuple[int, int] | None = None,
        activations: Any = _UNSET,
        force: bool = False,
    ) -> None:
        nonlocal last_push_ts, frames_rendered, screenshot_saved
        nonlocal last_walkable, last_wave, last_player_xy, last_goal_xy
        nonlocal last_opt_path, last_logits, last_chosen_action, last_action_labels
        nonlocal last_mode, last_iter, last_quest_label, last_world_goal, last_activations

        if mode is not None:
            if mode != last_mode and activations is _UNSET:
                last_activations = None
            last_mode = mode
        if walkable is not None:
            last_walkable = walkable
        if wave is not None:
            last_wave = wave
        if player_xy is not None:
            last_player_xy = player_xy
        if goal_xy is not None:
            last_goal_xy = goal_xy
        if logits is not None:
            last_logits = logits
        if chosen_action is not None:
            last_chosen_action = chosen_action
        if action_labels is not None:
            last_action_labels = action_labels
        if optimal_path is not None:
            last_opt_path = optimal_path
        if iteration is not None:
            last_iter = iteration
        if quest_label is not None:
            last_quest_label = quest_label
        if world_goal is not None:
            last_world_goal = world_goal
        if activations is not _UNSET:
            last_activations = activations

        if visualizer is None:
            return

        now = time.monotonic()
        if server is not None and not force and (now - last_push_ts) < frame_interval * 0.5:
            return

        with env_lock:
            screen = env.get_screen()

        data = VizFrameData(
            game_screen=screen,
            walkable=last_walkable,
            wave=last_wave,
            player_xy=last_player_xy,
            goal_xy=last_goal_xy,
            logits=last_logits,
            chosen_action=last_chosen_action,
            action_labels=last_action_labels,
            optimal_path=last_opt_path,
            mode=last_mode,
            param_count=total_params,
            iteration=last_iter,
            total_iterations=last_iter,
            map_name=state.map_name,
            world_player_xy=(state.player_x, state.player_y),
            world_goal_xy=last_world_goal,
            badges=state.badge_count,
            step_index=steps_taken,
            quest_label=last_quest_label,
            activations=last_activations,
        )
        frame = (
            visualizer.render_and_record(data)
            if record_path is not None
            else visualizer.render_frame(data)
        )
        frames_rendered += 1

        if screenshot_path is not None and not screenshot_saved:
            visualizer.save_screenshot(frame, screenshot_path)
            screenshot_saved = True

        if server is not None:
            chosen_name = ""
            if last_action_labels is not None and last_chosen_action is not None:
                if 0 <= last_chosen_action < len(last_action_labels):
                    chosen_name = last_action_labels[last_chosen_action]
            lead_lvl = state.party[0].level if state.party else 0
            lead_hp = f"{state.party[0].hp}/{state.party[0].max_hp}" if state.party else "0/0"
            telemetry = {
                "mode": last_mode,
                "quest": last_quest_label,
                "map": state.map_name,
                "player": [state.player_x, state.player_y],
                "goal": list(last_world_goal) if last_world_goal is not None else None,
                "action": chosen_name,
                "params": total_params,
                "gradient_steps": 0,
                "badges": state.badge_count,
                "party_count": state.party_count,
                "lead_level": lead_lvl,
                "lead_hp": lead_hp,
                "step": steps_taken,
                "battle_turns": battle_turns,
            }
            server.push_frame(frame, telemetry=telemetry)
            if not headless:
                elapsed = time.monotonic() - last_push_ts
                if last_push_ts > 0.0 and elapsed < frame_interval:
                    time.sleep(min(frame_interval - elapsed, frame_interval))
            last_push_ts = time.monotonic()

    def _on_emulator_tick() -> None:
        nonlocal tick_counter
        tick_counter += 1
        if visualizer is None:
            return
        stride = 4 if (server is not None or record_path is not None) else 16
        if tick_counter % stride == 0:
            with env_lock:
                cur_state = env.get_state()
            _emit_frame(cur_state)

    def _maybe_save_checkpoint(state: GameState, flags: QuestFlags) -> None:
        ckpt = router.pending_checkpoint(state, flags)
        if ckpt is None:
            return
        milestones_reached.append(ckpt.stem)
        if save_checkpoints and env_override is None:
            with env_lock:
                env.save_checkpoint(ckpt)
        if not quiet:
            shape_str = (
                f"{state.full_map_walkable.shape[0]}x{state.full_map_walkable.shape[1]}"
                if state.full_map_walkable is not None
                else "local"
            )
            print(
                f"[milestone] {ckpt.stem} | step={steps_taken} map={state.map_name} ({shape_str}) "
                f"pos=({state.player_x},{state.player_y}) party={state.party_count} "
                f"badges={state.badge_count}",
                flush=True,
            )

    last_map_id: int | None = None
    last_pos: tuple[int, int] | None = None
    stall_count = 0
    recent_maps: list[int] = []
    prev_sigterm = _install_sigterm_handler()

    try:
        while max_steps <= 0 or steps_taken < max_steps:
            if visualizer is not None:
                key = visualizer.poll_key()
                if key == "s":
                    _trigger_manual_checkpoint()
                elif key == "q":
                    break

            with env_lock:
                state = env.get_state()
                mem = getattr(getattr(env, "pyboy", None), "memory", None)
                flags = router.build_flags(state, mem=mem)
                auto_saved = auto_checkpointer.check_and_save(env, state, steps_taken)
            if auto_saved:
                auto_checkpoints.extend(auto_saved)
                if not quiet:
                    for p in auto_saved:
                        print(f"[auto-checkpoint] {p}", flush=True)

            _maybe_save_checkpoint(state, flags)

            if state.map_id != last_map_id:
                last_map_id = state.map_id
                recent_maps.append(state.map_id)
                if not quiet:
                    print(
                        f"[map] step={steps_taken} entered 0x{state.map_id:02X} ({state.map_name}) "
                        f"pos=({state.player_x},{state.player_y}) phase={flags.phase.name}",
                        flush=True,
                    )

            directive = router.get_directive(state, flags=flags, mem=mem)
            if directive.is_victory:
                _emit_frame(
                    state,
                    mode="OVERWORLD_TRANSFORMER",
                    quest_label=directive.quest_label,
                    force=True,
                )
                if not loop_forever or state_path is None:
                    break

                # Hold victory screen cleanly for ~5s while keeping LAN stream alive, then restart
                hold_end = time.monotonic() + max(0.0, float(victory_hold_seconds))
                quit_during_hold = False
                while time.monotonic() < hold_end:
                    if visualizer is not None:
                        hold_key = visualizer.poll_key()
                        if hold_key == "s":
                            _trigger_manual_checkpoint()
                        elif hold_key == "q":
                            quit_during_hold = True
                            break
                    _emit_frame(
                        state,
                        mode="OVERWORLD_TRANSFORMER",
                        quest_label=f"{directive.quest_label} — RESTARTING...",
                        force=True,
                    )
                    if server is None:
                        time.sleep(min(frame_interval, 0.05))
                if quit_during_hold:
                    break

                if not quiet:
                    print(f"[loop] Victory hold complete — restarting from '{state_path}'", flush=True)
                restarts += 1
                if max_steps > 0 and steps_taken == 0:
                    break
                with env_lock:
                    env.load_checkpoint(state_path)
                router.reset()
                auto_checkpointer.reset()
                last_map_id = None
                last_pos = None
                stall_count = 0
                continue

            # -----------------------------------------------------------------
            # 1. BATTLE MODE -> Strictly BattleMLP.select_action(...)
            #    Audit Fix #1: NEVER evaluate BattleMLP until is_battle_main_menu(mem)
            #    is strictly True AND enemy_hp > 0 AND player_max_hp > 0!
            #    Audit Fix #2: If HEAL_OR_SWITCH cannot execute, immediately
            #    re-query BattleMLP(..., has_potion_override=False).
            # -----------------------------------------------------------------
            if state.battle_mode != BattleMode.OVERWORLD:
                with env_lock:
                    bs = env.get_battle_state()
                    at_menu = bool(mem is not None and is_battle_main_menu(mem))
                kind = "TRAINER" if state.battle_mode == BattleMode.TRAINER else "WILD"

                if at_menu and bs.enemy_hp > 0 and bs.player_max_hp > 0:
                    battle_out = evaluate_battle_mlp(battle_model, bs)
                    chosen_label = battle_out.action_labels[int(battle_out.action)]
                    battle_label = (
                        f"{kind} BATTLE (Lv.{bs.player_level} vs Lv.{bs.enemy_level}) — {chosen_label}"
                    )
                    _emit_frame(
                        state,
                        mode="BATTLE_MLP",
                        logits=battle_out.logits.cpu().numpy(),
                        chosen_action=int(battle_out.action),
                        action_labels=battle_out.action_labels,
                        optimal_path=[],
                        quest_label=battle_label,
                        activations=_build_battle_activations(battle_out, battle_model.heal_threshold),
                        force=True,
                    )
                    with env_lock:
                        env.execute_battle_action(
                            int(battle_out.action),
                            max_wait_taps=28,
                            on_tick=_on_emulator_tick,
                        )
                        executed = bool(getattr(env, "last_battle_action_executed", True))

                    # Audit Fix #2: pure-neural re-query if Potion could not be used
                    if battle_out.action == BattleAction.HEAL_OR_SWITCH and not executed:
                        with env_lock:
                            bs = env.get_battle_state()
                        battle_out = evaluate_battle_mlp(battle_model, bs, has_potion_override=False)
                        chosen_label = battle_out.action_labels[int(battle_out.action)]
                        battle_label = (
                            f"{kind} BATTLE (Lv.{bs.player_level} vs Lv.{bs.enemy_level}) — {chosen_label}"
                        )
                        _emit_frame(
                            state,
                            mode="BATTLE_MLP",
                            logits=battle_out.logits.cpu().numpy(),
                            chosen_action=int(battle_out.action),
                            action_labels=battle_out.action_labels,
                            optimal_path=[],
                            quest_label=battle_label,
                            activations=_build_battle_activations(battle_out, battle_model.heal_threshold),
                            force=True,
                        )
                        with env_lock:
                            env.execute_battle_action(
                                int(battle_out.action),
                                max_wait_taps=28,
                                on_tick=_on_emulator_tick,
                            )

                    battle_turns += 1
                    battle_log.append(
                        {
                            "step": steps_taken,
                            "map_id": state.map_id,
                            "map_name": state.map_name,
                            "mode": kind,
                            "player_level": bs.player_level,
                            "player_hp": bs.player_hp,
                            "player_max_hp": bs.player_max_hp,
                            "enemy_species": bs.enemy_species,
                            "enemy_level": bs.enemy_level,
                            "enemy_hp": bs.enemy_hp,
                            "enemy_max_hp": bs.enemy_max_hp,
                            "action": int(battle_out.action),
                            "move": chosen_label,
                        }
                    )
                else:
                    # Battle intro wipe, "sent out", attack animation, XP/level-up, or victory text
                    _emit_frame(
                        state,
                        mode="BATTLE_MLP",
                        quest_label=f"{kind} BATTLE — ADVANCING TEXT",
                    )
                    with env_lock:
                        env.advance_dialogue(
                            taps=1,
                            button="b",
                            hold_frames=4,
                            settle_frames=12,
                            on_tick=_on_emulator_tick,
                        )
                    dialogue_taps += 1

                steps_taken += 1
                stall_count = 0
                continue

            # -----------------------------------------------------------------
            # 2. DIALOGUE / CUTSCENE / WARP-SETTLE MODE
            # -----------------------------------------------------------------
            in_oak_intro_cutscene = (
                state.map_id == MAP_OAKS_LAB
                and not flags.has_starter
                and flags.oak_lab_script < 6
            )
            with env_lock:
                dialogue_active = env.is_dialogue_or_cutscene()
            map_unsettled = not router._is_map_settled(state)
            if dialogue_active or in_oak_intro_cutscene or map_unsettled:
                need_confirm_yes = (
                    (state.map_id == MAP_OAKS_LAB and not flags.has_starter and flags.oak_lab_script >= 6)
                    or (
                        state.map_id in (MAP_VIRIDIAN_POKECENTER, MAP_PEWTER_POKECENTER)
                        and flags.party_hp_ratio < 0.99
                    )
                )
                btn = "a" if need_confirm_yes else "b"
                _emit_frame(
                    state,
                    mode="OVERWORLD_TRANSFORMER",
                    quest_label=f"{directive.quest_label} [DIALOGUE]",
                    world_goal=directive.world_goal_xy,
                )
                with env_lock:
                    env.advance_dialogue(
                        taps=1,
                        button=btn,
                        hold_frames=4,
                        settle_frames=12,
                        on_tick=_on_emulator_tick,
                    )
                dialogue_taps += 1
                steps_taken += 1
                stall_count = 0
                continue

            # -----------------------------------------------------------------
            # 3. FULL-MAP ZERO-BREADCRUMB OVERWORLD NAVIGATION
            #    Strictly LoopedBFSTransformer.forward(...) over the entire map!
            # -----------------------------------------------------------------
            full_walkable = (
                np.asarray(state.full_map_walkable, dtype=bool)
                if state.full_map_walkable is not None
                else np.asarray(state.local_walkable, dtype=bool)
            )
            world_pos = (state.player_x, state.player_y)
            world_goal = directive.world_goal_xy

            bfs_out, viz_wave, opt_path, viz_player, viz_goal = solve_full_map_with_bfs_transformer(
                bfs_model,
                full_walkable,
                world_pos,
                world_goal,
                exit_delta=directive.exit_delta,
            )

            logits_np = bfs_out.logits.detach().cpu().numpy()

            _emit_frame(
                state,
                mode="OVERWORLD_TRANSFORMER",
                walkable=full_walkable,
                wave=viz_wave,
                player_xy=viz_player,
                goal_xy=viz_goal,
                logits=logits_np,
                chosen_action=bfs_out.action,
                action_labels=ACTION_NAMES,
                optimal_path=opt_path,
                iteration=bfs_out.num_iterations,
                quest_label=directive.quest_label,
                world_goal=world_goal,
                activations=_build_overworld_activations(bfs_out),
                force=True,
            )

            if directive.should_interact:
                # Face interact_xy strictly using LoopedBFSTransformer's chosen action, then press A
                desired_dir = _ACTION_TO_FACING_DIR.get(bfs_out.action)
                with env_lock:
                    cur_dir = int(mem[0xC109]) & 0xFF if mem is not None else None
                    if cur_dir is None or cur_dir != desired_dir:
                        env.step_action(bfs_out.action, hold_frames=4, settle_frames=8)
                    env.interact(hold_frames=6, settle_frames=14)
                overworld_steps += 1
                steps_taken += 1
                stall_count = 0
                continue

            # Execute movement step strictly from LoopedBFSTransformer output
            with env_lock:
                env.step_action(bfs_out.action)
            overworld_steps += 1
            steps_taken += 1

            # Mild stall recovery: clear unexpected NPC/sign text boxes without altering pathing
            with env_lock:
                new_state = env.get_state()
            new_pos = (new_state.player_x, new_state.player_y)
            if new_state.map_id == state.map_id and new_pos == last_pos:
                stall_count += 1
                if stall_count in (4, 8):
                    with env_lock:
                        env.advance_dialogue(
                            taps=1,
                            button="b",
                            hold_frames=4,
                            settle_frames=8,
                            on_tick=_on_emulator_tick,
                        )
                elif stall_count >= 12:
                    with env_lock:
                        env.interact(hold_frames=4, settle_frames=8)
                    stall_count = 0
            else:
                stall_count = 0
            last_pos = new_pos
    except KeyboardInterrupt:
        interrupted = True
    finally:
        _restore_sigterm_handler(prev_sigterm)
        with env_lock:
            final_state = env.get_state()
            final_mem = getattr(getattr(env, "pyboy", None), "memory", None)
            final_flags = router.build_flags(final_state, mem=final_mem)
            if not interrupted:
                _maybe_save_checkpoint(final_state, final_flags)
        if visualizer is not None:
            visualizer.close()
        if server is not None:
            server.stop()
        if env_override is None:
            with env_lock:
                env.close()

    return {
        "steps": steps_taken,
        "overworld_steps": overworld_steps,
        "battle_turns": battle_turns,
        "dialogue_taps": dialogue_taps,
        "frames_rendered": frames_rendered,
        "param_count": total_params,
        "bfs_param_count": bfs_model.parameter_count(),
        "battle_param_count": battle_model.parameter_count(),
        "final_map_id": final_state.map_id,
        "final_map_name": final_state.map_name,
        "final_pos": (final_state.player_x, final_state.player_y),
        "party_count": final_state.party_count,
        "party": final_state.party,
        "badges_mask": final_state.badges_mask,
        "badge_count": final_state.badge_count,
        "phase": final_flags.phase.name,
        "has_starter": final_flags.has_starter,
        "has_oaks_parcel": final_flags.has_oaks_parcel,
        "delivered_parcel": final_flags.delivered_parcel,
        "has_boulder_badge": final_flags.has_boulder_badge,
        "milestones": milestones_reached,
        "auto_checkpoints": [str(p) for p in auto_checkpoints],
        "manual_checkpoints": [str(p) for p in manual_checkpoints],
        "maps_visited": recent_maps,
        "battle_log": battle_log,
        "restarts": restarts,
        "interrupted": interrupted,
        "stream_port": server.port if server is not None else None,
        "video_backend": getattr(visualizer, "video_backend", None),
        "device": str(torch_device),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Zero-Training Full-Map Looped BFS Transformer + Battle MLP from Pallet Town to Brock."
    )
    parser.add_argument("--rom", type=Path, default=Path("roms/pokemon_red.gb"), help="Path to Pokémon Red (US) ROM")
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("states/pallet_town.state"),
        help="Initial PyBoy .state snapshot (e.g. states/pallet_town.state or states/reds_house_2f.state)",
    )
    parser.add_argument(
        "--starter",
        type=str,
        default="squirtle",
        choices=("squirtle", "bulbasaur", "charmander"),
        help="Starter Pokémon to pick in Oak's Lab (default: squirtle)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Maximum decision steps (0 = continuous run until Boulder Badge is obtained)",
    )
    parser.add_argument("--fps", type=int, default=30, help="Target render/stream/video FPS")
    parser.add_argument("--serve", action="store_true", help="Start LAN 1080p MJPEG live viewer")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="HTTP stream bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP stream bind port (default: 8080)")
    parser.add_argument("--record", type=Path, default=None, help="Optional 1080p MP4 output path")
    parser.add_argument("--screenshot", type=Path, default=None, help="Optional 1080p PNG screenshot path")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("states"), help="Directory for milestone .state checkpoints")
    parser.add_argument("--no-checkpoints", action="store_true", help="Disable automatic milestone checkpoint writes")
    parser.add_argument(
        "--auto-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically save deterministic .state checkpoints into states/auto/ on map change, battle, or stuck",
    )
    parser.add_argument(
        "--auto-checkpoint-dir",
        type=Path,
        default=Path("states/auto"),
        help="Directory for AutoCheckpointer .state files (default: states/auto)",
    )
    parser.add_argument(
        "--manual-checkpoint-dir",
        type=Path,
        default=Path("states/manual"),
        help="Directory for manual S-hotkey .state files (default: states/manual)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Force PyBoy window='null' and disable live GUI window for faster-than-real-time clip rendering",
    )
    parser.add_argument(
        "--show-window",
        action="store_true",
        help="Display live OpenCV visualizer window (disabled automatically by --headless)",
    )
    parser.add_argument("--headless-fast", action="store_true", help="Skip 1080p rendering when not serving or recording")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Torch device for LoopedBFSTransformer (default: auto)",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="After defeating Brock, hold the victory screen for ~5s and restart from --state continuously",
    )
    parser.add_argument("--window", type=str, default="null", help="PyBoy window backend (null or SDL2)")
    parser.add_argument("--quiet", action="store_true", help="Reduce console logging")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    state_arg: Path | None = args.state
    if state_arg is not None and not state_arg.is_file():
        raise FileNotFoundError(f"State file not found: '{state_arg}'")
    result = run_full_progression(
        rom_path=args.rom,
        state_path=state_arg,
        starter=args.starter,
        max_steps=args.max_steps,
        fps=args.fps,
        record_path=args.record,
        screenshot_path=args.screenshot,
        checkpoint_dir=args.checkpoint_dir,
        save_checkpoints=not args.no_checkpoints,
        auto_checkpoint=args.auto_checkpoint,
        auto_checkpoint_dir=args.auto_checkpoint_dir,
        manual_checkpoint_dir=args.manual_checkpoint_dir,
        serve=args.serve,
        host=args.host,
        port=args.port,
        window=args.window,
        headless=args.headless or args.headless_fast,
        show_window=args.show_window,
        loop_forever=args.loop,
        device=args.device,
        quiet=args.quiet,
        render_frames=not args.headless_fast,
    )
    print(
        f"[done] phase={result['phase']} map={result['final_map_name']} "
        f"pos={result['final_pos']} steps={result['steps']} "
        f"(ow={result['overworld_steps']}, battle={result['battle_turns']}, dlg={result['dialogue_taps']}) "
        f"party={result['party_count']} badges={result['badge_count']} "
        f"params={result['param_count']} milestones={result['milestones']} "
        f"auto_ckpts={len(result['auto_checkpoints'])} interrupted={result['interrupted']} "
        f"device={result['device']}"
    )


if __name__ == "__main__":
    main()
