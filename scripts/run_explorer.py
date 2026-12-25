#!/usr/bin/env python3
"""Part 2 Live Runner: Zero-Coordinate Fog-of-War Episodic Map Memory + Warp-Graph Explorer.

Drives Pokémon Red & Blue (US) with ZERO hardcoded per-map `(x, y)` coordinates, ZERO
route waypoint tables, ZERO Python pathfinders, and ZERO gradient steps:
- Unified single PyTorch model ``UnifiedZeroTrainPokemonNet(overworld_arch="conv")``
  (**422 dense params, 190 non-zero, 24 ReLUs, 1.65 KB fp32 / 844 B fp16**; or 750 params
  with ``--overworld-arch transformer``):
  - ``overworld_bfs`` (``LoopedConvBFS``, 66 params): multi-source Fog-of-War ConvNet BFS
  - ``world_graph_bfs`` (``WorldGraphGNN``, 19 params): cross-map warp-graph Looped GNN
  - ``battle_mlp`` (``BattleMLP``, 265 params): Gen 1 type-chart & low-HP heal MLP
  - ``goal_mux`` (``GoalMuxNet``, 20 params): ReLU frontier detector & 4-tier/2-tier goal mux
  - ``mode_gate`` (``ModeGateMLP``, 52 params): 6-flag YES & 6-button ``[UP, DOWN, LEFT, RIGHT, A, B]`` arbiter
- Strictly reveals ONLY Red's current `9x10` visible viewport into persistent per-map
  PyTorch episodic map tensors and discovers warps, border connections, and NPCs live.
- Streams crisp 1080p Fog-of-War + Kanto Warp Graph + 6-button readout visuals via
  ``SplitScreenVisualizer`` and optional ``LiveStreamServer`` / ``--record`` MP4.
"""

from __future__ import annotations

import argparse
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any

import torch

from env import (
    AutoCheckpointer,
    BattleMode,
    GameState,
    PokemonRedEnv,
    is_battle_main_menu,
    read_event_flag,
)
from models import (
    ACTION_DELTAS,
    BUTTON_NAMES,
    BattleAction,
    BattleForwardOutput,
    BFSForwardOutput,
    GameButton,
    UnifiedZeroTrainPokemonNet,
)
from models.episodic_map import EpisodicMapExplorer, ExplorerPlan
from viz import LiveStreamServer, SplitScreenVisualizer, VizFrameData

_ACTION_TO_FACING_DIR: dict[int, int] = {
    0: 4,  # UP
    1: 0,  # DOWN
    2: 8,  # LEFT
    3: 12,  # RIGHT
}


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip:
                return str(ip)
    except OSError:
        pass
    return "127.0.0.1"


def _build_overworld_activations(output: BFSForwardOutput | None) -> dict[str, Any] | None:
    if (
        output is None
        or output.player_residual is None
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
    output: BattleForwardOutput | None,
    heal_threshold: float,
) -> dict[str, Any] | None:
    if (
        output is None
        or output.type_chart_weights is None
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


def _install_sigterm_handler() -> Any | None:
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


def run_explorer(
    *,
    rom_path: str | Path = "roms/pokemon_red.gb",
    state_path: str | Path | None = "states/reds_house_2f.state",
    start_delay: int = 0,
    max_steps: int = 14000,
    stop_on_badge: bool = True,
    fps: int = 30,
    record_path: str | Path | None = None,
    screenshot_path: str | Path | None = None,
    auto_checkpoint: bool = False,
    auto_checkpoint_dir: str | Path = "states/auto_episodic",
    manual_checkpoint_dir: str | Path = "states/manual",
    serve: bool = False,
    host: str = "0.0.0.0",
    port: int = 8080,
    window: str = "null",
    headless: bool = False,
    show_window: bool = False,
    device: str = "auto",
    overworld_arch: str = "conv",
    use_fp16: bool = False,
    quiet: bool = False,
    render_frames: bool = True,
    env_override: Any | None = None,
    visualizer_override: Any | None = None,
    net_override: UnifiedZeroTrainPokemonNet | None = None,
) -> dict[str, Any]:
    """Run the Zero-Coordinate Fog-of-War Episodic Map explorer with 1080p visualization."""
    effective_window = "null" if headless else window
    effective_show_window = False if headless else show_window
    torch_device = _resolve_device(device)

    if net_override is not None:
        net = net_override.to(torch_device)
    else:
        net = UnifiedZeroTrainPokemonNet(overworld_arch=overworld_arch).to(torch_device)
        if use_fp16:
            net = net.half()
    explorer = EpisodicMapExplorer(net=net, device=torch_device)
    total_params = explorer.parameter_count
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
    if start_delay > 0 and hasattr(env, "tick"):
        with env_lock:
            env.tick(int(start_delay), render=False)

    can_checkpoint = hasattr(env, "save_checkpoint")
    can_manual_checkpoint = hasattr(env, "save_manual_checkpoint")
    auto_checkpointer = AutoCheckpointer(
        output_dir=auto_checkpoint_dir,
        stuck_threshold=25,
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
            lan_ip = _detect_lan_ip()
            print(
                f"[web] Live 1080p Fog-of-War Episodic Map stream ready ({total_params:,} params, 0 gradient steps):\n"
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
    consecutive_dlg_taps = 0
    interrupted = False
    screenshot_saved = False
    maps_visited_order: list[int] = []
    last_logged_map: int | None = None
    milestones: list[str] = []
    seen_milestones: set[str] = set()

    # Track scripted pushback tiles (e.g. Viridian Old Man / Pewter City guide) generically
    pending_pushback: tuple[int, tuple[int, int], tuple[int, int]] | None = None
    last_plan: ExplorerPlan | None = None
    tick_counter = 0

    def _emit_plan_frame(state: GameState, plan: ExplorerPlan, *, force: bool = False) -> None:
        nonlocal last_push_ts, frames_rendered, screenshot_saved
        if visualizer is None:
            return
        now = time.monotonic()
        if server is not None and not force and (now - last_push_ts) < frame_interval * 0.5:
            return

        u = plan.unified_output
        mem_map = plan.map_memory
        px = max(0, min(mem_map.width - 1, int(state.player_x)))
        py = max(0, min(mem_map.height - 1, int(state.player_y)))

        if u.mode == "BATTLE_MLP" and u.battle_output is not None:
            logits_np = u.battle_output.logits.detach().cpu().numpy()
            chosen_idx = int(u.battle_output.action)
            labels = u.battle_output.action_labels
            acts = _build_battle_activations(u.battle_output, net.battle_mlp.heal_threshold)
            mode_str = "BATTLE_MLP"
            iters = 0
        else:
            logits_np = u.button_logits.detach().cpu().numpy()
            chosen_idx = int(u.button)
            labels = BUTTON_NAMES
            acts = _build_overworld_activations(u.overworld_output)
            mode_str = "BATTLE_MLP" if state.battle_mode != BattleMode.OVERWORLD else u.mode
            iters = u.overworld_output.num_iterations if u.overworld_output is not None else 0

        with env_lock:
            screen = env.get_screen()

        data = VizFrameData(
            game_screen=screen,
            walkable=mem_map.walkable.cpu().numpy(),
            wave=plan.wave,
            player_xy=(px, py),
            goal_xy=plan.goal_xy,
            logits=logits_np,
            chosen_action=chosen_idx,
            action_labels=labels,
            optimal_path=plan.optimal_path,
            mode=mode_str,
            param_count=total_params,
            iteration=iters,
            total_iterations=iters,
            map_name=state.map_name,
            world_player_xy=(state.player_x, state.player_y),
            world_goal_xy=plan.goal_xy,
            badges=state.badge_count,
            step_index=steps_taken,
            quest_label=plan.quest_label,
            activations=acts,
            seen_mask=mem_map.seen.cpu().numpy(),
            visited_mask=mem_map.visited.cpu().numpy(),
            warp_positions=mem_map.warp_positions(),
            frontier_mask=plan.frontier_mask,
            world_graph=plan.world_graph_viz,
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
            telemetry = {
                "mode": mode_str,
                "quest": plan.quest_label,
                "map": state.map_name,
                "player": [state.player_x, state.player_y],
                "action": labels[chosen_idx] if 0 <= chosen_idx < len(labels) else "",
                "params": total_params,
                "gradient_steps": 0,
                "maps_discovered": len(explorer.visited_map_ids),
                "fog_revealed_pct": round(mem_map.fog_revealed_ratio * 100.0, 1),
                "badges": state.badge_count,
                "party_count": state.party_count,
                "step": steps_taken,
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
        if visualizer is None or last_plan is None:
            return
        stride = 4 if (server is not None or record_path is not None) else 16
        if tick_counter % stride == 0:
            with env_lock:
                cur_s = env.get_state()
            _emit_plan_frame(cur_s, last_plan, force=False)

    def _track_milestones(
        state: GameState, bag_items: list[tuple[int, int]], mem: Any | None
    ) -> None:
        got_dex = bool(mem is not None and read_event_flag(mem, 4 * 8 + 5))
        checks = [
            ("got_starter", state.party_count > 0),
            ("got_oaks_parcel", any(item_id == 0x46 and qty > 0 for item_id, qty in bag_items)),
            ("got_pokedex", got_dex),
            ("boulder_badge", bool(state.badges_mask & 0x01)),
        ]
        for key, achieved in checks:
            if achieved and key not in seen_milestones:
                seen_milestones.add(key)
                milestones.append(key)
                if not quiet:
                    print(
                        f"[milestone] {key} | step={steps_taken} map={state.map_name} "
                        f"maps_visited={len(explorer.visited_map_ids)} party={state.party_count} "
                        f"badges={state.badge_count}",
                        flush=True,
                    )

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
                warps = env.get_map_warps() if hasattr(env, "get_map_warps") else []
                conns = env.get_map_connections() if hasattr(env, "get_map_connections") else {}
                npcs = env.get_visible_npcs() if hasattr(env, "get_visible_npcs") else []
                dims = (
                    env.get_map_dims()
                    if hasattr(env, "get_map_dims")
                    else state.local_walkable.shape
                )
                bag = env.get_bag_items() if hasattr(env, "get_bag_items") else []
                auto_saved = auto_checkpointer.check_and_save(env, state, steps_taken)
            if auto_saved:
                auto_checkpoints.extend(auto_saved)

            mem_map = explorer.observe(
                state, warps, conns, npcs, dims, bag_items=bag, step=steps_taken
            )
            _track_milestones(state, bag, mem)

            if state.map_id != last_logged_map:
                last_logged_map = state.map_id
                maps_visited_order.append(state.map_id)
                if not quiet:
                    print(
                        f"[map] step={steps_taken:4d} entered 0x{state.map_id:02X} ({state.map_name}) "
                        f"pos=({state.player_x},{state.player_y}) seen={mem_map.fog_revealed_ratio * 100:.0f}% "
                        f"maps={len(explorer.visited_map_ids)}/{len(explorer.known_map_ids)} epoch={explorer.quest_epoch}",
                        flush=True,
                    )

            if stop_on_badge and (state.badges_mask & 0x01):
                break

            in_battle = state.battle_mode != BattleMode.OVERWORLD
            with env_lock:
                bs = (
                    env.get_battle_state()
                    if (in_battle and hasattr(env, "get_battle_state"))
                    else None
                )
                at_menu = bool(in_battle and mem is not None and is_battle_main_menu(mem))
                dlg = (
                    bool(env.is_dialogue_or_cutscene())
                    if hasattr(env, "is_dialogue_or_cutscene")
                    else False
                )

            # Resolve scripted pushback detection once dialogue finishes without entering battle or changing map
            if pending_pushback is not None:
                pb_map, pb_from, pb_target = pending_pushback
                if in_battle or state.map_id != pb_map:
                    pending_pushback = None
                elif not dlg:
                    if (state.player_x, state.player_y) != pb_target:
                        explorer.record_pushback(pb_map, pb_target)
                    pending_pushback = None

            hp_low = bool(
                state.party
                and sum(p.max_hp for p in state.party) > 0
                and sum(p.hp for p in state.party) < sum(p.max_hp for p in state.party)
            )
            if in_battle or not dlg:
                consecutive_dlg_taps = 0
            else:
                consecutive_dlg_taps += 1
            # Pass raw hp_low_and_fresh flag directly to ModeGateMLP (starter/Pokécenter YES runs in ReLU weights)
            hp_low_and_fresh = bool(hp_low and consecutive_dlg_taps <= 24)

            plan = explorer.plan_action(
                state,
                battle_state=bs,
                at_battle_menu=at_menu,
                dialogue_active=dlg,
                hp_low_and_fresh=hp_low_and_fresh,
            )
            last_plan = plan
            _emit_plan_frame(state, plan, force=True)

            u = plan.unified_output
            if in_battle:
                if u.battle_output is not None and at_menu and bs is not None and bs.enemy_hp > 0:
                    with env_lock:
                        env.execute_battle_action(
                            int(u.battle_output.action),
                            max_wait_taps=28,
                            on_tick=_on_emulator_tick,
                        )
                        executed = bool(getattr(env, "last_battle_action_executed", True))
                    if u.battle_output.action == BattleAction.HEAL_OR_SWITCH and not executed:
                        with env_lock:
                            bs2 = env.get_battle_state()
                        plan2 = explorer.plan_action(
                            state,
                            battle_state=bs2,
                            at_battle_menu=at_menu,
                            has_potion_override=False,
                        )
                        last_plan = plan2
                        _emit_plan_frame(state, plan2, force=True)
                        if plan2.unified_output.battle_output is not None:
                            bo2 = plan2.unified_output.battle_output
                            act2 = int(bo2.action)
                            if bo2.action == BattleAction.HEAL_OR_SWITCH:
                                act2 = int(torch.argmax(bo2.logits[:4]).item())
                            with env_lock:
                                env.execute_battle_action(
                                    act2,
                                    max_wait_taps=28,
                                    on_tick=_on_emulator_tick,
                                )
                    battle_turns += 1
                else:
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
                continue

            if u.button in (GameButton.A, GameButton.B):
                if plan.target_npc_slot is not None:
                    with env_lock:
                        if plan.target_face_action is not None:
                            desired = _ACTION_TO_FACING_DIR.get(plan.target_face_action)
                            cur_dir = int(mem[0xC109]) & 0xFF if mem is not None else None
                            if cur_dir is None or cur_dir != desired:
                                env.step_action(
                                    plan.target_face_action, hold_frames=4, settle_frames=8
                                )
                        env.interact(hold_frames=6, settle_frames=14)
                    explorer.mark_npc_interacted(state.map_id, plan.target_npc_slot)
                    overworld_steps += 1
                else:
                    btn_str = "a" if u.button == GameButton.A else "b"
                    with env_lock:
                        env.advance_dialogue(
                            taps=1,
                            button=btn_str,
                            hold_frames=4,
                            settle_frames=12,
                            on_tick=_on_emulator_tick,
                        )
                    dialogue_taps += 1
                steps_taken += 1
                continue

            # Overworld cardinal step strictly from UnifiedZeroTrainPokemonNet
            prev_xy = (state.player_x, state.player_y)
            prev_map = state.map_id
            dx, dy = ACTION_DELTAS[int(u.button)]
            target_xy = (prev_xy[0] + dx, prev_xy[1] + dy)
            with env_lock:
                env.step_action(int(u.button))
                after = env.get_state()
                after_dlg = (
                    bool(env.is_dialogue_or_cutscene())
                    if hasattr(env, "is_dialogue_or_cutscene")
                    else False
                )
            overworld_steps += 1
            steps_taken += 1

            if after.map_id == prev_map and after.battle_mode == BattleMode.OVERWORLD:
                if after_dlg:
                    pending_pushback = (prev_map, prev_xy, target_xy)
                elif (after.player_x, after.player_y) == prev_xy:
                    explorer.record_bump(prev_map, target_xy, from_xy=prev_xy)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        _restore_sigterm_handler(prev_sigterm)
        with env_lock:
            final_state = env.get_state()
        if visualizer is not None:
            visualizer.close()
        if server is not None:
            server.stop()
        if env_override is None:
            with env_lock:
                env.close()

    total_cells = sum(m.height * m.width for m in explorer.maps.values())
    total_seen = sum(m.seen_tiles_count for m in explorer.maps.values())
    overall_fog_pct = (100.0 * total_seen / total_cells) if total_cells > 0 else 0.0

    return {
        "steps": steps_taken,
        "overworld_steps": overworld_steps,
        "battle_turns": battle_turns,
        "dialogue_taps": dialogue_taps,
        "frames_rendered": frames_rendered,
        "param_count": total_params,
        "param_breakdown": net.parameter_breakdown(),
        "overworld_arch": overworld_arch,
        "dtype": "float16" if use_fp16 else "float32",
        "maps_visited": sorted(explorer.visited_map_ids),
        "maps_visited_order": maps_visited_order,
        "maps_discovered_count": len(explorer.visited_map_ids),
        "known_maps_count": len(explorer.known_map_ids),
        "overall_fog_revealed_pct": round(overall_fog_pct, 1),
        "per_map_fog_pct": {
            mid: round(m.fog_revealed_ratio * 100.0, 1) for mid, m in sorted(explorer.maps.items())
        },
        "final_map_id": final_state.map_id,
        "final_map_name": final_state.map_name,
        "final_pos": (final_state.player_x, final_state.player_y),
        "party_count": final_state.party_count,
        "party": final_state.party,
        "badges_mask": final_state.badges_mask,
        "badge_count": final_state.badge_count,
        "has_boulder_badge": bool(final_state.badges_mask & 0x01),
        "milestones": milestones,
        "quest_epoch": explorer.quest_epoch,
        "auto_checkpoints": [str(p) for p in auto_checkpoints],
        "manual_checkpoints": [str(p) for p in manual_checkpoints],
        "interrupted": interrupted,
        "stream_port": server.port if server is not None else None,
        "device": str(torch_device),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Zero-Coordinate Fog-of-War Explorer (422 params default, 0 gradient steps)."
    )
    parser.add_argument(
        "--rom", type=Path, default=Path("roms/pokemon_red.gb"), help="Path to Pokémon Red (US) ROM"
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("states/reds_house_2f.state"),
        help="Initial PyBoy .state snapshot (default: states/reds_house_2f.state)",
    )
    parser.add_argument(
        "--start-delay",
        type=int,
        default=0,
        help="Initial emulator ticks before starting (shifts RNG for multi-seed evaluation)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=14000,
        help="Maximum decision steps (0 = run until Boulder Badge; default: 14000)",
    )
    parser.add_argument("--fps", type=int, default=30, help="Target render/stream/video FPS")
    parser.add_argument("--serve", action="store_true", help="Start LAN 1080p MJPEG live viewer")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="HTTP stream bind host")
    parser.add_argument("--port", type=int, default=8080, help="HTTP stream bind port")
    parser.add_argument("--record", type=Path, default=None, help="Optional 1080p MP4 output path")
    parser.add_argument(
        "--screenshot", type=Path, default=None, help="Optional 1080p PNG screenshot path"
    )
    parser.add_argument("--auto-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--headless", action="store_true", help="Force PyBoy window='null' and disable GUI window"
    )
    parser.add_argument(
        "--headless-fast",
        action="store_true",
        help="Skip 1080p frame rendering when not serving/recording",
    )
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--overworld-arch",
        type=str,
        default="conv",
        choices=("conv", "convnext", "transformer"),
        help="Overworld BFS backbone: 'conv' / 'convnext' (422 total params, default) or 'transformer' (750 total params)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Cast the 422-param model weights to float16 (844 bytes)",
    )
    parser.add_argument("--window", type=str, default="null")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_explorer(
        rom_path=args.rom,
        state_path=args.state,
        start_delay=args.start_delay,
        max_steps=args.max_steps,
        fps=args.fps,
        record_path=args.record,
        screenshot_path=args.screenshot,
        auto_checkpoint=args.auto_checkpoint,
        serve=args.serve,
        host=args.host,
        port=args.port,
        window=args.window,
        headless=args.headless or args.headless_fast,
        device=args.device,
        overworld_arch=args.overworld_arch,
        use_fp16=args.fp16,
        quiet=args.quiet,
        render_frames=not args.headless_fast,
    )
    print(
        f"[done] maps={result['maps_discovered_count']}/{result['known_maps_count']} "
        f"fog_revealed={result['overall_fog_revealed_pct']}% steps={result['steps']} "
        f"(ow={result['overworld_steps']}, battle={result['battle_turns']}, dlg={result['dialogue_taps']}) "
        f"final={result['final_map_name']} {result['final_pos']} party={result['party_count']} "
        f"badges={result['badge_count']} milestones={result['milestones']} params={result['param_count']}"
    )


if __name__ == "__main__":
    main()
