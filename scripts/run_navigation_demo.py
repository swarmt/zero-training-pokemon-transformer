#!/usr/bin/env python3
"""Milestone 2 Navigation Demo: Zero-Training Looped BFS Transformer + Live 1080p Visualizer.

Drives movement strictly from forward passes of the hand-written PyTorch
``LoopedBFSTransformer`` (0 gradient steps, zero fallback pathfinding).

Supports:
- Real Pokémon Red (US) ROM via PyBoy v2.9+ (``--rom roms/pokemon_red.gb --state states/pallet_town.state``)
- Synthetic Game Boy overworld mode (``--synthetic``) for immediate ROM-less live viewing & MP4 capture
- Deterministic ``.state`` auto-checkpointing (``--auto-checkpoint``) and manual ``S`` hotkey
- Headless faster-than-real-time 1080p MP4 export (``--headless --record outputs/navigation_demo.mp4``)
- Headless LAN MJPEG web streaming (``--serve --host 0.0.0.0 --port 8080``) ideal over SSH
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

from env import AutoCheckpointer, BattleMode, GameState, PokemonRedEnv
from models import ACTION_DELTAS, ACTION_NAMES, BFSForwardOutput, LoopedBFSTransformer
from viz import LiveStreamServer, SplitScreenVisualizer, VizFrameData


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
    """Trace the greedy path implied by the transformer's own ``all_logits`` tensor.

    This performs no search or pathfinding—it purely follows ``argmax(all_logits[y, x])``
    produced by the single forward pass of ``LoopedBFSTransformer``.
    """
    if not output.is_reachable:
        return []

    h, w = walkable.shape
    policy_actions = output.all_logits.argmax(dim=-1).cpu().numpy()
    path: list[tuple[int, int]] = [start_xy]
    visited = {start_xy}
    cx, cy = start_xy
    max_len = h * w

    for _ in range(max_len):
        if (cx, cy) == goal_xy:
            break
        act = int(policy_actions[cy, cx])
        dx, dy = ACTION_DELTAS[act]
        nx, ny = cx + dx, cy + dy
        if not (0 <= nx < w and 0 <= ny < h):
            break
        if (nx, ny) in visited:
            break
        if not bool(walkable[ny, nx]) and (nx, ny) != goal_xy:
            break
        path.append((nx, ny))
        visited.add((nx, ny))
        cx, cy = nx, ny

    return path


def world_goal_to_local(
    world_player_xy: tuple[int, int],
    world_goal_xy: tuple[int, int],
    local_player_xy: tuple[int, int],
    grid_shape: tuple[int, int],
    walkable: np.ndarray | None = None,
) -> tuple[int, int]:
    """Project a world-map coordinate into the local PyBoy viewport grid.

    If the target lies off-screen and ``walkable`` is provided, snaps to the
    nearest walkable tile in the visible viewport toward the target so the
    projected local goal never lands inside an out-of-room black border wall.
    """
    h, w = grid_shape
    raw_x = local_player_xy[0] + (world_goal_xy[0] - world_player_xy[0])
    raw_y = local_player_xy[1] + (world_goal_xy[1] - world_player_xy[1])
    if 0 <= raw_x < w and 0 <= raw_y < h:
        return (raw_x, raw_y)

    if walkable is not None:
        ys, xs = np.nonzero(walkable)
        if len(xs) > 0:
            d2 = (xs - raw_x) ** 2 + (ys - raw_y) ** 2
            if len(xs) > 1:
                is_player = (xs == local_player_xy[0]) & (ys == local_player_xy[1])
                d2 = np.where(is_player, d2 + 1e9, d2)
            best = int(np.argmin(d2))
            return (int(xs[best]), int(ys[best]))

    lx = max(0, min(w - 1, raw_x))
    ly = max(0, min(h - 1, raw_y))
    return (lx, ly)


class SyntheticOverworldEnv:
    """Self-contained Game Boy pixel-art overworld maze for ROM-less demo & streaming tests."""

    def __init__(self, width: int = 16, height: int = 16, seed: int = 7) -> None:
        self.width = width
        self.height = height
        self.seed = seed
        self.walkable, self.player_xy, self.goal_xy = self._build_maze(width, height, seed)
        self.map_name = "VIRIDIAN FOREST (SYNTHETIC)"
        self.badges = 0

    @staticmethod
    def _build_maze(
        width: int, height: int, seed: int
    ) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
        rng = np.random.default_rng(seed)
        grid = np.ones((height, width), dtype=bool)
        # Perimeter forest trees
        grid[0, :] = False
        grid[-1, :] = False
        grid[:, 0] = False
        grid[:, -1] = False

        # Structured Viridian-style tree columns with clear winding corridors
        for x in range(3, width - 2, 3):
            gap_y = int(rng.integers(2, height - 2))
            for y in range(1, height - 1):
                if abs(y - gap_y) > 1:
                    grid[y, x] = False

        # Add a few extra scenic tree clusters without sealing corridors
        for _ in range(width):
            rx = int(rng.integers(2, width - 2))
            ry = int(rng.integers(2, height - 2))
            if rx % 3 != 0 and (rx, ry) not in {(1, height - 2), (width - 2, 1)}:
                if rng.random() < 0.35:
                    grid[ry, rx] = False

        start_xy = (1, height - 2)
        goal_xy = (width - 2, 1)
        grid[start_xy[1], start_xy[0]] = True
        grid[goal_xy[1], goal_xy[0]] = True
        return grid, start_xy, goal_xy

    def get_state(self) -> GameState:
        return GameState(
            map_id=0x33,
            map_name=self.map_name,
            player_x=self.player_xy[0],
            player_y=self.player_xy[1],
            battle_mode=BattleMode.OVERWORLD,
            badges_mask=self.badges,
            badge_count=bin(self.badges).count("1"),
            party_count=1,
            party=[],
            local_walkable=self.walkable.copy(),
            local_player_xy=self.player_xy,
        )

    def step_action(self, action: int) -> GameState:
        dx, dy = ACTION_DELTAS[int(action)]
        nx, ny = self.player_xy[0] + dx, self.player_xy[1] + dy
        if 0 <= nx < self.width and 0 <= ny < self.height and bool(self.walkable[ny, nx]):
            self.player_xy = (nx, ny)
        return self.get_state()

    def get_screen(self) -> np.ndarray:
        """Render a crisp 144x160 classic Game Boy green-palette viewport centered on the player."""
        gb_lightest = np.array([224, 248, 208], dtype=np.uint8)
        gb_light = np.array([136, 192, 112], dtype=np.uint8)
        gb_dark = np.array([52, 104, 86], dtype=np.uint8)
        gb_darkest = np.array([8, 24, 32], dtype=np.uint8)

        screen = np.empty((144, 160, 3), dtype=np.uint8)
        screen[:, :] = gb_lightest

        view_rows, view_cols = 9, 10
        origin_x = self.player_xy[0] - 4
        origin_y = self.player_xy[1] - 4

        for vr in range(view_rows):
            for vc in range(view_cols):
                wx = origin_x + vc
                wy = origin_y + vr
                y0, x0 = vr * 16, vc * 16
                in_bounds = 0 <= wx < self.width and 0 <= wy < self.height
                is_wall = (not in_bounds) or (not bool(self.walkable[wy, wx]))

                if is_wall:
                    # Tree tile
                    screen[y0 : y0 + 16, x0 : x0 + 16] = gb_light
                    screen[y0 + 1 : y0 + 14, x0 + 2 : x0 + 14] = gb_darkest
                    screen[y0 + 2 : y0 + 12, x0 + 3 : x0 + 13] = gb_dark
                    screen[y0 + 4 : y0 + 10, x0 + 5 : x0 + 11] = gb_light
                    screen[y0 + 12 : y0 + 15, x0 + 6 : x0 + 10] = gb_darkest
                else:
                    # Path + subtle grass speck
                    screen[y0 : y0 + 16, x0 : x0 + 16] = gb_lightest
                    if (wx + wy) % 2 == 0:
                        screen[y0 + 7 : y0 + 9, x0 + 7 : x0 + 9] = gb_light

                if in_bounds and (wx, wy) == self.goal_xy:
                    # Goal flag / Pokéball pedestal
                    screen[y0 + 3 : y0 + 13, x0 + 3 : x0 + 13] = gb_darkest
                    screen[y0 + 4 : y0 + 8, x0 + 4 : x0 + 12] = gb_dark
                    screen[y0 + 9 : y0 + 12, x0 + 4 : x0 + 12] = gb_lightest
                    screen[y0 + 7 : y0 + 10, x0 + 6 : x0 + 10] = gb_darkest
                    screen[y0 + 8 : y0 + 9, x0 + 7 : x0 + 9] = gb_lightest

        # Draw trainer sprite at center tile (4, 4)
        py0, px0 = 4 * 16, 4 * 16
        screen[py0 + 2 : py0 + 6, px0 + 4 : px0 + 12] = gb_darkest  # Cap
        screen[py0 + 3 : py0 + 5, px0 + 5 : px0 + 11] = gb_dark
        screen[py0 + 6 : py0 + 10, px0 + 4 : px0 + 12] = gb_lightest  # Face
        screen[py0 + 6 : py0 + 10, px0 + 3 : px0 + 4] = gb_darkest
        screen[py0 + 6 : py0 + 10, px0 + 12 : px0 + 13] = gb_darkest
        screen[py0 + 7 : py0 + 9, px0 + 5 : px0 + 7] = gb_darkest  # Eyes
        screen[py0 + 7 : py0 + 9, px0 + 9 : px0 + 11] = gb_darkest
        screen[py0 + 10 : py0 + 14, px0 + 4 : px0 + 12] = gb_dark  # Jacket
        screen[py0 + 14 : py0 + 16, px0 + 4 : px0 + 7] = gb_darkest  # Boots
        screen[py0 + 14 : py0 + 16, px0 + 9 : px0 + 12] = gb_darkest

        return screen

    def close(self) -> None:
        return None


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


def run_navigation_demo(
    *,
    rom_path: str | Path = "roms/pokemon_red.gb",
    state_path: str | Path | None = None,
    goal_xy: tuple[int, int] | None = None,
    synthetic: bool = False,
    synthetic_size: int = 16,
    synthetic_seed: int = 7,
    max_steps: int = 80,
    fps: int = 30,
    animate_wave: bool = True,
    wave_stride: int = 2,
    hold_final_frames: int = 4,
    record_path: str | Path | None = None,
    screenshot_path: str | Path | None = None,
    serve: bool = False,
    host: str = "0.0.0.0",
    port: int = 8080,
    window: str = "null",
    headless: bool = False,
    show_window: bool = False,
    auto_checkpoint: bool = True,
    auto_checkpoint_dir: str | Path = "states/auto",
    manual_checkpoint_dir: str | Path = "states/manual",
    stuck_threshold: int = 25,
    loop_forever: bool = False,
    env_override: Any | None = None,
    visualizer_override: Any | None = None,
) -> dict[str, Any]:
    """Run the Looped BFS Transformer navigation loop with live 1080p visualization.

    Returns a summary dictionary with ``steps``, ``reached_goal``, ``param_count``,
    ``final_pos``, ``frames_rendered``, ``auto_checkpoints``, ``manual_checkpoints``,
    and ``interrupted``.
    """
    effective_window = "null" if headless else window
    effective_show_window = False if headless else show_window

    model = LoopedBFSTransformer()
    param_count = model.parameter_count()
    env_lock = threading.RLock()

    if env_override is not None:
        env = env_override
        is_synthetic = isinstance(env, SyntheticOverworldEnv)
        if state_path is not None and hasattr(env, "load_checkpoint"):
            with env_lock:
                env.load_checkpoint(state_path)
    elif synthetic:
        env = SyntheticOverworldEnv(
            width=synthetic_size, height=synthetic_size, seed=synthetic_seed
        )
        is_synthetic = True
    else:
        env = PokemonRedEnv(rom_path=rom_path, window=effective_window)
        is_synthetic = False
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
        print(f"[checkpoint] Manual state saved: {saved}", flush=True)
        return saved

    server: LiveStreamServer | None = None
    if serve:
        server = LiveStreamServer(
            host=host,
            port=port,
            max_fps=float(fps),
            on_checkpoint=_trigger_manual_checkpoint if can_manual_checkpoint else None,
        )
        server.start()
        lan_ip = detect_lan_ip()
        print(
            f"[web] Live 1080p stream ready:\n"
            f"      LAN:   http://{lan_ip}:{server.port}/\n"
            f"      Local: http://127.0.0.1:{server.port}/",
            flush=True,
        )

    visualizer = (
        visualizer_override
        if visualizer_override is not None
        else SplitScreenVisualizer(
            width=1920,
            height=1080,
            fps=fps,
            output_video_path=record_path,
            show_window=effective_show_window,
        )
    )

    frames_rendered = 0
    steps_taken = 0
    reached_goal = False
    interrupted = False
    final_pos: tuple[int, int] = (0, 0)
    last_frame: np.ndarray | None = None
    frame_interval = 1.0 / max(1, fps)
    prev_sigterm = _install_sigterm_handler()

    try:
        while True:
            with env_lock:
                state = env.get_state()
            if goal_xy is not None:
                target_world = goal_xy
            elif is_synthetic:
                target_world = env.goal_xy
            else:
                target_world = (state.player_x + 3, state.player_y)

            quit_requested = False
            for step_idx in range(max_steps):
                with env_lock:
                    state = env.get_state()
                    saved = auto_checkpointer.check_and_save(env, state, steps_taken)
                if saved:
                    auto_checkpoints.extend(saved)

                world_pos = (state.player_x, state.player_y)
                if world_pos == target_world:
                    reached_goal = True
                    break

                walkable = np.asarray(state.local_walkable, dtype=bool)
                local_player = state.local_player_xy
                if is_synthetic:
                    local_goal = target_world
                else:
                    local_goal = world_goal_to_local(
                        world_pos, target_world, local_player, walkable.shape, walkable=walkable
                    )

                # Pure forward pass of our hand-written PyTorch Looped BFS Transformer
                walkable_t = torch.from_numpy(walkable.astype(np.float32))
                output = model(
                    walkable_t,
                    player_xy=local_player,
                    goal_xy=local_goal,
                    stop_when_reached=False,
                )

                wave_hist = output.wave_history.cpu().numpy()
                logits_np = output.logits.cpu().numpy()
                opt_path = trace_transformer_policy_path(output, walkable, local_player, local_goal)
                mode = (
                    "OVERWORLD_TRANSFORMER"
                    if state.battle_mode == BattleMode.OVERWORLD
                    else "BATTLE_MLP"
                )
                with env_lock:
                    game_screen = env.get_screen()

                ow_activations = _build_overworld_activations(output)
                base_data = VizFrameData(
                    game_screen=game_screen,
                    walkable=walkable,
                    wave=wave_hist[-1],
                    player_xy=local_player,
                    goal_xy=local_goal,
                    logits=logits_np,
                    chosen_action=output.action,
                    optimal_path=opt_path,
                    mode=mode,
                    param_count=param_count,
                    iteration=output.num_iterations,
                    total_iterations=output.num_iterations,
                    map_name=state.map_name,
                    world_player_xy=world_pos,
                    world_goal_xy=target_world,
                    badges=state.badge_count,
                    step_index=steps_taken,
                    activations=ow_activations,
                )

                telemetry = {
                    "mode": mode,
                    "map": state.map_name,
                    "player": list(world_pos),
                    "goal": list(target_world),
                    "action": ACTION_NAMES[output.action],
                    "wave_iterations": output.num_iterations,
                    "params": param_count,
                    "gradient_steps": 0,
                    "step": steps_taken,
                }

                if animate_wave and (step_idx == 0 or is_synthetic):
                    frames = visualizer.render_wave_animation(
                        base_data,
                        wave_hist,
                        stride=max(1, wave_stride),
                        hold_final_frames=hold_final_frames,
                        record=record_path is not None,
                    )
                    for fr in frames:
                        last_frame = fr
                        frames_rendered += 1
                        if server is not None:
                            server.push_frame(fr, telemetry=telemetry)
                            if not headless:
                                time.sleep(frame_interval)
                else:
                    fr = (
                        visualizer.render_and_record(base_data)
                        if record_path is not None
                        else visualizer.render_frame(base_data)
                    )
                    last_frame = fr
                    frames_rendered += 1
                    if server is not None:
                        server.push_frame(fr, telemetry=telemetry)
                        if not headless:
                            time.sleep(frame_interval)

                if screenshot_path is not None and step_idx == 0 and last_frame is not None:
                    visualizer.save_screenshot(last_frame, screenshot_path)

                key = visualizer.poll_key()
                if key == "s":
                    _trigger_manual_checkpoint()
                elif key == "q":
                    quit_requested = True
                    break

                if not output.is_reachable:
                    break

                # Step emulator strictly using the transformer's output action
                with env_lock:
                    env.step_action(output.action)
                steps_taken += 1

                with env_lock:
                    after_state = env.get_state()
                if (after_state.player_x, after_state.player_y) == target_world:
                    reached_goal = True
                    with env_lock:
                        after_screen = env.get_screen()
                    final_data = VizFrameData(
                        game_screen=after_screen,
                        walkable=np.asarray(after_state.local_walkable, dtype=bool),
                        wave=wave_hist[-1],
                        player_xy=after_state.local_player_xy,
                        goal_xy=local_goal,
                        logits=logits_np,
                        chosen_action=output.action,
                        optimal_path=[local_goal],
                        mode=mode,
                        param_count=param_count,
                        iteration=output.num_iterations,
                        total_iterations=output.num_iterations,
                        map_name=after_state.map_name,
                        world_player_xy=(after_state.player_x, after_state.player_y),
                        world_goal_xy=target_world,
                        badges=after_state.badge_count,
                        step_index=steps_taken,
                        activations=ow_activations,
                    )
                    fr = (
                        visualizer.render_and_record(final_data)
                        if record_path is not None
                        else visualizer.render_frame(final_data)
                    )
                    last_frame = fr
                    frames_rendered += 1
                    if server is not None:
                        server.push_frame(
                            fr, telemetry={**telemetry, "step": steps_taken, "reached_goal": True}
                        )
                    break

            if quit_requested or not loop_forever or not is_synthetic:
                break
            # Reset synthetic maze with next seed for continuous live stream showcase
            synthetic_seed += 1
            env = SyntheticOverworldEnv(
                width=synthetic_size, height=synthetic_size, seed=synthetic_seed
            )
            reached_goal = False
    except KeyboardInterrupt:
        interrupted = True
    finally:
        _restore_sigterm_handler(prev_sigterm)
        with env_lock:
            final_state = env.get_state()
            final_pos = (final_state.player_x, final_state.player_y)
        visualizer.close()
        if server is not None:
            server.stop()
        if env_override is None:
            with env_lock:
                env.close()

    return {
        "steps": steps_taken,
        "reached_goal": reached_goal,
        "param_count": param_count,
        "final_pos": final_pos,
        "frames_rendered": frames_rendered,
        "auto_checkpoints": [str(p) for p in auto_checkpoints],
        "manual_checkpoints": [str(p) for p in manual_checkpoints],
        "interrupted": interrupted,
        "stream_port": server.port if server is not None else None,
        "video_backend": getattr(visualizer, "video_backend", None),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Zero-Training Looped BFS Transformer navigation demo."
    )
    parser.add_argument(
        "--rom", type=Path, default=Path("roms/pokemon_red.gb"), help="Path to Pokémon Red (US) ROM"
    )
    parser.add_argument(
        "--state", type=Path, default=None, help="Optional PyBoy .state checkpoint to load"
    )
    parser.add_argument("--goal-x", type=int, default=None, help="Target world X coordinate")
    parser.add_argument("--goal-y", type=int, default=None, help="Target world Y coordinate")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run ROM-less synthetic Game Boy overworld showcase",
    )
    parser.add_argument(
        "--synthetic-size", type=int, default=16, help="Grid size for --synthetic mode"
    )
    parser.add_argument("--seed", type=int, default=7, help="Maze seed for --synthetic mode")
    parser.add_argument("--max-steps", type=int, default=80, help="Maximum navigation steps")
    parser.add_argument("--fps", type=int, default=30, help="Target render/stream/video FPS")
    parser.add_argument(
        "--no-animate-wave",
        action="store_true",
        help="Skip per-iteration BFS wave animation frames",
    )
    parser.add_argument(
        "--wave-stride", type=int, default=2, help="Iteration stride when animating BFS waves"
    )
    parser.add_argument(
        "--record", type=Path, default=None, help="Output MP4 path (e.g. outputs/demo.mp4)"
    )
    parser.add_argument(
        "--screenshot", type=Path, default=None, help="Save initial 1080p showcase PNG"
    )
    parser.add_argument("--serve", action="store_true", help="Start LAN MJPEG HTTP live viewer")
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Web server bind host (default: 0.0.0.0 for LAN)",
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="Web server bind port (default: 8080)"
    )
    parser.add_argument(
        "--window", type=str, default="null", help="PyBoy window backend (null or SDL2)"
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
        help="Output directory for automatic .state checkpoints",
    )
    parser.add_argument(
        "--manual-checkpoint-dir",
        type=Path,
        default=Path("states/manual"),
        help="Output directory for manual S-hotkey .state checkpoints",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Continuously generate new mazes in --synthetic --serve mode",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    goal_xy = (
        (args.goal_x, args.goal_y)
        if (args.goal_x is not None and args.goal_y is not None)
        else None
    )
    result = run_navigation_demo(
        rom_path=args.rom,
        state_path=args.state,
        goal_xy=goal_xy,
        synthetic=args.synthetic,
        synthetic_size=args.synthetic_size,
        synthetic_seed=args.seed,
        max_steps=args.max_steps,
        fps=args.fps,
        animate_wave=not args.no_animate_wave,
        wave_stride=args.wave_stride,
        record_path=args.record,
        screenshot_path=args.screenshot,
        serve=args.serve,
        host=args.host,
        port=args.port,
        window=args.window,
        headless=args.headless,
        show_window=args.show_window,
        auto_checkpoint=args.auto_checkpoint,
        auto_checkpoint_dir=args.auto_checkpoint_dir,
        manual_checkpoint_dir=args.manual_checkpoint_dir,
        loop_forever=args.loop,
    )
    print(
        f"[done] reached_goal={result['reached_goal']} steps={result['steps']} "
        f"final_pos={result['final_pos']} params={result['param_count']} "
        f"frames={result['frames_rendered']} auto_ckpts={len(result['auto_checkpoints'])} "
        f"interrupted={result['interrupted']}"
    )


if __name__ == "__main__":
    main()
