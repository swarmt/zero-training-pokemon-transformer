#!/usr/bin/env python3
"""Live raw-button runner for the 17-parameter Tropical Value Iteration Network (WaveBrain).

Executes the pure zero-training raw-button loop on Pokémon Red or Blue (US):
    obs = env.read_observation()
    out, mem = brain(obs, mem)
    env.press_raw_button(int(out.button))

with `hide_warp_dest=True` (100% destination-blind) and optional live MJPEG web streaming
(`--web`) or MP4 video recording (`--record`) via ``WaveDashboardRenderer``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from env import PokemonRedEnv
from models import WaveBrain


def _make_renderer(fps: int, record_path: str | Path | None) -> Any | None:
    """Instantiate ``WaveDashboardRenderer`` if available in ``viz.visualizer``."""
    try:
        from viz.visualizer import WaveDashboardRenderer
    except ImportError:
        return None
    return WaveDashboardRenderer(fps=fps, output_video_path=record_path)


def run_explorer(
    *,
    rom_path: str | Path = "roms/pokemon_red.gb",
    state_path: str | Path | None = "states/reds_house_2f.state",
    fp16: bool = False,
    hide_walkable: bool = False,
    max_steps: int = 25000,
    delay: int = 0,
    stop_on_badge: bool = True,
    web: bool = False,
    host: str = "127.0.0.1",
    port: int = 8080,
    record_path: str | Path | None = None,
    fps: int = 30,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run ``WaveBrain`` end-to-end with raw Game Boy buttons ``0..5``."""
    torch.set_num_threads(1)
    brain = WaveBrain().half() if fp16 else WaveBrain()
    mem = brain.init_memory()

    need_viz = web or (record_path is not None)
    renderer = _make_renderer(fps=fps, record_path=record_path) if need_viz else None
    fallback_writer: cv2.VideoWriter | None = None
    if record_path is not None and renderer is None:
        out_p = Path(record_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fallback_writer = cv2.VideoWriter(str(out_p), fourcc, float(fps), (640, 576))

    server: Any | None = None
    if web:
        from viz.web_stream import LiveStreamServer

        server = LiveStreamServer(host=host, port=port, max_fps=float(fps))
        server.start()
        if not quiet:
            print(f"[web] WaveBrain live stream: http://127.0.0.1:{server.port}/", flush=True)

    if not quiet:
        dtype_lbl = "fp16" if fp16 else "fp32"
        print(
            f"[wave] params={brain.parameter_count()} ({brain.weight_nbytes()} B {dtype_lbl}), "
            f"RAM={mem.nbytes()} B ({mem.nbytes() / 1024:.2f} KB), "
            f"rom={rom_path}, hide_warp_dest=True, hide_walkable={hide_walkable}",
            flush=True,
        )

    t0 = time.perf_counter()
    won = False
    steps_run = 0
    last_map = -1
    final_obs: Any = None

    try:
        with PokemonRedEnv(
            rom_path=rom_path,
            hide_warp_dest=True,
            hide_walkable=hide_walkable,
        ) as env:
            if state_path is not None:
                env.load_checkpoint(state_path)
            for _ in range(max(0, int(delay))):
                env.pyboy.tick(1, False)  # Single idle frames matching run_benchmark.py RNG delays

            for step in range(max_steps):
                obs = env.read_observation()
                final_obs = obs
                if stop_on_badge and (obs.badges_mask & 1):
                    won = True
                    steps_run = step
                    break

                out, mem = brain(obs, mem)
                env.press_raw_button(int(out.button))
                steps_run = step + 1

                if not obs.in_battle and obs.party:
                    hp_cur, hp_max = obs.party[0].hp, obs.party[0].max_hp
                else:
                    hp_cur, hp_max = obs.player_hp, obs.player_max_hp

                if not quiet and (obs.map_id != last_map or step % 1000 == 0):
                    print(
                        f"step={step:5d} t={time.perf_counter() - t0:6.1f}s "
                        f"map={obs.map_id:3d} ({obs.map_name}) "
                        f"xy=({obs.player_x:2d},{obs.player_y:2d}) "
                        f"hp={hp_cur}/{hp_max} "
                        f"btn={out.button_name:<5s} badges={obs.badges_mask}",
                        flush=True,
                    )
                    last_map = obs.map_id

                if need_viz:
                    gb_frame = env.get_screen()
                    if renderer is not None:
                        frame_rgb = renderer.render_frame(
                            gb_frame, obs, out, mem, step=step, brain=brain
                        )
                    else:
                        frame_rgb = cv2.resize(
                            np.asarray(gb_frame, dtype=np.uint8),
                            (640, 576),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    if fallback_writer is not None:
                        fallback_writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
                    if server is not None:
                        server.push_frame(
                            frame_rgb,
                            telemetry={
                                "step": step,
                                "map_id": obs.map_id,
                                "map_name": obs.map_name,
                                "button": out.button_name,
                                "badges": obs.badges_mask,
                                "hp": f"{hp_cur}/{hp_max}",
                                "params": brain.parameter_count(),
                                "weight_bytes": brain.weight_nbytes(),
                                "ram_bytes": mem.nbytes(),
                            },
                        )
    finally:
        if renderer is not None and hasattr(renderer, "close"):
            renderer.close()
        if fallback_writer is not None:
            fallback_writer.release()
        if server is not None:
            server.stop()

    elapsed = time.perf_counter() - t0
    summary = {
        "won": won,
        "steps": steps_run,
        "elapsed_s": round(elapsed, 2),
        "params": brain.parameter_count(),
        "weight_bytes": brain.weight_nbytes(),
        "ram_bytes": mem.nbytes(),
        "map_id": int(final_obs.map_id) if final_obs is not None else -1,
        "badges_mask": int(final_obs.badges_mask) if final_obs is not None else 0,
    }
    if not quiet:
        status = "WIN (Boulder Badge)" if won else "STOPPED"
        print(
            f"[wave] {status} steps={steps_run} time={elapsed:.2f}s "
            f"map={summary['map_id']} badges={summary['badges_mask']}",
            flush=True,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 17-parameter WaveBrain on Pokémon Red/Blue.")
    parser.add_argument("--rom", default="roms/pokemon_red.gb", help="Path to Game Boy ROM")
    parser.add_argument("--state", default="states/reds_house_2f.state", help="Initial savestate")
    parser.add_argument("--fp16", action="store_true", help="Run weights in fp16 (34 bytes)")
    parser.add_argument(
        "--hide-walkable", action="store_true", help="Ablation: hide collision map (bump-only)"
    )
    parser.add_argument("--max-steps", type=int, default=25000, help="Maximum raw button steps")
    parser.add_argument("--delay", type=int, default=0, help="Initial RNG delay ticks")
    parser.add_argument("--web", action="store_true", help="Serve live MJPEG dashboard via HTTP")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host for --web")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port for --web")
    parser.add_argument("--record", default=None, help="Output MP4 path for recording")
    parser.add_argument("--fps", type=int, default=30, help="Render/recording FPS")
    parser.add_argument("--no-stop-on-badge", action="store_true", help="Keep running after Brock")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs")
    args = parser.parse_args()

    run_explorer(
        rom_path=args.rom,
        state_path=args.state,
        fp16=args.fp16,
        hide_walkable=args.hide_walkable,
        max_steps=args.max_steps,
        delay=args.delay,
        stop_on_badge=not args.no_stop_on_badge,
        web=args.web,
        host=args.host,
        port=args.port,
        record_path=args.record,
        fps=args.fps,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
