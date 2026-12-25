#!/usr/bin/env python3
"""Shoot 1080p 30fps obsidian-black B-roll clips for WaveBrain (17 params / 34 B fp16).

Replaces all legacy v1/422-param capture code with pure raw-button ``WaveBrain`` execution
(``obs = env.read_observation(); out, mem = brain(obs, mem); env.press_raw_button(int(out.button))``):
  - Single-pass ``WaveDashboardRenderer`` episode highlights (Red & Blind Blue)
  - 16-screen ``4x4`` native-aspect nearest-neighbor parallel multi-GameBoy race mosaic
    (8 Pokémon Red + 8 Blind Pokémon Blue shifted-RNG seeds racing simultaneously, with live
    milestone leaderboard and zero squashed split-screen!).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from env import PokemonRedEnv, read_event_flag
from models import WaveBrain
from viz.visualizer import (
    _MONO_BOLD_CANDIDATES,
    _MONO_REG_CANDIDATES,
    _SANS_BOLD_CANDIDATES,
    _SANS_REG_CANDIDATES,
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    BG_DARK,
    BORDER_DIM,
    BORDER_SUBTLE,
    CARD_BG,
    CARD_INNER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WaveDashboardRenderer,
    _find_font_path,
    _load_font,
)

WIDTH, HEIGHT = 1920, 1080
FPS = 30

_MILESTONE_LABELS: tuple[str, ...] = ("START", "PARCEL", "DEX", "FOREST", "PEWTER", "GYM", "BADGE")

_FONTS: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_FONT_PATHS = {
    "sb": _find_font_path(_SANS_BOLD_CANDIDATES),
    "sr": _find_font_path(_SANS_REG_CANDIDATES),
    "mb": _find_font_path(_MONO_BOLD_CANDIDATES),
    "mr": _find_font_path(_MONO_REG_CANDIDATES),
}


def _font(style: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (style, size)
    if key not in _FONTS:
        _FONTS[key] = _load_font(_FONT_PATHS[style], size)
    return _FONTS[key]


@dataclass(frozen=True)
class RaceTileState:
    """Single tile snapshot inside the 16-screen 4x4 parallel Game Boy race mosaic."""

    label: str  # e.g. "RED d=11" or "BLUE d=35"
    is_blue: bool
    gb_screen: np.ndarray  # (144, 160, 3) uint8
    step: int
    map_name: str
    milestone_stage: int  # 0..6 index into _MILESTONE_LABELS
    won: bool = False


def compose_16screen_race_mosaic(
    tiles: list[RaceTileState],
    *,
    title: str = "16-SEED PARALLEL RACE  //  17 HAND-SET WEIGHTS (34 B FP16)",
    subtitle: str = "8 POKÉMON RED + 8 UNMODIFIED POKÉMON BLUE  •  4.58 KB PERSISTENT STATE  •  0 TRAINING",
) -> np.ndarray:
    """Compose a 1080p 4x4 native-aspect (10:9) nearest-neighbor multi-GameBoy race mosaic.

    Left side (x=24..1084): 16 crisp 240x216 (exact 10:9 Game Boy aspect) screens in a 4x4 grid.
    Right side (x=1104..1896): live 16-seed milestone leaderboard and win counter.
    """
    assert len(tiles) == 16, f"Expected 16 race tiles, got {len(tiles)}"

    canvas = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    canvas[:, :] = BG_DARK

    # Blit 16 native-aspect 240x216 nearest-neighbor Game Boy tiles cleanly into 4x4 grid
    tile_w, tile_h = 240, 216
    gap_x, gap_y = 20, 20
    grid_x0, grid_y0 = 32, 108

    tile_rects: list[tuple[int, int, int, int]] = []
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, 4)
        x0 = grid_x0 + c * (tile_w + gap_x)
        y0 = grid_y0 + r * (tile_h + gap_y)
        gb = np.asarray(tile.gb_screen, dtype=np.uint8)
        if gb.ndim == 3 and gb.shape[2] == 4:
            gb = gb[:, :, :3]
        up = cv2.resize(gb, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = up
        tile_rects.append((x0, y0, x0 + tile_w, y0 + tile_h))

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)

    # Top Header Bar (y=16..88)
    draw.rounded_rectangle(
        (24, 16, WIDTH - 24, 88), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )
    draw.line((36, 16, 300, 16), fill=ACCENT_CYAN, width=3)
    parts = title.split("//", 1)
    draw.text((46, 44), parts[0].strip(), font=_font("sb", 22), fill=TEXT_PRIMARY, anchor="lm")
    if len(parts) == 2:
        w0 = draw.textlength(parts[0].strip(), font=_font("sb", 22))
        draw.text((46 + w0 + 12, 44), "//", font=_font("sb", 22), fill=ACCENT_CYAN, anchor="lm")
        w1 = draw.textlength("//", font=_font("sb", 22))
        draw.text(
            (46 + w0 + 24 + w1, 44),
            parts[1].strip(),
            font=_font("sb", 22),
            fill=TEXT_PRIMARY,
            anchor="lm",
        )
    draw.text((46, 70), subtitle, font=_font("mr", 12), fill=TEXT_SECONDARY, anchor="lm")

    wins = sum(1 for t in tiles if t.won)
    win_col = ACCENT_EMERALD if wins > 0 else ACCENT_CYAN
    pill = f"BOULDER BADGES: {wins:2d} / 16"
    pw = int(draw.textlength(pill, font=_font("mb", 15))) + 32
    draw.rounded_rectangle(
        (WIDTH - 40 - pw, 34, WIDTH - 40, 70),
        radius=8,
        fill=CARD_INNER,
        outline=win_col,
        width=2,
    )
    draw.text((WIDTH - 40 - pw // 2, 52), pill, font=_font("mb", 15), fill=win_col, anchor="mm")

    # Crisp borders & corner labels on each of the 16 Game Boy tiles
    for tile, (x0, y0, x1, y1) in zip(tiles, tile_rects, strict=True):
        accent = ACCENT_EMERALD if tile.won else (ACCENT_CYAN if tile.is_blue else ACCENT_AMBER)
        draw.rectangle((x0 - 2, y0 - 2, x1 + 1, y1 + 1), outline=accent, width=2)
        tag = f"{tile.label} • {'WIN' if tile.won else f'{tile.step:,}'}"
        tw = int(draw.textlength(tag, font=_font("mb", 11))) + 12
        draw.rectangle((x0, y0, min(x1, x0 + tw), y0 + 18), fill=(10, 10, 14))
        draw.text((x0 + 6, y0 + 9), tag, font=_font("mb", 11), fill=accent, anchor="lm")

    # Right Sidebar: Live 16-Seed Parallel Race Leaderboard (x=1092..1896, y=104..1056)
    sx0, sy0, sx1, sy1 = 1092, 104, WIDTH - 24, HEIGHT - 24
    draw.rounded_rectangle(
        (sx0, sy0, sx1, sy1), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )
    draw.ellipse((sx0 + 18, sy0 + 20, sx0 + 26, sy0 + 28), fill=ACCENT_GOLD)
    draw.text(
        (sx0 + 34, sy0 + 24),
        "LIVE MILESTONE RACE  (8 RED + 8 UNMODIFIED BLUE)",
        font=_font("mb", 13),
        fill=TEXT_PRIMARY,
        anchor="lm",
    )
    draw.text(
        (sx1 - 18, sy0 + 24),
        "RAW BUTTONS • 0 MACROS",
        font=_font("mr", 12),
        fill=TEXT_MUTED,
        anchor="rm",
    )

    row_y0 = sy0 + 50
    row_h = 54
    bar_x0, bar_x1 = sx0 + 240, sx1 - 142
    bar_w = bar_x1 - bar_x0

    for idx, tile in enumerate(tiles):
        ry = row_y0 + idx * row_h
        accent = ACCENT_EMERALD if tile.won else (ACCENT_CYAN if tile.is_blue else ACCENT_AMBER)
        draw.rounded_rectangle(
            (sx0 + 14, ry, sx1 - 14, ry + row_h - 6),
            radius=8,
            fill=CARD_INNER,
            outline=ACCENT_EMERALD if tile.won else BORDER_DIM,
            width=1,
        )
        draw.ellipse((sx0 + 24, ry + 19, sx0 + 32, ry + 27), fill=accent)
        draw.text(
            (sx0 + 40, ry + 16), tile.label, font=_font("mb", 13), fill=TEXT_PRIMARY, anchor="lm"
        )
        draw.text(
            (sx0 + 40, ry + 34),
            tile.map_name.upper()[:18],
            font=_font("mr", 11),
            fill=TEXT_MUTED,
            anchor="lm",
        )

        # 7-stage milestone progress bar
        stage = max(0, min(len(_MILESTONE_LABELS) - 1, int(tile.milestone_stage)))
        frac = 1.0 if tile.won else (stage + 1) / float(len(_MILESTONE_LABELS))
        draw.rounded_rectangle((bar_x0, ry + 16, bar_x1, ry + 30), radius=4, fill=(22, 22, 28))
        fw = max(12, int(round(bar_w * frac)))
        draw.rounded_rectangle((bar_x0, ry + 16, bar_x0 + fw, ry + 30), radius=4, fill=accent)

        st_lbl = "BADGE!" if tile.won else _MILESTONE_LABELS[stage]
        draw.text((sx1 - 24, ry + 16), st_lbl, font=_font("mb", 12), fill=accent, anchor="rm")
        draw.text(
            (sx1 - 24, ry + 34),
            f"{tile.step:,} st",
            font=_font("mr", 11),
            fill=TEXT_SECONDARY,
            anchor="rm",
        )

    return np.asarray(img, dtype=np.uint8)


def shoot_single_episode_broll(
    rom_path: Path,
    state_path: Path,
    output_path: Path,
    *,
    title: str = "TROPICAL VALUE ITERATION  //  POKÉMON RED",
    delay: int = 0,
    max_steps: int = 20000,
    stride: int = 8,
    fps: int = FPS,
    fp16: bool = True,
) -> dict[str, Any]:
    """Record a single unbroken raw-button WaveBrain episode via WaveDashboardRenderer."""
    torch.set_num_threads(1)
    brain = WaveBrain().half() if fp16 else WaveBrain()
    mem = brain.init_memory()
    won = False
    steps = 0
    frames_written = 0

    with (
        PokemonRedEnv(rom_path, window="null", hide_warp_dest=True) as env,
        WaveDashboardRenderer(fps=fps, output_video_path=output_path, title=title) as renderer,
    ):
        env.load_checkpoint(state_path)
        for _ in range(max(0, delay)):
            env.pyboy.tick(1, False)

        for step in range(max_steps):
            obs = env.read_observation()
            if obs.badges_mask & 1:
                won = True
                steps = step
                gb = env.get_screen()
                out, mem = brain(obs, mem)
                for _ in range(fps):
                    renderer.render_frame(gb, obs, out, mem, step=step, brain=brain)
                    frames_written += 1
                break

            out, mem = brain(obs, mem)
            if step % max(1, stride) == 0 or obs.in_battle:
                renderer.render_frame(env.get_screen(), obs, out, mem, step=step, brain=brain)
                frames_written += 1
            env.press_raw_button(int(out.button))
            steps = step + 1

    return {"won": won, "steps": steps, "frames": frames_written, "output": str(output_path)}


def shoot_16screen_race_video(
    output_path: Path,
    *,
    red_delays: tuple[int, ...] = (11, 35, 172, 193, 195, 356, 359, 387),
    blue_delays: tuple[int, ...] = (11, 35, 172, 193, 195, 356, 359, 387),
    max_steps: int = 20000,
    steps_per_frame: int = 35,
    fps: int = FPS,
) -> Path:
    """Run 16 real fp16 WaveBrain seeds (8 Red + 8 Blue) in lockstep and render the 4x4 race MP4."""
    assert len(red_delays) == 8 and len(blue_delays) == 8
    torch.set_num_threads(1)

    configs = [
        (f"RED d={d}", False, Path("roms/pokemon_red.gb"), Path("states/reds_house_2f.state"), d)
        for d in red_delays
    ] + [
        (
            f"BLUE d={d}",
            True,
            Path("roms/pokemon_blue.gb"),
            Path("states/blue_reds_house_2f.state"),
            d,
        )
        for d in blue_delays
    ]

    envs: list[PokemonRedEnv] = []
    brains: list[WaveBrain] = []
    mems: list[Any] = []
    stages: list[int] = [0] * 16
    wons: list[bool] = [False] * 16
    steps_arr: list[int] = [0] * 16
    last_screens: list[np.ndarray] = []
    last_maps: list[str] = ["Red's House 2F"] * 16

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"],
    )

    try:
        for _lbl, _is_b, rom_p, st_p, delay in configs:
            env = PokemonRedEnv(rom_p, window="null", hide_warp_dest=True)
            env.load_checkpoint(st_p)
            for _ in range(delay):
                env.pyboy.tick(1, False)
            b = WaveBrain().half()
            envs.append(env)
            brains.append(b)
            mems.append(b.init_memory())
            last_screens.append(env.get_screen())

        for frame_tick in range(0, max_steps, steps_per_frame):
            if all(wons):
                break
            tile_states: list[RaceTileState] = []
            for i, (lbl, is_b, _rp, _sp, _d) in enumerate(configs):
                if not wons[i]:
                    for _ in range(steps_per_frame):
                        obs = envs[i].read_observation()
                        last_maps[i] = obs.map_name
                        if obs.party_count > 0:
                            stages[i] = max(stages[i], 0)
                        if any(it == 0x46 and q > 0 for it, q in obs.bag_items):
                            stages[i] = max(stages[i], 1)
                        if read_event_flag(envs[i].pyboy.memory, 37):
                            stages[i] = max(stages[i], 2)
                        if obs.map_id == 0x33:
                            stages[i] = max(stages[i], 3)
                        if obs.map_id == 0x02:
                            stages[i] = max(stages[i], 4)
                        if obs.map_id == 0x36:
                            stages[i] = max(stages[i], 5)
                        if obs.badges_mask & 1:
                            stages[i] = 6
                            wons[i] = True
                            break
                        out, mems[i] = brains[i](obs, mems[i])
                        envs[i].press_raw_button(int(out.button))
                        steps_arr[i] += 1
                    last_screens[i] = envs[i].get_screen()

                tile_states.append(
                    RaceTileState(
                        label=lbl,
                        is_blue=is_b,
                        gb_screen=last_screens[i],
                        step=steps_arr[i],
                        map_name=last_maps[i],
                        milestone_stage=stages[i],
                        won=wons[i],
                    )
                )
            mosaic = compose_16screen_race_mosaic(tile_states)
            writer.append_data(mosaic)
            if frame_tick == 0 or all(wons):
                if all(wons):
                    for _ in range(fps * 2):
                        writer.append_data(mosaic)
    finally:
        writer.close()
        for env in envs:
            env.close()

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Shoot 1080p WaveBrain B-roll clips.")
    parser.add_argument(
        "--mode",
        choices=("red", "blue", "race16"),
        default="red",
        help="Clip mode to shoot (default: red)",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/broll_v2/wave_broll.mp4"))
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()

    if args.mode == "race16":
        out_p = shoot_16screen_race_video(args.output, max_steps=args.max_steps)
        print(f"Saved 16-screen parallel race mosaic -> {out_p}")
    elif args.mode == "blue":
        res = shoot_single_episode_broll(
            Path("roms/pokemon_blue.gb"),
            Path("states/blue_reds_house_2f.state"),
            args.output,
            title="TROPICAL VALUE ITERATION  //  UNMODIFIED POKÉMON BLUE",
            delay=args.delay,
            max_steps=args.max_steps,
            stride=args.stride,
        )
        print(f"Shot Blue B-roll -> {res}")
    else:
        res = shoot_single_episode_broll(
            Path("roms/pokemon_red.gb"),
            Path("states/reds_house_2f.state"),
            args.output,
            title="TROPICAL VALUE ITERATION  //  POKÉMON RED",
            delay=args.delay,
            max_steps=args.max_steps,
            stride=args.stride,
        )
        print(f"Shot Red B-roll -> {res}")


if __name__ == "__main__":
    main()
