"""Generate a crisp, zero-cringe YouTube thumbnail (1280x720 + 1920x1080) from real ROM frames.

Uses 100% authentic game frames from PyBoy + the real 394-parameter LoopedBFSTransformer
48x34 Viridian Forest BFS wavefront, styled in the exact #0D1117 / cyan / gold / emerald
visual language of the video.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from env import PokemonRedEnv, is_battle_main_menu
from models import ACTION_DELTAS, LoopedBFSTransformer
from viz.visualizer import (
    ACCENT_AMBER,
    ACCENT_AMBER_BG,
    ACCENT_BLUE,
    ACCENT_CYAN,
    ACCENT_CYAN_BG,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    BG_DARK,
    BORDER_SUBTLE,
    UNREACHED_COLOR,
    WALL_BORDER,
    WALL_COLOR,
    WALL_HATCH,
    WAVE_CMAP_LUT,
    _MONO_BOLD_CANDIDATES,
    _SANS_BOLD_CANDIDATES,
    _find_font_path,
    _load_font,
)


def _capture_viridian_forest_assets(
    rom_path: Path,
    forest_state: Path,
    walk_north_steps: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int], tuple[int, int], list[tuple[int, int]]]:
    """Load Viridian Forest from real ROM, walk slightly north for a full pixel-art frame, and solve BFS."""
    with PokemonRedEnv(rom_path, window="null") as env:
        state = env.load_checkpoint(forest_state)
        # Settle warp fade-in
        for _ in range(120):
            if state.full_map_walkable is not None and state.full_map_walkable.shape == (48, 34):
                env.tick(20, render=True)
                state = env.get_state()
                if env.get_screen().mean() > 60.0:
                    break
            env.tick(5, render=True)
            state = env.get_state()

        # Walk a few tiles north so the 160x144 Game Boy frame is 100% lush forest (no black southern void)
        for _ in range(walk_north_steps):
            env.step_action(0)
            state = env.get_state()
            if state.battle_mode != 0:
                break

        gb_screen = env.get_screen()
        walkable = state.full_map_walkable
        assert walkable is not None and walkable.shape == (48, 34)
        pxy = (int(state.player_x), int(state.player_y))
        gxy = (1, 0)

    model = LoopedBFSTransformer()
    out = model(torch.from_numpy(walkable), player_xy=pxy, goal_xy=gxy, stop_when_reached=True)
    wave = out.wave_history[-1].cpu().numpy()
    all_logits = out.all_logits.cpu().numpy()

    path = [pxy]
    cx, cy = pxy
    seen = {pxy}
    gh, gw = walkable.shape
    for _ in range(gh * gw):
        if (cx, cy) == gxy:
            break
        act = int(np.argmax(all_logits[cy, cx]))
        dx, dy = ACTION_DELTAS[act]
        nx, ny = cx + dx, cy + dy
        if not (0 <= nx < gw and 0 <= ny < gh) or (nx, ny) in seen:
            break
        seen.add((nx, ny))
        path.append((nx, ny))
        cx, cy = nx, ny

    return gb_screen, walkable, wave, pxy, gxy, path


def _capture_brock_battle_screen(rom_path: Path, battle_state: Path) -> np.ndarray:
    """Capture a crisp real Game Boy frame of Squirtle vs Brock's Geodude."""
    with PokemonRedEnv(rom_path, window="null") as env:
        env.load_checkpoint(battle_state)
        for _ in range(80):
            bs = env.get_battle_state()
            if is_battle_main_menu(env.pyboy.memory) and bs.enemy_hp > 0 and bs.player_max_hp > 0:
                break
            env.advance_dialogue(taps=1, button="b")
            env.tick(8, render=True)
        return env.get_screen()


def _render_highres_wave_panel(
    walkable: np.ndarray,
    wave: np.ndarray,
    player_xy: tuple[int, int],
    goal_xy: tuple[int, int],
    optimal_path: list[tuple[int, int]],
    tile: int = 24,
) -> np.ndarray:
    """Render a vivid, thick-stroked high-resolution BFS wavefront suitable for thumbnail zoom."""
    gh, gw = walkable.shape
    walk = walkable > 0.5
    cell_rgb = np.empty((gh, gw, 3), dtype=np.uint8)
    cell_rgb[~walk] = WALL_COLOR
    cell_rgb[walk] = UNREACHED_COLOR

    reached = walk & (wave > 1e-9)
    if np.any(reached):
        w_vals = wave[reached]
        w_max = float(np.max(w_vals))
        norm = np.clip(w_vals / max(w_max, 1e-12), 0.0, 1.0)
        curved = 0.08 + 0.92 * np.power(norm, 0.52)
        lut_idx = np.clip(np.round(curved * 255.0), 0, 255).astype(np.int32)
        cell_rgb[reached] = WAVE_CMAP_LUT[lut_idx]

    grid_img = np.repeat(np.repeat(cell_rgb, tile, axis=0), tile, axis=1)
    ph, pw = grid_img.shape[:2]

    # Subtle diagonal wall hatch + crisp tile gridlines
    yy, xx = np.ogrid[:ph, :pw]
    hatch = ((xx + yy) % 8 == 0)
    wall_px = np.repeat(np.repeat(~walk, tile, axis=0), tile, axis=1)
    grid_img[wall_px & hatch] = WALL_HATCH

    gm = np.zeros((ph, pw), dtype=bool)
    gm[::tile, :] = True
    gm[:, ::tile] = True
    grid_img[gm & wall_px] = WALL_BORDER
    reached_px = np.repeat(np.repeat(reached, tile, axis=0), tile, axis=1)
    gm_r = gm & reached_px
    grid_img[gm_r] = (grid_img[gm_r].astype(np.uint16) * 78 // 100).astype(np.uint8)

    # Extra-vivid glowing optimal path so it pops even at 320px thumbnail width
    if len(optimal_path) >= 2:
        pts = np.array(
            [(int((x + 0.5) * tile), int((y + 0.5) * tile)) for x, y in optimal_path],
            dtype=np.int32,
        )
        glow1 = grid_img.copy()
        cv2.polylines(glow1, [pts], False, ACCENT_CYAN, max(12, tile // 2 + 4), cv2.LINE_AA)
        cv2.addWeighted(glow1, 0.52, grid_img, 0.48, 0.0, dst=grid_img)
        cv2.polylines(grid_img, [pts], False, (125, 240, 255), max(7, tile // 3), cv2.LINE_AA)
        cv2.polylines(grid_img, [pts], False, (255, 255, 255), max(4, tile // 5), cv2.LINE_AA)

    # Bold Goal (G) & Player (P) markers
    sans_bold = _find_font_path(_SANS_BOLD_CANDIDATES)
    mfont = _load_font(sans_bold, int(round(tile * 0.92)))

    gx, gy = goal_xy
    gcx, gcy = int((gx + 0.5) * tile), int((gy + 0.5) * tile)
    gr = int(round(tile * 0.72))
    cv2.circle(grid_img, (gcx, gcy), gr + 4, (10, 14, 20), -1, cv2.LINE_AA)
    cv2.circle(grid_img, (gcx, gcy), gr, ACCENT_GOLD, -1, cv2.LINE_AA)
    cv2.circle(grid_img, (gcx, gcy), int(gr * 0.72), (6, 78, 59), -1, cv2.LINE_AA)

    px, py = player_xy
    pcx, pcy = int((px + 0.5) * tile), int((py + 0.5) * tile)
    pr = int(round(tile * 0.72))
    cv2.circle(grid_img, (pcx, pcy), pr + 4, (10, 14, 20), -1, cv2.LINE_AA)
    cv2.circle(grid_img, (pcx, pcy), pr, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(grid_img, (pcx, pcy), int(pr * 0.74), ACCENT_BLUE, -1, cv2.LINE_AA)

    pil_grid = Image.fromarray(grid_img)
    gd = ImageDraw.Draw(pil_grid)
    gd.text((gcx, gcy), "G", font=mfont, fill=(255, 255, 255), anchor="mm")
    gd.text((pcx, pcy), "P", font=mfont, fill=(255, 255, 255), anchor="mm")
    return np.asarray(pil_grid, dtype=np.uint8)


def _tint_gameboy_screen(gb_rgb: np.ndarray) -> np.ndarray:
    """Apply a subtle warm classic Game Boy Pocket/Super GB tint so white background feels tactile, not harsh."""
    # Preserve authentic Game Boy pixel art contrast while giving crisp rich darks
    arr = gb_rgb.astype(np.float32)
    # Slight warm retro cream tint on highlights (255,255,255 -> 236,246,222)
    tint = np.array([0.93, 0.97, 0.87], dtype=np.float32)
    out = np.clip(arr * tint, 0, 255).astype(np.uint8)
    return out


def compose_thumbnail(
    gb_screen: np.ndarray,
    walkable: np.ndarray,
    wave: np.ndarray,
    player_xy: tuple[int, int],
    goal_xy: tuple[int, int],
    optimal_path: list[tuple[int, int]],
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """Compose a razor-sharp 16:9 YouTube thumbnail at any target resolution (1280x720 or 1920x1080)."""
    # Render internally at 1920x1080 master resolution for ultra-clean typography & glow, then downsample with Lanczos if 720p
    W, H = 1920, 1080

    # 1. Deep #0D1117 base with subtle micro-dot grid
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:, :] = BG_DARK
    canvas[14::28, 14::28] = (24, 31, 42)

    # 2. Right side (~55%): Full-height vivid Viridian Forest BFS Wavefront bleeding cleanly into edges
    wave_full = _render_highres_wave_panel(walkable, wave, player_xy, goal_xy, optimal_path, tile=22)
    # Place wave hero on the right side (x ~ 1120..1876), full height for maximum visual presence
    target_h = H - 32
    scale = target_h / wave_full.shape[0]
    target_w = int(round(wave_full.shape[1] * scale))
    wave_resized = cv2.resize(wave_full, (target_w, target_h), interpolation=cv2.INTER_AREA)

    wx1 = W - 40
    wx0 = wx1 - target_w
    wy0 = (H - target_h) // 2
    wy1 = wy0 + target_h

    # Soft cyan-gold ambient glow behind the wavefront map
    glow_bg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_bg)
    gdraw.rounded_rectangle((wx0 - 18, wy0 - 18, wx1 + 18, wy1 + 18), radius=28, fill=(34, 211, 238, 42))
    glow_bg = glow_bg.filter(ImageFilter.GaussianBlur(radius=36))

    base_img = Image.fromarray(canvas).convert("RGBA")
    base_img = Image.alpha_composite(base_img, glow_bg)
    canvas = np.array(base_img.convert("RGB"), dtype=np.uint8, copy=True)

    # Paste wavefront with clean rounded dark border
    cv2.rectangle(canvas, (wx0 - 4, wy0 - 4), (wx1 + 4, wy1 + 4), (54, 72, 92), 3)
    canvas[wy0:wy1, wx0:wx1] = wave_resized

    # 3. Left side: Crisp nearest-neighbor Game Boy screen framed cleanly in the upper-left/mid-left
    #    Use exact 5x nearest-neighbor (800x720) — razor-sharp retro pixel art!
    gb_tinted = _tint_gameboy_screen(gb_screen)
    gb_w, gb_h = 800, 720
    gb_up = cv2.resize(gb_tinted, (gb_w, gb_h), interpolation=cv2.INTER_NEAREST)
    gx0 = 64
    gy0 = 44
    gx1 = gx0 + gb_w
    gy1 = gy0 + gb_h

    # Soft drop shadow + subtle cyan rim bezel around Game Boy frame
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle((gx0 - 16, gy0 - 16, gx1 + 16, gy1 + 16), radius=24, fill=(0, 0, 0, 175))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=22))
    comp = Image.alpha_composite(Image.fromarray(canvas).convert("RGBA"), shadow)
    cdraw = ImageDraw.Draw(comp)
    cdraw.rounded_rectangle(
        (gx0 - 12, gy0 - 12, gx1 + 12, gy1 + 12),
        radius=18,
        fill=(10, 14, 20, 255),
        outline=(64, 82, 102, 255),
        width=4,
    )
    canvas = np.array(comp.convert("RGB"), dtype=np.uint8, copy=True)
    canvas[gy0:gy1, gx0:gx1] = gb_up

    # 4. Subtle dark bottom-left & center-left gradient scrim so monumental text pops at 320px mobile width
    scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    scrim_arr = np.zeros((H, W, 4), dtype=np.uint8)
    # Dark smooth gradient across bottom half (y = 500..1080) concentrated on left/center (x = 0..1280)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    v_grad = np.clip((yy - 0.44) / 0.42, 0.0, 1.0) ** 1.35
    h_grad = np.clip(1.0 - (xx - 0.48) / 0.36, 0.15, 1.0)
    alpha = np.clip(v_grad * h_grad * 238.0, 0, 240).astype(np.uint8)
    scrim_arr[:, :, 0] = 10
    scrim_arr[:, :, 1] = 14
    scrim_arr[:, :, 2] = 20
    scrim_arr[:, :, 3] = alpha
    scrim = Image.fromarray(scrim_arr, mode="RGBA")
    final_rgba = Image.alpha_composite(Image.fromarray(canvas).convert("RGBA"), scrim)

    # 5. Bold, Minimal, Ultra-Legible Typography (anchored cleanly in bottom-left / center-left,
    #    completely clear of YouTube's bottom-right duration badge!)
    draw = ImageDraw.Draw(final_rgba)
    sans_bold = _find_font_path(_SANS_BOLD_CANDIDATES)
    mono_bold = _find_font_path(_MONO_BOLD_CANDIDATES) or sans_bold

    f_pill = _load_font(mono_bold, 42)
    f_hero = _load_font(sans_bold, 178)
    f_sub = _load_font(mono_bold, 44)

    tx = 72

    # Top pill: 0% TRAINING (bright emerald/cyan)
    p1_txt = "0% TRAINING"
    p1_w = int(round(draw.textlength(p1_txt, font=f_pill) + 56))
    p1_h = 68
    p1_y0 = 656
    draw.rounded_rectangle(
        (tx, p1_y0, tx + p1_w, p1_y0 + p1_h),
        radius=14,
        fill=(10, 42, 54, 245),
        outline=(34, 211, 238, 255),
        width=4,
    )
    draw.text((tx + p1_w // 2, p1_y0 + p1_h // 2), p1_txt, font=f_pill, fill=(56, 232, 248, 255), anchor="mm")

    # Massive Headline: 659 PARAMS (with crisp drop shadow + "659" glowing gold/white contrast)
    hero_y = 834
    h_p1 = "659"
    h_p2 = " PARAMS"
    w_p1 = draw.textlength(h_p1, font=f_hero)

    # Thick dark stroke + soft drop shadow for 320px mobile readability
    for ox, oy, a_sh in ((8, 10, 220), (0, 6, 180)):
        draw.text((tx + ox, hero_y + oy), h_p1 + h_p2, font=f_hero, fill=(6, 9, 14, a_sh), anchor="lm")
    draw.text((tx, hero_y), h_p1, font=f_hero, fill=(255, 224, 92, 255), anchor="lm", stroke_width=5, stroke_fill=(10, 14, 20, 255))
    draw.text((tx + w_p1, hero_y), h_p2, font=f_hero, fill=(248, 252, 255, 255), anchor="lm", stroke_width=5, stroke_fill=(10, 14, 20, 255))

    # Sub-pill underneath: 2.57 KB • BEATS BROCK (warm gold/amber)
    sub_txt = "2.57 KB  •  BEATS BROCK"
    sub_w = int(round(draw.textlength(sub_txt, font=f_sub) + 60))
    sub_h = 72
    sub_y0 = 950
    draw.rounded_rectangle(
        (tx, sub_y0, tx + sub_w, sub_y0 + sub_h),
        radius=14,
        fill=(56, 34, 14, 245),
        outline=(251, 191, 36, 255),
        width=4,
    )
    draw.text((tx + sub_w // 2, sub_y0 + sub_h // 2), sub_txt, font=f_sub, fill=(254, 230, 138, 255), anchor="mm")

    master_rgb = final_rgba.convert("RGB")
    if (width, height) == (W, H):
        return np.asarray(master_rgb, dtype=np.uint8)
    resized = master_rgb.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate crisp 1280x720 + 1920x1080 YouTube thumbnails.")
    parser.add_argument("--rom", type=Path, default=Path("roms/pokemon_red.gb"))
    parser.add_argument("--forest-state", type=Path, default=Path("states/06_viridian_forest.state"))
    parser.add_argument("--battle-state", type=Path, default=Path("states/auto/battle_2_map_54_2703.state"))
    parser.add_argument("--scene", choices=("battle", "forest"), default="battle", help="Left-pane Game Boy scene.")
    parser.add_argument("--output", type=Path, default=Path("outputs/youtube_thumbnail.png"))
    parser.add_argument("--output-1080p", type=Path, default=Path("outputs/youtube_thumbnail_1080p.png"))
    args = parser.parse_args()

    forest_gb, walkable, wave, pxy, gxy, path = _capture_viridian_forest_assets(args.rom, args.forest_state)
    if args.scene == "battle" and args.battle_state.is_file():
        left_gb = _capture_brock_battle_screen(args.rom, args.battle_state)
    else:
        left_gb = forest_gb

    thumb_1080 = compose_thumbnail(left_gb, walkable, wave, pxy, gxy, path, width=1920, height=1080)
    thumb_720 = np.asarray(
        Image.fromarray(thumb_1080).resize((1280, 720), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(thumb_720).save(args.output, format="PNG")
    if args.output_1080p is not None:
        args.output_1080p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(thumb_1080).save(args.output_1080p, format="PNG")

    print(f"Saved 1280x720 thumbnail -> {args.output} ({args.output.stat().st_size / 1024:.1f} KB)")
    if args.output_1080p is not None:
        print(f"Saved 1920x1080 thumbnail -> {args.output_1080p} ({args.output_1080p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
