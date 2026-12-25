"""Generate a crisp, mobile-legible YouTube thumbnail (1280x720 + 1920x1080) for the 17-weight WaveBrain.

Uses real Game Boy frames from PyBoy + the parameter-free Tropical Value Iteration ``wave()``
front over a 9x10 Fog-of-War Viridian Forest map, styled in the Antigravity UI obsidian-black
(#09090B) / cyan / gold / emerald visual language.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from env import PokemonRedEnv
from models.wave_brain import ACTION_DELTAS, WaveBrain
from viz.visualizer import (
    _MONO_BOLD_CANDIDATES,
    _SANS_BOLD_CANDIDATES,
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    BG_DARK,
    UNREACHED_COLOR,
    WALL_BORDER,
    WALL_COLOR,
    WALL_HATCH,
    WAVE_CMAP_LUT,
    _find_font_path,
    _load_font,
    compute_wave_diagnostics,
)

FOG_DARK = (6, 6, 8)
FOG_HATCH = (14, 14, 18)


def _compute_frontier_mask(walkable: np.ndarray, seen_mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of seen walkable tiles bordering at least one unseen tile."""
    seen = seen_mask > 0.5
    walk = walkable > 0.5
    unseen = ~seen
    adj_unseen = np.zeros_like(seen, dtype=bool)
    adj_unseen[1:, :] |= unseen[:-1, :]
    adj_unseen[:-1, :] |= unseen[1:, :]
    adj_unseen[:, 1:] |= unseen[:, :-1]
    adj_unseen[:, :-1] |= unseen[:, 1:]
    return seen & walk & adj_unseen


def _trace_greedy_uphill_wave_path(
    scent: np.ndarray,
    walkable: np.ndarray,
    seen_mask: np.ndarray,
    start_xy: tuple[int, int],
    max_len: int = 160,
) -> list[tuple[int, int]]:
    """Trace WaveBrain's exact greedy uphill ascent on its live Tropical Scent Wave."""
    gh, gw = scent.shape
    cx, cy = start_xy
    if not (0 <= cx < gw and 0 <= cy < gh):
        return []
    path: list[tuple[int, int]] = [(cx, cy)]
    visited = {(cx, cy)}
    for _ in range(max_len):
        cur_val = float(scent[cy, cx])
        best_val = cur_val + 1e-5
        best_next: tuple[int, int] | None = None
        for dx, dy in ACTION_DELTAS:
            nx, ny = cx + dx, cy + dy
            if (
                0 <= nx < gw
                and 0 <= ny < gh
                and (nx, ny) not in visited
                and seen_mask[ny, nx]
                and walkable[ny, nx] > 0.5
            ):
                nv = float(scent[ny, nx])
                if nv > best_val:
                    best_val = nv
                    best_next = (nx, ny)
        if best_next is None:
            break
        visited.add(best_next)
        path.append(best_next)
        cx, cy = best_next
    return path


def _capture_viridian_fog_assets(
    rom_path: Path,
    start_state: Path,
    max_steps: int = 10500,
    target_fog_pct: float = 58.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[int, int],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Run real fp16 WaveBrain (hide_warp_dest=True) from start_state and capture a live Viridian Forest wave."""
    torch.set_num_threads(1)
    brain = WaveBrain().half().eval()
    mem = brain.init_memory()

    best_snapshot: (
        tuple[
            float,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[int, int],
            list[tuple[int, int]],
            list[tuple[int, int]],
        ]
        | None
    ) = None

    with PokemonRedEnv(rom_path, window="null", hide_warp_dest=True) as env:
        env.load_checkpoint(start_state)

        for _ in range(max_steps):
            obs = env.read_observation()
            if obs.badges_mask & 1:
                break

            out, mem = brain(obs, mem)
            if obs.map_id == 0x33 and not obs.in_battle and not obs.dialogue_active:
                diag = compute_wave_diagnostics(brain, obs, mem)
                gb = env.get_screen()
                if (
                    gb.mean() > 55.0
                    and gb[:, :24].mean() > 45.0
                    and gb[:, -24:].mean() > 45.0
                    and diag.fog_pct >= 42.0
                ):
                    cur_grid = diag.cur_grid
                    seen_mask = cur_grid > 0
                    walkable = (cur_grid >= 2).astype(np.float32)
                    frontier_mask = _compute_frontier_mask(walkable, seen_mask)
                    pxy = (int(obs.player_x), int(obs.player_y))
                    path = _trace_greedy_uphill_wave_path(diag.scent, walkable, seen_mask, pxy)
                    warps = [(int(dx), int(dy)) for dx, dy, _ in diag.door_coords]
                    # Prefer rich mid-exploration frames (~50-70% revealed) with a long real uphill scent path
                    fog_score = 1.0 - abs(diag.fog_pct - target_fog_pct) / 30.0
                    path_score = min(len(path), 40) / 40.0
                    score = fog_score * 2.0 + path_score * 2.0
                    if best_snapshot is None or score > best_snapshot[0]:
                        best_snapshot = (
                            score,
                            gb.copy(),
                            walkable.copy(),
                            seen_mask.copy(),
                            frontier_mask.copy(),
                            diag.scent.copy(),
                            pxy,
                            path,
                            warps,
                        )
                    if diag.fog_pct >= target_fog_pct and len(path) >= 16:
                        break

            env.press_raw_button(int(out.button))

    if best_snapshot is None:
        raise RuntimeError(
            f"WaveBrain did not capture a bright Viridian Forest (0x33) frame within {max_steps} steps"
        )
    _, gb_screen, walkable, seen_mask, frontier_mask, wave_field, pxy, path, warps = best_snapshot
    return gb_screen, walkable, seen_mask, frontier_mask, wave_field, pxy, path, warps


def _render_fog_of_war_wave_panel(
    walkable: np.ndarray,
    seen_mask: np.ndarray,
    frontier_mask: np.ndarray,
    wave: np.ndarray,
    player_xy: tuple[int, int],
    optimal_path: list[tuple[int, int]],
    warp_positions: list[tuple[int, int]] | None = None,
    tile: int = 22,
) -> np.ndarray:
    """Render a dramatic high-resolution Fog-of-War + multi-source frontier BFS wavefront."""
    gh, gw = walkable.shape
    walk = walkable > 0.5
    seen = seen_mask > 0.5
    frontier = (frontier_mask > 0.5) & seen & walk

    cell_rgb = np.empty((gh, gw, 3), dtype=np.uint8)
    cell_rgb[~seen] = FOG_DARK
    cell_rgb[seen & (~walk)] = WALL_COLOR
    cell_rgb[seen & walk] = UNREACHED_COLOR

    reached = seen & walk & (wave > 1e-9)
    if np.any(reached):
        w_vals = wave[reached]
        w_max = float(np.max(w_vals))
        w_p05 = float(np.percentile(w_vals, 5))
        span = (
            max(3.0, min(14.0, w_max - w_p05))
            if (w_max - w_p05) > 0.25
            else max(3.0, w_max - float(np.min(w_vals)))
        )
        lo = w_max - span
        norm = np.clip((w_vals - lo) / max(w_max - lo, 1e-6), 0.0, 1.0)
        curved = 0.06 + 0.94 * np.power(norm, 0.85)
        lut_idx = np.clip(np.round(curved * 255.0), 0, 255).astype(np.int32)
        cell_rgb[reached] = WAVE_CMAP_LUT[lut_idx]

    grid_img = np.repeat(np.repeat(cell_rgb, tile, axis=0), tile, axis=1)
    ph, pw = grid_img.shape[:2]

    # Crosshatch on unseen Fog of War + diagonal hatch on seen walls
    yy, xx = np.ogrid[:ph, :pw]
    fog_cross = ((xx + yy) % 10 == 0) | ((xx - yy) % 10 == 0)
    fog_px = np.repeat(np.repeat(~seen, tile, axis=0), tile, axis=1)
    grid_img[fog_px & fog_cross] = FOG_HATCH

    wall_hatch = (xx + yy) % 7 == 0
    seen_wall_px = np.repeat(np.repeat(seen & (~walk), tile, axis=0), tile, axis=1)
    grid_img[seen_wall_px & wall_hatch] = WALL_HATCH

    # Subtle tile gridlines
    gm = np.zeros((ph, pw), dtype=bool)
    gm[::tile, :] = True
    gm[:, ::tile] = True
    grid_img[gm & seen_wall_px] = WALL_BORDER
    reached_px = np.repeat(np.repeat(reached, tile, axis=0), tile, axis=1)
    gm_r = gm & reached_px
    grid_img[gm_r] = (grid_img[gm_r].astype(np.uint16) * 78 // 100).astype(np.uint8)

    # Crisp glowing cyan/emerald border tracing the Fog-of-War exploration boundary
    fog_edge = np.zeros((gh, gw), dtype=bool)
    fog_edge[1:, :] |= seen[1:, :] & (~seen[:-1, :])
    fog_edge[:-1, :] |= seen[:-1, :] & (~seen[1:, :])
    fog_edge[:, 1:] |= seen[:, 1:] & (~seen[:, :-1])
    fog_edge[:, :-1] |= seen[:, :-1] & (~seen[:, 1:])

    # Highlight emerald frontier beacons right along the revealed edge
    f_ys, f_xs = np.where(frontier)
    for fy, fx in zip(f_ys.tolist(), f_xs.tolist(), strict=False):
        x0, y0 = fx * tile, fy * tile
        cv2.rectangle(grid_img, (x0 + 2, y0 + 2), (x0 + tile - 3, y0 + tile - 3), ACCENT_EMERALD, 2)
        cx, cy = x0 + tile // 2, y0 + tile // 2
        cv2.circle(grid_img, (cx, cy), max(3, tile // 5), (167, 243, 208), -1, cv2.LINE_AA)

    # Discovered warp diamonds (amber)
    for wx, wy in warp_positions or ():
        if 0 <= wx < gw and 0 <= wy < gh:
            wcx = int((wx + 0.5) * tile)
            wcy = int((wy + 0.5) * tile)
            dr = int(round(tile * 0.55))
            diamond = np.array(
                [(wcx, wcy - dr), (wcx + dr, wcy), (wcx, wcy + dr), (wcx - dr, wcy)],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(grid_img, diamond, ACCENT_AMBER, cv2.LINE_AA)
            cv2.polylines(grid_img, [diamond], True, (255, 248, 220), 2, cv2.LINE_AA)

    # Vivid glowing optimal path polyline so it pops even at 320px thumbnail width
    if len(optimal_path) >= 2:
        pts = np.array(
            [(int((x + 0.5) * tile), int((y + 0.5) * tile)) for x, y in optimal_path],
            dtype=np.int32,
        )
        glow1 = grid_img.copy()
        cv2.polylines(glow1, [pts], False, ACCENT_CYAN, max(12, tile // 2 + 4), cv2.LINE_AA)
        cv2.addWeighted(glow1, 0.55, grid_img, 0.45, 0.0, dst=grid_img)
        cv2.polylines(grid_img, [pts], False, (125, 240, 255), max(7, tile // 3), cv2.LINE_AA)
        cv2.polylines(grid_img, [pts], False, (255, 255, 255), max(4, tile // 5), cv2.LINE_AA)

        # Target frontier ring at end of optimal path
        tx, ty = optimal_path[-1]
        tcx, tcy = int((tx + 0.5) * tile), int((ty + 0.5) * tile)
        tr = int(round(tile * 0.66))
        cv2.circle(grid_img, (tcx, tcy), tr + 3, (8, 8, 10), -1, cv2.LINE_AA)
        cv2.circle(grid_img, (tcx, tcy), tr, ACCENT_GOLD, -1, cv2.LINE_AA)
        cv2.circle(grid_img, (tcx, tcy), int(tr * 0.65), (6, 78, 59), -1, cv2.LINE_AA)

    # Bold Player (P) marker
    sans_bold = _find_font_path(_SANS_BOLD_CANDIDATES)
    mfont = _load_font(sans_bold, int(round(tile * 0.90)))
    px, py = player_xy
    pcx, pcy = int((px + 0.5) * tile), int((py + 0.5) * tile)
    pr = int(round(tile * 0.72))
    cv2.circle(grid_img, (pcx, pcy), pr + 4, (8, 8, 10), -1, cv2.LINE_AA)
    cv2.circle(grid_img, (pcx, pcy), pr, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(grid_img, (pcx, pcy), int(pr * 0.74), ACCENT_BLUE, -1, cv2.LINE_AA)

    pil_grid = Image.fromarray(grid_img)
    gd = ImageDraw.Draw(pil_grid)
    gd.text((pcx, pcy), "P", font=mfont, fill=(255, 255, 255), anchor="mm")
    return np.array(pil_grid, dtype=np.uint8, copy=True)


def _tint_gameboy_screen(gb_rgb: np.ndarray) -> np.ndarray:
    """Apply a subtle warm retro Game Boy tint so highlights feel tactile, not harsh."""
    arr = gb_rgb.astype(np.float32)
    tint = np.array([0.94, 0.98, 0.88], dtype=np.float32)
    return np.clip(arr * tint, 0, 255).astype(np.uint8)


def compose_thumbnail_v2(
    gb_screen: np.ndarray,
    walkable: np.ndarray,
    seen_mask: np.ndarray,
    frontier_mask: np.ndarray,
    wave: np.ndarray,
    player_xy: tuple[int, int],
    optimal_path: list[tuple[int, int]],
    warp_positions: list[tuple[int, int]] | None = None,
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """Compose the flagship 16:9 YouTube thumbnail for the 17-weight Tropical Value Iteration video."""
    W, H = 1920, 1080

    # 1. Antigravity obsidian-black #09090B base with subtle neutral charcoal micro-dot grid
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:, :] = BG_DARK
    canvas[14::28, 14::28] = (20, 20, 24)

    # 2. Right side: Full-height Fog-of-War Viridian Forest wavefront
    wave_full = _render_fog_of_war_wave_panel(
        walkable=walkable,
        seen_mask=seen_mask,
        frontier_mask=frontier_mask,
        wave=wave,
        player_xy=player_xy,
        optimal_path=optimal_path,
        warp_positions=warp_positions,
        tile=22,
    )
    target_h = H - 32
    scale = target_h / wave_full.shape[0]
    target_w = int(round(wave_full.shape[1] * scale))
    wave_resized = cv2.resize(wave_full, (target_w, target_h), interpolation=cv2.INTER_AREA)

    wx1 = W - 40
    wx0 = wx1 - target_w
    wy0 = (H - target_h) // 2
    wy1 = wy0 + target_h

    # Soft cyan-emerald ambient glow behind the Fog-of-War map
    glow_bg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_bg)
    gdraw.rounded_rectangle(
        (wx0 - 18, wy0 - 18, wx1 + 18, wy1 + 18), radius=28, fill=(34, 211, 238, 46)
    )
    glow_bg = glow_bg.filter(ImageFilter.GaussianBlur(radius=36))

    base_img = Image.alpha_composite(Image.fromarray(canvas).convert("RGBA"), glow_bg)
    canvas = np.array(base_img.convert("RGB"), dtype=np.uint8, copy=True)

    cv2.rectangle(canvas, (wx0 - 4, wy0 - 4), (wx1 + 4, wy1 + 4), (48, 48, 56), 3)
    canvas[wy0:wy1, wx0:wx1] = wave_resized

    # 3. Left side: Crisp 5x nearest-neighbor Game Boy screen (800x720)
    gb_tinted = _tint_gameboy_screen(gb_screen)
    gb_w, gb_h = 800, 720
    gb_up = cv2.resize(gb_tinted, (gb_w, gb_h), interpolation=cv2.INTER_NEAREST)
    gx0, gy0 = 64, 44
    gx1, gy1 = gx0 + gb_w, gy0 + gb_h

    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        (gx0 - 16, gy0 - 16, gx1 + 16, gy1 + 16), radius=24, fill=(0, 0, 0, 180)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=22))
    comp = Image.alpha_composite(Image.fromarray(canvas).convert("RGBA"), shadow)
    cdraw = ImageDraw.Draw(comp)
    cdraw.rounded_rectangle(
        (gx0 - 12, gy0 - 12, gx1 + 12, gy1 + 12),
        radius=18,
        fill=(8, 8, 10, 255),
        outline=(52, 52, 60, 255),
        width=4,
    )
    canvas = np.array(comp.convert("RGB"), dtype=np.uint8, copy=True)
    canvas[gy0:gy1, gx0:gx1] = gb_up

    # 4. Smooth bottom-left scrim so monumental text pops at 320px mobile width
    scrim_arr = np.zeros((H, W, 4), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    v_grad = np.clip((yy - 0.42) / 0.42, 0.0, 1.0) ** 1.3
    h_grad = np.clip(1.0 - (xx - 0.50) / 0.36, 0.14, 1.0)
    alpha = np.clip(v_grad * h_grad * 242.0, 0, 244).astype(np.uint8)
    scrim_arr[:, :, 0] = 8
    scrim_arr[:, :, 1] = 8
    scrim_arr[:, :, 2] = 10
    scrim_arr[:, :, 3] = alpha
    final_rgba = Image.alpha_composite(
        Image.fromarray(canvas).convert("RGBA"),
        Image.fromarray(scrim_arr, mode="RGBA"),
    )

    # 5. Monumental Minimal Typography (clear of YouTube bottom-right timestamp badge!)
    draw = ImageDraw.Draw(final_rgba)
    sans_bold = _find_font_path(_SANS_BOLD_CANDIDATES)
    mono_bold = _find_font_path(_MONO_BOLD_CANDIDATES) or sans_bold

    f_pill = _load_font(mono_bold, 42)
    f_hero = _load_font(sans_bold, 182)
    f_sub = _load_font(mono_bold, 44)

    tx = 72

    # Top pill: 0% TRAINING (electric cyan)
    p1_txt = "0% TRAINING"
    p1_w = int(round(draw.textlength(p1_txt, font=f_pill) + 56))
    p1_h = 68
    p1_y0 = 648
    draw.rounded_rectangle(
        (tx, p1_y0, tx + p1_w, p1_y0 + p1_h),
        radius=14,
        fill=(10, 42, 54, 248),
        outline=(34, 211, 238, 255),
        width=4,
    )
    draw.text(
        (tx + p1_w // 2, p1_y0 + p1_h // 2),
        p1_txt,
        font=f_pill,
        fill=(56, 232, 248, 255),
        anchor="mm",
    )

    # Massive Headline: 17 WEIGHTS (gold + crisp white contrast)
    hero_y = 830
    h_p1 = "17"
    h_p2 = " WEIGHTS"
    w_p1 = draw.textlength(h_p1, font=f_hero)

    for ox, oy, a_sh in ((8, 10, 225), (0, 6, 185)):
        draw.text(
            (tx + ox, hero_y + oy), h_p1 + h_p2, font=f_hero, fill=(6, 6, 8, a_sh), anchor="lm"
        )
    draw.text(
        (tx, hero_y),
        h_p1,
        font=f_hero,
        fill=(255, 224, 92, 255),
        anchor="lm",
        stroke_width=5,
        stroke_fill=(8, 8, 10, 255),
    )
    draw.text(
        (tx + w_p1, hero_y),
        h_p2,
        font=f_hero,
        fill=(248, 252, 255, 255),
        anchor="lm",
        stroke_width=5,
        stroke_fill=(8, 8, 10, 255),
    )

    # Bottom sub-pill: 34 BYTES  •  4.58 KB RAM (warm gold/amber)
    sub_txt = "34 BYTES  •  4.58 KB RAM"
    sub_w = int(round(draw.textlength(sub_txt, font=f_sub) + 60))
    sub_h = 74
    sub_y0 = 948
    draw.rounded_rectangle(
        (tx, sub_y0, tx + sub_w, sub_y0 + sub_h),
        radius=14,
        fill=(44, 28, 12, 248),
        outline=(251, 191, 36, 255),
        width=4,
    )
    draw.text(
        (tx + sub_w // 2, sub_y0 + sub_h // 2),
        sub_txt,
        font=f_sub,
        fill=(254, 230, 138, 255),
        anchor="mm",
    )

    # Small clean Fog-of-War map tag anchored over the dark unseen northwest fog quadrant
    # (zero overlap with revealed trails AND completely clear of YouTube's bottom-right timestamp badge!)
    f_tag = _load_font(mono_bold, 24)
    tag_txt = "TROPICAL WAVE  •  99/100 RED & BLUE"
    tag_w = int(round(draw.textlength(tag_txt, font=f_tag) + 32))
    tag_h = 44
    tx0 = wx0 + 24
    tx1 = tx0 + tag_w
    ty0 = wy0 + 28
    draw.rounded_rectangle(
        (tx0, ty0, tx1, ty0 + tag_h),
        radius=9,
        fill=(11, 11, 14, 238),
        outline=(34, 211, 238, 220),
        width=2,
    )
    draw.text(
        (tx0 + tag_w // 2, ty0 + tag_h // 2),
        tag_txt,
        font=f_tag,
        fill=(103, 232, 249, 255),
        anchor="mm",
    )

    master_rgb = final_rgba.convert("RGB")
    if (width, height) == (W, H):
        return np.array(master_rgb, dtype=np.uint8, copy=True)
    resized = master_rgb.resize((width, height), Image.Resampling.LANCZOS)
    return np.array(resized, dtype=np.uint8, copy=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate crisp 1280x720 + 1920x1080 17-weight WaveBrain YouTube thumbnails."
    )
    parser.add_argument("--rom", type=Path, default=Path("roms/pokemon_red.gb"))
    parser.add_argument("--start-state", type=Path, default=Path("states/reds_house_2f.state"))
    parser.add_argument("--max-steps", type=int, default=10500)
    parser.add_argument("--target-fog-pct", type=float, default=58.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/youtube_thumbnail_v2.png"))
    parser.add_argument(
        "--output-1080p", type=Path, default=Path("outputs/youtube_thumbnail_v2_1080p.png")
    )
    args = parser.parse_args()

    gb_screen, walkable, seen_mask, frontier_mask, wave, pxy, path, warps = (
        _capture_viridian_fog_assets(
            args.rom,
            args.start_state,
            max_steps=args.max_steps,
            target_fog_pct=args.target_fog_pct,
        )
    )

    thumb_1080 = compose_thumbnail_v2(
        gb_screen=gb_screen,
        walkable=walkable,
        seen_mask=seen_mask,
        frontier_mask=frontier_mask,
        wave=wave,
        player_xy=pxy,
        optimal_path=path,
        warp_positions=warps,
        width=1920,
        height=1080,
    )
    thumb_720 = np.array(
        Image.fromarray(thumb_1080).resize((1280, 720), Image.Resampling.LANCZOS),
        dtype=np.uint8,
        copy=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(thumb_720).save(args.output, format="PNG")
    if args.output_1080p is not None:
        args.output_1080p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(thumb_1080).save(args.output_1080p, format="PNG")

    print(f"Saved 1280x720 thumbnail -> {args.output} ({args.output.stat().st_size / 1024:.1f} KB)")
    if args.output_1080p is not None:
        print(
            f"Saved 1920x1080 thumbnail -> {args.output_1080p} ({args.output_1080p.stat().st_size / 1024:.1f} KB)"
        )


if __name__ == "__main__":
    main()
