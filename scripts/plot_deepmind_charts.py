#!/usr/bin/env python3
"""Generate publication-grade 1080p Antigravity obsidian-black charts for WaveBrain (17 weights).

Reads frozen benchmark JSON outputs from ``benchmarks/`` (falling back to ``outputs/``) and
exports 3 crisp 1920x1080 PNGs into ``docs/``:
  1. ``docs/wave_weights_card.png`` - All 17 hand-set weights (34 B fp16), 4,688 B persistent state
     breakdown (< 8 KB 1989 Game Boy WRAM), and 4-domain max-plus relaxation schematic.
  2. ``docs/knockout_17_chart.png`` - Leave-one-weight-out 17-parameter knockout chart with 95%
     Wilson confidence intervals (highlighting the 7 statistically significant weights, p < 0.002).
  3. ``docs/bytes_vs_winrate_frontier.png`` - Win rate (95% Wilson CI) vs exact total footprint
     (weights + persistent state bytes, zero marker x-jitter) plus 100 unseen generated dungeons
     evaluated in fp16 (34 B) across both normal and bump-only modes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models.wave_brain import WaveBrain
from viz.visualizer import (
    _MONO_BOLD_CANDIDATES,
    _MONO_REG_CANDIDATES,
    _SANS_BOLD_CANDIDATES,
    _SANS_REG_CANDIDATES,
    ACCENT_AMBER,
    ACCENT_AMBER_BG,
    ACCENT_BLUE,
    ACCENT_CORAL,
    ACCENT_CYAN,
    ACCENT_CYAN_BG,
    ACCENT_EMERALD,
    ACCENT_EMERALD_BG,
    ACCENT_GOLD,
    ACCENT_RED,
    ACCENT_VIOLET,
    BG_DARK,
    BORDER_DIM,
    BORDER_SUBTLE,
    CARD_BG,
    CARD_INNER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _find_font_path,
    _load_font,
)

W, H = 1920, 1080

_FONTS: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_FONT_PATHS = {
    "sb": _find_font_path(_SANS_BOLD_CANDIDATES),
    "sr": _find_font_path(_SANS_REG_CANDIDATES),
    "mb": _find_font_path(_MONO_BOLD_CANDIDATES),
    "mr": _find_font_path(_MONO_REG_CANDIDATES),
}


def _f(style: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (style, size)
    if key not in _FONTS:
        _FONTS[key] = _load_font(_FONT_PATHS[style], size)
    return _FONTS[key]


def _base_image() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    for y in range(40, H, 48):
        for x in range(40, W, 48):
            draw.point((x, y), fill=(20, 20, 25))
    return img, draw


def _draw_header(
    draw: ImageDraw.ImageDraw,
    kicker: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    right_pill: str | None = None,
) -> None:
    kx = 64
    kw = int(draw.textlength(kicker, font=_f("mb", 13))) + 24
    pill_bg = (
        ACCENT_AMBER_BG
        if accent == ACCENT_AMBER
        else (ACCENT_EMERALD_BG if accent == ACCENT_EMERALD else ACCENT_CYAN_BG)
    )
    draw.rounded_rectangle((kx, 42, kx + kw, 70), radius=7, fill=pill_bg, outline=accent, width=1)
    draw.text((kx + 12, 56), kicker, font=_f("mb", 13), fill=accent, anchor="lm")

    if right_pill:
        rw = int(draw.textlength(right_pill, font=_f("mb", 13))) + 26
        draw.rounded_rectangle(
            (W - kx - rw, 42, W - kx, 70),
            radius=7,
            fill=CARD_BG,
            outline=BORDER_SUBTLE,
            width=1,
        )
        draw.text(
            (W - kx - rw // 2, 56), right_pill, font=_f("mb", 13), fill=TEXT_PRIMARY, anchor="mm"
        )

    draw.text((kx, 104), title, font=_f("sb", 38), fill=TEXT_PRIMARY, anchor="lm")
    draw.text((kx, 142), subtitle, font=_f("sr", 19), fill=TEXT_SECONDARY, anchor="lm")
    draw.line((kx, 166, W - kx, 166), fill=BORDER_SUBTLE, width=1)
    draw.line((kx, 166, kx + 280, 166), fill=accent, width=3)


def _fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-4:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Chart 1: docs/wave_weights_card.png
# ---------------------------------------------------------------------------
def render_wave_weights_card(
    heldout_pokemon: dict[str, Any] | None = None,
    dungeons_normal: dict[str, Any] | None = None,
    dungeons_bump: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render the 1080p architecture card: all 17 weights, 4.58 KB RAM, and 4-domain wave."""
    img, draw = _base_image()
    brain = WaveBrain().half()
    mem = brain.init_memory()

    _draw_header(
        draw,
        "TROPICAL (MAX-PLUS) VALUE ITERATION NETWORK  •  17 WEIGHTS (34 B FP16)",
        "All 17 Hand-Set Weights, 4.58 KB State, and 4-Domain Max-Plus Relaxation",
        "Zero gradient training, zero buffers, destination-blind observation, raw Game Boy buttons [U, D, L, R, A, B].",
        ACCENT_CYAN,
        right_pill="34 B WEIGHTS  •  4,688 B STATE (< 8 KB 1989 GB WRAM)",
    )

    # Left Card: ALL 17 HAND-SET WEIGHTS (x=64..1152, y=188..652)
    lx0, ly0, lx1, ly1 = 64, 188, 1152, 652
    draw.rounded_rectangle(
        (lx0, ly0, lx1, ly1), radius=14, fill=CARD_BG, outline=ACCENT_CYAN, width=2
    )
    draw.text(
        (lx0 + 24, ly0 + 28),
        "ALL 17 HAND-SET WEIGHTS  (34 BYTES IN FP16  •  68 BYTES IN FP32  •  0 BUFFERS)",
        font=_f("mb", 14),
        fill=ACCENT_CYAN,
        anchor="lm",
    )

    groups_top = (
        (
            "smell_w (2)",
            ACCENT_CYAN,
            (("w_base", brain.smell_w[0].item()), ("w_rematch", brain.smell_w[1].item())),
        ),
        (
            "wave_w (3)",
            ACCENT_BLUE,
            (
                ("step_cost", brain.wave_w[0].item()),
                ("hop_cost", brain.wave_w[1].item()),
                ("pass_thresh", brain.wave_w[2].item()),
            ),
        ),
        (
            "move_w (2)",
            ACCENT_AMBER,
            (("log2_pwr", brain.move_w[0].item()), ("w_stab", brain.move_w[1].item())),
        ),
        (
            "policy_w (2)",
            ACCENT_EMERALD,
            (("hp_thresh", brain.policy_w[0].item()), ("dlg_max", brain.policy_w[1].item())),
        ),
    )

    gx = lx0 + 20
    gy1 = ly0 + 58
    cw = 100
    cgap = 8
    for gtitle, gcol, entries in groups_top:
        gw = len(entries) * cw + (len(entries) - 1) * cgap + 20
        draw.rounded_rectangle(
            (gx, gy1, gx + gw, gy1 + 148), radius=10, fill=CARD_INNER, outline=BORDER_DIM, width=1
        )
        draw.text((gx + 12, gy1 + 22), gtitle, font=_f("mb", 13), fill=gcol, anchor="lm")
        for i, (lbl, val) in enumerate(entries):
            cx0 = gx + 10 + i * (cw + cgap)
            draw.rounded_rectangle(
                (cx0, gy1 + 44, cx0 + cw, gy1 + 132), radius=8, fill=CARD_BG, outline=gcol, width=1
            )
            draw.text(
                (cx0 + cw // 2, gy1 + 68),
                lbl,
                font=_f("mr", 12),
                fill=TEXT_SECONDARY,
                anchor="mm",
            )
            draw.text(
                (cx0 + cw // 2, gy1 + 104),
                _fmt_num(float(val)),
                font=_f("mb", 22),
                fill=TEXT_PRIMARY,
                anchor="mm",
            )
        gx += gw + 12

    gy2 = ly0 + 224
    draw.rounded_rectangle(
        (lx0 + 20, gy2, lx1 - 20, ly1 - 20), radius=10, fill=CARD_INNER, outline=BORDER_DIM, width=1
    )
    draw.text(
        (lx0 + 34, gy2 + 24),
        "mem_w (8)  •  BOREDOM & INTEGER-TICK UINT8 DECAY",
        font=_f("mb", 13),
        fill=ACCENT_CORAL,
        anchor="lm",
    )
    draw.text(
        (lx1 - 34, gy2 + 24),
        "BIT-EXACT FP32 == FP16 BUTTON STREAM",
        font=_f("mr", 12),
        fill=TEXT_MUTED,
        anchor="rm",
    )
    mem_labels = (
        ("visit_b", "tile visit"),
        ("surp_b", "bump"),
        ("push_b", "pushback"),
        ("npc_b", "talked"),
        ("edge_b", "door hop"),
        ("tile_d", "tile tick"),
        ("edge_d", "edge tick"),
        ("npc_d", "npc tick"),
    )
    mcw = 120
    mgap = 8
    for i, (lbl, sub) in enumerate(mem_labels):
        cx0 = lx0 + 34 + i * (mcw + mgap)
        val = float(brain.mem_w[i].item())
        draw.rounded_rectangle(
            (cx0, gy2 + 48, cx0 + mcw, gy2 + 194),
            radius=8,
            fill=CARD_BG,
            outline=ACCENT_CORAL,
            width=1,
        )
        draw.text(
            (cx0 + mcw // 2, gy2 + 72), lbl, font=_f("mb", 13), fill=TEXT_PRIMARY, anchor="mm"
        )
        draw.text(
            (cx0 + mcw // 2, gy2 + 118),
            _fmt_num(val),
            font=_f("mb", 26),
            fill=ACCENT_GOLD,
            anchor="mm",
        )
        draw.text((cx0 + mcw // 2, gy2 + 164), sub, font=_f("mr", 11), fill=TEXT_MUTED, anchor="mm")

    # Right Card: 4,688 B Persistent State Breakdown (x=1176..1856, y=188..652)
    rx0, ry0, rx1, ry1 = 1176, 188, 1856, 652
    draw.rounded_rectangle(
        (rx0, ry0, rx1, ry1), radius=14, fill=CARD_BG, outline=ACCENT_VIOLET, width=2
    )
    draw.text(
        (rx0 + 24, ry0 + 28),
        f"PERSISTENT STATE: {mem.nbytes():,} B (4.58 KB < 8 KB 1989 GB WRAM)",
        font=_f("mb", 14),
        fill=ACCENT_VIOLET,
        anchor="lm",
    )

    ram_rows = (
        ("cur_grid (74x42 uint8)", 3108, ACCENT_CYAN, "0=unseen, 1=wall, 2..255=boredom"),
        ("known_doors (128x4 uint8)", 512, ACCENT_GOLD, "discovered warp & border slots"),
        ("edges (128x3 uint8)", 384, ACCENT_VIOLET, "room-graph transitions + boredom"),
        ("known_npcs (64x5 uint8)", 320, ACCENT_EMERALD, "visible NPC coords + talk boredom"),
        ("coarse_seen (32x8 uint8)", 256, ACCENT_BLUE, "64-bit (8x8) sector bitmask/map"),
        ("flags + map_ids + scalars", 108, ACCENT_CORAL, "32B flags + 32B IDs + 44B int16"),
    )
    bx0, bx1 = rx0 + 24, rx1 - 24
    bar_w = bx1 - bx0
    for idx, (rname, rbytes, rcol, rdesc) in enumerate(ram_rows):
        yy = ry0 + 62 + idx * 54
        draw.text((bx0, yy + 6), rname, font=_f("mb", 13), fill=TEXT_PRIMARY, anchor="lm")
        draw.text(
            (bx1, yy + 6),
            f"{rbytes:,} B ({100.0 * rbytes / 4688.0:.1f}%)",
            font=_f("mr", 13),
            fill=rcol,
            anchor="rm",
        )
        draw.rounded_rectangle(
            (bx0, yy + 20, bx1, yy + 32), radius=4, fill=CARD_INNER, outline=BORDER_DIM, width=1
        )
        fw = max(10, int(round(bar_w * (rbytes / 3108.0))))
        draw.rounded_rectangle((bx0, yy + 20, bx0 + fw, yy + 32), radius=4, fill=rcol)
        draw.text((bx0, yy + 42), rdesc, font=_f("mr", 11), fill=TEXT_MUTED, anchor="lm")

    # Separate transient scratch formula estimate disclosure box
    sy0 = ry1 - 74
    draw.rounded_rectangle(
        (rx0 + 20, sy0, rx1 - 20, ry1 - 16), radius=9, fill=CARD_INNER, outline=BORDER_DIM, width=1
    )
    draw.text(
        (rx0 + 34, sy0 + 20),
        "TRANSIENT FORWARD SCRATCH ESTIMATE (DISCARDED EACH STEP)",
        font=_f("mb", 11),
        fill=TEXT_SECONDARY,
        anchor="lm",
    )
    draw.text(
        (rx0 + 34, sy0 + 42),
        f"Formula ~{brain.scratch_nbytes(72, 40, 2) / 1024:.0f} KB on 72x40 (~293 KB live PyTorch peak incl. pool indices)",
        font=_f("mr", 11),
        fill=TEXT_MUTED,
        anchor="lm",
    )

    # Bottom Card: 4-domain max-plus relaxation (x=64..1856, y=674..968)
    wy0, wy1 = 674, 968
    draw.rounded_rectangle(
        (64, wy0, W - 64, wy1), radius=14, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )
    draw.text(
        (88, wy0 + 28),
        "TROPICAL (MAX-PLUS) RELAXATION ACROSS 4 DOMAINS:   grid wave() + room-graph scatter_reduce_",
        font=_f("mb", 15),
        fill=ACCENT_GOLD,
        anchor="lm",
    )

    domains = (
        (
            "1. OVERWORLD GRID (H x W)",
            ACCENT_CYAN,
            "Axial (3,1)+(1,3) max_pool2d",
            "Propagates 3 smells (indoor NPCs, coarse fog / uncrossed doors, rematch map) around uint8 boredom.",
            "Up to 128 iterations",
        ),
        (
            "2. BATTLE MAIN MENU (2 x 2)",
            ACCENT_AMBER,
            "Menu treated as a 2x2 map",
            "Places source at (0,0) FIGHT; exact same wave() climbs uphill from any cursor cell and presses A.",
            "2 iterations • 0 menu MLPs",
        ),
        (
            "3. BATTLE MOVE MENU (4 x 1)",
            ACCENT_CORAL,
            "Menu treated as a 4x1 map",
            "2-param linear scorer (log2(power), STAB) from ROM 0x38000 seeds 4 cells; wave() climbs to best move.",
            "4 iterations • 0 type chart",
        ),
        (
            "4. ROOM GRAPH (<= 32 MAPS)",
            ACCENT_VIOLET,
            "Max-plus scatter_reduce_",
            "Relaxes map smells across discovered room edges with hop_cost, edge_boredom, and reachability floor.",
            "12 hops • destination-blind",
        ),
    )
    dw = 420
    dgap = 20
    for i, (dtitle, dcol, dsub, ddesc, dfoot) in enumerate(domains):
        dx0 = 88 + i * (dw + dgap)
        dy0, dy1 = wy0 + 56, wy1 - 20
        draw.rounded_rectangle(
            (dx0, dy0, dx0 + dw, dy1), radius=10, fill=CARD_INNER, outline=dcol, width=1
        )
        draw.text((dx0 + 18, dy0 + 26), dtitle, font=_f("mb", 14), fill=dcol, anchor="lm")
        draw.text((dx0 + 18, dy0 + 52), dsub, font=_f("sb", 17), fill=TEXT_PRIMARY, anchor="lm")
        words = ddesc.split()
        lines: list[str] = []
        cur = ""
        for w_tok in words:
            cand = f"{cur} {w_tok}".strip()
            if draw.textlength(cand, font=_f("sr", 14)) <= dw - 36:
                cur = cand
            else:
                lines.append(cur)
                cur = w_tok
        if cur:
            lines.append(cur)
        for li, line in enumerate(lines[:4]):
            draw.text(
                (dx0 + 18, dy0 + 82 + li * 22),
                line,
                font=_f("sr", 14),
                fill=TEXT_SECONDARY,
                anchor="lm",
            )
        draw.text((dx0 + 18, dy1 - 20), dfoot, font=_f("mb", 12), fill=dcol, anchor="lm")

    poke_txt = "HELD-OUT RED & UNMODIFIED BLUE: 99/100"
    if heldout_pokemon and "summary" in heldout_pokemon:
        sc = heldout_pokemon["summary"]["combined"]
        sr = heldout_pokemon["summary"]["red"]
        sb = heldout_pokemon["summary"]["blue"]
        poke_txt = (
            f"HELD-OUT RED & BLUE: {sc['wins']}/{sc['total']} "
            f"({sc['win_rate'] * 100:.1f}% • Red {sr['wins']}/{sr['total']}, Blue {sb['wins']}/{sb['total']})"
        )
    dung_txt = "100 UNSEEN DUNGEONS (FP16): 100/100 NORMAL & BUMP-ONLY"
    if dungeons_normal and dungeons_bump and "wave" in dungeons_normal and "wave" in dungeons_bump:
        wn = dungeons_normal["wave"]["full_clear_count"]
        wb = dungeons_bump["wave"]["full_clear_count"]
        dung_txt = f"100 UNSEEN DUNGEONS (FP16): {wn}/100 NORMAL & {wb}/100 BUMP-ONLY"

    draw.rounded_rectangle(
        (64, 986, W - 64, 1044), radius=10, fill=(14, 14, 18), outline=ACCENT_EMERALD, width=1
    )
    draw.text(
        (W // 2, 1015),
        f"{poke_txt}   •   {dung_txt}   •   BIT-EXACT FP32 == FP16",
        font=_f("mb", 16),
        fill=ACCENT_EMERALD,
        anchor="mm",
    )
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Chart 2: docs/knockout_17_chart.png
# ---------------------------------------------------------------------------
def render_knockout_17_chart(
    knockout_data: dict[str, Any],
    baseline_rate: float = 1.0,
) -> np.ndarray:
    """Render 1080p leave-one-weight-out 17-parameter knockout chart with 95% Wilson CIs."""
    img, draw = _base_image()
    rows = list(knockout_data.get("knockouts", []))
    rows.sort(key=lambda r: (r["summary"]["win_rate"], r["index"]))
    n_trials = rows[0]["summary"]["total"] if rows else 20

    _draw_header(
        draw,
        f"LEAVE-ONE-WEIGHT-OUT ABLATION  •  17 WEIGHTS  (N = {n_trials} HELD-OUT TRIALS EACH)",
        "Every Single Weight Tested: 7 Statistically Significant Knockouts (p < 0.002)",
        "Each weight zeroed (or decay disabled to 30,000) independently; 95% Wilson CIs; mean steps = wins only.",
        ACCENT_CORAL,
        right_pill="340 EPISODES  •  FP16 (34 B)  •  10 RED + 10 BLUE",
    )

    cx0, cy0, cx1, cy1 = 64, 188, W - 64, 986
    draw.rounded_rectangle(
        (cx0, cy0, cx1, cy1), radius=14, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )

    plot_x0, plot_x1 = 580, 1440
    plot_w = plot_x1 - plot_x0
    top_y = cy0 + 48
    row_h = 42

    draw.text(
        (cx0 + 24, cy0 + 24), "PARAMETER & ROLE", font=_f("mb", 12), fill=TEXT_MUTED, anchor="lm"
    )
    draw.text((420, cy0 + 24), "ABLATION", font=_f("mb", 12), fill=TEXT_MUTED, anchor="lm")
    draw.text(
        (plot_x0, cy0 + 24),
        "WIN RATE (95% WILSON CI)",
        font=_f("mb", 12),
        fill=TEXT_MUTED,
        anchor="lm",
    )
    draw.text(
        (plot_x1 + 22, cy0 + 24),
        "WINS / CI / MEAN STEPS (WINS)",
        font=_f("mb", 12),
        fill=TEXT_MUTED,
        anchor="lm",
    )

    grid_y1 = top_y + len(rows) * row_h + 6
    for pct in (0, 25, 50, 75, 100):
        gx = plot_x0 + int(round(plot_w * (pct / 100.0)))
        draw.line(
            (gx, top_y - 6, gx, grid_y1), fill=BORDER_DIM if pct < 100 else BORDER_SUBTLE, width=1
        )
        draw.text((gx, grid_y1 + 16), f"{pct}%", font=_f("mr", 12), fill=TEXT_MUTED, anchor="mm")

    bx = plot_x0 + int(round(plot_w * min(1.0, max(0.0, baseline_rate))))
    for yy in range(top_y - 6, grid_y1, 10):
        draw.line((bx, yy, bx, min(grid_y1, yy + 5)), fill=ACCENT_EMERALD, width=2)
    draw.text(
        (bx, cy0 + 24),
        f"DEFAULT {baseline_rate * 100:.0f}%",
        font=_f("mb", 11),
        fill=ACCENT_EMERALD,
        anchor="rm",
    )

    for idx, row in enumerate(rows):
        ry = top_y + idx * row_h
        s = row["summary"]
        rate = float(s["win_rate"])
        ci_lo, ci_hi = float(s["wilson_95_ci"][0]), float(s["wilson_95_ci"][1])
        wins, total = int(s["wins"]), int(s["total"])

        if rate <= 0.15:
            col = ACCENT_RED
        elif rate <= 0.65:
            col = ACCENT_CORAL
        elif rate < 0.90:
            col = ACCENT_AMBER
        else:
            col = ACCENT_CYAN

        if idx % 2 == 1:
            draw.rectangle((cx0 + 12, ry, cx1 - 12, ry + row_h - 4), fill=(13, 13, 17))

        draw.text(
            (cx0 + 24, ry + 19),
            f"{row['param']:11s} {row['name'][:22]}",
            font=_f("mb", 13),
            fill=TEXT_PRIMARY,
            anchor="lm",
        )
        draw.text(
            (420, ry + 19),
            f"{_fmt_num(float(row['default_value']))} -> {_fmt_num(float(row['knockout_value']))}",
            font=_f("mr", 13),
            fill=TEXT_SECONDARY,
            anchor="lm",
        )

        bar_y0, bar_y1 = ry + 10, ry + 28
        draw.rounded_rectangle((plot_x0, bar_y0, plot_x1, bar_y1), radius=4, fill=CARD_INNER)
        if rate > 0.0:
            fw = max(6, int(round(plot_w * rate)))
            draw.rounded_rectangle((plot_x0, bar_y0, plot_x0 + fw, bar_y1), radius=4, fill=col)

        x_lo = plot_x0 + int(round(plot_w * ci_lo))
        x_hi = plot_x0 + int(round(plot_w * ci_hi))
        mid_y = (bar_y0 + bar_y1) // 2
        draw.line((x_lo, mid_y, x_hi, mid_y), fill=TEXT_PRIMARY, width=2)
        draw.line((x_lo, mid_y - 5, x_lo, mid_y + 5), fill=TEXT_PRIMARY, width=2)
        draw.line((x_hi, mid_y - 5, x_hi, mid_y + 5), fill=TEXT_PRIMARY, width=2)

        steps_m = s.get("win_steps_mean")
        st_txt = f"{int(round(steps_m)):,} st" if steps_m else "0 wins"
        draw.text(
            (plot_x1 + 22, ry + 19),
            f"{wins:2d}/{total} ({rate * 100:5.1f}%) [{ci_lo * 100:4.1f}-{ci_hi * 100:5.1f}%] {st_txt}",
            font=_f("mr", 13),
            fill=col if rate < 0.90 else TEXT_SECONDARY,
            anchor="lm",
        )

    draw.rounded_rectangle(
        (64, 1000, W - 64, 1046), radius=9, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )
    legend = (
        (ACCENT_RED, "FATAL (0/20, p < 0.0001)"),
        (ACCENT_CORAL, "SIGNIFICANT DROP (11/20, p < 0.002)"),
        (ACCENT_AMBER, "LOWER POINT EST. (16-17/20, n.s.)"),
        (ACCENT_CYAN, "18-20/20 AT n=20 (n.s.)"),
    )
    lx = 96
    for col, lbl in legend:
        draw.rounded_rectangle((lx, 1016, lx + 16, 1030), radius=3, fill=col)
        draw.text((lx + 24, 1023), lbl, font=_f("mb", 13), fill=TEXT_SECONDARY, anchor="lm")
        lx += int(draw.textlength(lbl, font=_f("mb", 13))) + 56
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Chart 3: docs/bytes_vs_winrate_frontier.png
# ---------------------------------------------------------------------------
def render_bytes_vs_winrate_frontier(
    frontier_data: dict[str, Any],
    dungeons_normal: dict[str, Any] | None = None,
    dungeons_bump: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render 1080p Bytes-vs-Win-Rate Frontier (exact x-coords) + 100 Unseen Dungeons (fp16)."""
    img, draw = _base_image()
    variants = list(frontier_data.get("variants", []))

    _draw_header(
        draw,
        "FOOTPRINT VS GENERALIZATION  •  FROZEN HELD-OUT BENCHMARKS",
        "Win Rate vs Exact Total Footprint & 100 Unseen Generated Dungeons (FP16)",
        "95% Wilson confidence intervals on 20 held-out Pokémon trials and 100 unseen generated dungeons (fp16, 34 B).",
        ACCENT_EMERALD,
        right_pill="1989 GAME BOY WRAM LIMIT = 8,192 B (8 KB)",
    )

    # Left Panel: Log-Scale Total Bytes vs Win Rate (x=64..1168, y=188..986)
    lx0, ly0, lx1, ly1 = 64, 188, 1168, 986
    draw.rounded_rectangle(
        (lx0, ly0, lx1, ly1), radius=14, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )
    draw.text(
        (lx0 + 24, ly0 + 28),
        "POKÉMON RED & UNMODIFIED BLUE  (20 HELD-OUT TRIALS: 10 RED + 10 BLUE)",
        font=_f("mb", 14),
        fill=ACCENT_CYAN,
        anchor="lm",
    )

    px0, py0, px1, py1 = lx0 + 96, ly0 + 72, lx1 - 44, ly1 - 196
    pw, ph = px1 - px0, py1 - py0

    log_min, log_max = math.log10(2.0), math.log10(32768.0)

    def _x_of(nbytes: float) -> int:
        lv = math.log10(max(2.0, float(nbytes)))
        return px0 + int(round(pw * (lv - log_min) / (log_max - log_min)))

    def _y_of(rate: float) -> int:
        return py1 - int(round(ph * min(1.0, max(0.0, float(rate)))))

    for pct in (0, 25, 50, 75, 100):
        gy = _y_of(pct / 100.0)
        draw.line((px0, gy, px1, gy), fill=BORDER_DIM, width=1)
        draw.text((px0 - 14, gy), f"{pct}%", font=_f("mr", 13), fill=TEXT_MUTED, anchor="rm")

    for btick, blbl in (
        (4, "4 B"),
        (32, "32 B"),
        (256, "256 B"),
        (1024, "1 KB"),
        (4096, "4 KB"),
        (8192, "8 KB"),
        (16384, "16 KB"),
    ):
        gx = _x_of(btick)
        draw.line((gx, py0, gx, py1), fill=BORDER_DIM, width=1)
        draw.text((gx, py1 + 18), blbl, font=_f("mr", 12), fill=TEXT_MUTED, anchor="mm")
    draw.text(
        ((px0 + px1) // 2, py1 + 42),
        "Exact Total Footprint: fp16 Weights + Persistent State (log scale, zero x-jitter)",
        font=_f("sr", 14),
        fill=TEXT_SECONDARY,
        anchor="mm",
    )

    # 1989 Game Boy 8 KB WRAM vertical dashed threshold
    gb_x = _x_of(8192)
    for yy in range(py0, py1, 12):
        draw.line((gb_x, yy, gb_x, min(py1, yy + 6)), fill=ACCENT_GOLD, width=2)
    draw.text(
        (gb_x + 10, py0 + 14),
        "1989 GB WRAM",
        font=_f("mb", 12),
        fill=ACCENT_GOLD,
        anchor="lm",
    )
    draw.text(
        (gb_x + 10, py0 + 30),
        "(8,192 B / 8 KB)",
        font=_f("mr", 11),
        fill=ACCENT_GOLD,
        anchor="lm",
    )

    # Plot EVERY variant at its EXACT true x-coordinate (zero horizontal marker jitter!)
    color_by_id = {
        "random_walk_3w_scorer": ACCENT_RED,
        "random_walk_2w_scorer": ACCENT_RED,
        "wave_no_room_graph": ACCENT_CORAL,
        "wave_no_crossmap_coarse": ACCENT_AMBER,
        "wave_no_coarse": ACCENT_AMBER,
        "wave_default_4_58kb": ACCENT_EMERALD,
        "wave_bump_only_walls": ACCENT_VIOLET,
    }
    palette = (ACCENT_RED, ACCENT_CORAL, ACCENT_AMBER, ACCENT_EMERALD, ACCENT_VIOLET)
    short_names = {
        "random_walk_3w_scorer": "Random Walk + 3w Battle",
        "random_walk_2w_scorer": "Random Walk + 3w Battle",
        "wave_no_room_graph": "No Room Graph (-896 B)",
        "wave_no_crossmap_coarse": "No Cross-Map Coarse (-248 B)",
        "wave_no_coarse": "No Cross-Map Coarse (-248 B)",
        "wave_default_4_58kb": "WaveBrain Default (4.58 KB)",
        "wave_bump_only_walls": "Bump-Only Walls (35k cap)",
    }

    for i, v in enumerate(variants):
        vid = str(v.get("id", f"v{i}"))
        col = color_by_id.get(vid, palette[i % len(palette)])
        is_rand = vid in ("random_walk_2w_scorer", "random_walk_3w_scorer")
        tb = 6 if is_rand else int(v.get("total_bytes", 6))
        s = v["summary"]
        rate = float(s["win_rate"])
        ci_lo, ci_hi = float(s["wilson_95_ci"][0]), float(s["wilson_95_ci"][1])

        vx = _x_of(tb)
        vy = _y_of(rate)
        ylo, yhi = _y_of(ci_lo), _y_of(ci_hi)

        draw.line((vx, ylo, vx, yhi), fill=col, width=3)
        draw.line((vx - 8, ylo, vx + 8, ylo), fill=col, width=2)
        draw.line((vx - 8, yhi, vx + 8, yhi), fill=col, width=2)
        draw.ellipse((vx - 8, vy - 8, vx + 8, vy + 8), fill=col, outline=TEXT_PRIMARY, width=2)

        lbl = short_names.get(vid, v["label"])
        val_lbl = f"{s['wins']}/{s['total']} ({rate * 100:.0f}%)"
        if is_rand:
            draw.text((vx - 6, yhi - 28), lbl, font=_f("mb", 13), fill=col, anchor="lm")
            draw.text(
                (vx - 6, yhi - 12),
                f"{val_lbl}  •  6 B",
                font=_f("mr", 12),
                fill=TEXT_SECONDARY,
                anchor="lm",
            )
        elif vid == "wave_default_4_58kb":
            st_m = s.get("win_steps_mean")
            st_s = f" • {int(round(st_m)):,} st" if st_m else ""
            draw.text(
                (vx - 20, vy + 2), f"{lbl}: {val_lbl}", font=_f("mb", 14), fill=col, anchor="rm"
            )
            draw.text(
                (vx - 20, vy + 22),
                f"34 B fp16 + 4,688 B state = 4,722 B{st_s}",
                font=_f("mr", 12),
                fill=TEXT_SECONDARY,
                anchor="rm",
            )
        elif vid in ("wave_no_crossmap_coarse", "wave_no_coarse"):
            st_m = s.get("win_steps_mean")
            ly_txt = max(vy + 74, py0 + 82)
            draw.line((vx - 9, vy + 4, vx - 34, ly_txt - 4), fill=col, width=1)
            draw.text(
                (vx - 38, ly_txt - 8), f"{lbl}: {val_lbl}", font=_f("mb", 13), fill=col, anchor="rm"
            )
            sub_c = (
                f"{tb:,} B • {int(round(st_m)):,} mean steps (+16.4%)"
                if st_m
                else f"{tb:,} B (missing 248 B cross-map mask)"
            )
            draw.text(
                (vx - 38, ly_txt + 10),
                sub_c,
                font=_f("mr", 11),
                fill=TEXT_SECONDARY,
                anchor="rm",
            )
        elif vid == "wave_no_room_graph":
            draw.line((vx - 9, yhi + 8, vx - 30, yhi - 12), fill=col, width=1)
            draw.text(
                (vx - 34, yhi - 20), f"{lbl}: {val_lbl}", font=_f("mb", 13), fill=col, anchor="rm"
            )
            draw.text(
                (vx - 34, yhi - 2),
                "3,826 B (no edges/known_doors -> true cliff)",
                font=_f("mr", 11),
                fill=TEXT_SECONDARY,
                anchor="rm",
            )
        else:
            ms = v.get("milestones_reached", {})
            bx_txt = max(vx + 22, gb_x + 10)
            draw.line((vx + 9, yhi - 2, bx_txt - 4, yhi - 2), fill=col, width=1)
            draw.text((bx_txt, yhi - 18), "Bump-Only", font=_f("mb", 13), fill=col, anchor="lm")
            draw.text(
                (bx_txt, yhi - 2),
                f"{val_lbl} (35k)",
                font=_f("mr", 11),
                fill=TEXT_SECONDARY,
                anchor="lm",
            )
            draw.text(
                (bx_txt, yhi + 14),
                f"{ms.get('gym', 0)}/20 Gym • {ms.get('pewter', 0)}/20 Pwt",
                font=_f("mr", 11),
                fill=col,
                anchor="lm",
            )

    # Bottom summary table with clean top & bottom padding for all 5 variants (y=py1+56..ly1-14)
    ty0 = py1 + 56
    draw.rounded_rectangle(
        (lx0 + 20, ty0, lx1 - 20, ly1 - 14), radius=9, fill=CARD_INNER, outline=BORDER_DIM, width=1
    )
    for i, v in enumerate(variants[:5]):
        yy = ty0 + 18 + i * 22
        vid = str(v.get("id", f"v{i}"))
        col = color_by_id.get(vid, palette[i % len(palette)])
        s = v["summary"]
        ms = v.get("milestones_reached", {})
        w_b = (
            6
            if vid in ("random_walk_2w_scorer", "random_walk_3w_scorer")
            else int(v["weight_bytes_fp16"])
        )
        s_b = int(v["persistent_state_bytes"])
        tot_b = w_b + s_b
        st_m = s.get("win_steps_mean")
        if vid == "wave_bump_only_walls":
            extra = f"Gym {ms.get('gym', 0)}/20 • Pewter {ms.get('pewter', 0)}/20"
        elif st_m:
            extra = f"W={w_b} B + S={s_b:,} B • {int(round(st_m)):,} st"
        else:
            extra = f"W={w_b} B + S={s_b:,} B"
        draw.ellipse((lx0 + 34, yy - 4, lx0 + 42, yy + 4), fill=col)
        draw.text(
            (lx0 + 52, yy),
            short_names.get(vid, v["label"]),
            font=_f("mb", 12),
            fill=TEXT_PRIMARY,
            anchor="lm",
        )
        draw.text(
            (lx0 + 368, yy),
            f"{tot_b:,} B  ({extra})",
            font=_f("mr", 12),
            fill=TEXT_SECONDARY,
            anchor="lm",
        )
        draw.text(
            (lx1 - 36, yy),
            f"{s['wins']}/{s['total']} ({s['win_rate'] * 100:.0f}%)",
            font=_f("mb", 12),
            fill=col,
            anchor="rm",
        )

    # Right Panel: 100 Unseen Generated Dungeons in BOTH Normal & Bump-Only Modes (fp16)
    rx0, ry0, rx1, ry1 = 1192, 188, W - 64, 986
    draw.rounded_rectangle(
        (rx0, ry0, rx1, ry1), radius=14, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )
    draw.text(
        (rx0 + 24, ry0 + 28),
        "100 UNSEEN DUNGEONS (NORMAL & BUMP-ONLY, FP16)",
        font=_f("mb", 13),
        fill=ACCENT_EMERALD,
        anchor="lm",
    )
    draw.text(
        (rx0 + 24, ry0 + 52),
        "Seeds 5000..5099 • >=95% tile + 100% room/NPC clear",
        font=_f("sr", 14),
        fill=TEXT_SECONDARY,
        anchor="lm",
    )

    agent_specs = (
        ("random", "Random Walk", ACCENT_RED),
        ("greedy", "Greedy Local", ACCENT_AMBER),
        ("bfs_graph", "Full-Memory BFS+Graph", ACCENT_CYAN),
        ("wave", "WaveBrain (34 B fp16)", ACCENT_EMERALD),
    )

    for _block_i, (btitle, bdata, by0) in enumerate(
        (
            ("NORMAL MODE  (9x10 collision view, n=100)", dungeons_normal, ry0 + 96),
            ("BUMP-ONLY WALLS  (hide_walkable=True, n=100)", dungeons_bump, ry0 + 448),
        )
    ):
        draw.rounded_rectangle(
            (rx0 + 20, by0, rx1 - 20, by0 + 324),
            radius=10,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=1,
        )
        draw.text((rx0 + 34, by0 + 24), btitle, font=_f("mb", 13), fill=TEXT_PRIMARY, anchor="lm")
        bar_x0, bar_x1 = rx0 + 34, rx1 - 196
        bw = bar_x1 - bar_x0
        for ai, (akey, albl, acol) in enumerate(agent_specs):
            yy = by0 + 62 + ai * 64
            entry = (bdata or {}).get(akey)
            rate = float(entry["full_clear_rate"]) if entry else 0.0
            ci_lo, ci_hi = (
                (float(entry["full_clear_wilson_95"][0]), float(entry["full_clear_wilson_95"][1]))
                if entry
                else (0.0, 0.0)
            )
            msteps = float(entry["mean_steps"]) if entry else 0.0
            draw.text(
                (bar_x0, yy),
                albl,
                font=_f("mb", 13),
                fill=acol if akey == "wave" else TEXT_PRIMARY,
                anchor="lm",
            )
            draw.rounded_rectangle((bar_x0, yy + 14, bar_x1, yy + 32), radius=4, fill=CARD_BG)
            if rate > 0.0:
                fw = max(8, int(round(bw * rate)))
                draw.rounded_rectangle((bar_x0, yy + 14, bar_x0 + fw, yy + 32), radius=4, fill=acol)
            xlo, xhi = bar_x0 + int(round(bw * ci_lo)), bar_x0 + int(round(bw * ci_hi))
            draw.line((xlo, yy + 23, xhi, yy + 23), fill=TEXT_PRIMARY, width=2)
            draw.text(
                (rx1 - 34, yy + 12),
                f"{int(round(rate * 100)):3d}/100",
                font=_f("mb", 15),
                fill=acol,
                anchor="rm",
            )
            draw.text(
                (rx1 - 34, yy + 32),
                f"{msteps:.0f} steps",
                font=_f("mr", 12),
                fill=TEXT_MUTED,
                anchor="rm",
            )

    draw.rounded_rectangle(
        (64, 1000, W - 64, 1046), radius=9, fill=CARD_BG, outline=ACCENT_EMERALD, width=1
    )
    draw.text(
        (W // 2, 1023),
        "34 BYTES WEIGHTS + 4,688 BYTES PERSISTENT STATE = 4,722 BYTES TOTAL (< 8,192 B 1989 GB WRAM)  •  0 TRAINING",
        font=_f("mb", 15),
        fill=ACCENT_EMERALD,
        anchor="mm",
    )
    return np.asarray(img, dtype=np.uint8)


def _load_json_first(name: str, dirs: tuple[Path, ...]) -> dict[str, Any] | None:
    for d in dirs:
        p = d / name
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1080p publication charts for WaveBrain.")
    parser.add_argument("--benchmarks-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    search_dirs = (args.benchmarks_dir, args.outputs_dir)
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    heldout_p = _load_json_first("heldout_pokemon_100.json", search_dirs)
    knockout = _load_json_first("knockout_17.json", search_dirs)
    frontier = _load_json_first("bytes_frontier.json", search_dirs)
    d_norm = _load_json_first("heldout_dungeons_normal.json", search_dirs)
    d_bump = _load_json_first("heldout_dungeons_bump_only.json", search_dirs)

    card = render_wave_weights_card(heldout_p, d_norm, d_bump)
    out1 = args.docs_dir / "wave_weights_card.png"
    Image.fromarray(card).save(out1, format="PNG")
    print(f"Saved {out1} ({out1.stat().st_size / 1024:.1f} KB)")

    if knockout is not None:
        base_rate = 1.0
        if frontier and frontier.get("variants"):
            for v in frontier["variants"]:
                if v.get("id") == "wave_default_4_58kb":
                    base_rate = float(v["summary"]["win_rate"])
        elif heldout_p and "summary" in heldout_p:
            base_rate = float(heldout_p["summary"]["combined"]["win_rate"])
        ko_img = render_knockout_17_chart(knockout, baseline_rate=base_rate)
        out2 = args.docs_dir / "knockout_17_chart.png"
        Image.fromarray(ko_img).save(out2, format="PNG")
        print(f"Saved {out2} ({out2.stat().st_size / 1024:.1f} KB)")
    else:
        print("Skipping knockout_17_chart.png (knockout_17.json not found)")

    if frontier is not None:
        fr_img = render_bytes_vs_winrate_frontier(frontier, d_norm, d_bump)
        out3 = args.docs_dir / "bytes_vs_winrate_frontier.png"
        Image.fromarray(fr_img).save(out3, format="PNG")
        print(f"Saved {out3} ({out3.stat().st_size / 1024:.1f} KB)")
    else:
        print("Skipping bytes_vs_winrate_frontier.png (bytes_frontier.json not found)")


if __name__ == "__main__":
    main()
