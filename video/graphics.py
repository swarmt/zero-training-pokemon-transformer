"""3Blue1Brown / Peter Whidden-style 1080p dark-mode motion graphics & subtitle overlay engine.

Shares the exact visual system (#0D1117 / #161B22 / #30363D / cyan #22D3EE / amber #FBBF24 /
emerald #34D399) and typography (FiraSans / FiraMono / DejaVuSans) of ``viz/visualizer.py`` so
cuts between live 1080p gameplay and explainer cards feel completely seamless.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator
from functools import lru_cache
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from viz.visualizer import (
    ACCENT_AMBER,
    ACCENT_AMBER_BG,
    ACCENT_BLUE,
    ACCENT_CORAL,
    ACCENT_CYAN,
    ACCENT_CYAN_BG,
    ACCENT_CYAN_SOFT,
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
    UNREACHED_COLOR,
    WALL_BORDER,
    WALL_COLOR,
    WAVE_CMAP_LUT,
    _MONO_BOLD_CANDIDATES,
    _MONO_REG_CANDIDATES,
    _SANS_BOLD_CANDIDATES,
    _SANS_REG_CANDIDATES,
    _find_font_path,
    _load_font,
)

WIDTH = 1920
HEIGHT = 1080

ACCENT_RED = (248, 113, 113)      # #F87171
ACCENT_RED_BG = (58, 22, 26)      # #3A161A
ACCENT_VIOLET = (167, 139, 250)   # #A78BFA
ACCENT_VIOLET_BG = (38, 28, 66)   # #261C42
ACCENT_EMERALD_BG = (14, 46, 38)  # #0E2E26

GRAPHIC_IDS: tuple[str, ...] = (
    "card_contrast",
    "card_papers",
    "card_token_anatomy",
    "card_attention_math",
    "card_wram_memory_map",
    "card_audit_before_after",
    "card_compression",
    "card_battle_mlp_diagram",
    "card_honest_verdict",
    "card_part2_teaser",
)


# ---------------------------------------------------------------------------
# Easing & Color Blending Helpers
# ---------------------------------------------------------------------------
def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def _ease_out_cubic(x: float) -> float:
    u = _clamp01(x)
    return 1.0 - (1.0 - u) ** 3


def _ease_in_out(x: float) -> float:
    u = _clamp01(x)
    return u * u * (3.0 - 2.0 * u)


def _stage(sec: float, start: float, duration: float) -> float:
    if duration <= 1e-6:
        return 1.0 if sec >= start else 0.0
    return _ease_out_cubic((sec - start) / duration)


def _lerp_color(
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    u = _clamp01(t)
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * u)),
        int(round(c0[1] + (c1[1] - c0[1]) * u)),
        int(round(c0[2] + (c1[2] - c0[2]) * u)),
    )


def _fade(color: tuple[int, int, int], alpha: float, bg: tuple[int, int, int] = CARD_BG) -> tuple[int, int, int]:
    return _lerp_color(bg, color, alpha)


# ---------------------------------------------------------------------------
# Cached Fonts & Base Background
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _font_paths() -> tuple[str | None, str | None, str | None, str | None]:
    sb = _find_font_path(_SANS_BOLD_CANDIDATES)
    sr = _find_font_path(_SANS_REG_CANDIDATES) or sb
    mb = _find_font_path(_MONO_BOLD_CANDIDATES) or sb
    mr = _find_font_path(_MONO_REG_CANDIDATES) or mb
    return sb, sr, mb, mr


@lru_cache(maxsize=64)
def _font(family: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    sb, sr, mb, mr = _font_paths()
    path = {"sb": sb, "sr": sr, "mb": mb, "mr": mr}[family]
    return _load_font(path, size)


@lru_cache(maxsize=1)
def _base_bg_canvas() -> np.ndarray:
    """Pre-render the 1920x1080 #0D1117 micro-dot technical background once."""
    arr = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    arr[:, :] = BG_DARK
    arr[14::28, 14::28] = (24, 31, 42)
    # Subtle radial vignette brightening slightly in the center
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    # Subtle outer architectural frame line
    draw.rounded_rectangle((28, 22, WIDTH - 28, HEIGHT - 22), radius=16, outline=(28, 35, 46), width=1)
    return np.array(img, dtype=np.uint8)


def _draw_header(
    draw: ImageDraw.ImageDraw,
    kicker: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    a_intro: float,
) -> None:
    """Draw a cohesive 3Blue1Brown-style card header at the top of a graphic slide."""
    dy = int(round((1.0 - a_intro) * 14))
    kx = 96
    ky = 104 + dy
    if kicker:
        draw.rounded_rectangle(
            (kx, ky - 14, kx + int(draw.textlength(kicker, font=_font("mb", 14))) + 24, ky + 14),
            radius=6,
            fill=_fade(_lerp_color(BG_DARK, accent, 0.16), a_intro, BG_DARK),
            outline=_fade(accent, a_intro, BG_DARK),
            width=1,
        )
        draw.text((kx + 12, ky), kicker, font=_font("mb", 14), fill=_fade(accent, a_intro, BG_DARK), anchor="lm")

    draw.text(
        (kx, 152 + dy),
        title,
        font=_font("sb", 44),
        fill=_fade(TEXT_PRIMARY, a_intro, BG_DARK),
        anchor="lm",
    )
    if subtitle:
        draw.text(
            (kx, 196 + dy),
            subtitle,
            font=_font("sr", 22),
            fill=_fade(TEXT_SECONDARY, a_intro, BG_DARK),
            anchor="lm",
        )
    # Clean horizontal accent rule
    rule_w = int(round(1728 * a_intro))
    if rule_w > 4:
        draw.line((kx, 224, kx + rule_w, 224), fill=BORDER_SUBTLE, width=1)
        draw.line((kx, 224, kx + min(rule_w, 220), 224), fill=accent, width=3)


def _draw_wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    max_w: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    line_h: int,
) -> int:
    """Wrap text cleanly within ``max_w`` pixels and return the final y coordinate."""
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    cy = y
    for ln in lines:
        draw.text((x, cy), ln, font=font, fill=fill, anchor="lt")
        cy += line_h
    return cy


# ---------------------------------------------------------------------------
# Card 1: card_contrast — Peter Whidden RL vs Weight-Space Programming
# ---------------------------------------------------------------------------
def _render_card_contrast(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.55)
    _draw_header(
        draw,
        "TWO COMPLETELY DIFFERENT PARADIGMS",
        "Two Completely Different Paradigms",
        "RL learns from raw pixels with zero prior rules — genuinely hard. WSP compiles known rules into weights.",
        ACCENT_CYAN,
        a_hdr,
    )

    # Left Card: Peter Whidden (2023)
    a_left = _stage(sec, 0.35, 0.65)
    lx0, ly0, lx1, ly1 = 96, 268, 916, 874
    ldy = int(round((1.0 - a_left) * 24))
    draw.rounded_rectangle(
        (lx0, ly0 + ldy, lx1, ly1 + ldy),
        radius=16,
        fill=_fade(CARD_BG, a_left, BG_DARK),
        outline=_fade(ACCENT_CORAL, a_left * 0.65, BG_DARK),
        width=2,
    )
    draw.rounded_rectangle(
        (lx0 + 28, ly0 + 26 + ldy, lx0 + 296, ly0 + 58 + ldy),
        radius=8,
        fill=_fade(ACCENT_AMBER_BG, a_left),
        outline=_fade(ACCENT_CORAL, a_left),
        width=1,
    )
    draw.text((lx0 + 162, ly0 + 42 + ldy), "REINFORCEMENT LEARNING", font=_font("mb", 15), fill=_fade(ACCENT_CORAL, a_left), anchor="mm")
    draw.text((lx0 + 28, ly0 + 92 + ldy), "Peter Whidden (2023)", font=_font("sb", 32), fill=_fade(TEXT_PRIMARY, a_left), anchor="lm")
    draw.text((lx0 + 28, ly0 + 128 + ldy), "PWhiddy/PokemonRedExperiments  •  10M+ views", font=_font("mr", 17), fill=_fade(TEXT_SECONDARY, a_left), anchor="lm")

    # Big animated stat: 50,000+ hrs
    a_lstat = _stage(sec, 0.85, 1.1)
    hrs_val = int(round(50000 * a_lstat))
    draw.rounded_rectangle(
        (lx0 + 28, ly0 + 164 + ldy, lx1 - 28, ly0 + 290 + ldy),
        radius=12,
        fill=_fade(CARD_INNER, a_left),
        outline=_fade(BORDER_DIM, a_left),
        width=1,
    )
    draw.text((lx0 + 52, ly0 + 194 + ldy), "SIMULATED GAMEPLAY TRAINING", font=_font("mb", 13), fill=_fade(TEXT_MUTED, a_left), anchor="lm")
    draw.text((lx0 + 52, ly0 + 244 + ldy), f"{hrs_val:,}+ hours", font=_font("mb", 48), fill=_fade(ACCENT_AMBER, a_left), anchor="lm")

    left_rows = [
        ("INPUT", "Raw 160×144 Game Boy pixels"),
        ("ALGORITHM", "PPO policy gradient optimization"),
        ("SCOPE", "General — learns exploration & vision"),
        ("HARD PART", "Discovers everything from scratch via reward"),
    ]
    for idx, (k, v) in enumerate(left_rows):
        ar = _stage(sec, 1.15 + idx * 0.25, 0.45)
        ry = ly0 + 332 + idx * 66 + ldy
        draw.line((lx0 + 28, ry - 20, lx1 - 28, ry - 20), fill=_fade(BORDER_DIM, ar), width=1)
        draw.text((lx0 + 36, ry + 6), k, font=_font("mb", 14), fill=_fade(TEXT_MUTED, ar), anchor="lm")
        draw.text((lx0 + 230, ry + 6), v, font=_font("sr", 20), fill=_fade(TEXT_PRIMARY, ar), anchor="lm")

    # Right Card: This Experiment
    a_right = _stage(sec, 0.70, 0.65)
    rx0, ry0, rx1, ry1 = 1004, 268, 1824, 874
    rdy = int(round((1.0 - a_right) * 24))
    draw.rounded_rectangle(
        (rx0, ry0 + rdy, rx1, ry1 + rdy),
        radius=16,
        fill=_fade(CARD_BG, a_right, BG_DARK),
        outline=_fade(ACCENT_CYAN, a_right * 0.85, BG_DARK),
        width=2,
    )
    draw.rounded_rectangle(
        (rx0 + 28, ry0 + 26 + rdy, rx0 + 324, ry0 + 58 + rdy),
        radius=8,
        fill=_fade(ACCENT_CYAN_BG, a_right),
        outline=_fade(ACCENT_CYAN, a_right),
        width=1,
    )
    draw.text((rx0 + 176, ry0 + 42 + rdy), "WEIGHT-SPACE PROGRAMMING", font=_font("mb", 15), fill=_fade(ACCENT_CYAN, a_right), anchor="mm")
    draw.text((rx0 + 28, ry0 + 92 + rdy), "This Experiment (Zero Training)", font=_font("sb", 32), fill=_fade(TEXT_PRIMARY, a_right), anchor="lm")
    draw.text((rx0 + 28, ry0 + 128 + rdy), "Hand-written PyTorch weights  •  requires_grad=False", font=_font("mr", 17), fill=_fade(TEXT_SECONDARY, a_right), anchor="lm")

    # Big stat: 0.00 hours / 659 params
    draw.rounded_rectangle(
        (rx0 + 28, ry0 + 164 + rdy, rx1 - 28, ly0 + 290 + rdy),
        radius=12,
        fill=_fade(CARD_INNER, a_right),
        outline=_fade(ACCENT_CYAN, a_right * 0.45),
        width=1,
    )
    draw.text((rx0 + 52, ry0 + 194 + rdy), "TRAINING TIME  •  TOTAL MODEL SIZE", font=_font("mb", 13), fill=_fade(TEXT_MUTED, a_right), anchor="lm")
    draw.text((rx0 + 52, ry0 + 244 + rdy), "0.00 hrs", font=_font("mb", 48), fill=_fade(ACCENT_EMERALD, a_right), anchor="lm")
    draw.text((rx0 + 332, ry0 + 244 + rdy), "659 params", font=_font("mb", 42), fill=_fade(ACCENT_CYAN, a_right), anchor="lm")
    draw.text((rx1 - 52, ry0 + 246 + rdy), "2.57 KB", font=_font("mb", 24), fill=_fade(ACCENT_GOLD, a_right), anchor="rm")

    right_rows = [
        ("INPUT", "Clean Game Boy WRAM (read-only)"),
        ("ARCHITECTURE", "394-param MQA Transformer + 265-param MLP"),
        ("SCOPE", "Narrow — compiles known BFS & type rules"),
        ("GRADIENT STEPS", "0  (174 non-zero weights compiled by hand)"),
    ]
    for idx, (k, v) in enumerate(right_rows):
        ar = _stage(sec, 1.55 + idx * 0.25, 0.45)
        ry = ry0 + 332 + idx * 66 + rdy
        draw.line((rx0 + 28, ry - 20, rx1 - 28, ry - 20), fill=_fade(BORDER_DIM, ar), width=1)
        draw.text((rx0 + 36, ry + 6), k, font=_font("mb", 14), fill=_fade(TEXT_MUTED, ar), anchor="lm")
        vcol = ACCENT_EMERALD if idx == 3 else TEXT_PRIMARY
        draw.text((rx0 + 230, ry + 6), v, font=_font("sr", 20), fill=_fade(vcol, ar), anchor="lm")

    # Neutral divider dot (no "VS" dunking)
    a_vs = _stage(sec, 0.95, 0.45)
    if a_vs > 0.05:
        vcx, vcy = WIDTH // 2, 570
        draw.line((vcx, 310, vcx, 830), fill=_fade(BORDER_DIM, a_vs, BG_DARK), width=1)
        r = int(round(6 * a_vs))
        draw.ellipse((vcx - r, vcy - r, vcx + r, vcy + r), fill=_fade(BORDER_SUBTLE, a_vs, BG_DARK))

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 2: card_papers — Academic Lineage Timeline
# ---------------------------------------------------------------------------
def _render_card_papers(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.50)
    _draw_header(
        draw,
        "THE RESEARCH LINEAGE",
        "Weight-Space Programming & Looped Transformers",
        "Compiling exact algorithms directly into transformer attention and FFN matrices — no training required.",
        ACCENT_CYAN,
        a_hdr,
    )

    papers = [
        (
            "ICML 2021",
            "Weiss, Goldberg & Yahav",
            "Thinking Like Transformers (RASP)",
            "Showed that self-attention + MLP layers form a clean human-readable programming language.",
            ACCENT_CYAN_SOFT,
            False,
        ),
        (
            "NeurIPS 2023",
            "Lindner, Kramár, Farquhar, Rahtz, McGrath & Mikulik (DeepMind)",
            "Tracr: Compiled Transformers as a Laboratory for Interpretability",
            "Built a compiler that turns RASP programs directly into exact transformer weight matrices.",
            ACCENT_CYAN_SOFT,
            False,
        ),
        (
            "ICML 2023",
            "Giannou, Rajput, Sohn, Lee, Lee & Papailiopoulos",
            "Looped Transformers as Programmable Computers",
            "Proved a single weight-tied transformer block looped T times acts as a programmable CPU.",
            ACCENT_VIOLET,
            False,
        ),
        (
            "LoopedWSP",
            "Elsayed, Heakl, Shaker, Khan & Khan  (mbzuai-oryx/LoopedWSP)",
            "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning",
            "Single hand-written looped block executes BFS on 30×30 / 60×60 / 100×100 mazes at 100% accuracy.",
            ACCENT_AMBER,
            False,
        ),
        (
            "THIS VIDEO",
            "A neat application of LoopedWSP  •  659 Dense Parameters (174 Non-Zero, 2.57 KB)",
            "Zero-Training Looped BFS Transformer (394) + Gen 1 Battle MLP (265)",
            "A neat application: LoopedWSP on Pokémon Red (659 params, Pallet Town → Brock).",
            ACCENT_EMERALD,
            True,
        ),
    ]

    rail_x = 152
    top_y = 266
    step_y = 122
    card_h = 104

    # Animated vertical timeline rail
    a_rail = _stage(sec, 0.25, 1.8)
    rail_end = top_y + int(round((len(papers) - 1) * step_y * a_rail)) + card_h // 2
    draw.line((rail_x, top_y + card_h // 2, rail_x, rail_end), fill=BORDER_SUBTLE, width=3)

    for idx, (tag, authors, title, desc, accent, is_hero) in enumerate(papers):
        a = _stage(sec, 0.35 + idx * 0.42, 0.55)
        if a <= 0.01:
            continue
        cy = top_y + idx * step_y
        mid_y = cy + card_h // 2
        dx = int(round((1.0 - a) * 28))

        # Timeline node circle
        nr = 11 if is_hero else 8
        draw.ellipse(
            (rail_x - nr, mid_y - nr, rail_x + nr, mid_y + nr),
            fill=_fade(accent, a, BG_DARK),
            outline=_fade(TEXT_PRIMARY if is_hero else BG_DARK, a, BG_DARK),
            width=2,
        )
        draw.line((rail_x + nr + 2, mid_y, 204 + dx, mid_y), fill=_fade(accent, a * 0.6, BG_DARK), width=2)

        # Paper card
        cx0, cx1 = 204 + dx, 1824
        card_fill = (16, 32, 34) if is_hero else CARD_BG
        card_out = accent if is_hero else BORDER_SUBTLE
        draw.rounded_rectangle(
            (cx0, cy, cx1, cy + card_h),
            radius=12,
            fill=_fade(card_fill, a, BG_DARK),
            outline=_fade(card_out, a, BG_DARK),
            width=2 if is_hero else 1,
        )

        # Left year/tag pill
        px0, px1 = cx0 + 20, cx0 + 168
        draw.rounded_rectangle(
            (px0, cy + 28, px1, cy + card_h - 28),
            radius=8,
            fill=_fade(_lerp_color(CARD_INNER, accent, 0.18), a, card_fill),
            outline=_fade(accent, a, card_fill),
            width=1,
        )
        draw.text(((px0 + px1) // 2, mid_y), tag, font=_font("mb", 16), fill=_fade(accent, a, card_fill), anchor="mm")

        # Title, authors, summary
        tx = px1 + 24
        draw.text((tx, cy + 24), title, font=_font("sb", 22 if is_hero else 21), fill=_fade(TEXT_PRIMARY, a, card_fill), anchor="lm")
        draw.text((tx, cy + 54), authors, font=_font("mr", 15), fill=_fade(accent if is_hero else TEXT_SECONDARY, a, card_fill), anchor="lm")
        draw.text((tx, cy + 80), desc, font=_font("sr", 16), fill=_fade(TEXT_SECONDARY, a, card_fill), anchor="lm")

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 3: card_attention_math — 4-Head Q·K Routing + Looped Water Flood
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _mini_maze_bfs() -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], tuple[int, int], tuple[int, int]]:
    """Precompute a crisp 6x6 mini-maze for the water-flood animation."""
    H, W = 6, 6
    walk = np.ones((H, W), dtype=bool)
    walk[1:5, 2] = False
    walk[1:4, 4] = False
    walk[3, 4] = True
    player_xy = (0, 5)
    goal_xy = (5, 0)

    dist = np.full((H, W), -1, dtype=np.int32)
    q: deque[tuple[int, int]] = deque([goal_xy])
    dist[goal_xy[1], goal_xy[0]] = 0
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and walk[ny, nx] and dist[ny, nx] == -1:
                dist[ny, nx] = dist[y, x] + 1
                q.append((nx, ny))

    path = [player_xy]
    cx, cy = player_xy
    while (cx, cy) != goal_xy:
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < W and 0 <= ny < H and dist[ny, nx] == dist[cy, cx] - 1:
                path.append((nx, ny))
                cx, cy = nx, ny
                break
        else:
            break
    return walk, dist, path, player_xy, goal_xy


def _render_card_attention_math(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "INSIDE THE 394-PARAMETER TRANSFORMER",
        "Self-Attention as a 4-Neighbor Graph + ReLU Water Flood",
        "No convolutions. No graph library. Pure matrix multiplication (Q · K^T) and a 4-neuron ReLU loop.",
        ACCENT_CYAN,
        a_hdr,
    )

    # -----------------------------------------------------------------------
    # Left Panel: 5x5 Grid + 4 Directional Attention Heads + OOB Sink
    # -----------------------------------------------------------------------
    lx0, ly0, lx1, ly1 = 96, 256, 944, 886
    a_l = _stage(sec, 0.25, 0.55)
    draw.rounded_rectangle((lx0, ly0, lx1, ly1), radius=14, fill=_fade(CARD_BG, a_l, BG_DARK), outline=_fade(BORDER_SUBTLE, a_l, BG_DARK), width=1)
    draw.text((lx0 + 26, ly0 + 32), "1. MULTI-QUERY ATTENTION  (4 DIRECTIONAL HEADS)", font=_font("mb", 16), fill=_fade(ACCENT_CYAN, a_l), anchor="lm")

    cell = 78
    gx0 = lx0 + 48
    gy0 = ly0 + 76
    cx_idx, cy_idx = 2, 2

    # Highlighting neighbor cells for center (2, 2)
    head_specs = [
        ("UP", (2, 1), ACCENT_CYAN, 0.65),
        ("DOWN", (2, 3), ACCENT_VIOLET, 1.00),
        ("LEFT", (1, 2), ACCENT_EMERALD, 1.35),
        ("RIGHT", (3, 2), ACCENT_AMBER, 1.70),
    ]
    active_nbrs = {pos: (lbl, col, _stage(sec, st, 0.45)) for lbl, pos, col, st in head_specs}

    for r in range(5):
        for c in range(5):
            x0 = gx0 + c * cell
            y0 = gy0 + r * cell
            x1 = x0 + cell - 4
            y1 = y0 + cell - 4
            if (c, r) == (cx_idx, cy_idx):
                fill_c = ACCENT_CYAN_BG
                out_c = ACCENT_CYAN
                bw = 2
            elif (c, r) in active_nbrs:
                _, col, ha = active_nbrs[(c, r)]
                fill_c = _lerp_color(UNREACHED_COLOR, col, 0.24 * ha)
                out_c = _lerp_color(BORDER_DIM, col, ha)
                bw = 2 if ha > 0.3 else 1
            else:
                fill_c = UNREACHED_COLOR
                out_c = (28, 38, 54)
                bw = 1
            draw.rounded_rectangle((x0, y0, x1, y1), radius=7, fill=_fade(fill_c, a_l), outline=_fade(out_c, a_l), width=bw)
            if (c, r) == (cx_idx, cy_idx):
                draw.text(((x0 + x1) // 2, (y0 + y1) // 2 - 10), "p", font=_font("sb", 24), fill=_fade(TEXT_PRIMARY, a_l), anchor="mm")
                draw.text(((x0 + x1) // 2, (y0 + y1) // 2 + 16), "(x, y)", font=_font("mr", 13), fill=_fade(ACCENT_CYAN, a_l), anchor="mm")
            elif (c, r) in active_nbrs:
                lbl, col, ha = active_nbrs[(c, r)]
                draw.text(((x0 + x1) // 2, (y0 + y1) // 2 - 10), lbl, font=_font("mb", 14), fill=_fade(col, ha), anchor="mm")
                draw.text(((x0 + x1) // 2, (y0 + y1) // 2 + 14), "1.00", font=_font("mb", 16), fill=_fade(TEXT_PRIMARY, ha), anchor="mm")
            else:
                draw.text(((x0 + x1) // 2, (y0 + y1) // 2), f"({c},{r})", font=_font("mr", 12), fill=_fade((68, 80, 98), a_l), anchor="mm")

    # Draw animated attention beams from center (2, 2) to the 4 cardinal neighbors
    cpx = gx0 + cx_idx * cell + (cell - 4) // 2
    cpy = gy0 + cy_idx * cell + (cell - 4) // 2
    for lbl, (nc, nr), col, st in head_specs:
        ha = _stage(sec, st, 0.45)
        if ha <= 0.02:
            continue
        npx = gx0 + nc * cell + (cell - 4) // 2
        npy = gy0 + nr * cell + (cell - 4) // 2
        # Start near center edge, travel toward neighbor
        dx = npx - cpx
        dy = npy - cpy
        sx = cpx + int(round(dx * 0.34))
        sy = cpy + int(round(dy * 0.34))
        ex = cpx + int(round(dx * (0.34 + 0.32 * ha)))
        ey = cpy + int(round(dy * (0.34 + 0.32 * ha)))
        draw.line((sx, sy, ex, ey), fill=col, width=4)

    # OOB Sink Node on the right of the 5x5 grid
    a_oob = _stage(sec, 2.0, 0.55)
    ox0, oy0, ox1, oy1 = gx0 + 5 * cell + 42, gy0 + 110, lx1 - 30, gy0 + 278
    draw.rounded_rectangle(
        (ox0, oy0, ox1, oy1),
        radius=12,
        fill=_fade(ACCENT_RED_BG, a_oob),
        outline=_fade(ACCENT_RED, a_oob),
        width=2,
    )
    draw.text(((ox0 + ox1) // 2, oy0 + 34), "OOB SINK TOKEN", font=_font("mb", 15), fill=_fade(ACCENT_RED, a_oob), anchor="mm")
    draw.text(((ox0 + ox1) // 2, oy0 + 68), "Map edges route", font=_font("sr", 16), fill=_fade(TEXT_PRIMARY, a_oob), anchor="mm")
    draw.text(((ox0 + ox1) // 2, oy0 + 92), "off-grid heads here", font=_font("sr", 16), fill=_fade(TEXT_PRIMARY, a_oob), anchor="mm")
    draw.text(((ox0 + ox1) // 2, oy0 + 132), "value = 0.00", font=_font("mb", 18), fill=_fade((252, 165, 165), a_oob), anchor="mm")
    # Dashed beam from right border tile (4, 2) -> OOB sink
    if a_oob > 0.1:
        bx_start = gx0 + 5 * cell - 2
        by_mid = gy0 + 2 * cell + (cell - 4) // 2
        draw.line((bx_start, by_mid, ox0 - 2, by_mid), fill=_fade(ACCENT_RED, a_oob), width=3)

    # Equation card at bottom of left panel
    eq_y0, eq_y1 = ly0 + 492, ly1 - 24
    draw.rounded_rectangle((lx0 + 26, eq_y0, lx1 - 26, eq_y1), radius=10, fill=_fade(CARD_INNER, a_l), outline=_fade(BORDER_DIM, a_l), width=1)
    draw.text(
        (lx0 + 46, eq_y0 + 34),
        "Q · K^T  =  -½ β || p' - (p + d) ||²    (β = 420)",
        font=_font("mb", 20),
        fill=_fade(ACCENT_CYAN, a_l),
        anchor="lm",
    )
    draw.text(
        (lx0 + 46, eq_y0 + 74),
        "Distance 0 → softmax = 1.000000    •    Distance ≥ 1 → exp(-210) = 0.0",
        font=_font("mr", 16),
        fill=_fade(TEXT_SECONDARY, a_l),
        anchor="lm",
    )

    # -----------------------------------------------------------------------
    # Right Panel: Animated Water Flood (Looped 4-Neuron ReLU FFN)
    # -----------------------------------------------------------------------
    rx0, ry0, rx1, ry1 = 976, 256, 1824, 886
    a_r = _stage(sec, 0.45, 0.55)
    draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=14, fill=_fade(CARD_BG, a_r, BG_DARK), outline=_fade(BORDER_SUBTLE, a_r, BG_DARK), width=1)

    walk, dist, path, pxy, gxy = _mini_maze_bfs()
    max_d = int(dist.max())
    p_dist = int(dist[pxy[1], pxy[0]])  # exact step count from G to P

    # Animate wave iteration from 0 -> p_dist + 2 across middle ~65% of clip
    flood_start = 1.0
    flood_span = max(2.2, min(5.2, duration * 0.65))
    prog = _clamp01((sec - flood_start) / flood_span)
    cur_iter = int(round(prog * (p_dist + 2)))
    total_show = p_dist + 2

    draw.text(
        (rx0 + 26, ry0 + 32),
        f"2. LOOPED ReLU WATER FLOOD   (LOOP  t = {cur_iter} / {total_show})",
        font=_font("mb", 16),
        fill=_fade(ACCENT_GOLD, a_r),
        anchor="lm",
    )

    mcell = 66
    mgx0 = rx0 + (rx1 - rx0 - 6 * mcell) // 2
    mgy0 = ry0 + 74

    path_set = set(path) if cur_iter >= p_dist else set()

    # Pass 1: Draw 6x6 maze tile backgrounds
    tile_ages: dict[tuple[int, int], tuple[int, float]] = {}
    for r in range(6):
        for c in range(6):
            x0 = mgx0 + c * mcell
            y0 = mgy0 + r * mcell
            x1 = x0 + mcell - 4
            y1 = y0 + mcell - 4
            if not walk[r, c]:
                draw.rounded_rectangle((x0, y0, x1, y1), radius=6, fill=_fade(WALL_COLOR, a_r), outline=_fade(WALL_BORDER, a_r), width=1)
                draw.line((x0 + 8, y1 - 8, x1 - 8, y0 + 8), fill=_fade((46, 54, 66), a_r), width=2)
                continue

            d = int(dist[r, c])
            reached = 0 <= d <= cur_iter
            if reached:
                age = cur_iter + 1 - d
                norm = age / max(1, cur_iter + 1)
                lut_i = int(np.clip(round((0.08 + 0.92 * (norm ** 0.6)) * 255), 0, 255))
                ccol = tuple(int(v) for v in WAVE_CMAP_LUT[lut_i])
                draw.rounded_rectangle((x0, y0, x1, y1), radius=6, fill=_fade(ccol, a_r), outline=_fade(BG_DARK, a_r), width=1)
                tile_ages[(c, r)] = (age, norm)
            else:
                draw.rounded_rectangle((x0, y0, x1, y1), radius=6, fill=_fade(UNREACHED_COLOR, a_r), outline=_fade((28, 38, 54), a_r), width=1)
                draw.text(((x0 + x1) // 2, (y0 + y1) // 2), "0", font=_font("mr", 16), fill=_fade((56, 68, 86), a_r), anchor="mm")

    # Pass 2: Once wave reaches Player, draw glowing optimal path UNDER the integer age pills
    if cur_iter >= p_dist:
        pts = [
            (mgx0 + c * mcell + (mcell - 4) // 2, mgy0 + r * mcell + (mcell - 4) // 2)
            for c, r in path
        ]
        draw.line(pts, fill=ACCENT_CYAN, width=8, joint="curve")
        draw.line(pts, fill=(255, 255, 255), width=3, joint="curve")

    # Pass 3: Draw crisp integer age labels (with dark pill halo on path tiles so numbers never collide with line)
    for (c, r), (age, norm) in tile_ages.items():
        if (c, r) in (pxy, gxy):
            continue
        x0 = mgx0 + c * mcell
        y0 = mgy0 + r * mcell
        cx = x0 + (mcell - 4) // 2
        cy = y0 + (mcell - 4) // 2
        if (c, r) in path_set:
            pr = 16
            draw.ellipse((cx - pr, cy - pr, cx + pr, cy + pr), fill=(13, 17, 23), outline=(255, 255, 255), width=2)
            draw.text((cx, cy), str(age), font=_font("mb", 17), fill=ACCENT_GOLD if norm > 0.6 else ACCENT_CYAN, anchor="mm")
        else:
            txt_col = (12, 18, 28) if norm > 0.65 else TEXT_PRIMARY
            draw.text((cx, cy), str(age), font=_font("mb", 21), fill=_fade(txt_col, a_r), anchor="mm")

    # Draw Goal (G) and Player (P) badges
    for (mc, mr), ch, fill_c, ring_c in (
        (gxy, "G", (6, 78, 59), ACCENT_GOLD),
        (pxy, "P", ACCENT_BLUE, (255, 255, 255)),
    ):
        mx = mgx0 + mc * mcell + (mcell - 4) // 2
        my = mgy0 + mr * mcell + (mcell - 4) // 2
        rad = 18
        draw.ellipse((mx - rad - 2, my - rad - 2, mx + rad + 2, my + rad + 2), fill=BG_DARK)
        draw.ellipse((mx - rad, my - rad, mx + rad, my + rad), fill=fill_c, outline=ring_c, width=3)
        draw.text((mx, my), ch, font=_font("sb", 18), fill=(255, 255, 255), anchor="mm")

    # Bottom equation card for FFN loop
    req_y0, req_y1 = ry0 + 492, ry1 - 24
    draw.rounded_rectangle((rx0 + 26, req_y0, rx1 - 26, req_y1), radius=10, fill=_fade(CARD_INNER, a_r), outline=_fade(BORDER_DIM, a_r), width=1)
    draw.text(
        (rx0 + 46, req_y0 + 34),
        "wet = ReLU(4z - 2) - ReLU(4z - 3) in {0, 1}   •   age += wet",
        font=_font("mb", 18),
        fill=_fade(ACCENT_EMERALD, a_r),
        anchor="lm",
    )
    draw.text(
        (rx0 + 46, req_y0 + 74),
        "Readout:  action = argmax( age_UP, age_DOWN, age_LEFT, age_RIGHT )",
        font=_font("mr", 16),
        fill=_fade(TEXT_SECONDARY, a_r),
        anchor="lm",
    )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 4: card_audit_before_after — Self-Audit Fixes
# ---------------------------------------------------------------------------
def _render_card_audit(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.50)
    _draw_header(
        draw,
        "HONEST ENGINEERING AUDIT",
        "V1 Beat Brock — Then We Audited Our Own Shortcuts",
        "Every hand-placed crutch or bug we caught was ripped out and replaced with pure neural computation.",
        ACCENT_AMBER,
        a_hdr,
    )

    items = [
        (
            "9 × 10 Local Screen Only",
            "Couldn't see around long U-shaped forest walls",
            "Full WRAM Maps (0xC6E8)",
            "Entire 48×34 Viridian Forest (1,632 tokens) solved in 1 pass",
        ),
        (
            "33 Viridian Forest Breadcrumbs",
            "Intermediate waypoints carried part of the navigation",
            "1 Single Goal Per Map (0 Breadcrumbs)",
            "Only (1, 0) for all of Viridian Forest — 0 waypoints anywhere",
        ),
        (
            "Turn-0 Stale Battle RAM Bug",
            "Squirtle fired TACKLE on Brock's Geodude before menu loaded",
            "Strict Battle Menu Gating",
            "BattleMLP gated on is_battle_main_menu() → 9/9 BUBBLE",
        ),
        (
            "Python Potion Move Fallback",
            "Code picked a fallback move if bag had 0 Potions",
            "100% Pure Neural + 80/80 Random Starts",
            "Re-queries BattleMLP(has_potion=False); 80/80 optimal paths",
        ),
    ]

    # Column headers
    a_cols = _stage(sec, 0.25, 0.45)
    draw.text((118, 266), "V1 AUDIT FINDINGS  (REMOVED)", font=_font("mb", 17), fill=_fade(ACCENT_RED, a_cols, BG_DARK), anchor="lm")
    draw.text((1036, 266), "V2 CLEAN BUILD  (VERIFIED)", font=_font("mb", 17), fill=_fade(ACCENT_EMERALD, a_cols, BG_DARK), anchor="lm")

    row_y0 = 298
    row_step = 144
    card_h = 122

    for idx, (old_t, old_d, new_t, new_d) in enumerate(items):
        a_old = _stage(sec, 0.35 + idx * 0.45, 0.45)
        a_strike = _stage(sec, 0.85 + idx * 0.45, 0.40)
        a_new = _stage(sec, 1.05 + idx * 0.45, 0.50)

        ry = row_y0 + idx * row_step
        mid_y = ry + card_h // 2

        # Left card (V1 problem)
        lx0, lx1 = 96, 896
        draw.rounded_rectangle(
            (lx0, ry, lx1, ry + card_h),
            radius=12,
            fill=_fade(CARD_BG, a_old, BG_DARK),
            outline=_fade(ACCENT_RED if a_strike > 0.2 else BORDER_SUBTLE, a_old, BG_DARK),
            width=1,
        )
        # Crisp vector X badge
        draw.rounded_rectangle((lx0 + 20, mid_y - 18, lx0 + 56, mid_y + 18), radius=8, fill=_fade(ACCENT_RED_BG, a_old), outline=_fade(ACCENT_RED, a_old), width=1)
        xcx, xcy = lx0 + 38, mid_y
        draw.line((xcx - 7, xcy - 7, xcx + 7, xcy + 7), fill=_fade(ACCENT_RED, a_old), width=3)
        draw.line((xcx - 7, xcy + 7, xcx + 7, xcy - 7), fill=_fade(ACCENT_RED, a_old), width=3)

        old_col = _lerp_color(TEXT_PRIMARY, TEXT_MUTED, a_strike * 0.65)
        draw.text((lx0 + 76, ry + 42), old_t, font=_font("sb", 24), fill=_fade(old_col, a_old), anchor="lm")
        draw.text((lx0 + 76, ry + 82), old_d, font=_font("sr", 18), fill=_fade(TEXT_SECONDARY, a_old * (1.0 - 0.35 * a_strike)), anchor="lm")

        # Animated red strikethrough sweeping across the V1 title
        if a_strike > 0.02:
            tw = draw.textlength(old_t, font=_font("sb", 24))
            draw.line((lx0 + 74, ry + 43, lx0 + 74 + int(round((tw + 8) * a_strike)), ry + 43), fill=ACCENT_RED, width=3)

        # Center arrow
        if a_new > 0.05:
            ax0, ax1 = 918, 994
            draw.line((ax0, mid_y, ax0 + int(round((ax1 - ax0 - 8) * a_new)), mid_y), fill=_fade(ACCENT_EMERALD, a_new, BG_DARK), width=3)
            tip_x = ax0 + int(round((ax1 - ax0) * a_new))
            draw.polygon([(tip_x, mid_y), (tip_x - 12, mid_y - 8), (tip_x - 12, mid_y + 8)], fill=_fade(ACCENT_EMERALD, a_new, BG_DARK))

        # Right card (V2 fix)
        rx0, rx1 = 1016, 1824
        rdx = int(round((1.0 - a_new) * 20))
        if a_new > 0.01:
            draw.rounded_rectangle(
                (rx0 + rdx, ry, rx1, ry + card_h),
                radius=12,
                fill=_fade((16, 28, 30), a_new, BG_DARK),
                outline=_fade(ACCENT_EMERALD, a_new * 0.85, BG_DARK),
                width=2,
            )
            draw.rounded_rectangle((rx0 + 20 + rdx, mid_y - 18, rx0 + 56 + rdx, mid_y + 18), radius=8, fill=_fade(ACCENT_EMERALD_BG, a_new), outline=_fade(ACCENT_EMERALD, a_new), width=1)
            ccx, ccy = rx0 + 38 + rdx, mid_y
            draw.line((ccx - 8, ccy + 1, ccx - 2, ccy + 7), fill=_fade(ACCENT_EMERALD, a_new), width=3)
            draw.line((ccx - 2, ccy + 7, ccx + 9, ccy - 7), fill=_fade(ACCENT_EMERALD, a_new), width=3)
            draw.text((rx0 + 76 + rdx, ry + 42), new_t, font=_font("sb", 24), fill=_fade(TEXT_PRIMARY, a_new), anchor="lm")
            draw.text((rx0 + 76 + rdx, ry + 82), new_d, font=_font("sr", 18), fill=_fade(TEXT_SECONDARY, a_new), anchor="lm")

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 5: card_compression — 38.7x Shrink to 659 Params (2.57 KB)
# ---------------------------------------------------------------------------
def _render_card_compression(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "WEIGHT-SPACE COMPRESSION",
        "Tidying Up the Zeros:  25,506 → 659 Dense Params",
        "Turns out 95.5% of v1's weights were just zeros — MQA and weight sharing tidy it down to 2.57 KB.",
        ACCENT_EMERALD,
        a_hdr,
    )

    # Top Compression Funnel Card
    cx0, cy0, cx1, cy1 = 96, 256, 1824, 560
    a_top = _stage(sec, 0.25, 0.50)
    draw.rounded_rectangle((cx0, cy0, cx1, cy1), radius=14, fill=_fade(CARD_BG, a_top, BG_DARK), outline=_fade(BORDER_SUBTLE, a_top, BG_DARK), width=1)

    stages = [
        ("V1 DENSE WEIGHTS", "25,506 params", "95.5% exact zeros  •  102.0 KB", 1.00, (100, 116, 139), 0.45),
        ("V1 NON-ZERO WEIGHTS", "1,122 non-zero", "Actual algorithmic core inside v1", 0.22, ACCENT_CYAN_SOFT, 1.05),
        ("V2 COMPACT MODEL", "659 dense  (174 non-zero)", "2.57 KB float32  •  38.7× compression", 0.085, ACCENT_EMERALD, 1.65),
    ]

    bar_x0 = cx0 + 332
    bar_x1 = cx1 - 412
    bar_max_w = bar_x1 - bar_x0

    for idx, (label, big_v, sub_v, frac, col, st) in enumerate(stages):
        a = _stage(sec, st, 0.65)
        ry = cy0 + 42 + idx * 88
        draw.text((cx0 + 32, ry + 16), label, font=_font("mb", 15), fill=_fade(TEXT_SECONDARY, a), anchor="lm")
        draw.text((cx0 + 32, ry + 42), sub_v, font=_font("sr", 15), fill=_fade(TEXT_MUTED, a), anchor="lm")

        # Track
        draw.rounded_rectangle((bar_x0, ry + 6, bar_x1, ry + 46), radius=9, fill=_fade(CARD_INNER, a), outline=_fade(BORDER_DIM, a), width=1)
        fw = max(18, int(round(bar_max_w * frac * a)))
        draw.rounded_rectangle((bar_x0 + 2, ry + 8, bar_x0 + fw, ry + 44), radius=7, fill=_fade(col, a))

        # Right callout number
        draw.text((bar_x1 + 24, ry + 26), big_v, font=_font("mb", 22 if idx < 2 else 23), fill=_fade(ACCENT_GOLD if idx == 2 else TEXT_PRIMARY, a), anchor="lm")

    # Bottom Breakdown: 394 + 265 = 659
    a_b1 = _stage(sec, 2.15, 0.55)
    a_b2 = _stage(sec, 2.45, 0.55)

    # Left: 394 MQA Transformer
    bx0, by0, bx1, by1 = 96, 588, 944, 876
    draw.rounded_rectangle((bx0, by0, bx1, by1), radius=14, fill=_fade(CARD_BG, a_b1, BG_DARK), outline=_fade(ACCENT_CYAN, a_b1 * 0.8, BG_DARK), width=2)
    draw.text((bx0 + 28, by0 + 34), "OVERWORLD BRAIN  •  MQA LOOPED TRANSFORMER", font=_font("mb", 15), fill=_fade(ACCENT_CYAN, a_b1), anchor="lm")
    draw.text((bx0 + 28, by0 + 84), "394 params", font=_font("mb", 42), fill=_fade(TEXT_PRIMARY, a_b1), anchor="lm")
    draw.text((bx0 + 310, by0 + 88), "69 non-zero  •  1.54 KB", font=_font("mb", 20), fill=_fade(ACCENT_CYAN_SOFT, a_b1), anchor="lm")

    t_parts = [
        ("W_Q (4 heads)", "200"),
        ("W_K (shared)", "50"),
        ("W_V (shared)", "10"),
        ("W_O", "40"),
        ("FFN (d=4)", "84"),
        ("readout_v", "10"),
    ]
    pw = 124
    for i, (pn, pv) in enumerate(t_parts):
        px = bx0 + 28 + i * (pw + 10)
        draw.rounded_rectangle((px, by0 + 134, px + pw, by0 + 216), radius=8, fill=_fade(CARD_INNER, a_b1), outline=_fade(BORDER_DIM, a_b1), width=1)
        draw.text((px + pw // 2, by0 + 158), pn, font=_font("mr", 13), fill=_fade(TEXT_SECONDARY, a_b1), anchor="mm")
        draw.text((px + pw // 2, by0 + 190), pv, font=_font("mb", 22), fill=_fade(ACCENT_CYAN, a_b1), anchor="mm")
    draw.text((bx0 + 28, by0 + 250), "d_model = 10   •   100% optimal on 48×34 Viridian Forest (23 ms CUDA)", font=_font("sr", 17), fill=_fade(TEXT_SECONDARY, a_b1), anchor="lm")

    # Right: 265 Battle MLP
    rx0, ry0, rx1, ry1 = 976, 588, 1824, 876
    draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=14, fill=_fade(CARD_BG, a_b2, BG_DARK), outline=_fade(ACCENT_AMBER, a_b2 * 0.8, BG_DARK), width=2)
    draw.text((rx0 + 28, ry0 + 34), "BATTLE BRAIN  •  WEIGHT-SHARED GEN 1 MLP", font=_font("mb", 15), fill=_fade(ACCENT_AMBER, a_b2), anchor="lm")
    draw.text((rx0 + 28, ry0 + 84), "265 params", font=_font("mb", 42), fill=_fade(TEXT_PRIMARY, a_b2), anchor="lm")
    draw.text((rx0 + 310, ry0 + 88), "105 non-zero  •  1.04 KB", font=_font("mb", 20), fill=_fade(ACCENT_GOLD, a_b2), anchor="lm")

    b_parts = [
        ("15×15 Gen 1 Type Chart", "225"),
        ("Shared Move Scorer", "32"),
        ("HP Heal Gate (35%)", "8"),
    ]
    bpw = 252
    for i, (pn, pv) in enumerate(b_parts):
        px = rx0 + 28 + i * (bpw + 18)
        draw.rounded_rectangle((px, ry0 + 134, px + bpw, ry0 + 216), radius=8, fill=_fade(CARD_INNER, a_b2), outline=_fade(BORDER_DIM, a_b2), width=1)
        draw.text((px + bpw // 2, ry0 + 158), pn, font=_font("mr", 14), fill=_fade(TEXT_SECONDARY, a_b2), anchor="mm")
        draw.text((px + bpw // 2, ry0 + 190), pv, font=_font("mb", 24), fill=_fade(ACCENT_AMBER, a_b2), anchor="mm")
    draw.text((rx0 + 28, ry0 + 250), "Full 15-type dual-stacking (4×, 0.25×, 0×) + STAB + 0-PP mask + Potion gate", font=_font("sr", 17), fill=_fade(TEXT_SECONDARY, a_b2), anchor="lm")

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 6: card_honest_verdict — Radical Honesty Summary
# ---------------------------------------------------------------------------
def _render_card_honest_verdict(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.50)
    _draw_header(
        draw,
        "KEEPING IT HONEST",
        "What Generalized  &  What We Handed It",
        "Clear boundaries between what the 659 weights compute and what our emulator harness provides.",
        ACCENT_EMERALD,
        a_hdr,
    )

    gen_items = [
        ("Any 2D Map, Maze, or Moving NPC", "50/50 random 20×20 mazes + entire 48×34 Viridian Forest (0 breadcrumbs)."),
        ("80 / 80 Random Start Generalization", "Drop Red on any walkable tile on real ROM maps → 100% optimal shortest path."),
        ("Any Gen 1 Pokémon & Matchup", "Dual-type 4× / 0.25× / 0× immunity, STAB, move power, 0-PP mask, 35% HP heal."),
        ("All 3 Starters on One Frozen Model", "Squirtle (BUBBLE), Bulbasaur (VINE WHIP), and Charmander (EMBER) all beat Brock."),
    ]
    given_items = [
        ("Clean Read-Only WRAM Access", "Game Boy memory gives map blocks (0xC6E8), NPC coordinates, HP, and moves."),
        ("1 Macro Goal Per Map + Menu Taps", "A 15-map quest table picks each door/exit, and the harness advances text boxes."),
        ("Human-Compiled Algorithms", "We wrote the BFS & Gen 1 type math into weights instead of discovering them."),
        ("No Raw-Pixel Vision", "Unlike Peter Whidden's RL agent, there is no CNN learning from screen pixels."),
    ]

    # Left Card: Generalized
    a_l = _stage(sec, 0.30, 0.50)
    lx0, ly0, lx1, ly1 = 96, 258, 944, 806
    draw.rounded_rectangle((lx0, ly0, lx1, ly1), radius=14, fill=_fade(CARD_BG, a_l, BG_DARK), outline=_fade(ACCENT_EMERALD, a_l * 0.8, BG_DARK), width=2)
    # Vector checkmark icon
    draw.line((lx0 + 28, ly0 + 35, lx0 + 34, ly0 + 41), fill=_fade(ACCENT_EMERALD, a_l), width=3)
    draw.line((lx0 + 34, ly0 + 41, lx0 + 44, ly0 + 27), fill=_fade(ACCENT_EMERALD, a_l), width=3)
    draw.text((lx0 + 56, ly0 + 34), "WHAT GENERALIZED", font=_font("mb", 18), fill=_fade(ACCENT_EMERALD, a_l), anchor="lm")
    for idx, (head, body) in enumerate(gen_items):
        ai = _stage(sec, 0.55 + idx * 0.35, 0.45)
        iy = ly0 + 78 + idx * 114
        draw.rounded_rectangle((lx0 + 24, iy, lx1 - 24, iy + 98), radius=10, fill=_fade(CARD_INNER, ai), outline=_fade(BORDER_DIM, ai), width=1)
        draw.text((lx0 + 44, iy + 28), head, font=_font("sb", 21), fill=_fade(TEXT_PRIMARY, ai), anchor="lm")
        _draw_wrap_text(draw, body, lx0 + 44, iy + 52, (lx1 - lx0) - 88, _font("sr", 16), _fade(TEXT_SECONDARY, ai), 22)

    # Right Card: Supplied
    a_r = _stage(sec, 0.55, 0.50)
    rx0, ry0, rx1, ry1 = 976, 258, 1824, 806
    draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=14, fill=_fade(CARD_BG, a_r, BG_DARK), outline=_fade(ACCENT_AMBER, a_r * 0.8, BG_DARK), width=2)
    draw.text((rx0 + 28, ry0 + 34), "•  WHAT WE HANDED IT", font=_font("mb", 18), fill=_fade(ACCENT_AMBER, a_r), anchor="lm")
    for idx, (head, body) in enumerate(given_items):
        ai = _stage(sec, 0.85 + idx * 0.35, 0.45)
        iy = ry0 + 78 + idx * 114
        draw.rounded_rectangle((rx0 + 24, iy, rx1 - 24, iy + 98), radius=10, fill=_fade(CARD_INNER, ai), outline=_fade(BORDER_DIM, ai), width=1)
        draw.text((rx0 + 44, iy + 28), head, font=_font("sb", 21), fill=_fade(TEXT_PRIMARY, ai), anchor="lm")
        _draw_wrap_text(draw, body, rx0 + 44, iy + 52, (rx1 - rx0) - 88, _font("sr", 16), _fade(TEXT_SECONDARY, ai), 22)

    # Bottom Calm Closing Telemetry Banner
    a_bot = _stage(sec, 2.20, 0.60)
    if a_bot > 0.02:
        draw.rounded_rectangle(
            (96, 826, 1824, 896),
            radius=12,
            fill=_fade((16, 24, 34), a_bot, BG_DARK),
            outline=_fade(ACCENT_CYAN, a_bot * 0.65, BG_DARK),
            width=1,
        )
        draw.text(
            (WIDTH // 2, 861),
            "659 PARAMETERS   •   174 NON-ZERO   •   2.57 KB   •   0 GRADIENT STEPS   •   BOULDER BADGE",
            font=_font("mb", 21),
            fill=_fade(ACCENT_CYAN, a_bot, BG_DARK),
            anchor="mm",
        )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 7: card_token_anatomy — 10-Channel Residual Register Breakdown
# ---------------------------------------------------------------------------
def _render_card_token_anatomy(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "INPUT REPRESENTATION  •  d_model = 10",
        "Anatomy of a Single Map Token",
        "Every walkable tile, wall, and NPC becomes one 10-number residual vector — plus 1 OOB sink token.",
        ACCENT_CYAN,
        a_hdr,
    )

    # Left Mini-Map Card (9x7 stylized forest patch)
    mx0, my0, mx1, my1 = 96, 256, 558, 654
    a_m = _stage(sec, 0.25, 0.50)
    draw.rounded_rectangle((mx0, my0, mx1, my1), radius=14, fill=_fade(CARD_BG, a_m, BG_DARK), outline=_fade(BORDER_SUBTLE, a_m, BG_DARK), width=1)
    draw.text((mx0 + 24, my0 + 28), "VIRIDIAN FOREST  (48 × 34)", font=_font("mb", 15), fill=_fade(ACCENT_CYAN, a_m), anchor="lm")

    cell = 44
    gx0 = mx0 + 32
    gy0 = my0 + 54
    wall_coords = {
        (0,0),(1,0),(2,0),(6,0),(7,0),(8,0),
        (0,1),(8,1),(0,2),(3,2),(4,2),(8,2),
        (0,3),(4,3),(8,3),(0,4),(6,4),(7,4),(8,4),
        (0,5),(1,5),(8,5),(0,6),(1,6),(2,6),(7,6),(8,6),
    }
    focus_tile = (4, 5)
    goal_tile = (4, 0)
    pulse = 0.5 + 0.5 * math.sin(sec * 4.5)

    for r in range(7):
        for c in range(9):
            x0 = gx0 + c * cell
            y0 = gy0 + r * cell
            x1 = x0 + cell - 3
            y1 = y0 + cell - 3
            if (c, r) in wall_coords:
                draw.rounded_rectangle((x0, y0, x1, y1), radius=4, fill=_fade(WALL_COLOR, a_m), outline=_fade(WALL_BORDER, a_m), width=1)
            elif (c, r) == focus_tile:
                fc = _lerp_color(ACCENT_CYAN_BG, ACCENT_CYAN, 0.25 + 0.20 * pulse)
                draw.rounded_rectangle((x0, y0, x1, y1), radius=5, fill=_fade(fc, a_m), outline=_fade(ACCENT_CYAN, a_m), width=3)
                draw.text(((x0 + x1) // 2, (y0 + y1) // 2), "P", font=_font("sb", 18), fill=_fade((255, 255, 255), a_m), anchor="mm")
            elif (c, r) == goal_tile:
                draw.rounded_rectangle((x0, y0, x1, y1), radius=5, fill=_fade((14, 58, 46), a_m), outline=_fade(ACCENT_GOLD, a_m), width=2)
                draw.text(((x0 + x1) // 2, (y0 + y1) // 2), "G", font=_font("sb", 17), fill=_fade(ACCENT_GOLD, a_m), anchor="mm")
            else:
                draw.rounded_rectangle((x0, y0, x1, y1), radius=4, fill=_fade(UNREACHED_COLOR, a_m), outline=_fade((28, 38, 54), a_m), width=1)

    # Callout rays from focused tile -> right register panel
    a_ray = _stage(sec, 0.55, 0.45)
    if a_ray > 0.05:
        fx = gx0 + focus_tile[0] * cell + cell - 2
        fy = gy0 + focus_tile[1] * cell + cell // 2
        draw.line((fx, fy, mx1 + int(round(48 * a_ray)), 282), fill=_fade(ACCENT_CYAN, a_ray * 0.45, BG_DARK), width=2)
        draw.line((fx, fy, mx1 + int(round(48 * a_ray)), 628), fill=_fade(ACCENT_CYAN, a_ray * 0.45, BG_DARK), width=2)

    draw.text((mx0 + 24, my1 - 22), "Tile (17, 47)  →  1 row of X", font=_font("mr", 14), fill=_fade(TEXT_SECONDARY, a_m), anchor="lm")

    # Right Panel: 10 Residual Register Blocks (2 rows x 5 cols)
    rx0, ry0, rx1, ry1 = 604, 256, 1824, 654
    draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=14, fill=_fade(CARD_BG, a_m, BG_DARK), outline=_fade(ACCENT_CYAN, a_m * 0.65, BG_DARK), width=2)
    draw.text((rx0 + 26, ry0 + 28), "10-CHANNEL RESIDUAL VECTOR  h[P]  (d_model = 10)", font=_font("mb", 16), fill=_fade(ACCENT_CYAN, a_m), anchor="lm")
    draw.text((rx1 - 26, ry0 + 28), "STATIC GEOMETRY (ch 0–4)  •  LIVE BFS STATE (ch 5–9)", font=_font("mr", 14), fill=_fade(TEXT_MUTED, a_m), anchor="rm")

    wave_flip = _stage(sec, 2.0, 0.8)
    v_anim = int(round(2 * _stage(sec, 2.1, 0.9)))
    registers = [
        ("ch 0", "x_c", "+0.5", "Centered X coord", ACCENT_CYAN_SOFT),
        ("ch 1", "y_c", "+23.5", "Centered Y coord", ACCENT_CYAN_SOFT),
        ("ch 2", "r²", "552.5", "x_c² + y_c² norm", ACCENT_VIOLET),
        ("ch 3", "is_grid", "1.0", "1 on map, 0 OOB", ACCENT_CYAN_SOFT),
        ("ch 4", "is_oob", "0.0", "1 only on OOB sink", ACCENT_RED),
        ("ch 5", "is_walk", "1.0", "1 passable, 0 wall", ACCENT_EMERALD),
        ("ch 6", "is_goal", "0.0", "1 at target (1, 0)", ACCENT_GOLD),
        ("ch 7", "r", "1.0" if wave_flip > 0.5 else "0.0", "Wet / reached bit", ACCENT_EMERALD),
        ("ch 8", "v", str(v_anim), "Wave age (t=134)", ACCENT_CYAN),
        ("ch 9", "Σr", "scratch", "4-head neighbor sum", ACCENT_AMBER),
    ]

    cw, ch_h = 222, 152
    gx_gap, gy_gap = 14, 16
    start_x = rx0 + 26
    start_y = ry0 + 58

    for idx, (ch_id, sym, val_s, desc, col) in enumerate(registers):
        ar = _stage(sec, 0.45 + idx * 0.14, 0.40)
        if ar <= 0.01:
            continue
        col_i = idx % 5
        row_i = idx // 5
        bx0 = start_x + col_i * (cw + gx_gap)
        by0 = start_y + row_i * (ch_h + gy_gap)
        draw.rounded_rectangle(
            (bx0, by0, bx0 + cw, by0 + ch_h),
            radius=10,
            fill=_fade(CARD_INNER, ar),
            outline=_fade(col, ar * 0.75),
            width=2 if idx in (7, 8) and wave_flip > 0.5 else 1,
        )
        draw.text((bx0 + 14, by0 + 20), ch_id, font=_font("mr", 13), fill=_fade(TEXT_MUTED, ar), anchor="lm")
        draw.text((bx0 + cw - 14, by0 + 20), sym, font=_font("mb", 18), fill=_fade(col, ar), anchor="rm")
        draw.text((bx0 + cw // 2, by0 + 78), val_s, font=_font("mb", 32 if len(val_s) <= 5 else 24), fill=_fade(TEXT_PRIMARY, ar), anchor="mm")
        draw.text((bx0 + cw // 2, by0 + 126), desc, font=_font("sr", 14), fill=_fade(TEXT_SECONDARY, ar), anchor="mm")

    # Bottom Tensor Pipeline Card
    a_bot = _stage(sec, 1.85, 0.55)
    by0, by1 = 682, 876
    draw.rounded_rectangle((96, by0, 1824, by1), radius=14, fill=_fade(CARD_BG, a_bot, BG_DARK), outline=_fade(BORDER_SUBTLE, a_bot, BG_DARK), width=1)
    boxes = [
        (124, 592, "INPUT MATRIX  X", "(1,633 × 10)", "48×34 Viridian Forest (1,632 tiles) + 1 OOB sink", ACCENT_CYAN_SOFT),
        (680, 1180, "WEIGHT-TIED LOOP BLOCK", "394 params  (× T loops)", "MQA 4 heads + 4-neuron ReLU FFN  •  0 gradients", ACCENT_EMERALD),
        (1268, 1796, "ALL-CELL ACTION LOGITS", "(1,632 × 4)", "Exact [UP, DOWN, LEFT, RIGHT] scores on every tile", ACCENT_GOLD),
    ]
    for x0, x1, hdr, shape_s, sub_s, col in boxes:
        draw.rounded_rectangle((x0, by0 + 22, x1, by1 - 22), radius=10, fill=_fade(CARD_INNER, a_bot), outline=_fade(col, a_bot * 0.75), width=1)
        cxm = (x0 + x1) // 2
        draw.text((cxm, by0 + 48), hdr, font=_font("mb", 14), fill=_fade(col, a_bot), anchor="mm")
        draw.text((cxm, by0 + 94), shape_s, font=_font("mb", 28), fill=_fade(TEXT_PRIMARY, a_bot), anchor="mm")
        draw.text((cxm, by0 + 140), sub_s, font=_font("sr", 15), fill=_fade(TEXT_SECONDARY, a_bot), anchor="mm")

    for ax0, ax1 in ((602, 670), (1190, 1258)):
        ym = (by0 + by1) // 2
        draw.line((ax0, ym, ax1 - 10, ym), fill=_fade(ACCENT_CYAN, a_bot), width=3)
        draw.polygon([(ax1, ym), (ax1 - 12, ym - 8), (ax1 - 12, ym + 8)], fill=_fade(ACCENT_CYAN, a_bot))

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 8: card_wram_memory_map — Read-Only Game Boy WRAM Bus Inspector
# ---------------------------------------------------------------------------
def _render_card_wram_memory_map(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "GAME BOY HARDWARE INTERFACE",
        "Reading Real 1996 Pokémon Red WRAM",
        "Zero pixel scraping. Zero memory edits. Direct read-only access to the Game Boy RAM bus.",
        ACCENT_EMERALD,
        a_hdr,
    )

    # Prominent Top-Right Read-Only Guarantee Badge
    a_badge = _stage(sec, 0.30, 0.50)
    bx0, by0, bx1, by1 = 1356, 94, 1824, 148
    draw.rounded_rectangle(
        (bx0, by0, bx1, by1),
        radius=10,
        fill=_fade(ACCENT_EMERALD_BG, a_badge, BG_DARK),
        outline=_fade(ACCENT_EMERALD, a_badge, BG_DARK),
        width=2,
    )
    # Vector checkmark inside badge
    draw.line((bx0 + 20, by0 + 28, bx0 + 26, by0 + 34), fill=_fade(ACCENT_EMERALD, a_badge, BG_DARK), width=3)
    draw.line((bx0 + 26, by0 + 34, bx0 + 36, by0 + 20), fill=_fade(ACCENT_EMERALD, a_badge, BG_DARK), width=3)
    draw.text((bx0 + 48, (by0 + by1) // 2), "STRICTLY READ-ONLY  •  ZERO RAM WRITES", font=_font("mb", 15), fill=_fade(ACCENT_EMERALD, a_badge, BG_DARK), anchor="lm")

    # Left Panel: WRAM Memory Inspector Table
    lx0, ly0, lx1, ly1 = 96, 256, 1268, 878
    a_l = _stage(sec, 0.25, 0.50)
    draw.rounded_rectangle((lx0, ly0, lx1, ly1), radius=14, fill=_fade(CARD_BG, a_l, BG_DARK), outline=_fade(BORDER_SUBTLE, a_l, BG_DARK), width=1)
    draw.text((lx0 + 28, ly0 + 30), "ADDRESS", font=_font("mb", 14), fill=_fade(TEXT_MUTED, a_l), anchor="lm")
    draw.text((lx0 + 190, ly0 + 30), "POKERED SYMBOL", font=_font("mb", 14), fill=_fade(TEXT_MUTED, a_l), anchor="lm")
    draw.text((lx0 + 478, ly0 + 30), "LIVE VALUE", font=_font("mb", 14), fill=_fade(TEXT_MUTED, a_l), anchor="lm")
    draw.text((lx0 + 780, ly0 + 30), "USED FOR", font=_font("mb", 14), fill=_fade(TEXT_MUTED, a_l), anchor="lm")
    draw.line((lx0 + 20, ly0 + 50, lx1 - 20, ly0 + 50), fill=_fade(BORDER_DIM, a_l), width=1)

    wram_rows = [
        ("0xD35E", "wCurMap", "0x33 (Viridian Forest)", "Selects single map destination", ACCENT_CYAN),
        ("0xD361–62", "wYCoord / wXCoord", "(17, 47)", "Player token position P", ACCENT_CYAN_SOFT),
        ("0xC6E8", "wOverworldMap", "24 × 17 blocks (48×34)", "Full map layout (0 breadcrumbs)", ACCENT_EMERALD),
        ("0xD52B–2C", "wTilesetBlocksPtr", "ROM Bank 26 · 0x69FF", "Block → passable tile collision", ACCENT_EMERALD),
        ("0xC100/C200", "wSpriteStateData", "Active Slots 1..15", "Live moving NPC & trainer walls", ACCENT_VIOLET),
        ("0xD057", "wIsInBattle", "0=OW · 1=Wild · 2=Trn", "Switches Transformer / BattleMLP", ACCENT_AMBER),
        ("0xD356", "wObtainedBadges", "0x01 (Boulder Badge)", "Gym victory detection", ACCENT_GOLD),
    ]

    # Subtle animated bus scan highlighting one row at a time
    scan_idx = int((sec * 1.4)) % len(wram_rows)
    row_y0 = ly0 + 64
    row_step = 78
    row_h = 66

    for idx, (addr, sym, val, desc, col) in enumerate(wram_rows):
        ar = _stage(sec, 0.35 + idx * 0.22, 0.45)
        if ar <= 0.01:
            continue
        ry = row_y0 + idx * row_step
        is_scan = idx == scan_idx and sec > 1.2
        rfill = _lerp_color(CARD_INNER, col, 0.14) if is_scan else CARD_INNER
        rout = col if is_scan else BORDER_DIM
        draw.rounded_rectangle((lx0 + 20, ry, lx1 - 20, ry + row_h), radius=9, fill=_fade(rfill, ar), outline=_fade(rout, ar), width=2 if is_scan else 1)

        # Hex address pill
        draw.rounded_rectangle((lx0 + 32, ry + 15, lx0 + 168, ry + row_h - 15), radius=6, fill=_fade(_lerp_color(CARD_BG, col, 0.18), ar, rfill), outline=_fade(col, ar * 0.85, rfill), width=1)
        draw.text((lx0 + 100, ry + row_h // 2), addr, font=_font("mb", 16), fill=_fade(col, ar, rfill), anchor="mm")

        draw.text((lx0 + 190, ry + row_h // 2), sym, font=_font("mb", 18), fill=_fade(TEXT_PRIMARY, ar, rfill), anchor="lm")
        draw.text((lx0 + 478, ry + row_h // 2), val, font=_font("mr", 17), fill=_fade(col if is_scan else TEXT_PRIMARY, ar, rfill), anchor="lm")
        draw.text((lx0 + 780, ry + row_h // 2), desc, font=_font("sr", 17), fill=_fade(TEXT_SECONDARY, ar, rfill), anchor="lm")

    # Right Panel: Read-Only Architecture & Live Hex Bus Pulse
    rx0, ry0, rx1, ry1 = 1296, 256, 1824, 878
    a_r = _stage(sec, 0.70, 0.55)
    draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=14, fill=_fade(CARD_BG, a_r, BG_DARK), outline=_fade(ACCENT_EMERALD, a_r * 0.75, BG_DARK), width=2)

    draw.text((rx0 + 26, ry0 + 32), "ONE-WAY BUS ARCHITECTURE", font=_font("mb", 15), fill=_fade(ACCENT_EMERALD, a_r), anchor="lm")

    # Bus flow boxes
    draw.rounded_rectangle((rx0 + 26, ry0 + 62, rx1 - 26, ry0 + 148), radius=10, fill=_fade(CARD_INNER, a_r), outline=_fade(BORDER_SUBTLE, a_r), width=1)
    draw.text(((rx0 + rx1) // 2, ry0 + 92), "PyBoy v2.9.1  •  1996 ROM", font=_font("sb", 21), fill=_fade(TEXT_PRIMARY, a_r), anchor="mm")
    draw.text(((rx0 + rx1) // 2, ry0 + 122), "Real Game Boy CPU & 8 KB WRAM (64 KB bus)", font=_font("mr", 14), fill=_fade(TEXT_SECONDARY, a_r), anchor="mm")

    # Downward READ arrow + crossed-out upward WRITE
    ym0, ym1 = ry0 + 156, ry0 + 226
    ax_read = rx0 + 156
    draw.line((ax_read, ym0, ax_read, ym1 - 10), fill=_fade(ACCENT_EMERALD, a_r), width=4)
    draw.polygon([(ax_read, ym1), (ax_read - 9, ym1 - 12), (ax_read + 9, ym1 - 12)], fill=_fade(ACCENT_EMERALD, a_r))
    draw.text((ax_read + 18, (ym0 + ym1) // 2), "READ ONLY", font=_font("mb", 14), fill=_fade(ACCENT_EMERALD, a_r), anchor="lm")

    ax_wr = rx0 + 354
    draw.line((ax_wr, ym1, ax_wr, ym0 + 10), fill=_fade(ACCENT_RED, a_r * 0.6), width=3)
    draw.line((ax_wr - 10, (ym0 + ym1) // 2 - 10, ax_wr + 10, (ym0 + ym1) // 2 + 10), fill=_fade(ACCENT_RED, a_r), width=3)
    draw.line((ax_wr - 10, (ym0 + ym1) // 2 + 10, ax_wr + 10, (ym0 + ym1) // 2 - 10), fill=_fade(ACCENT_RED, a_r), width=3)
    draw.text((ax_wr + 18, (ym0 + ym1) // 2), "NO WRITES", font=_font("mb", 14), fill=_fade(ACCENT_RED, a_r), anchor="lm")

    draw.rounded_rectangle((rx0 + 26, ry0 + 234, rx1 - 26, ry0 + 320), radius=10, fill=_fade(CARD_INNER, a_r), outline=_fade(ACCENT_CYAN, a_r * 0.7), width=1)
    draw.text(((rx0 + rx1) // 2, ry0 + 264), "659-Param Neural Models", font=_font("sb", 21), fill=_fade(ACCENT_CYAN, a_r), anchor="mm")
    draw.text(((rx0 + rx1) // 2, ry0 + 294), "Outputs standard D-Pad / A / B presses only", font=_font("mr", 14), fill=_fade(TEXT_SECONDARY, a_r), anchor="mm")

    # 4 Integrity Guarantees
    guarantees = [
        "Zero memory pokes, warps, or HP edits",
        "Zero RNG manipulation or savestate scumming",
        "Full real-time PyBoy frame & battle physics",
        "100% reproducible from deterministic .state",
    ]
    for i, gtxt in enumerate(guarantees):
        ag = _stage(sec, 1.35 + i * 0.25, 0.45)
        gy = ry0 + 356 + i * 44
        draw.line((rx0 + 30, gy + 1, rx0 + 35, gy + 6), fill=_fade(ACCENT_EMERALD, ag), width=3)
        draw.line((rx0 + 35, gy + 6, rx0 + 44, gy - 6), fill=_fade(ACCENT_EMERALD, ag), width=3)
        draw.text((rx0 + 56, gy), gtxt, font=_font("sr", 17), fill=_fade(TEXT_PRIMARY, ag), anchor="lm")

    # Live Hex Pulse Bar at bottom of right panel
    hx0, hy0, hx1, hy1 = rx0 + 26, ry1 - 92, rx1 - 26, ry1 - 22
    draw.rounded_rectangle((hx0, hy0, hx1, hy1), radius=8, fill=_fade(CARD_INNER, a_r), outline=_fade(BORDER_DIM, a_r), width=1)
    draw.text((hx0 + 14, hy0 + 18), "LIVE BUS SNAPSHOT  (VIRIDIAN FOREST)", font=_font("mb", 11), fill=_fade(TEXT_MUTED, a_r), anchor="lm")
    hex_bytes = ("33", "2F", "11", "18", "11", "1A", "69", "FF", "00", "01")
    hi_byte = int((sec * 5.0)) % len(hex_bytes)
    for bi, hb in enumerate(hex_bytes):
        bx = hx0 + 26 + bi * 44
        col = ACCENT_EMERALD if bi == hi_byte else TEXT_SECONDARY
        draw.text((bx, hy0 + 48), hb, font=_font("mb", 17), fill=_fade(col, a_r), anchor="mm")

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 9: card_battle_mlp_diagram — 265-Parameter BattleMLP Dataflow
# ---------------------------------------------------------------------------
def _render_card_battle_mlp_diagram(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "BATTLE BRAIN  •  265 DENSE PARAMS (1.04 KB)",
        "How 265 Parameters Handle Gen 1 Battles",
        "Exact Gen 1 15-type math, STAB, move power, 0-PP masking, and a 35% HP heal gate — in 2 ReLU layers.",
        ACCENT_AMBER,
        a_hdr,
    )

    y_top, y_bot = 258, 876

    # Column 1: Inputs (x = 96..396)
    a1 = _stage(sec, 0.25, 0.45)
    c1x0, c1x1 = 96, 396
    draw.rounded_rectangle((c1x0, y_top, c1x1, y_bot), radius=14, fill=_fade(CARD_BG, a1, BG_DARK), outline=_fade(BORDER_SUBTLE, a1, BG_DARK), width=1)
    draw.text((c1x0 + 22, y_top + 30), "1. BATTLE INPUTS", font=_font("mb", 15), fill=_fade(TEXT_SECONDARY, a1), anchor="lm")

    # Box 1A: Enemy Types
    draw.rounded_rectangle((c1x0 + 18, y_top + 58, c1x1 - 18, y_top + 190), radius=10, fill=_fade(CARD_INNER, a1), outline=_fade(ACCENT_AMBER, a1 * 0.6), width=1)
    draw.text((c1x0 + 32, y_top + 82), "ENEMY TYPES (15-d)", font=_font("mb", 12), fill=_fade(ACCENT_AMBER, a1), anchor="lm")
    draw.text((c1x0 + 32, y_top + 112), "Brock's Geodude / Onix", font=_font("sr", 16), fill=_fade(TEXT_PRIMARY, a1), anchor="lm")
    for k, tlbl in enumerate(("GND", "RCK")):
        px0 = c1x0 + 32 + k * 84
        draw.rounded_rectangle((px0, y_top + 138, px0 + 70, y_top + 172), radius=6, fill=_fade(ACCENT_AMBER_BG, a1), outline=_fade(ACCENT_AMBER, a1), width=1)
        draw.text((px0 + 35, y_top + 155), tlbl, font=_font("mb", 16), fill=_fade(ACCENT_AMBER, a1), anchor="mm")

    # Box 1B: 4 Move Slots
    draw.rounded_rectangle((c1x0 + 18, y_top + 210, c1x1 - 18, y_top + 452), radius=10, fill=_fade(CARD_INNER, a1), outline=_fade(ACCENT_CYAN, a1 * 0.5), width=1)
    draw.text((c1x0 + 32, y_top + 234), "4 MOVE SLOTS (4 × 19)", font=_font("mb", 12), fill=_fade(ACCENT_CYAN, a1), anchor="lm")
    slot_rows = [
        ("BUBBLE", "WAT · 20 pwr", ACCENT_CYAN),
        ("TACKLE", "NOR · 35 pwr", TEXT_PRIMARY),
        ("TAIL WHIP", "NOR · status", TEXT_SECONDARY),
        ("---", "0 PP (masked)", TEXT_MUTED),
    ]
    for si, (mn, md, mc) in enumerate(slot_rows):
        sy = y_top + 272 + si * 44
        draw.text((c1x0 + 32, sy), mn, font=_font("mb", 15), fill=_fade(mc, a1), anchor="lm")
        draw.text((c1x1 - 30, sy), md, font=_font("mr", 13), fill=_fade(TEXT_MUTED, a1), anchor="rm")

    # Box 1C: HP & Potion
    draw.rounded_rectangle((c1x0 + 18, y_top + 472, c1x1 - 18, y_bot - 18), radius=10, fill=_fade(CARD_INNER, a1), outline=_fade(ACCENT_EMERALD, a1 * 0.5), width=1)
    draw.text((c1x0 + 32, y_top + 498), "HP & BAG (2-d)", font=_font("mb", 12), fill=_fade(ACCENT_EMERALD, a1), anchor="lm")
    draw.text((c1x0 + 32, y_top + 534), "hp_ratio  in [0, 1]", font=_font("mr", 16), fill=_fade(TEXT_PRIMARY, a1), anchor="lm")
    draw.text((c1x0 + 32, y_top + 566), "has_potion  in {0, 1}", font=_font("mr", 16), fill=_fade(TEXT_SECONDARY, a1), anchor="lm")

    # Column 2: 15x15 Type Chart Matrix (225 params) (x = 440..872)
    a2 = _stage(sec, 0.70, 0.50)
    c2x0, c2x1 = 440, 872
    draw.rounded_rectangle((c2x0, y_top, c2x1, y_bot), radius=14, fill=_fade(CARD_BG, a2, BG_DARK), outline=_fade(ACCENT_AMBER, a2 * 0.75, BG_DARK), width=2)
    draw.text((c2x0 + 22, y_top + 30), "2. TYPE_CHART  (15×15 = 225)", font=_font("mb", 15), fill=_fade(ACCENT_AMBER, a2), anchor="lm")

    # Stylized crisp 15x15 Gen 1 matrix preview
    mc = 22
    mx0 = c2x0 + (c2x1 - c2x0 - 15 * mc) // 2
    my0 = y_top + 66
    # Deterministic Gen 1 highlights (WAT=9, GRS=10, NOR=0 vs GND=4, RCK=5)
    super_cells = {(9,4),(9,5),(9,8),(10,4),(10,5),(10,9),(8,6),(8,10),(8,13),(1,0),(1,5),(1,13),(4,5),(4,8),(4,11),(4,3),(5,2),(5,6),(5,8),(5,13),(11,2),(11,9),(13,2),(13,4),(13,10),(13,14),(12,1),(12,3),(2,1),(2,6),(2,10),(6,3),(6,10),(6,12),(3,6),(3,10),(14,14)}
    resist_cells = {(0,5),(8,5),(8,8),(8,9),(8,14),(9,9),(9,10),(9,14),(10,2),(10,3),(10,6),(10,8),(10,10),(10,14),(11,10),(11,11),(11,14),(1,2),(1,3),(1,6),(1,12)}
    immune_cells = {(0,7),(1,7),(4,2),(7,0),(7,12),(11,4)}
    for r in range(15):
        for c in range(15):
            x0, y0 = mx0 + c * mc, my0 + r * mc
            if (r, c) in super_cells:
                col = (16, 185, 129) if c in (4, 5) else (15, 118, 96)
            elif (r, c) in immune_cells:
                col = (92, 22, 42)
            elif (r, c) in resist_cells:
                col = (160, 68, 46) if c in (4, 5) else (92, 44, 34)
            else:
                col = (34, 42, 54) if (c in (4, 5) or r in (0, 9)) else (22, 27, 34)
            draw.rectangle((x0 + 1, y0 + 1, x0 + mc - 2, y0 + mc - 2), fill=_fade(col, a2))

    # Highlight GND & RCK cols and WAT & NOR rows
    for c in (4, 5):
        draw.rectangle((mx0 + c * mc, my0, mx0 + (c + 1) * mc - 1, my0 + 15 * mc - 1), outline=_fade(ACCENT_AMBER, a2), width=2)
    for r in (0, 9):
        draw.rectangle((mx0, my0 + r * mc, mx0 + 15 * mc - 1, my0 + (r + 1) * mc - 1), outline=_fade(ACCENT_CYAN, a2), width=1)
    for c in (4, 5):
        draw.rectangle((mx0 + c * mc, my0 + 9 * mc, mx0 + (c + 1) * mc - 1, my0 + 10 * mc - 1), outline=_fade(ACCENT_GOLD, a2), width=2)

    # Stacked log2 readout below matrix
    sm_y = my0 + 15 * mc + 24
    draw.rounded_rectangle((c2x0 + 20, sm_y, c2x1 - 20, y_bot - 20), radius=10, fill=_fade(CARD_INNER, a2), outline=_fade(BORDER_DIM, a2), width=1)
    draw.text((c2x0 + 36, sm_y + 28), "log2(multiplier) stacks cleanly:", font=_font("mr", 14), fill=_fade(TEXT_SECONDARY, a2), anchor="lm")
    draw.text((c2x0 + 36, sm_y + 66), "WAT vs GND(+1) + RCK(+1) = +2", font=_font("mb", 18), fill=_fade(ACCENT_GOLD, a2), anchor="lm")
    draw.text((c2x0 + 36, sm_y + 102), "→  4× super effective", font=_font("mb", 19), fill=_fade(ACCENT_EMERALD, a2), anchor="lm")
    draw.text((c2x0 + 36, sm_y + 140), "NOR vs GND(0) + RCK(-1) = -1 (0.5×)", font=_font("mr", 15), fill=_fade(ACCENT_CORAL, a2), anchor="lm")

    # Column 3: Shared Move Scorer (32 params) + Heal Gate (8 params) (x = 916..1408)
    a3 = _stage(sec, 1.25, 0.50)
    c3x0, c3x1 = 916, 1408

    # Top Card: Move Scorer
    draw.rounded_rectangle((c3x0, y_top, c3x1, y_top + 382), radius=14, fill=_fade(CARD_BG, a3, BG_DARK), outline=_fade(ACCENT_CYAN, a3 * 0.75, BG_DARK), width=2)
    draw.text((c3x0 + 22, y_top + 30), "3A. SHARED MOVE SCORER  (32 PARAMS)", font=_font("mb", 15), fill=_fade(ACCENT_CYAN, a3), anchor="lm")
    draw.text((c3x0 + 22, y_top + 58), "Same 2-layer ReLU runs across all 4 move slots", font=_font("sr", 15), fill=_fade(TEXT_SECONDARY, a3), anchor="lm")

    neurons = [
        ("n0: DMG", "+1", "10 + eff + 0.58·STAB + log2(pwr)", ACCENT_EMERALD),
        ("n1: STAT", "+1", "Status fallback (+1.0 baseline)", ACCENT_CYAN),
        ("n2: INV", "-1000", "Masks 0-PP & empty move slots", ACCENT_RED),
        ("n3: IMM", "-1", "0× immunity: ReLU(50−10) → −40", ACCENT_VIOLET),
    ]
    for ni, (nl, nw, nd, nc) in enumerate(neurons):
        ny = y_top + 86 + ni * 70
        draw.rounded_rectangle((c3x0 + 20, ny, c3x1 - 20, ny + 58), radius=9, fill=_fade(CARD_INNER, a3), outline=_fade(nc, a3 * 0.7), width=1)
        draw.text((c3x0 + 36, ny + 18), nl, font=_font("mb", 16), fill=_fade(nc, a3), anchor="lm")
        draw.text((c3x1 - 36, ny + 18), f"fc2: {nw}", font=_font("mb", 15), fill=_fade(TEXT_PRIMARY, a3), anchor="rm")
        draw.text((c3x0 + 36, ny + 42), nd, font=_font("mr", 14), fill=_fade(TEXT_SECONDARY, a3), anchor="lm")

    # Bottom Card: Heal Gate
    hy0 = y_top + 402
    draw.rounded_rectangle((c3x0, hy0, c3x1, y_bot), radius=14, fill=_fade(CARD_BG, a3, BG_DARK), outline=_fade(ACCENT_EMERALD, a3 * 0.75, BG_DARK), width=2)
    draw.text((c3x0 + 22, hy0 + 30), "3B. POTION HEAL GATE  (8 PARAMS)", font=_font("mb", 15), fill=_fade(ACCENT_EMERALD, a3), anchor="lm")
    draw.text((c3x0 + 22, hy0 + 66), "2 saturated ReLU neurons:  LOW_HP, SAT", font=_font("mr", 16), fill=_fade(TEXT_PRIMARY, a3), anchor="lm")
    draw.rounded_rectangle((c3x0 + 20, hy0 + 94, c3x1 - 20, y_bot - 20), radius=9, fill=_fade(CARD_INNER, a3), outline=_fade(BORDER_DIM, a3), width=1)
    draw.text((c3x0 + 36, hy0 + 124), "IF  hp_ratio < 35%  AND  has_potion == 1:", font=_font("mb", 15), fill=_fade(ACCENT_AMBER, a3), anchor="lm")
    draw.text((c3x0 + 36, hy0 + 160), "→  HEAL logit = +30.0  (above attack moves)", font=_font("mb", 16), fill=_fade(ACCENT_EMERALD, a3), anchor="lm")

    # Column 4: 5-Action Argmax Readout (x = 1452..1824)
    a4 = _stage(sec, 1.80, 0.55)
    c4x0, c4x1 = 1452, 1824
    draw.rounded_rectangle((c4x0, y_top, c4x1, y_bot), radius=14, fill=_fade(CARD_BG, a4, BG_DARK), outline=_fade(ACCENT_GOLD, a4 * 0.8, BG_DARK), width=2)
    draw.text((c4x0 + 22, y_top + 30), "4. ARGMAX OUTPUT", font=_font("mb", 15), fill=_fade(ACCENT_GOLD, a4), anchor="lm")

    out_bars = [
        ("BUBBLE", "+16.91", 1.00, ACCENT_AMBER, True),
        ("TACKLE", "+14.13", 0.78, (88, 102, 122), False),
        ("TAIL WHIP", "+1.00", 0.14, (71, 85, 105), False),
        ("---", "0 PP", 0.00, (52, 60, 72), False),
        ("HEAL/SW", "+0.00", 0.06, (71, 85, 105), False),
    ]
    for bi, (lbl, vstr, frac, bcol, is_win) in enumerate(out_bars):
        by = y_top + 78 + bi * 86
        if is_win:
            draw.rounded_rectangle((c4x0 + 14, by - 10, c4x1 - 14, by + 64), radius=9, fill=_fade((40, 28, 14), a4), outline=_fade(ACCENT_AMBER, a4), width=1)
        draw.text((c4x0 + 26, by + 12), lbl, font=_font("mb", 17), fill=_fade(ACCENT_GOLD if is_win else TEXT_PRIMARY, a4), anchor="lm")
        draw.text((c4x1 - 26, by + 12), vstr, font=_font("mb", 17), fill=_fade(ACCENT_AMBER if is_win else TEXT_MUTED, a4), anchor="rm")
        draw.rounded_rectangle((c4x0 + 26, by + 32, c4x1 - 26, by + 50), radius=5, fill=_fade(CARD_INNER, a4), outline=_fade(BORDER_DIM, a4), width=1)
        if frac > 0.0:
            fw = max(12, int(round((c4x1 - c4x0 - 56) * frac * a4)))
            draw.rounded_rectangle((c4x0 + 28, by + 34, c4x0 + 28 + fw, by + 48), radius=4, fill=_fade(bcol, a4))

    draw.rounded_rectangle((c4x0 + 20, y_bot - 94, c4x1 - 20, y_bot - 20), radius=10, fill=_fade(CARD_INNER, a4), outline=_fade(ACCENT_AMBER, a4 * 0.6), width=1)
    draw.text(((c4x0 + c4x1) // 2, y_bot - 68), "265 dense  •  105 non-zero", font=_font("mb", 16), fill=_fade(TEXT_PRIMARY, a4), anchor="mm")
    draw.text(((c4x0 + c4x1) // 2, y_bot - 40), "1.04 KB  •  0.05 ms CPU", font=_font("mr", 15), fill=_fade(ACCENT_AMBER, a4), anchor="mm")

    # Connecting arrows between columns
    for ax0, ax1, ay, aa in (
        (402, 434, 420, a2),
        (878, 910, 420, a3),
        (1414, 1446, 420, a4),
        (1414, 1446, 750, a4),
    ):
        if aa > 0.1:
            draw.line((ax0, ay, ax1 - 8, ay), fill=_fade(ACCENT_AMBER, aa, BG_DARK), width=3)
            draw.polygon([(ax1, ay), (ax1 - 10, ay - 7), (ax1 - 10, ay + 7)], fill=_fade(ACCENT_AMBER, aa, BG_DARK))

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 10: card_part2_teaser — Final Scorecard + Road to Elite Four
# ---------------------------------------------------------------------------
def _render_card_part2_teaser(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "SUMMARY  •  NEXT EXPERIMENT?",
        "659 Hand-Written Parameters — Pallet Town to Brock",
        "Same frozen 2.57 KB weights got Squirtle, Bulbasaur, and even Charmander past Brock.",
        ACCENT_CYAN,
        a_hdr,
    )

    # Top 5-Metric Scorecard Row (y = 258..434)
    metrics = [
        ("659", "DENSE PARAMETERS", "174 non-zero weights", ACCENT_CYAN),
        ("2.57 KB", "TOTAL MODEL SIZE", "Float32 weight footprint", ACCENT_GOLD),
        ("0", "GRADIENT STEPS", "Zero optimizers or backprop", ACCENT_EMERALD),
        ("3 / 3", "GEN 1 STARTERS", "Squirtle · Bulbasaur · Charmander", ACCENT_AMBER),
        ("BADGE #1", "BOULDER BADGE", "Verified on 1996 Pokémon Red", ACCENT_EMERALD),
    ]
    mw = 330
    mgap = 19
    for i, (big, lbl, sub, col) in enumerate(metrics):
        am = _stage(sec, 0.25 + i * 0.16, 0.45)
        if am <= 0.01:
            continue
        mx0 = 96 + i * (mw + mgap)
        my0, my1 = 258, 430
        dy = int(round((1.0 - am) * 18))
        draw.rounded_rectangle((mx0, my0 + dy, mx0 + mw, my1 + dy), radius=14, fill=_fade(CARD_BG, am, BG_DARK), outline=_fade(col, am * 0.8, BG_DARK), width=2)
        cxm = mx0 + mw // 2
        draw.text((cxm, my0 + 30 + dy), lbl, font=_font("mb", 13), fill=_fade(col, am), anchor="mm")
        draw.text((cxm, my0 + 88 + dy), big, font=_font("mb", 42), fill=_fade(TEXT_PRIMARY, am), anchor="mm")
        draw.text((cxm, my0 + 142 + dy), sub, font=_font("sr", 15), fill=_fade(TEXT_SECONDARY, am), anchor="mm")

    # Bottom Part 2 Teaser Container (y = 466..882)
    a_p2 = _stage(sec, 1.15, 0.55)
    px0, py0, px1, py1 = 96, 466, 1824, 882
    draw.rounded_rectangle((px0, py0, px1, py1), radius=16, fill=_fade(CARD_BG, a_p2, BG_DARK), outline=_fade(BORDER_SUBTLE, a_p2, BG_DARK), width=1)

    # PART 2? pill + headline
    pulse = 0.5 + 0.5 * math.sin(sec * 3.5)
    p2_out = _lerp_color(ACCENT_CYAN, ACCENT_GOLD, 0.35 * pulse)
    draw.rounded_rectangle((px0 + 30, py0 + 26, px0 + 178, py0 + 66), radius=10, fill=_fade(ACCENT_CYAN_BG, a_p2), outline=_fade(p2_out, a_p2), width=2)
    draw.text((px0 + 104, py0 + 46), "NEXT?", font=_font("mb", 22), fill=_fade(ACCENT_CYAN, a_p2), anchor="mm")
    draw.text(
        (px0 + 202, py0 + 46),
        "How Far Can a Compact Weight-Space Program Go?",
        font=_font("sb", 30),
        fill=_fade(TEXT_PRIMARY, a_p2),
        anchor="lm",
    )

    roadmap = [
        (
            "+12 PARAMS",
            "Pokéball Catching Gate",
            "A tiny ReLU gate reading enemy HP ratio & Pokéball count to catch wild counters automatically.",
            ACCENT_CYAN,
        ),
        (
            "+30 PARAMS",
            "Party Switching MLP",
            "Run all 6 party Pokémon through the same 225-param type matrix and swap into bad matchups.",
            ACCENT_AMBER,
        ),
        (
            "< 1,000 PARAMS",
            "All 8 Gyms & The Elite Four",
            "HM navigation (Cut, Surf, Strength), Mt. Moon, Misty, Silph Co., and Champion Blue — still 0 gradients.",
            ACCENT_EMERALD,
        ),
    ]
    rw = 536
    rgap = 28
    for idx, (tag, title, body, col) in enumerate(roadmap):
        ar = _stage(sec, 1.55 + idx * 0.35, 0.50)
        if ar <= 0.01:
            continue
        rx0 = px0 + 30 + idx * (rw + rgap)
        ry0, ry1 = py0 + 94, py1 - 80
        rdy = int(round((1.0 - ar) * 20))
        draw.rounded_rectangle((rx0, ry0 + rdy, rx0 + rw, ry1 + rdy), radius=12, fill=_fade(CARD_INNER, ar), outline=_fade(col, ar * 0.75), width=2)
        draw.rounded_rectangle((rx0 + 22, ry0 + 22 + rdy, rx0 + 188, ry0 + 52 + rdy), radius=7, fill=_fade(_lerp_color(CARD_BG, col, 0.18), ar, CARD_INNER), outline=_fade(col, ar), width=1)
        draw.text((rx0 + 105, ry0 + 37 + rdy), tag, font=_font("mb", 15), fill=_fade(col, ar), anchor="mm")
        draw.text((rx0 + 22, ry0 + 84 + rdy), title, font=_font("sb", 25), fill=_fade(TEXT_PRIMARY, ar), anchor="lm")
        _draw_wrap_text(draw, body, rx0 + 22, ry0 + 114 + rdy, rw - 44, _font("sr", 18), _fade(TEXT_SECONDARY, ar), 28)

    # Bottom CTA line
    a_cta = _stage(sec, 2.55, 0.55)
    draw.text(
        (WIDTH // 2, py1 - 36),
        "Full source code, exact 659 weights, and every benchmark are open for inspection.",
        font=_font("sr", 20),
        fill=_fade(TEXT_SECONDARY, a_cta),
        anchor="mm",
    )

    return np.array(img, dtype=np.uint8)


_CARD_RENDERERS: dict[str, Callable[[float, float], np.ndarray]] = {
    "card_contrast": _render_card_contrast,
    "card_papers": _render_card_papers,
    "card_token_anatomy": _render_card_token_anatomy,
    "card_attention_math": _render_card_attention_math,
    "card_wram_memory_map": _render_card_wram_memory_map,
    "card_audit_before_after": _render_card_audit,
    "card_compression": _render_card_compression,
    "card_battle_mlp_diagram": _render_card_battle_mlp_diagram,
    "card_honest_verdict": _render_card_honest_verdict,
    "card_part2_teaser": _render_card_part2_teaser,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def render_graphic_clip(
    graphic_id: str,
    duration_sec: float,
    fps: int = 30,
) -> Iterator[np.ndarray]:
    """Yield animated `(1080, 1920, 3)` uint8 RGB frames for one of the 10 motion graphic cards."""
    if graphic_id not in _CARD_RENDERERS:
        raise ValueError(f"Unknown graphic_id {graphic_id!r}; expected one of {GRAPHIC_IDS}")
    renderer = _CARD_RENDERERS[graphic_id]
    dur = max(0.1, float(duration_sec))
    fps_i = max(1, int(fps))
    n_frames = max(1, int(round(dur * fps_i)))

    for idx in range(n_frames):
        sec = idx / float(fps_i)
        yield renderer(sec, dur)


def _sanitize_overlay_text(text: str) -> str:
    """Replace rare Unicode math symbols unsupported by FiraMono/FiraSans so zero tofu boxes render."""
    return (
        text.replace("\u2016", "||")   # ‖ -> ||
        .replace("\u1d40", "^T")       # ᵀ -> ^T
        .replace("\u2208", "in")       # ∈ -> in
        .replace("\u2194", "/")        # ↔ -> /
    )


def burn_subtitle_overlay(
    frame_rgb: np.ndarray,
    lines: list[str],
    act_label: str = "",
    badge_text: str = "",
) -> np.ndarray:
    """Overlay crisp compact lower-third subtitles and top-margin act/caption pills without mutating input."""
    out = np.array(frame_rgb, dtype=np.uint8, copy=True)
    h, w = out.shape[:2]
    clean_lines = [_sanitize_overlay_text(ln.strip()) for ln in lines if ln and ln.strip()]
    clean_act = _sanitize_overlay_text(act_label.strip()) if act_label else ""
    clean_badge = _sanitize_overlay_text(badge_text.strip()) if badge_text else ""

    if not clean_lines and not clean_act and not clean_badge:
        return out

    sx = w / 1920.0
    sy = h / 1080.0
    s = min(sx, sy)

    # 1. Top-center act_label & badge_text pills (sits cleanly inside empty header gap x=700..1160, y=24..84
    #    on both gameplay B-roll and motion graphic cards — NEVER collides with bottom subtitles or HUD!)
    if clean_act or clean_badge:
        act_font = _font("mb", max(9, int(round(11 * s))))
        badge_font = _font("mb", max(9, int(round(12 * s))))
        meas = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        max_pill_w = int(round(456 * sx))

        def _fit_text(txt: str, fnt: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_w: int) -> str:
            t = txt.upper()
            while len(t) > 6 and meas.textlength(t, font=fnt) > max_w:
                t = t[:-2] + "…"
            return t

        act_txt = _fit_text(clean_act, act_font, max_pill_w - int(round(24 * s))) if clean_act else ""
        badge_txt = _fit_text(clean_badge, badge_font, max_pill_w - int(round(24 * s))) if clean_badge else ""

        act_w = int(round(meas.textlength(act_txt, font=act_font) + 22 * s)) if act_txt else 0
        act_h = int(round(22 * s)) if act_txt else 0
        badge_w = int(round(meas.textlength(badge_txt, font=badge_font) + 22 * s)) if badge_txt else 0
        badge_h = int(round(24 * s)) if badge_txt else 0
        vgap = int(round(5 * s)) if (act_txt and badge_txt) else 0

        top_total_w = max(act_w, badge_w) + 4
        top_total_h = act_h + badge_h + vgap
        cx = int(round(932 * sx))
        cy = int(round(54 * sy))
        tx0 = max(0, cx - top_total_w // 2)
        ty0 = max(0, cy - top_total_h // 2)
        tx1 = min(w, tx0 + top_total_w)
        ty1 = min(h, ty0 + top_total_h)

        base_roi = Image.fromarray(out[ty0:ty1, tx0:tx1]).convert("RGBA")
        ov = Image.new("RGBA", (tx1 - tx0, ty1 - ty0), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        rcx = (tx1 - tx0) // 2
        cur_y = 0

        if act_txt:
            ax0 = rcx - act_w // 2
            ax1 = ax0 + act_w
            od.rounded_rectangle(
                (ax0, cur_y, ax1 - 1, cur_y + act_h - 1),
                radius=max(4, int(round(6 * s))),
                fill=(13, 17, 23, 215),
                outline=(48, 54, 61, 230),
                width=1,
            )
            od.text((rcx, cur_y + act_h // 2), act_txt, font=act_font, fill=(139, 148, 158, 255), anchor="mm")
            cur_y += act_h + vgap

        if badge_txt:
            bx0 = rcx - badge_w // 2
            bx1 = bx0 + badge_w
            od.rounded_rectangle(
                (bx0, cur_y, bx1 - 1, cur_y + badge_h - 1),
                radius=max(4, int(round(6 * s))),
                fill=(12, 34, 48, 224),
                outline=(34, 211, 238, 215),
                width=1,
            )
            od.text((rcx, cur_y + badge_h // 2), badge_txt, font=badge_font, fill=(34, 211, 238, 255), anchor="mm")

        out[ty0:ty1, tx0:tx1] = np.asarray(Image.alpha_composite(base_roi, ov).convert("RGB"), dtype=np.uint8)

    # 2. Compact lower-third subtitle pill anchored tightly to the bottom edge (y ≈ 986–1070)
    if clean_lines:
        sub_font = _font("sb", max(14, int(round(30 * s))))
        meas = ImageDraw.Draw(Image.new("RGBA", (1, 1)))

        pad_x = int(round(24 * s))
        pad_y = int(round(8 * s))
        line_h = int(round(34 * s))
        bottom_margin = int(round(10 * s))

        shown = clean_lines[:2]
        max_tw = max(meas.textlength(ln, font=sub_font) for ln in shown)
        pill_w = min(w - int(round(96 * sx)), int(round(max_tw + 2 * pad_x)))
        pill_h = pad_y * 2 + line_h * len(shown)

        ry1 = min(h, h - bottom_margin)
        ry0 = max(0, ry1 - pill_h)
        rx0 = max(0, (w - pill_w) // 2)
        rx1 = min(w, rx0 + pill_w)

        base_roi = Image.fromarray(out[ry0:ry1, rx0:rx1]).convert("RGBA")
        ov = Image.new("RGBA", (rx1 - rx0, ry1 - ry0), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        roi_cx = (rx1 - rx0) // 2

        od.rounded_rectangle(
            (0, 0, rx1 - rx0 - 1, ry1 - ry0 - 1),
            radius=max(6, int(round(12 * s))),
            fill=(13, 17, 23, 218),
            outline=(56, 66, 78, 235),
            width=max(1, int(round(1.5 * s))),
        )
        for idx, ln in enumerate(shown):
            ly = pad_y + idx * line_h + line_h // 2
            od.text((roi_cx + 1, ly + 1), ln, font=sub_font, fill=(0, 0, 0, 210), anchor="mm")
            od.text((roi_cx, ly), ln, font=sub_font, fill=(246, 250, 255, 255), anchor="mm")

        out[ry0:ry1, rx0:rx1] = np.asarray(Image.alpha_composite(base_roi, ov).convert("RGB"), dtype=np.uint8)

    return out
