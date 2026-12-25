"""Flagship 1080p Antigravity Obsidian-Black motion graphic cards for WaveBrain v3 (17 weights).

Self-contained 1080p motion graphics and subtitle/pill overlay engine using the Antigravity UI
obsidian-black palette (#09090B / #111114 / #26262C / cyan #22D3EE / amber #FBBF24 /
emerald #34D399 / violet #A78BFA). Zero em-dashes, zero missing glyphs, zero legacy claims.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.plot_deepmind_charts import (
    render_bytes_vs_winrate_frontier,
    render_knockout_17_chart,
    render_wave_weights_card,
)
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
    ACCENT_CYAN_SOFT,
    ACCENT_EMERALD,
    ACCENT_EMERALD_BG,
    ACCENT_GOLD,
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

WIDTH = 1920
HEIGHT = 1080
ACCENT_VIOLET_BG = (30, 22, 52)
REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
OUTPUTS_DIR = REPO_ROOT / "outputs"

GRAPHIC_IDS_V2: tuple[str, ...] = (
    "card_384_overview",
    "card_384_contrast",
    "card_384_papers",
    "card_conv_bfs_math",
    "card_world_graph_gnn",
    "card_384_neuron_circuit",
    "card_384_battle_mlp",
    "card_wave_disclosures",
    "card_384_next",
)

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_FONT_PATHS = {
    "sb": _find_font_path(_SANS_BOLD_CANDIDATES),
    "sr": _find_font_path(_SANS_REG_CANDIDATES),
    "mb": _find_font_path(_MONO_BOLD_CANDIDATES),
    "mr": _find_font_path(_MONO_REG_CANDIDATES),
}


def _font(style: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (style, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = _load_font(_FONT_PATHS[style], size)
    return _FONT_CACHE[key]


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else min(1.0, x)


def _ease_out(t: float) -> float:
    u = _clamp01(t)
    return 1.0 - (1.0 - u) ** 3


def _stage(sec: float, start: float, dur: float) -> float:
    return _ease_out((sec - start) / max(dur, 1e-4))


def _lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    u = _clamp01(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * u)),
        int(round(c1[1] + (c2[1] - c1[1]) * u)),
        int(round(c1[2] + (c2[2] - c1[2]) * u)),
    )


def _fade(
    color: tuple[int, int, int], alpha: float, bg: tuple[int, int, int] = BG_DARK
) -> tuple[int, int, int]:
    return _lerp_color(bg, color, alpha)


@lru_cache(maxsize=1)
def _base_bg_canvas() -> np.ndarray:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_DARK)
    draw = ImageDraw.Draw(img)
    for y in range(44, HEIGHT, 48):
        for x in range(44, WIDTH, 48):
            draw.point((x, y), fill=(20, 20, 25))
    return np.asarray(img, dtype=np.uint8)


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
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    for idx, line in enumerate(lines):
        draw.text((x, y + idx * line_h), line, font=font, fill=fill, anchor="lt")
    return len(lines)


def _draw_header(
    draw: ImageDraw.ImageDraw,
    kicker: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    alpha: float,
) -> None:
    kx = 96
    kw = int(draw.textlength(kicker, font=_font("mb", 14))) + 24
    bg_p = (
        ACCENT_AMBER_BG
        if accent == ACCENT_AMBER
        else (ACCENT_EMERALD_BG if accent == ACCENT_EMERALD else ACCENT_CYAN_BG)
    )
    draw.rounded_rectangle(
        (kx, 58, kx + kw, 86),
        radius=7,
        fill=_fade(bg_p, alpha),
        outline=_fade(accent, alpha),
        width=1,
    )
    draw.text((kx + 12, 72), kicker, font=_font("mb", 14), fill=_fade(accent, alpha), anchor="lm")
    draw.text((kx, 128), title, font=_font("sb", 42), fill=_fade(TEXT_PRIMARY, alpha), anchor="lm")
    draw.text(
        (kx, 174), subtitle, font=_font("sr", 21), fill=_fade(TEXT_SECONDARY, alpha), anchor="lm"
    )
    draw.line((kx, 206, WIDTH - kx, 206), fill=_fade(BORDER_SUBTLE, alpha), width=1)
    draw.line((kx, 206, kx + int(280 * alpha), 206), fill=_fade(accent, alpha), width=3)


def _sanitize_overlay_text(text: str) -> str:
    """Replace unsupported Unicode glyphs with safe equivalents across FiraSans/FiraMono."""
    repl = (
        (chr(0x2014), "-"),
        (chr(0x2016), "||"),
        (chr(0x1D40), "^T"),
        (chr(0x2208), "in"),
        (chr(0x2194), "<->"),
    )
    out = str(text)
    for src, dst in repl:
        out = out.replace(src, dst)
    return out


def burn_subtitle_overlay(
    frame_rgb: np.ndarray,
    lines: list[str],
    act_label: str = "",
    badge_text: str = "",
) -> np.ndarray:
    """Overlay crisp obsidian-black subtitle box and optional top act/badge pills (non-mutating)."""
    base = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    if act_label:
        al = _sanitize_overlay_text(act_label)
        aw = int(draw.textlength(al, font=_font("mb", 13))) + 24
        draw.rounded_rectangle(
            (32, 20, 32 + aw, 48),
            radius=7,
            fill=(14, 14, 18, 224),
            outline=(38, 38, 44, 240),
            width=1,
        )
        draw.text((44, 34), al, font=_font("mb", 13), fill=(34, 211, 238, 255), anchor="lm")

    if badge_text:
        bt = _sanitize_overlay_text(badge_text)
        bw = int(draw.textlength(bt, font=_font("mb", 13))) + 24
        draw.rounded_rectangle(
            (WIDTH - 32 - bw, 20, WIDTH - 32, 48),
            radius=7,
            fill=(14, 14, 18, 224),
            outline=(251, 191, 36, 220),
            width=1,
        )
        draw.text(
            (WIDTH - 32 - bw // 2, 34),
            bt,
            font=_font("mb", 13),
            fill=(244, 244, 246, 255),
            anchor="mm",
        )

    clean_lines = [_sanitize_overlay_text(ln.strip()) for ln in lines if ln.strip()][:2]
    if clean_lines:
        f_sub = _font("sb", 30)
        max_tw = max(int(draw.textlength(ln, font=f_sub)) for ln in clean_lines)
        box_w = min(WIDTH - 120, max_tw + 68)
        line_h = 40
        box_h = len(clean_lines) * line_h + 26
        x0 = (WIDTH - box_w) // 2
        y0 = HEIGHT - box_h - 32
        draw.rounded_rectangle(
            (x0, y0, x0 + box_w, y0 + box_h),
            radius=12,
            fill=(9, 9, 11, 232),
            outline=(48, 48, 56, 240),
            width=2,
        )
        for idx, ln in enumerate(clean_lines):
            cy = y0 + 13 + idx * line_h + line_h // 2
            draw.text((WIDTH // 2, cy), ln, font=f_sub, fill=(244, 244, 246, 255), anchor="mm")

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8).copy()


def _require_json(name: str) -> dict[str, Any]:
    """Load a verified benchmark JSON from tracked ``benchmarks/`` (falling back to ``outputs/``)."""
    for directory in (BENCHMARKS_DIR, OUTPUTS_DIR):
        path = directory / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Required benchmark JSON {name!r} not found in {BENCHMARKS_DIR} or {OUTPUTS_DIR}"
    )


@lru_cache(maxsize=4)
def _cached_chart_image(kind: str) -> np.ndarray:
    """Build and cache our 3 publication charts strictly from verified benchmark JSON files."""
    if kind == "weights":
        heldout_p = _require_json("heldout_pokemon_100.json")
        d_norm = _require_json("heldout_dungeons_normal.json")
        d_bump = _require_json("heldout_dungeons_bump_only.json")
        return render_wave_weights_card(heldout_p, d_norm, d_bump)
    if kind == "knockout":
        ko = _require_json("knockout_17.json")
        return render_knockout_17_chart(ko, baseline_rate=1.0)
    if kind == "frontier":
        fr = _require_json("bytes_frontier.json")
        d_norm = _require_json("heldout_dungeons_normal.json")
        d_bump = _require_json("heldout_dungeons_bump_only.json")
        return render_bytes_vs_winrate_frontier(fr, d_norm, d_bump)
    raise ValueError(f"Unknown chart kind {kind!r}")


def _animate_chart_reveal(chart_rgb: np.ndarray, sec: float, duration: float) -> np.ndarray:
    """Smooth obsidian wipe-in + subtle pulse highlight over a cached 1080p publication chart."""
    a = _stage(sec, 0.0, min(0.85, max(0.3, duration * 0.45)))
    bg = _base_bg_canvas()
    # Vertical curtain reveal + fade so frame 0 != frame N smoothly
    reveal_y = int(round(HEIGHT * (0.20 + 0.80 * a)))
    out = bg.copy()
    blended = (bg.astype(np.float32) * (1.0 - a) + chart_rgb.astype(np.float32) * a).astype(
        np.uint8
    )
    out[:reveal_y] = blended[:reveal_y]
    # Subtle animated accent bar along top edge
    bar_w = int(round(WIDTH * _clamp01(sec / max(duration, 0.1))))
    if bar_w > 0:
        out[0:3, 0:bar_w] = ACCENT_CYAN
    return out


# ---------------------------------------------------------------------------
# Card 1: card_384_overview (WaveBrain v3: 17 weights / 34 B fp16 / 99/100)
# ---------------------------------------------------------------------------
def _render_card_384_overview(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)
    _draw_header(
        draw,
        "TROPICAL VALUE ITERATION NETWORK  •  17 WEIGHTS (34 BYTES FP16)",
        "17 Hand-Set Weights, 4.58 KB State, 99/100 Held-Out Wins",
        "Zero training, zero buffers, destination-blind observation, raw Game Boy buttons [U, D, L, R, A, B].",
        ACCENT_CYAN,
        _stage(sec, 0.0, 0.45),
    )

    stages = (
        (
            "STAGE 1",
            "Read-Only WRAM & ROM",
            ACCENT_EMERALD,
            (
                "9x10 local collision view",
                "Visible NPCs & doorway coords",
                "165 ROM moves (0x38000)",
                "Zero warp-dest peeking",
            ),
        ),
        (
            "STAGE 2",
            "4.58 KB uint8 State",
            ACCENT_CYAN,
            (
                "4,688 B (< 8 KB 1989 GB WRAM)",
                "cur_grid 74x42 uint8 boredom",
                "256 B coarse 8x8 fog mask",
                "Integer-tick fp16 decay",
            ),
        ),
        (
            "STAGE 3",
            "17 Hand-Set Weights",
            ACCENT_GOLD,
            (
                "34 B fp16 / 68 B fp32",
                "0-param axial max-pool wave()",
                "Same wave on 2x2 & 4x1 menus",
                "2-weight STAB + log2(pwr)",
            ),
        ),
        (
            "STAGE 4",
            "99/100 Held-Out Wins",
            ACCENT_AMBER,
            (
                "Red: 50/50 [92.9%, 100%]",
                "Unmodified Blue: 49/50 [89.5%, 99.6%]",
                "Bit-exact fp32 == fp16 SHA-256",
                "100 unseen dungeons (2 modes)",
            ),
        ),
    )
    bw, gap, y0, y1 = 398, 46, 256, 616
    for idx, (kicker, title, col, bullets) in enumerate(stages):
        a = _stage(sec, 0.20 + idx * 0.25, 0.45)
        if a <= 0.01:
            continue
        x0 = 96 + idx * (bw + gap)
        dy = int(round((1.0 - a) * 18))
        draw.rounded_rectangle(
            (x0, y0 + dy, x0 + bw, y1 + dy),
            radius=14,
            fill=_fade(CARD_BG, a),
            outline=_fade(col, a * 0.85),
            width=2,
        )
        draw.rounded_rectangle(
            (x0 + 22, y0 + 22 + dy, x0 + 132, y0 + 50 + dy),
            radius=6,
            fill=_fade(CARD_INNER, a),
            outline=_fade(col, a),
            width=1,
        )
        draw.text(
            (x0 + 77, y0 + 36 + dy), kicker, font=_font("mb", 13), fill=_fade(col, a), anchor="mm"
        )
        draw.text(
            (x0 + 22, y0 + 84 + dy),
            title,
            font=_font("sb", 25),
            fill=_fade(TEXT_PRIMARY, a),
            anchor="lm",
        )
        draw.line(
            (x0 + 22, y0 + 110 + dy, x0 + bw - 22, y0 + 110 + dy),
            fill=_fade(BORDER_DIM, a),
            width=1,
        )
        for bi, bt in enumerate(bullets):
            by = y0 + 146 + bi * 48 + dy
            draw.ellipse((x0 + 24, by - 4, x0 + 32, by + 4), fill=_fade(col, a))
            draw.text(
                (x0 + 44, by),
                bt,
                font=_font("sr", 19),
                fill=_fade(TEXT_PRIMARY if bi == 0 else TEXT_SECONDARY, a),
                anchor="lm",
            )

    tiles = (
        ("17", "HAND-SET WEIGHTS", "34 B fp16 • 0 buffers", ACCENT_CYAN),
        ("4.58 KB", "PERSISTENT STATE", "4,688 B (< 8 KB 1989 WRAM)", ACCENT_GOLD),
        ("0", "GRADIENT STEPS", "Zero training / zero macros", ACCENT_EMERALD),
        ("99 / 100", "HELD-OUT RED & BLUE", "95% CI [94.6%, 99.8%]", ACCENT_AMBER),
        ("100 / 100", "UNSEEN DUNGEONS (FP16)", "Normal & bump-only (34 B)", ACCENT_VIOLET),
    )
    tw, tgap, ty0, ty1 = 330, 19, 656, 864
    for i, (big, lbl, sub, col) in enumerate(tiles):
        at = _stage(sec, 1.25 + i * 0.12, 0.40)
        if at <= 0.01:
            continue
        tx0 = 96 + i * (tw + tgap)
        cxm = tx0 + tw // 2
        draw.rounded_rectangle(
            (tx0, ty0, tx0 + tw, ty1),
            radius=14,
            fill=_fade(CARD_INNER, at),
            outline=_fade(col, at * 0.75),
            width=2,
        )
        draw.text((cxm, ty0 + 34), lbl, font=_font("mb", 13), fill=_fade(col, at), anchor="mm")
        draw.text(
            (cxm, ty0 + 102), big, font=_font("mb", 42), fill=_fade(TEXT_PRIMARY, at), anchor="mm"
        )
        draw.text(
            (cxm, ty0 + 166), sub, font=_font("sr", 16), fill=_fade(TEXT_SECONDARY, at), anchor="mm"
        )
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 2: card_384_contrast (Raw-Pixel RL vs 17-Weight Tropical VIN)
# ---------------------------------------------------------------------------
def _render_card_384_contrast(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)
    _draw_header(
        draw,
        "DIFFERENT PROBLEM, DIFFERENT MECHANISM",
        "Pixel + RAM-Reward RL vs Compiled Tropical VIN",
        "Whidden's 2023 RL agent learned from pixels + RAM-derived rewards; this tests a minimal compiled wave.",
        ACCENT_AMBER,
        _stage(sec, 0.0, 0.45),
    )

    cards = (
        (
            96,
            918,
            ACCENT_AMBER,
            "REINFORCEMENT LEARNING",
            "Peter Whidden (2023)",
            "~50,000 emulator hours of PPO",
            (
                ("INPUT", "160x144 pixels + RAM-derived rewards"),
                ("DISCOVERY", "Learns navigation & battles via PPO"),
                ("TRAINING", "~50,000 game hours of gradient descent"),
                ("STRENGTH", "Pixel policy trained with RAM reward shaping"),
            ),
        ),
        (
            1002,
            1824,
            ACCENT_CYAN,
            "TROPICAL VALUE ITERATION",
            "WaveBrain v3 (Zero Training)",
            "17 hand-set fp16 weights (34 bytes)",
            (
                ("INPUT", "Read-only WRAM + ROM 0x38000 (no warp destinations)"),
                ("MECHANISM", "0-param max-plus wave() + 4.58 KB uint8"),
                ("TRAINING", "0 gradient steps (bit-exact fp32 == fp16)"),
                ("RESULT", "99/100 Red & Blue + 100 unseen dungeons"),
            ),
        ),
    )
    for idx, (x0, x1, col, badge, title, sub, rows) in enumerate(cards):
        a = _stage(sec, 0.25 + idx * 0.35, 0.50)
        if a <= 0.01:
            continue
        y0, y1 = 264, 868
        dy = int(round((1.0 - a) * 18))
        draw.rounded_rectangle(
            (x0, y0 + dy, x1, y1 + dy),
            radius=16,
            fill=_fade(CARD_BG, a),
            outline=_fade(col, a * 0.85),
            width=2,
        )
        draw.rounded_rectangle(
            (x0 + 28, y0 + 26 + dy, x0 + 310, y0 + 58 + dy),
            radius=8,
            fill=_fade(CARD_INNER, a),
            outline=_fade(col, a),
            width=1,
        )
        draw.text(
            (x0 + 169, y0 + 42 + dy), badge, font=_font("mb", 14), fill=_fade(col, a), anchor="mm"
        )
        draw.text(
            (x0 + 28, y0 + 96 + dy),
            title,
            font=_font("sb", 32),
            fill=_fade(TEXT_PRIMARY, a),
            anchor="lm",
        )
        draw.text(
            (x0 + 28, y0 + 132 + dy),
            sub,
            font=_font("mr", 17),
            fill=_fade(TEXT_SECONDARY, a),
            anchor="lm",
        )
        for ri, (k, v) in enumerate(rows):
            ry = y0 + 204 + ri * 96 + dy
            draw.line((x0 + 28, ry - 20, x1 - 28, ry - 20), fill=_fade(BORDER_DIM, a), width=1)
            draw.text((x0 + 36, ry + 10), k, font=_font("mb", 14), fill=_fade(col, a), anchor="lm")
            draw.text(
                (x0 + 196, ry + 10),
                v,
                font=_font("sr", 21),
                fill=_fade(TEXT_PRIMARY, a),
                anchor="lm",
            )
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 3: card_384_papers (All 6 Research Citations)
# ---------------------------------------------------------------------------
def _render_card_384_papers(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)
    _draw_header(
        draw,
        "RESEARCH LINEAGE  •  ALL 6 CITATIONS",
        "Value Iteration Networks, Tropical Geometry & Looped Architectures",
        "Foundations behind this 17-weight model. Game Boy WRAM/ROM offsets credited to pret/pokered.",
        ACCENT_CYAN,
        _stage(sec, 0.0, 0.45),
    )

    papers = (
        (
            "NeurIPS 2016",
            "Tamar, Wu, Thomas, Levine & Abbeel",
            "Value Iteration Networks (VIN)",
            "Embedded differentiable value iteration directly inside a spatial convolutional network.",
            ACCENT_CYAN,
        ),
        (
            "ICML 2018",
            "Zhang, Naitzat & Lim",
            "Tropical Geometry of Deep Neural Networks",
            "Connected piecewise-linear ReLU / max-plus networks to tropical algebra.",
            ACCENT_CYAN_SOFT,
        ),
        (
            "2023 RL",
            "Peter Whidden",
            "Training AI to Play Pokemon with RL (~50k hrs, pixel + RAM rewards)",
            "Trained a pixel PPO agent on Pokemon Red with RAM-derived rewards (~50,000 game hours).",
            ACCENT_AMBER,
        ),
        (
            "Research Blog",
            "Elsayed, Heakl, Shaker, Khan & Khan (+ Claude Opus 5.5) • MBZUAI",
            "Looped Weight-Space Programming (LoopedWSP)",
            "Constructed looped weight blocks solving 30x30 to 100x100 mazes with zero training.",
            ACCENT_VIOLET,
        ),
        (
            "arXiv 2611",
            "Jens Lehmann  (arXiv:2611.16981)",
            "Compiling Known Rules into Compact Neural Agents",
            "Formalized compiling known algorithmic rules directly into compact neural network weights.",
            ACCENT_CORAL,
        ),
        (
            "arXiv 2612",
            "Chaohao Yang, Jin Hong Moon & Anand Bhattad  (Johns Hopkins • arXiv:2612.37755)",
            "ConvNets Beat Transformers in Parameter-Matched Looped Vision Models",
            "Showed looped spatial convolutions beat parameter-matched attention across vision tasks.",
            ACCENT_EMERALD,
        ),
    )
    rail_x, top_y, step_y, card_h = 148, 238, 108, 94
    for idx, (tag, authors, title, desc, accent) in enumerate(papers):
        a = _stage(sec, 0.20 + idx * 0.26, 0.42)
        if a <= 0.01:
            continue
        cy = top_y + idx * step_y
        mid_y = cy + card_h // 2
        dx = int(round((1.0 - a) * 20))
        draw.ellipse((rail_x - 8, mid_y - 8, rail_x + 8, mid_y + 8), fill=_fade(accent, a))
        cx0, cx1 = 198 + dx, 1824
        draw.rounded_rectangle(
            (cx0, cy, cx1, cy + card_h),
            radius=11,
            fill=_fade(CARD_BG, a),
            outline=_fade(BORDER_SUBTLE, a),
            width=1,
        )
        px0, px1 = cx0 + 18, cx0 + 162
        draw.rounded_rectangle(
            (px0, cy + 24, px1, cy + card_h - 24),
            radius=7,
            fill=_fade(CARD_INNER, a),
            outline=_fade(accent, a),
            width=1,
        )
        draw.text(
            ((px0 + px1) // 2, mid_y), tag, font=_font("mb", 14), fill=_fade(accent, a), anchor="mm"
        )
        tx = px1 + 22
        draw.text(
            (tx, cy + 22), title, font=_font("sb", 20), fill=_fade(TEXT_PRIMARY, a), anchor="lm"
        )
        draw.text((tx, cy + 48), authors, font=_font("mr", 14), fill=_fade(accent, a), anchor="lm")
        draw.text(
            (tx, cy + 72), desc, font=_font("sr", 15), fill=_fade(TEXT_SECONDARY, a), anchor="lm"
        )
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 4: card_conv_bfs_math (Parameter-Free Max-Plus wave() Operator)
# ---------------------------------------------------------------------------
def _render_card_conv_bfs_math(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)
    _draw_header(
        draw,
        "SPATIAL OPERATOR  •  0 CONV PARAMETERS",
        "One Max-Plus Wave Operator: Axial (3,1) + (1,3) Max-Pools",
        "Max as tropical addition and -cost as tropical multiplication propagate 3 smells around uint8 boredom.",
        ACCENT_CYAN,
        _stage(sec, 0.0, 0.45),
    )

    panels = (
        (
            96,
            614,
            ACCENT_CYAN,
            "1. ZERO-PARAM NEIGHBOR MAX",
            "max(max_pool2d(3,1), max_pool2d(1,3))",
            (
                "Gathers 4-connected neighbors",
                "0 convolution weights",
                "Runs on HxW, 2x2, and 4x1 grids",
                "Zero-padding gives OOB border",
            ),
        ),
        (
            658,
            1262,
            ACCENT_EMERALD,
            "2. MAX-PLUS RELAXATION",
            "s <- max(src, open * relu(nbr_max(s) - cost))",
            (
                "step_cost = 0.25 (1 weight)",
                "cost = step_cost + relu(boredom - 24)",
                "Unbored tiles stay fast; hot tiles bend",
                "Bounded max-plus wave in tropical algebra",
            ),
        ),
        (
            1306,
            1824,
            ACCENT_GOLD,
            "3. THREE SMELLS + UINT8 DECAY",
            "smell_w = [200, 250]  •  uint8 boredom",
            (
                "Smell 1: unbored indoor NPCs (200)",
                "Smell 2: 256 B coarse fog + doors (200)",
                "Smell 3: blackout rematch map (250)",
                "Integer-tick decay -> bit-exact fp16",
            ),
        ),
    )
    y0, y1 = 262, 668
    for idx, (x0, x1, col, head, eq, bullets) in enumerate(panels):
        a = _stage(sec, 0.25 + idx * 0.30, 0.45)
        if a <= 0.01:
            continue
        draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=14,
            fill=_fade(CARD_BG, a),
            outline=_fade(col, a * 0.85),
            width=2,
        )
        draw.text((x0 + 24, y0 + 32), head, font=_font("mb", 15), fill=_fade(col, a), anchor="lm")
        draw.rounded_rectangle(
            (x0 + 20, y0 + 60, x1 - 20, y0 + 114),
            radius=9,
            fill=_fade(CARD_INNER, a),
            outline=_fade(BORDER_DIM, a),
            width=1,
        )
        draw.text(
            ((x0 + x1) // 2, y0 + 87),
            eq,
            font=_font("mb", 15),
            fill=_fade(TEXT_PRIMARY, a),
            anchor="mm",
        )
        for bi, btxt in enumerate(bullets):
            by = y0 + 154 + bi * 58
            draw.ellipse((x0 + 26, by - 4, x0 + 34, by + 4), fill=_fade(col, a))
            draw.text(
                (x0 + 46, by),
                btxt,
                font=_font("sr", 19),
                fill=_fade(TEXT_SECONDARY, a),
                anchor="lm",
            )

    a_bot = _stage(sec, 1.30, 0.45)
    draw.rounded_rectangle(
        (96, 704, 1824, 872),
        radius=14,
        fill=_fade(CARD_INNER, a_bot),
        outline=_fade(ACCENT_CYAN, a_bot * 0.7),
        width=1,
    )
    draw.text(
        (WIDTH // 2, 756),
        "WHY INTEGER-TICK UINT8 BOREDOM?",
        font=_font("mb", 15),
        fill=_fade(ACCENT_GOLD, a_bot),
        anchor="mm",
    )
    draw.text(
        (WIDTH // 2, 804),
        "Integer ticks decay by 1 every N steps so float16 sub-ULP rounding never freezes decay.",
        font=_font("sr", 22),
        fill=_fade(TEXT_PRIMARY, a_bot),
        anchor="mm",
    )
    draw.text(
        (WIDTH // 2, 842),
        "Result: bit-exact fp32 (68 B) == fp16 (34 B) button-stream SHA-256 across 13,839 Red & 11,480 Blue steps.",
        font=_font("mr", 16),
        fill=_fade(ACCENT_EMERALD, a_bot),
        anchor="mm",
    )
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 5: card_world_graph_gnn (Destination-Blind Room Graph scatter_reduce_)
# ---------------------------------------------------------------------------
def _render_card_world_graph_gnn(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)
    _draw_header(
        draw,
        "CROSS-MAP ROUTING  •  STRUCTURALLY DESTINATION-BLIND",
        "Zero Warp-Destination Peeking: Room-Graph scatter_reduce_",
        "obs.warps is AST-verified absent from models/wave_brain.py; doors are learned only by crossing them.",
        ACCENT_VIOLET,
        _stage(sec, 0.0, 0.45),
    )

    lx0, ly0, lx1, ly1 = 96, 260, 1020, 872
    a_l = _stage(sec, 0.25, 0.45)
    draw.rounded_rectangle(
        (lx0, ly0, lx1, ly1),
        radius=14,
        fill=_fade(CARD_BG, a_l),
        outline=_fade(ACCENT_VIOLET, a_l * 0.8),
        width=2,
    )
    draw.text(
        (lx0 + 26, ly0 + 32),
        "DISCOVERED ROOM GRAPH  (PALLET TOWN -> PEWTER GYM, <= 32 SLOTS)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_VIOLET, a_l),
        anchor="lm",
    )

    nodes = (
        ("Pallet", (220, 740), ACCENT_CYAN),
        ("Oak Lab", (420, 740), ACCENT_GOLD),
        ("Route 1", (320, 580), ACCENT_CYAN),
        ("Viridian", (520, 520), ACCENT_CYAN),
        ("Route 2", (660, 400), ACCENT_AMBER),
        ("Forest", (820, 440), ACCENT_EMERALD),
        ("Pewter", (860, 320), ACCENT_VIOLET),
        ("Gym", (940, 380), ACCENT_CORAL),
    )
    edges = ((0, 1), (0, 2), (2, 3), (3, 4), (4, 5), (5, 4), (4, 6), (6, 7))
    for u, v in edges:
        draw.line((nodes[u][1], nodes[v][1]), fill=_fade(BORDER_SUBTLE, a_l), width=3)
    for ni, (nlbl, (nx, ny), ncol) in enumerate(nodes):
        an = _stage(sec, 0.35 + ni * 0.14, 0.40)
        if an <= 0.01:
            continue
        draw.ellipse(
            (nx - 34, ny - 34, nx + 34, ny + 34),
            fill=_fade(CARD_INNER, an),
            outline=_fade(ncol, an),
            width=2,
        )
        draw.text((nx, ny), nlbl, font=_font("mb", 13), fill=_fade(TEXT_PRIMARY, an), anchor="mm")

    rx0, ry0, rx1, ry1 = 1052, 260, 1824, 872
    a_r = _stage(sec, 0.50, 0.45)
    draw.rounded_rectangle(
        (rx0, ry0, rx1, ry1),
        radius=14,
        fill=_fade(CARD_BG, a_r),
        outline=_fade(ACCENT_CYAN, a_r * 0.8),
        width=2,
    )
    draw.text(
        (rx0 + 26, ry0 + 32),
        "COMPACT STATE & RELAXATION",
        font=_font("mb", 15),
        fill=_fade(ACCENT_CYAN, a_r),
        anchor="lm",
    )
    specs = (
        (
            "known_doors (128x4 uint8 = 512 B)",
            "Uncrossed doors smell like w_base=200 until Red walks through them.",
        ),
        (
            "edges (128x3 uint8 = 384 B)",
            "Logs [src, dst, edge_boredom] only after real map transitions.",
        ),
        (
            "Max-Plus scatter_reduce_ (12 hops)",
            "ws[src] = max(ws[src], relu(ws[dst] - hop_cost - edge_b)); c_floor keeps multi-hop chains > 0 while edge_b < pushback_b.",
        ),
        (
            "Zero Self-Echo + Split-Map Transit",
            "Zeroes ws[cur_map] before relaxation so Route 2 split halves transit cleanly.",
        ),
    )
    for i, (sh, sb) in enumerate(specs):
        iy = ry0 + 78 + i * 124
        draw.rounded_rectangle(
            (rx0 + 24, iy, rx1 - 24, iy + 106),
            radius=10,
            fill=_fade(CARD_INNER, a_r),
            outline=_fade(BORDER_DIM, a_r),
            width=1,
        )
        draw.text(
            (rx0 + 42, iy + 28),
            sh,
            font=_font("mb", 17),
            fill=_fade(TEXT_PRIMARY, a_r),
            anchor="lm",
        )
        _draw_wrap_text(
            draw,
            sb,
            rx0 + 42,
            iy + 50,
            (rx1 - rx0) - 84,
            _font("sr", 16),
            _fade(TEXT_SECONDARY, a_r),
            22,
        )
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 6: card_384_neuron_circuit (Live 17-Weight Knockout Chart Reveal)
# ---------------------------------------------------------------------------
def _render_card_384_neuron_circuit(sec: float, duration: float) -> np.ndarray:
    return _animate_chart_reveal(_cached_chart_image("knockout"), sec, duration)


# ---------------------------------------------------------------------------
# Card 7: card_384_battle_mlp (Every Menu Is a Small Map: 2x2 & 4x1 Wave)
# ---------------------------------------------------------------------------
def _render_card_384_battle_mlp(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)
    _draw_header(
        draw,
        "EVERY MENU IS A SMALL MAP  •  2 WEIGHTS + 0 MACROS",
        "Battle Main (2x2) & Move Select (4x1) Run the Exact Same wave()",
        "Zero battle cursor macros and zero Gen 1 type chart: 165 move powers & types come from ROM 0x38000.",
        ACCENT_AMBER,
        _stage(sec, 0.0, 0.45),
    )

    # Left: 2x2 Main Menu Grid (x=96..620)
    a1 = _stage(sec, 0.25, 0.45)
    draw.rounded_rectangle(
        (96, 260, 620, 868),
        radius=14,
        fill=_fade(CARD_BG, a1),
        outline=_fade(ACCENT_AMBER, a1 * 0.8),
        width=2,
    )
    draw.text(
        (120, 294),
        "1. BATTLE MAIN MENU (2x2 GRID)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_AMBER, a1),
        anchor="lm",
    )
    cells_2x2 = (
        (("FIGHT", "1.00 (SRC)", ACCENT_GOLD), ("PKMN", "0.75", ACCENT_CYAN)),
        (("ITEM", "0.75", ACCENT_CYAN), ("RUN", "0.50", ACCENT_BLUE)),
    )
    for r in range(2):
        for c in range(2):
            lbl, sc, col = cells_2x2[r][c]
            x0, y0 = 132 + c * 234, 354 + r * 170
            draw.rounded_rectangle(
                (x0, y0, x0 + 216, y0 + 150),
                radius=11,
                fill=_fade(CARD_INNER, a1),
                outline=_fade(col, a1),
                width=2,
            )
            draw.text(
                (x0 + 108, y0 + 54),
                lbl,
                font=_font("mb", 24),
                fill=_fade(TEXT_PRIMARY, a1),
                anchor="mm",
            )
            draw.text(
                (x0 + 108, y0 + 102),
                f"wave = {sc}",
                font=_font("mr", 16),
                fill=_fade(col, a1),
                anchor="mm",
            )
    draw.text(
        (358, 760),
        "2 wave() iterations from any cursor",
        font=_font("sr", 18),
        fill=_fade(TEXT_SECONDARY, a1),
        anchor="mm",
    )
    draw.text(
        (358, 798),
        "Climb uphill -> press A at FIGHT peak",
        font=_font("mb", 16),
        fill=_fade(ACCENT_GOLD, a1),
        anchor="mm",
    )

    # Center: 4x1 Move Menu Grid (x=664..1256)
    a2 = _stage(sec, 0.65, 0.45)
    draw.rounded_rectangle(
        (664, 260, 1256, 868),
        radius=14,
        fill=_fade(CARD_BG, a2),
        outline=_fade(ACCENT_CORAL, a2 * 0.8),
        width=2,
    )
    draw.text(
        (688, 294),
        "2. BATTLE MOVE MENU (4x1 GRID)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_CORAL, a2),
        anchor="lm",
    )
    moves = (
        ("1. SCRATCH", "pwr=40 • no STAB", "score=11.64", "wave=12.39", ACCENT_CYAN),
        ("2. GROWL", "pwr=0 • status", "score= 1.00", "wave=12.64", TEXT_MUTED),
        ("3. EMBER", "pwr=40 • FIRE STAB", "score=12.89", "wave=12.89 (PEAK)", ACCENT_GOLD),
        ("4. ---", "0 PP (masked)", "score= 0.00", "wave=12.64", TEXT_MUTED),
    )
    for r, (mn, md, msc, mwv, col) in enumerate(moves):
        y0 = 342 + r * 114
        draw.rounded_rectangle(
            (692, y0, 1228, y0 + 96),
            radius=10,
            fill=_fade(CARD_INNER, a2),
            outline=_fade(col, a2),
            width=2 if r == 2 else 1,
        )
        draw.text(
            (714, y0 + 30),
            mn,
            font=_font("mb", 20),
            fill=_fade(TEXT_PRIMARY if r != 3 else TEXT_MUTED, a2),
            anchor="lm",
        )
        draw.text(
            (714, y0 + 64), md, font=_font("mr", 14), fill=_fade(TEXT_SECONDARY, a2), anchor="lm"
        )
        draw.text((1206, y0 + 30), msc, font=_font("mb", 17), fill=_fade(col, a2), anchor="rm")
        draw.text((1206, y0 + 64), mwv, font=_font("mr", 14), fill=_fade(col, a2), anchor="rm")
    draw.text(
        (960, 828),
        "4 wave() iterations -> cursor climbs to EMBER -> press A",
        font=_font("mb", 15),
        fill=_fade(ACCENT_GOLD, a2),
        anchor="mm",
    )

    # Right: 2-Weight Scorer + STAB Knockout (x=1300..1824)
    a3 = _stage(sec, 1.05, 0.45)
    draw.rounded_rectangle(
        (1300, 260, 1824, 868),
        radius=14,
        fill=_fade(CARD_BG, a3),
        outline=_fade(ACCENT_EMERALD, a3 * 0.8),
        width=2,
    )
    draw.text(
        (1324, 294),
        "3. TWO BATTLE WEIGHTS (4 B FP16)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_EMERALD, a3),
        anchor="lm",
    )
    draw.rounded_rectangle(
        (1324, 342, 1800, 500),
        radius=10,
        fill=_fade(CARD_INNER, a3),
        outline=_fade(BORDER_DIM, a3),
        width=1,
    )
    draw.text(
        (1346, 378),
        "move_w[0] = 2.00  (log2 power)",
        font=_font("mb", 18),
        fill=_fade(ACCENT_CYAN, a3),
        anchor="lm",
    )
    draw.text(
        (1346, 418),
        "move_w[1] = 1.25  (STAB bonus)",
        font=_font("mb", 18),
        fill=_fade(ACCENT_GOLD, a3),
        anchor="lm",
    )
    draw.text(
        (1346, 462),
        "2^(1.25 / 2.0) = 1.54x effective STAB",
        font=_font("mr", 15),
        fill=_fade(TEXT_SECONDARY, a3),
        anchor="lm",
    )

    draw.rounded_rectangle(
        (1324, 526, 1800, 840),
        radius=10,
        fill=_fade(CARD_INNER, a3),
        outline=_fade(ACCENT_CORAL, a3),
        width=1,
    )
    draw.text(
        (1346, 560),
        "LEAVE-ONE-WEIGHT-OUT ABLATION (n=20)",
        font=_font("mb", 14),
        fill=_fade(ACCENT_CORAL, a3),
        anchor="lm",
    )
    _draw_wrap_text(
        draw,
        "Zeroing w_stab (1.25 -> 0) is 1 of 7 significant knockouts (p < 0.002): wins drop 20/20 -> 11/20 (55%) as Charmander picks Scratch over Ember.",
        1346,
        594,
        430,
        _font("sr", 18),
        _fade(TEXT_PRIMARY, a3),
        28,
    )
    draw.text(
        (1346, 774),
        "Zero hardcoded Python move dict:",
        font=_font("mb", 15),
        fill=_fade(ACCENT_EMERALD, a3),
        anchor="lm",
    )
    draw.text(
        (1346, 804),
        "All 165 moves read from ROM 0x38000",
        font=_font("mr", 15),
        fill=_fade(TEXT_SECONDARY, a3),
        anchor="lm",
    )
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 8: card_wave_disclosures (Bytes-vs-Win-Rate Frontier + 100 Unseen Dungeons)
# ---------------------------------------------------------------------------
def _render_card_wave_disclosures(sec: float, duration: float) -> np.ndarray:
    return _animate_chart_reveal(_cached_chart_image("frontier"), sec, duration)


# ---------------------------------------------------------------------------
# Card 9: card_384_next (Full Boundaries, Disclosures & GitHub)
# ---------------------------------------------------------------------------
def _render_card_384_next(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)
    _draw_header(
        draw,
        "ARCHITECTURAL BOUNDARIES  •  OPEN SOURCE",
        "Exact Scope, Footprint Disclosures & Tracked Benchmarks",
        "Every weight, failure trace, SHA-256 hash, and reproduction command is public on GitHub.",
        ACCENT_EMERALD,
        _stage(sec, 0.0, 0.45),
    )

    boxes = (
        (
            "FOOTPRINT",
            ACCENT_CYAN,
            "34 B Weights + 4.58 KB State",
            "17 fp16 scalars (0 buffers) + 4,688 B persistent uint8 state (< 8 KB 1989 GB WRAM). Formula ~225 KB grid scratch (~293 KB live PyTorch peak).",
        ),
        (
            "CODE BOUNDARY",
            ACCENT_AMBER,
            "1,079 Lines in models/wave_brain.py",
            "5 core wave/policy functions are AST-verified zero-branch; perception marshaling and uint8 table bookkeeping use standard Python.",
        ),
        (
            "INPUTS & SCOPE",
            ACCENT_VIOLET,
            "Read-Only WRAM (Pallet -> Brock)",
            "Reads WRAM walkability, map_id/dims, conn keys, party/bag/NPC/dialogue state, ROM 0x38000 moves. Never reads obs.warps.",
        ),
    )
    rw, rgap, ry0, ry1 = 552, 36, 260, 628
    for idx, (tag, col, title, body) in enumerate(boxes):
        ar = _stage(sec, 0.25 + idx * 0.28, 0.45)
        if ar <= 0.01:
            continue
        rx0 = 96 + idx * (rw + rgap)
        dy = int(round((1.0 - ar) * 18))
        draw.rounded_rectangle(
            (rx0, ry0 + dy, rx0 + rw, ry1 + dy),
            radius=14,
            fill=_fade(CARD_BG, ar),
            outline=_fade(col, ar * 0.8),
            width=2,
        )
        draw.rounded_rectangle(
            (rx0 + 26, ry0 + 28 + dy, rx0 + 210, ry0 + 60 + dy),
            radius=8,
            fill=_fade(CARD_INNER, ar),
            outline=_fade(col, ar),
            width=1,
        )
        draw.text(
            (rx0 + 118, ry0 + 44 + dy), tag, font=_font("mb", 15), fill=_fade(col, ar), anchor="mm"
        )
        draw.text(
            (rx0 + 26, ry0 + 104 + dy),
            title,
            font=_font("sb", 25),
            fill=_fade(TEXT_PRIMARY, ar),
            anchor="lm",
        )
        _draw_wrap_text(
            draw,
            body,
            rx0 + 26,
            ry0 + 144 + dy,
            rw - 52,
            _font("sr", 19),
            _fade(TEXT_SECONDARY, ar),
            30,
        )

    a_repo = _stage(sec, 1.15, 0.45)
    draw.rounded_rectangle(
        (96, 672, 1824, 864),
        radius=14,
        fill=_fade(CARD_INNER, a_repo),
        outline=_fade(ACCENT_EMERALD, a_repo * 0.8),
        width=2,
    )
    draw.text(
        (WIDTH // 2, 722),
        "ALL 17 WEIGHTS, CHARTS & TRACKED BENCHMARKS/*.JSON",
        font=_font("mb", 15),
        fill=_fade(ACCENT_EMERALD, a_repo),
        anchor="mm",
    )
    draw.text(
        (WIDTH // 2, 772),
        "github.com/swarmt/zero-training-pokemon-transformer",
        font=_font("mb", 30),
        fill=_fade(TEXT_PRIMARY, a_repo),
        anchor="mm",
    )
    draw.text(
        (WIDTH // 2, 824),
        "MIT License  •  524 Game Boy episodes + 100 unseen dungeons (2 modes, fp16)  •  Credit: pret/pokered",
        font=_font("sr", 18),
        fill=_fade(TEXT_SECONDARY, a_repo),
        anchor="mm",
    )
    return np.asarray(img, dtype=np.uint8)


_CARD_RENDERERS_V2: dict[str, Callable[[float, float], np.ndarray]] = {
    "card_384_overview": _render_card_384_overview,
    "card_384_contrast": _render_card_384_contrast,
    "card_384_papers": _render_card_384_papers,
    "card_conv_bfs_math": _render_card_conv_bfs_math,
    "card_world_graph_gnn": _render_card_world_graph_gnn,
    "card_384_neuron_circuit": _render_card_384_neuron_circuit,
    "card_384_battle_mlp": _render_card_384_battle_mlp,
    "card_wave_disclosures": _render_card_wave_disclosures,
    "card_384_next": _render_card_384_next,
}


def render_graphic_clip(
    graphic_id: str,
    duration_sec: float,
    fps: int = 30,
) -> Iterator[np.ndarray]:
    """Yield animated ``(1080, 1920, 3)`` uint8 RGB frames for one of the 9 WaveBrain v3 cards."""
    if graphic_id not in _CARD_RENDERERS_V2:
        raise ValueError(f"Unknown v2 graphic_id {graphic_id!r}; expected one of {GRAPHIC_IDS_V2}")
    renderer = _CARD_RENDERERS_V2[graphic_id]
    dur = max(0.1, float(duration_sec))
    fps_i = max(1, int(fps))
    n_frames = max(1, int(round(dur * fps_i)))
    for idx in range(n_frames):
        yield renderer(idx / float(fps_i), dur)
