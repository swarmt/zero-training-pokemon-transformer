"""Flagship 1080p Antigravity Obsidian-Black motion graphic cards for the 422-parameter model.

Self-contained 1080p motion graphics, live 24-ReLU neural oscilloscope renderer, and
subtitle/pill overlay engine using the Antigravity UI obsidian-black palette
(#09090B / #111114 / #26262C / cyan #22D3EE / amber #FBBF24 / emerald #34D399 / violet #A78BFA).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from viz.visualizer import (
    _MONO_BOLD_CANDIDATES,
    _MONO_REG_CANDIDATES,
    _SANS_BOLD_CANDIDATES,
    _SANS_REG_CANDIDATES,
    ACCENT_AMBER,
    ACCENT_AMBER_BG,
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
    WAVE_CMAP_LUT,
    _find_font_path,
    _load_font,
)

WIDTH = 1920
HEIGHT = 1080

ACCENT_RED = (248, 113, 113)  # #F87171
ACCENT_RED_BG = (48, 18, 22)  # #301216
ACCENT_VIOLET = (167, 139, 250)  # #A78BFA
ACCENT_VIOLET_BG = (30, 22, 52)  # #1E1634
ACCENT_EMERALD_BG = (12, 36, 30)  # #0C241E


# ---------------------------------------------------------------------------
# Easing, Color, Typography & Circuit Drawing Helpers (Self-Contained)
# ---------------------------------------------------------------------------
def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (min(1.0, x))


def _ease_out_cubic(x: float) -> float:
    u = _clamp01(x)
    return 1.0 - (1.0 - u) ** 3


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


def _fade(
    color: tuple[int, int, int], alpha: float, bg: tuple[int, int, int] = CARD_BG
) -> tuple[int, int, int]:
    return _lerp_color(bg, color, alpha)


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
    """Antigravity UI obsidian-black 1920x1080 backdrop with subtle neutral charcoal micro-dots."""
    arr = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    arr[:, :] = BG_DARK
    arr[14::28, 14::28] = (20, 20, 24)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (24, 24, WIDTH - 24, HEIGHT - 24), radius=18, outline=BORDER_DIM, width=1
    )
    return np.array(img, dtype=np.uint8)


def _draw_header(
    draw: ImageDraw.ImageDraw,
    kicker: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    a_intro: float,
) -> None:
    """Draw a crisp obsidian-black motion graphic card header."""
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
        draw.text(
            (kx + 12, ky),
            kicker,
            font=_font("mb", 14),
            fill=_fade(accent, a_intro, BG_DARK),
            anchor="lm",
        )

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


def _draw_circuit_wire(
    draw: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float,
    pulse_t: float | None = None,
    width: int = 2,
    arrow: bool = True,
) -> None:
    """Draw a crisp circuit wire with optional animated signal pulse dot and arrowhead."""
    if alpha <= 0.02:
        return
    c_wire = _fade(_lerp_color(BORDER_SUBTLE, color, 0.72), alpha, BG_DARK)
    x0, y0 = p0
    x1, y1 = p1
    draw.line((x0, y0, x1, y1), fill=c_wire, width=width)
    if arrow:
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length > 8.0:
            ux, uy = dx / length, dy / length
            px, py = -uy, ux
            al = 8.0
            tip = (x1, y1)
            left = (int(round(x1 - ux * al + px * 5.0)), int(round(y1 - uy * al + py * 5.0)))
            right = (int(round(x1 - ux * al - px * 5.0)), int(round(y1 - uy * al - py * 5.0)))
            draw.polygon([tip, left, right], fill=c_wire)
    if pulse_t is not None and alpha > 0.3:
        u = pulse_t % 1.0
        px = int(round(x0 + (x1 - x0) * u))
        py = int(round(y0 + (y1 - y0) * u))
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=_fade(color, alpha, BG_DARK))
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(255, 255, 255))


def _draw_neuron_node(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    radius: int,
    label: str,
    sub: str,
    color: tuple[int, int, int],
    alpha: float,
    glow: float = 0.0,
) -> None:
    """Draw an individual ReLU neuron node with crisp ring, label, and sub-formula."""
    if alpha <= 0.02:
        return
    bg_mix = 0.22 + 0.26 * _clamp01(glow)
    fill_c = _fade(_lerp_color(CARD_INNER, color, bg_mix), alpha, CARD_BG)
    out_c = _fade(_lerp_color(color, (255, 255, 255), 0.30 * _clamp01(glow)), alpha, CARD_BG)
    if glow > 0.25:
        draw.ellipse(
            (cx - radius - 3, cy - radius - 3, cx + radius + 3, cy + radius + 3),
            outline=_fade(color, alpha * 0.45 * glow, CARD_BG),
            width=2,
        )
    draw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius), fill=fill_c, outline=out_c, width=2
    )
    draw.text(
        (cx, cy - 5),
        label,
        font=_font("mb", 13 if len(label) <= 5 else 11),
        fill=_fade(TEXT_PRIMARY, alpha, CARD_BG),
        anchor="mm",
    )
    draw.text(
        (cx, cy + 10), sub, font=_font("mr", 10), fill=_fade(color, alpha, CARD_BG), anchor="mm"
    )


def _sanitize_overlay_text(text: str) -> str:
    """Replace rare Unicode math symbols unsupported by FiraMono/FiraSans so zero tofu boxes render."""
    return (
        text.replace(chr(0x2016), "||")
        .replace(chr(0x1D40), "^T")
        .replace(chr(0x2208), "in")
        .replace(chr(0x2194), "/")
    )


def burn_subtitle_overlay(
    frame_rgb: np.ndarray,
    lines: list[str],
    act_label: str = "",
    badge_text: str = "",
) -> np.ndarray:
    """Overlay crisp Antigravity obsidian-black lower-third subtitles and top-margin act/caption pills."""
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

    # 1. Top-center act_label & badge_text pills (sits cleanly inside empty header gap x=700..1160, y=24..84)
    if clean_act or clean_badge:
        act_font = _font("mb", max(9, int(round(11 * s))))
        badge_font = _font("mb", max(9, int(round(12 * s))))
        meas = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        max_pill_w = int(round(456 * sx))

        def _fit_text(
            txt: str, fnt: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_w: int
        ) -> str:
            t = txt.upper()
            while len(t) > 6 and meas.textlength(t, font=fnt) > max_w:
                t = t[:-2] + "…"
            return t

        act_txt = (
            _fit_text(clean_act, act_font, max_pill_w - int(round(24 * s))) if clean_act else ""
        )
        badge_txt = (
            _fit_text(clean_badge, badge_font, max_pill_w - int(round(24 * s)))
            if clean_badge
            else ""
        )

        act_w = int(round(meas.textlength(act_txt, font=act_font) + 22 * s)) if act_txt else 0
        act_h = int(round(22 * s)) if act_txt else 0
        badge_w = (
            int(round(meas.textlength(badge_txt, font=badge_font) + 22 * s)) if badge_txt else 0
        )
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
                fill=(9, 9, 11, 224),
                outline=(38, 38, 44, 235),
                width=1,
            )
            od.text(
                (rcx, cur_y + act_h // 2),
                act_txt,
                font=act_font,
                fill=(156, 158, 166, 255),
                anchor="mm",
            )
            cur_y += act_h + vgap

        if badge_txt:
            bx0 = rcx - badge_w // 2
            bx1 = bx0 + badge_w
            od.rounded_rectangle(
                (bx0, cur_y, bx1 - 1, cur_y + badge_h - 1),
                radius=max(4, int(round(6 * s))),
                fill=(12, 30, 36, 230),
                outline=(34, 211, 238, 220),
                width=1,
            )
            od.text(
                (rcx, cur_y + badge_h // 2),
                badge_txt,
                font=badge_font,
                fill=(34, 211, 238, 255),
                anchor="mm",
            )

        out[ty0:ty1, tx0:tx1] = np.array(
            Image.alpha_composite(base_roi, ov).convert("RGB"), dtype=np.uint8, copy=True
        )

    # 2. Compact obsidian-black lower-third subtitle pill anchored to bottom edge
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
            fill=(9, 9, 11, 226),
            outline=(44, 44, 52, 240),
            width=max(1, int(round(1.5 * s))),
        )
        for idx, ln in enumerate(shown):
            ly = pad_y + idx * line_h + line_h // 2
            od.text((roi_cx + 1, ly + 1), ln, font=sub_font, fill=(0, 0, 0, 215), anchor="mm")
            od.text((roi_cx, ly), ln, font=sub_font, fill=(244, 244, 246, 255), anchor="mm")

        out[ry0:ry1, rx0:rx1] = np.array(
            Image.alpha_composite(base_roi, ov).convert("RGB"), dtype=np.uint8, copy=True
        )

    return out


GRAPHIC_IDS_V2: tuple[str, ...] = (
    "card_384_overview",
    "card_384_contrast",
    "card_384_papers",
    "card_conv_bfs_math",
    "card_world_graph_gnn",
    "card_384_neuron_circuit",
    "card_384_battle_mlp",
    "card_384_honest_verdict",
    "card_384_next",
)
GRAPHIC_IDS = GRAPHIC_IDS_V2


# ---------------------------------------------------------------------------
# Card 1: card_384_overview -- End-to-End 422-Param Fog-of-War Pipeline
# ---------------------------------------------------------------------------
def _render_card_384_overview(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "SYSTEM ARCHITECTURE  •  422 PARAMETERS (844 BYTES FP16)",
        "Zero-Training Fog-of-War Mapping for Pokemon Red & Blue",
        "Read-only 9x10 Game Boy viewport, Episodic Map Memory, and one 422-float PyTorch module.",
        ACCENT_CYAN,
        a_hdr,
    )

    # 4-stage horizontal flow pipeline (y = 262..618)
    stages = [
        (
            "STAGE 1",
            "Read-Only WRAM & ROM",
            ACCENT_EMERALD,
            (
                "9x10 tile view + map bounds",
                "Visible NPCs & warp metadata",
                "165 moves from ROM 0x38000",
                "Zero RAM writes or pokes",
            ),
        ),
        (
            "STAGE 2",
            "Episodic Map Memory",
            ACCENT_CYAN,
            (
                "Starts 0% tiles seen at step 0",
                "Reveals 9x10 tiles as Red walks",
                "GoalMuxNet picks priority goals",
                "Zero hardcoded route coords",
            ),
        ),
        (
            "STAGE 3",
            "422-Param PyTorch Net",
            ACCENT_GOLD,
            (
                "66p ConvNet + 19p Map GNN",
                "265p Gen 1 Battle MLP",
                "20p Frontier & GoalMuxNet",
                "52p 6-Flag ModeGate MLP",
            ),
        ),
        (
            "STAGE 4",
            "94/100 (94%) Shifted-RNG",
            ACCENT_AMBER,
            (
                "Red: 47/50 (d=0: 5,701 steps)",
                "Blue: 47/50 (d=0: 5,598 steps)",
                "2/2 fp16 (844 B) • 0 Blue code",
                "STAB ablation: 2/20 (10%)",
            ),
        ),
    ]

    box_w = 398
    gap = 46
    y0, y1 = 264, 616
    pulse = sec * 0.7

    for idx, (kicker, title, col, bullets) in enumerate(stages):
        a = _stage(sec, 0.25 + idx * 0.30, 0.50)
        if a <= 0.01:
            continue
        x0 = 96 + idx * (box_w + gap)
        x1 = x0 + box_w
        dy = int(round((1.0 - a) * 20))
        draw.rounded_rectangle(
            (x0, y0 + dy, x1, y1 + dy),
            radius=14,
            fill=_fade(CARD_BG, a, BG_DARK),
            outline=_fade(col, a * 0.85, BG_DARK),
            width=2,
        )
        draw.rounded_rectangle(
            (x0 + 22, y0 + 22 + dy, x0 + 132, y0 + 50 + dy),
            radius=6,
            fill=_fade(_lerp_color(CARD_INNER, col, 0.18), a),
            outline=_fade(col, a),
            width=1,
        )
        draw.text(
            (x0 + 77, y0 + 36 + dy), kicker, font=_font("mb", 13), fill=_fade(col, a), anchor="mm"
        )
        draw.text(
            (x0 + 22, y0 + 82 + dy),
            title,
            font=_font("sb", 25),
            fill=_fade(TEXT_PRIMARY, a),
            anchor="lm",
        )
        draw.line(
            (x0 + 22, y0 + 108 + dy, x1 - 22, y0 + 108 + dy), fill=_fade(BORDER_DIM, a), width=1
        )
        for bi, bt in enumerate(bullets):
            by = y0 + 144 + bi * 48 + dy
            draw.ellipse((x0 + 24, by - 4, x0 + 32, by + 4), fill=_fade(col, a))
            draw.text(
                (x0 + 44, by),
                bt,
                font=_font("sr", 19),
                fill=_fade(TEXT_PRIMARY if bi == 0 else TEXT_SECONDARY, a),
                anchor="lm",
            )

        if idx > 0:
            prev_x1 = 96 + (idx - 1) * (box_w + gap) + box_w
            _draw_circuit_wire(
                draw,
                (prev_x1 + 4, (y0 + y1) // 2),
                (x0 - 4, (y0 + y1) // 2),
                col,
                a,
                pulse + idx * 0.25,
                width=3,
            )

    # Bottom 5-Tile Footprint & Result Strip (y = 656..876)
    _stage(sec, 1.55, 0.55)
    tiles = [
        ("422", "DENSE PARAMETERS", "190 non-zero floats", ACCENT_CYAN),
        ("844 B", "FP16 FOOTPRINT", "1.65 KB in float32", ACCENT_GOLD),
        ("0", "GRADIENT STEPS", "Hand-compiled weights", ACCENT_EMERALD),
        ("0", "ROUTE COORDINATES", "Zero hardcoded (x, y)", ACCENT_VIOLET),
        ("94 / 100", "SHIFTED-RNG WINS", "47/50 Red • 47/50 Blue • 2/2 fp16", ACCENT_AMBER),
    ]
    tw = 330
    tgap = 19
    ty0, ty1 = 660, 868
    for i, (big, lbl, sub, col) in enumerate(tiles):
        at = _stage(sec, 1.65 + i * 0.14, 0.45)
        if at <= 0.01:
            continue
        tx0 = 96 + i * (tw + tgap)
        cxm = tx0 + tw // 2
        draw.rounded_rectangle(
            (tx0, ty0, tx0 + tw, ty1),
            radius=14,
            fill=_fade(CARD_INNER, at, BG_DARK),
            outline=_fade(col, at * 0.75, BG_DARK),
            width=2,
        )
        draw.text(
            (cxm, ty0 + 34), lbl, font=_font("mb", 13), fill=_fade(col, at, BG_DARK), anchor="mm"
        )
        draw.text(
            (cxm, ty0 + 104),
            big,
            font=_font("mb", 46),
            fill=_fade(TEXT_PRIMARY, at, BG_DARK),
            anchor="mm",
        )
        draw.text(
            (cxm, ty0 + 166),
            sub,
            font=_font("sr", 16),
            fill=_fade(TEXT_SECONDARY, at, BG_DARK),
            anchor="mm",
        )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 2: card_384_contrast -- RL vs Weight-Space Programming (Respectful)
# ---------------------------------------------------------------------------
def _render_card_384_contrast(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.50)
    _draw_header(
        draw,
        "TWO COMPLETELY DIFFERENT PARADIGMS",
        "Reinforcement Learning  &  Weight-Space Programming",
        "RL learns vision and exploration from raw pixels (genuinely hard). WSP compiles known algorithms into weights.",
        ACCENT_CYAN,
        a_hdr,
    )

    # Left Card: Peter Whidden (2023)
    a_l = _stage(sec, 0.30, 0.60)
    lx0, ly0, lx1, ly1 = 96, 266, 918, 876
    ldy = int(round((1.0 - a_l) * 20))
    draw.rounded_rectangle(
        (lx0, ly0 + ldy, lx1, ly1 + ldy),
        radius=16,
        fill=_fade(CARD_BG, a_l, BG_DARK),
        outline=_fade(ACCENT_CORAL, a_l * 0.7, BG_DARK),
        width=2,
    )
    draw.rounded_rectangle(
        (lx0 + 28, ly0 + 26 + ldy, lx0 + 300, ly0 + 58 + ldy),
        radius=8,
        fill=_fade(ACCENT_AMBER_BG, a_l),
        outline=_fade(ACCENT_CORAL, a_l),
        width=1,
    )
    draw.text(
        (lx0 + 164, ly0 + 42 + ldy),
        "REINFORCEMENT LEARNING",
        font=_font("mb", 15),
        fill=_fade(ACCENT_CORAL, a_l),
        anchor="mm",
    )
    draw.text(
        (lx0 + 28, ly0 + 94 + ldy),
        "Peter Whidden (2023)",
        font=_font("sb", 32),
        fill=_fade(TEXT_PRIMARY, a_l),
        anchor="lm",
    )
    draw.text(
        (lx0 + 28, ly0 + 130 + ldy),
        "PWhiddy/PokemonRedExperiments  •  PPO on Game Boy",
        font=_font("mr", 17),
        fill=_fade(TEXT_SECONDARY, a_l),
        anchor="lm",
    )

    a_cnt = _stage(sec, 0.80, 1.0)
    hrs_val = int(round(50000 * a_cnt))
    draw.rounded_rectangle(
        (lx0 + 28, ly0 + 166 + ldy, lx1 - 28, ly0 + 292 + ldy),
        radius=12,
        fill=_fade(CARD_INNER, a_l),
        outline=_fade(BORDER_DIM, a_l),
        width=1,
    )
    draw.text(
        (lx0 + 52, ly0 + 196 + ldy),
        "SIMULATED GAMEPLAY TRAINING",
        font=_font("mb", 13),
        fill=_fade(TEXT_MUTED, a_l),
        anchor="lm",
    )
    draw.text(
        (lx0 + 52, ly0 + 246 + ldy),
        f"~{hrs_val:,} hours",
        font=_font("mb", 46),
        fill=_fade(ACCENT_AMBER, a_l),
        anchor="lm",
    )

    left_rows = [
        ("INPUT", "Raw 160x144 Game Boy pixels"),
        ("METHOD", "PPO policy gradient optimization"),
        ("SCOPE", "General: learns perception & exploration"),
        ("STRENGTH", "Discovers gameplay from scratch via reward"),
    ]
    for idx, (k, v) in enumerate(left_rows):
        ar = _stage(sec, 1.05 + idx * 0.22, 0.45)
        ry = ly0 + 334 + idx * 66 + ldy
        draw.line((lx0 + 28, ry - 20, lx1 - 28, ry - 20), fill=_fade(BORDER_DIM, ar), width=1)
        draw.text(
            (lx0 + 36, ry + 6), k, font=_font("mb", 14), fill=_fade(TEXT_MUTED, ar), anchor="lm"
        )
        draw.text(
            (lx0 + 224, ry + 6), v, font=_font("sr", 20), fill=_fade(TEXT_PRIMARY, ar), anchor="lm"
        )

    # Right Card: Weight-Space Programming (422 params)
    a_r = _stage(sec, 0.65, 0.60)
    rx0, ry0, rx1, ry1 = 1002, 266, 1824, 876
    rdy = int(round((1.0 - a_r) * 20))
    draw.rounded_rectangle(
        (rx0, ry0 + rdy, rx1, ry1 + rdy),
        radius=16,
        fill=_fade(CARD_BG, a_r, BG_DARK),
        outline=_fade(ACCENT_CYAN, a_r * 0.85, BG_DARK),
        width=2,
    )
    draw.rounded_rectangle(
        (rx0 + 28, ry0 + 26 + rdy, rx0 + 332, ry0 + 58 + rdy),
        radius=8,
        fill=_fade(ACCENT_CYAN_BG, a_r),
        outline=_fade(ACCENT_CYAN, a_r),
        width=1,
    )
    draw.text(
        (rx0 + 180, ry0 + 42 + rdy),
        "WEIGHT-SPACE PROGRAMMING",
        font=_font("mb", 15),
        fill=_fade(ACCENT_CYAN, a_r),
        anchor="mm",
    )
    draw.text(
        (rx0 + 28, ry0 + 94 + rdy),
        "This Experiment (Zero Training)",
        font=_font("sb", 32),
        fill=_fade(TEXT_PRIMARY, a_r),
        anchor="lm",
    )
    draw.text(
        (rx0 + 28, ry0 + 130 + rdy),
        "Hand-compiled PyTorch floats  •  requires_grad=False",
        font=_font("mr", 17),
        fill=_fade(TEXT_SECONDARY, a_r),
        anchor="lm",
    )

    draw.rounded_rectangle(
        (rx0 + 28, ry0 + 166 + rdy, rx1 - 28, ry0 + 292 + rdy),
        radius=12,
        fill=_fade(CARD_INNER, a_r),
        outline=_fade(ACCENT_CYAN, a_r * 0.5),
        width=1,
    )
    draw.text(
        (rx0 + 52, ry0 + 196 + rdy),
        "TRAINING TIME  •  TOTAL MODEL SIZE",
        font=_font("mb", 13),
        fill=_fade(TEXT_MUTED, a_r),
        anchor="lm",
    )
    draw.text(
        (rx0 + 52, ry0 + 246 + rdy),
        "0.00 hrs",
        font=_font("mb", 46),
        fill=_fade(ACCENT_EMERALD, a_r),
        anchor="lm",
    )
    draw.text(
        (rx0 + 324, ry0 + 246 + rdy),
        "422 params",
        font=_font("mb", 40),
        fill=_fade(ACCENT_CYAN, a_r),
        anchor="lm",
    )
    draw.text(
        (rx1 - 46, ry0 + 248 + rdy),
        "844 B",
        font=_font("mb", 24),
        fill=_fade(ACCENT_GOLD, a_r),
        anchor="rm",
    )

    right_rows = [
        ("INPUT", "Clean read-only 9x10 WRAM (no raw pixels)"),
        ("ARCHITECTURE", "66p Conv + 19p GNN + 265p MLP + 20p Mux + 52p Gate"),
        ("SCOPE", "Narrow: compiles BFS, GNN, Mux & Gen 1 rules"),
        ("GRADIENT STEPS", "0  (190 non-zero floats, 1.65 KB fp32)"),
    ]
    for idx, (k, v) in enumerate(right_rows):
        ar = _stage(sec, 1.45 + idx * 0.22, 0.45)
        ry = ry0 + 334 + idx * 66 + rdy
        draw.line((rx0 + 28, ry - 20, rx1 - 28, ry - 20), fill=_fade(BORDER_DIM, ar), width=1)
        draw.text(
            (rx0 + 36, ry + 6), k, font=_font("mb", 14), fill=_fade(TEXT_MUTED, ar), anchor="lm"
        )
        vcol = ACCENT_EMERALD if idx == 3 else TEXT_PRIMARY
        draw.text((rx0 + 224, ry + 6), v, font=_font("sr", 20), fill=_fade(vcol, ar), anchor="lm")

    # Subtle neutral divider line
    a_div = _stage(sec, 0.85, 0.45)
    if a_div > 0.05:
        draw.line(
            (WIDTH // 2, 310, WIDTH // 2, 830), fill=_fade(BORDER_DIM, a_div, BG_DARK), width=1
        )
        draw.ellipse(
            (WIDTH // 2 - 5, 565, WIDTH // 2 + 5, 575), fill=_fade(BORDER_SUBTLE, a_div, BG_DARK)
        )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 3: card_384_papers -- Research Lineage (RASP -> LoopedWSP -> Looped ConvNets)
# ---------------------------------------------------------------------------
def _render_card_384_papers(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "THE RESEARCH LINEAGE",
        "Weight-Space Programming & Looped Spatial Architectures",
        "Four papers and a research blog that inspired this 422-parameter Game Boy experiment.",
        ACCENT_CYAN,
        a_hdr,
    )

    papers = [
        (
            "ICML 2021",
            "Weiss, Goldberg & Yahav",
            "Thinking Like Transformers (RASP)",
            "Showed how attention and MLP layers map onto a clean algorithmic programming language.",
            ACCENT_CYAN_SOFT,
            False,
        ),
        (
            "NeurIPS 2023",
            "Lindner, Kramar, Farquhar, Rahtz, McGrath & Mikulik (DeepMind)",
            "Tracr: Compiled Transformers as a Laboratory for Interpretability",
            "Compiled RASP programs directly into exact neural network weights without gradient descent.",
            ACCENT_CYAN_SOFT,
            False,
        ),
        (
            "ICML 2023",
            "Giannou, Rajput, Sohn, Lee, Lee & Papailiopoulos",
            "Looped Transformers as Programmable Computers",
            "Demonstrated that looping a single weight-tied block T times acts as a programmable computer.",
            ACCENT_VIOLET,
            False,
        ),
        (
            "Research Blog",
            "Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan (+ Claude Opus 5.5) • MBZUAI",
            "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning",
            "A single looped block solving 30x30 / 60x60 / 100x100 mazes at 100% accuracy.",
            ACCENT_AMBER,
            False,
        ),
        (
            "Dec 2026",
            "Chaohao Yang, Jin Hong Moon & Anand Bhattad  (Johns Hopkins • arXiv:2612.37755)",
            "ConvNets Beat Transformers in Parameter-Matched Looped Vision Models",
            "Showed looped spatial convolutions beat parameter-matched attention on ImageNet recognition, DINO self-supervision & image generation.",
            ACCENT_CORAL,
            False,
        ),
        (
            "THIS VIDEO",
            "A neat application of LoopedWSP + Looped ConvNets  •  422 Params (844 B fp16)",
            "66p ConvNet + 19p GNN + 265p Battle MLP + 20p GoalMux + 52p ModeGate",
            "Fog-of-War mapping (zero hardcoded coords) beating Brock on both Pokemon Red and blind Pokemon Blue.",
            ACCENT_EMERALD,
            True,
        ),
    ]

    rail_x = 148
    top_y = 250
    step_y = 106
    card_h = 92

    a_rail = _stage(sec, 0.20, 1.8)
    rail_end = top_y + int(round((len(papers) - 1) * step_y * a_rail)) + card_h // 2
    draw.line((rail_x, top_y + card_h // 2, rail_x, rail_end), fill=BORDER_SUBTLE, width=3)

    for idx, (tag, authors, title, desc, accent, is_hero) in enumerate(papers):
        a = _stage(sec, 0.25 + idx * 0.34, 0.45)
        if a <= 0.01:
            continue
        cy = top_y + idx * step_y
        mid_y = cy + card_h // 2
        dx = int(round((1.0 - a) * 24))

        nr = 10 if is_hero else 7
        draw.ellipse(
            (rail_x - nr, mid_y - nr, rail_x + nr, mid_y + nr),
            fill=_fade(accent, a, BG_DARK),
            outline=_fade(TEXT_PRIMARY if is_hero else BG_DARK, a, BG_DARK),
            width=2,
        )
        draw.line(
            (rail_x + nr + 2, mid_y, 198 + dx, mid_y), fill=_fade(accent, a * 0.6, BG_DARK), width=2
        )

        cx0, cx1 = 198 + dx, 1824
        card_fill = (16, 32, 34) if is_hero else CARD_BG
        card_out = accent if is_hero else BORDER_SUBTLE
        draw.rounded_rectangle(
            (cx0, cy, cx1, cy + card_h),
            radius=11,
            fill=_fade(card_fill, a, BG_DARK),
            outline=_fade(card_out, a, BG_DARK),
            width=2 if is_hero else 1,
        )

        px0, px1 = cx0 + 18, cx0 + 162
        draw.rounded_rectangle(
            (px0, cy + 24, px1, cy + card_h - 24),
            radius=7,
            fill=_fade(_lerp_color(CARD_INNER, accent, 0.18), a, card_fill),
            outline=_fade(accent, a, card_fill),
            width=1,
        )
        draw.text(
            ((px0 + px1) // 2, mid_y),
            tag,
            font=_font("mb", 15),
            fill=_fade(accent, a, card_fill),
            anchor="mm",
        )

        tx = px1 + 22
        draw.text(
            (tx, cy + 22),
            title,
            font=_font("sb", 20 if is_hero else 19),
            fill=_fade(TEXT_PRIMARY, a, card_fill),
            anchor="lm",
        )
        draw.text(
            (tx, cy + 48),
            authors,
            font=_font("mr", 14),
            fill=_fade(accent if is_hero else TEXT_SECONDARY, a, card_fill),
            anchor="lm",
        )
        draw.text(
            (tx, cy + 72),
            desc,
            font=_font("sr", 15),
            fill=_fade(TEXT_SECONDARY, a, card_fill),
            anchor="lm",
        )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 4: card_conv_bfs_math -- 66-Param Looped ConvNet BFS Explainer
# ---------------------------------------------------------------------------
def _render_card_conv_bfs_math(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "SPATIAL BACKBONE  •  66 DENSE PARAMS (24 NON-ZERO)",
        "LoopedConvBFS: O(HW) Per Loop BFS in a 66-Param Looped ConvNet",
        "Inspired by Yang, Moon & Bhattad (Dec 2026): depthwise 3x3 + pointwise 1x1 ReLU + residual (plain ConvNet, not ConvNeXt V2).",
        ACCENT_CYAN,
        a_hdr,
    )

    # Top Row: 3 stages of the 66-param Looped ConvNet (y = 256..630)
    y0, y1 = 256, 628

    # Panel A: Depthwise 3x3 Cross Kernel (9 params)
    a1 = _stage(sec, 0.25, 0.50)
    p1x0, p1x1 = 96, 598
    draw.rounded_rectangle(
        (p1x0, y0, p1x1, y1),
        radius=14,
        fill=_fade(CARD_BG, a1, BG_DARK),
        outline=_fade(ACCENT_CYAN, a1 * 0.8, BG_DARK),
        width=2,
    )
    draw.text(
        (p1x0 + 24, y0 + 28),
        "1. DEPTHWISE 3x3 CONV  (9p, 4 nz)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_CYAN, a1),
        anchor="lm",
    )
    draw.text(
        (p1x0 + 24, y0 + 54),
        "Gathers 4-neighbor reachability sum Σr",
        font=_font("sr", 16),
        fill=_fade(TEXT_SECONDARY, a1),
        anchor="lm",
    )

    # Crisp 3x3 kernel visualization [[0,1,0],[1,0,1],[0,1,0]]
    kvals = ((0, 1, 0), (1, 0, 1), (0, 1, 0))
    kc = 68
    kx0 = p1x0 + (p1x1 - p1x0 - 3 * kc) // 2
    ky0 = y0 + 86
    for r in range(3):
        for c in range(3):
            v = kvals[r][c]
            x0, yy0 = kx0 + c * kc, ky0 + r * kc
            fc = ACCENT_CYAN_BG if v == 1 else CARD_INNER
            oc = ACCENT_CYAN if v == 1 else BORDER_DIM
            draw.rounded_rectangle(
                (x0 + 3, yy0 + 3, x0 + kc - 3, yy0 + kc - 3),
                radius=8,
                fill=_fade(fc, a1),
                outline=_fade(oc, a1),
                width=2 if v == 1 else 1,
            )
            draw.text(
                (x0 + kc // 2, yy0 + kc // 2),
                str(v),
                font=_font("mb", 28),
                fill=_fade(ACCENT_CYAN if v == 1 else TEXT_MUTED, a1),
                anchor="mm",
            )

    draw.text(
        ((p1x0 + p1x1) // 2, y1 - 44),
        "Zero-padding at map borders",
        font=_font("mr", 15),
        fill=_fade(TEXT_PRIMARY, a1),
        anchor="mm",
    )
    draw.text(
        ((p1x0 + p1x1) // 2, y1 - 22),
        "= intrinsic OOB sink (0 extra params)",
        font=_font("mr", 14),
        fill=_fade(ACCENT_CYAN_SOFT, a1),
        anchor="mm",
    )

    # Panel B: Pointwise 1x1 3-ReLU Flood Update (21 params)
    a2 = _stage(sec, 0.65, 0.50)
    p2x0, p2x1 = 650, 1270
    _draw_circuit_wire(
        draw,
        (p1x1 + 4, (y0 + y1) // 2),
        (p2x0 - 4, (y0 + y1) // 2),
        ACCENT_EMERALD,
        a2,
        sec * 0.7,
        width=3,
    )
    draw.rounded_rectangle(
        (p2x0, y0, p2x1, y1),
        radius=14,
        fill=_fade(CARD_BG, a2, BG_DARK),
        outline=_fade(ACCENT_EMERALD, a2 * 0.8, BG_DARK),
        width=2,
    )
    draw.text(
        (p2x0 + 24, y0 + 28),
        "2. POINTWISE 1x1 ReLU MLP  (21p, 16 nz)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_EMERALD, a2),
        anchor="lm",
    )
    draw.text(
        (p2x0 + 24, y0 + 54),
        "Looped T times on [walk, goal, r, Σr]",
        font=_font("sr", 16),
        fill=_fade(TEXT_SECONDARY, a2),
        anchor="lm",
    )

    # 3 ReLU Neuron Nodes inside Panel B
    conv_neurons = (
        ("n0: z+", "ReLU(4z-2)", "step up", ACCENT_EMERALD),
        ("n1: z-", "ReLU(4z-3)", "clamp <= 1", ACCENT_EMERALD),
        ("n2: r", "ReLU(r)", "old r", ACCENT_CYAN),
    )
    for ni, (nl, fml, desc, nc) in enumerate(conv_neurons):
        ncx = p2x0 + 114 + ni * 196
        ncy = y0 + 150
        g = 0.5 + 0.5 * math.sin(sec * 3.0 + ni * 1.1)
        _draw_neuron_node(draw, ncx, ncy, 44, nl, desc, nc, a2, glow=g)
        draw.text(
            (ncx, ncy + 62), fml, font=_font("mb", 14), fill=_fade(TEXT_PRIMARY, a2), anchor="mm"
        )

    draw.rounded_rectangle(
        (p2x0 + 24, y1 - 102, p2x1 - 24, y1 - 20),
        radius=10,
        fill=_fade(CARD_INNER, a2),
        outline=_fade(BORDER_DIM, a2),
        width=1,
    )
    draw.text(
        ((p2x0 + p2x1) // 2, y1 - 74),
        "r_new = clamp(walk·(r + Σr) + goal, 0, 1)",
        font=_font("mb", 16),
        fill=_fade(ACCENT_EMERALD, a2),
        anchor="mm",
    )
    draw.text(
        ((p2x0 + p2x1) // 2, y1 - 44),
        "v_next = v + r_new   (pw_fc1: 15p  +  pw_fc2: 6p)",
        font=_font("mr", 14),
        fill=_fade(TEXT_SECONDARY, a2),
        anchor="mm",
    )

    # Panel C: 4 Shifted 3x3 Readout Kernels (36 params)
    a3 = _stage(sec, 1.05, 0.50)
    p3x0, p3x1 = 1322, 1824
    _draw_circuit_wire(
        draw,
        (p2x1 + 4, (y0 + y1) // 2),
        (p3x0 - 4, (y0 + y1) // 2),
        ACCENT_GOLD,
        a3,
        sec * 0.7 + 0.3,
        width=3,
    )
    draw.rounded_rectangle(
        (p3x0, y0, p3x1, y1),
        radius=14,
        fill=_fade(CARD_BG, a3, BG_DARK),
        outline=_fade(ACCENT_GOLD, a3 * 0.8, BG_DARK),
        width=2,
    )
    draw.text(
        (p3x0 + 24, y0 + 28),
        "3. 4-DIR 3x3 READOUT  (36p, 4 nz)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_GOLD, a3),
        anchor="lm",
    )
    draw.text(
        (p3x0 + 24, y0 + 54),
        "4 shifted 1-hot kernels read [v_U, v_D, v_L, v_R]",
        font=_font("sr", 15),
        fill=_fade(TEXT_SECONDARY, a3),
        anchor="lm",
    )

    # 4 mini 3x3 directional kernels in a 2x2 grid
    dir_specs = (
        ("UP", (0, 1), ACCENT_CYAN),
        ("DOWN", (2, 1), ACCENT_VIOLET),
        ("LEFT", (1, 0), ACCENT_EMERALD),
        ("RIGHT", (1, 2), ACCENT_AMBER),
    )
    sk = 26
    for di, (dlbl, (hr, hc), dcol) in enumerate(dir_specs):
        bx = p3x0 + 58 + (di % 2) * 212
        by = y0 + 88 + (di // 2) * 124
        draw.text(
            (bx + (3 * sk) // 2, by), dlbl, font=_font("mb", 13), fill=_fade(dcol, a3), anchor="mm"
        )
        for rr in range(3):
            for cc in range(3):
                is_one = rr == hr and cc == hc
                x0, yy0 = bx + cc * sk, by + 16 + rr * sk
                draw.rounded_rectangle(
                    (x0 + 1, yy0 + 1, x0 + sk - 2, yy0 + sk - 2),
                    radius=4,
                    fill=_fade(_lerp_color(CARD_INNER, dcol, 0.35) if is_one else CARD_INNER, a3),
                    outline=_fade(dcol if is_one else BORDER_DIM, a3),
                    width=1,
                )
                draw.text(
                    (x0 + sk // 2, yy0 + sk // 2),
                    "1" if is_one else "0",
                    font=_font("mb", 12),
                    fill=_fade(TEXT_PRIMARY if is_one else TEXT_MUTED, a3),
                    anchor="mm",
                )

    draw.text(
        ((p3x0 + p3x1) // 2, y1 - 24),
        "Exact argmax over all 4 neighbor wave ages",
        font=_font("mr", 14),
        fill=_fade(TEXT_SECONDARY, a3),
        anchor="mm",
    )

    # Bottom Head-to-Head Benchmark Card: O(HW) ConvNet vs O((HW)^2) Transformer (y = 654..878)
    a4 = _stage(sec, 1.50, 0.55)
    by0, by1 = 656, 878
    draw.rounded_rectangle(
        (96, by0, 1824, by1),
        radius=14,
        fill=_fade(CARD_BG, a4, BG_DARK),
        outline=_fade(BORDER_SUBTLE, a4, BG_DARK),
        width=1,
    )
    draw.text(
        (126, by0 + 30),
        "HEAD-TO-HEAD ON REAL 48x34 VIRIDIAN FOREST  (1,632 TILES, 133-STEP PATH, BITWISE-IDENTICAL OUTPUTS)",
        font=_font("mb", 14),
        fill=_fade(TEXT_SECONDARY, a4),
        anchor="lm",
    )

    bars = [
        (
            "LoopedBFSTransformer  O((HW)²)/loop",
            "394 params  •  69.12 ms @ 16T CPU",
            1.00,
            (100, 116, 139),
        ),
        (
            "LoopedConvBFS         O(HW)/loop",
            "66 params  •  ~12× @ 16T • ~52× @ 4T • ~180× @ 1T • 1.3× GPU",
            0.085,
            ACCENT_CYAN,
        ),
    ]
    bx0, bx1 = 540, 1060
    for bi, (lbl, stat, frac, bcol) in enumerate(bars):
        ry = by0 + 78 + bi * 74
        draw.text(
            (126, ry + 18),
            lbl,
            font=_font("mb", 16),
            fill=_fade(ACCENT_CYAN if bi == 1 else TEXT_PRIMARY, a4),
            anchor="lm",
        )
        draw.rounded_rectangle(
            (bx0, ry, bx1, ry + 36),
            radius=8,
            fill=_fade(CARD_INNER, a4),
            outline=_fade(BORDER_DIM, a4),
            width=1,
        )
        fw = max(22, int(round((bx1 - bx0 - 4) * frac * a4)))
        draw.rounded_rectangle(
            (bx0 + 2, ry + 2, bx0 + 2 + fw, ry + 34), radius=6, fill=_fade(bcol, a4)
        )
        draw.text(
            (bx1 + 22, ry + 18),
            stat,
            font=_font("mb", 15),
            fill=_fade(ACCENT_GOLD if bi == 1 else TEXT_SECONDARY, a4),
            anchor="lm",
        )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 5: card_world_graph_gnn -- 19-Param Looped GNN over Dynamic Warp Graph
# ---------------------------------------------------------------------------
def _render_card_world_graph_gnn(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "CROSS-MAP PLANNER  •  19 DENSE PARAMS (14 NON-ZERO)",
        "WorldGraphGNN: A 19-Parameter Looped Graph Neural Network",
        "The map graph lives in dynamic runtime map memory (empty at step 0). The 19 weights store only the shortest-path algorithm.",
        ACCENT_VIOLET,
        a_hdr,
    )

    # Left Panel: Dynamic Discovered Kanto Warp Graph (x = 96..1010, y = 258..876)
    lx0, ly0, lx1, ly1 = 96, 258, 1010, 876
    a_l = _stage(sec, 0.25, 0.50)
    draw.rounded_rectangle(
        (lx0, ly0, lx1, ly1),
        radius=14,
        fill=_fade(CARD_BG, a_l, BG_DARK),
        outline=_fade(ACCENT_VIOLET, a_l * 0.8, BG_DARK),
        width=2,
    )
    draw.text(
        (lx0 + 26, ly0 + 30),
        "EPISODIC WARP GRAPH  (adj: M x M, STARTS EMPTY)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_VIOLET, a_l),
        anchor="lm",
    )

    # Animated graph wave propagating backward from Oak's Lab (goal after Parcel) -> Viridian Mart!
    gnodes = [
        ("Red's 2F", (220, 748), 2, False, False),
        ("Red's 1F", (390, 748), 3, False, False),
        ("Pallet Town", (560, 646), 4, False, False),
        ("Oak's Lab", (350, 560), 5, True, False),  # Goal map! (wave peak = 5)
        ("Route 1", (560, 494), 3, False, False),
        ("Viridian City", (560, 368), 2, False, False),
        ("Viridian Mart", (810, 368), 1, False, True),  # Current map! (Red just got Parcel)
        ("Route 2", (810, 520), 1, False, False),
    ]
    gedges = ((0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6), (5, 7))
    # Highlight optimal return path: 6 -> 5 -> 4 -> 2 -> 3
    path_edges = {(5, 6), (4, 5), (2, 4), (2, 3)}

    wave_step = int(round(_clamp01((sec - 0.8) / 2.2) * 5.0))

    for u, v in gedges:
        pu, pv = gnodes[u][1], gnodes[v][1]
        is_path = (u, v) in path_edges and wave_step >= 4
        ecol = ACCENT_CYAN if is_path else BORDER_SUBTLE
        ew = 5 if is_path else 2
        draw.line((pu[0], pu[1], pv[0], pv[1]), fill=_fade(ecol, a_l), width=ew)

    for _idx, (lbl, (nx, ny), w_final, is_goal, is_cur) in enumerate(gnodes):
        hop_dist = 5 - w_final
        active_wave = max(0, wave_step - hop_dist + 1) if wave_step >= hop_dist else 0
        pw, ph = 158, 50
        px0, py0 = nx - pw // 2, ny - ph // 2
        if is_goal:
            fc = (52, 42, 14)
            oc = ACCENT_GOLD
        elif is_cur:
            fc = ACCENT_CYAN_BG
            oc = ACCENT_CYAN
        elif active_wave > 0:
            norm = min(1.0, active_wave / 5.0)
            lut_i = int(np.clip(round((0.15 + 0.85 * norm) * 255), 0, 255))
            wc = tuple(int(v) for v in WAVE_CMAP_LUT[lut_i])
            fc = (int(16 + wc[0] * 0.25), int(20 + wc[1] * 0.25), int(28 + wc[2] * 0.25))
            oc = wc
        else:
            fc = CARD_INNER
            oc = BORDER_DIM
        draw.rounded_rectangle(
            (px0, py0, px0 + pw, py0 + ph),
            radius=10,
            fill=_fade(fc, a_l),
            outline=_fade(oc, a_l),
            width=2,
        )
        draw.text(
            (nx - 14, ny), lbl, font=_font("mb", 14), fill=_fade(TEXT_PRIMARY, a_l), anchor="mm"
        )
        tag = f"v={active_wave}"
        draw.text(
            (px0 + pw - 12, ny),
            tag,
            font=_font("mb", 12),
            fill=_fade(ACCENT_GOLD if is_goal else ACCENT_CYAN_SOFT, a_l),
            anchor="rm",
        )

    draw.rounded_rectangle(
        (lx0 + 24, ly1 - 74, lx1 - 24, ly1 - 20),
        radius=9,
        fill=_fade(CARD_INNER, a_l),
        outline=_fade(BORDER_DIM, a_l),
        width=1,
    )
    draw.text(
        ((lx0 + lx1) // 2, ly1 - 47),
        "Example: Oak's Parcel return: Mart → Viridian → Route 1 → Pallet Town → Oak's Lab",
        font=_font("sr", 16),
        fill=_fade(TEXT_SECONDARY, a_l),
        anchor="mm",
    )

    # Right Panel: The 19-Param GNN Block Internals (x = 1042..1824, y = 258..876)
    rx0, ry0, rx1, ry1 = 1042, 258, 1824, 876
    a_r = _stage(sec, 0.65, 0.55)
    draw.rounded_rectangle(
        (rx0, ry0, rx1, ry1),
        radius=14,
        fill=_fade(CARD_BG, a_r, BG_DARK),
        outline=_fade(BORDER_SUBTLE, a_r, BG_DARK),
        width=1,
    )
    draw.text(
        (rx0 + 26, ry0 + 30),
        "INSIDE THE 19-PARAM LOOPED GNN BLOCK",
        font=_font("mb", 15),
        fill=_fade(ACCENT_VIOLET, a_r),
        anchor="lm",
    )

    # Step 1: W_msg
    draw.rounded_rectangle(
        (rx0 + 26, ry0 + 62, rx1 - 26, ry0 + 162),
        radius=10,
        fill=_fade(CARD_INNER, a_r),
        outline=_fade(ACCENT_VIOLET, a_r * 0.7),
        width=1,
    )
    draw.text(
        (rx0 + 44, ry0 + 90),
        "1. GRAPH MESSAGE PASSING  (W_msg: 2 params)",
        font=_font("mb", 14),
        fill=_fade(ACCENT_VIOLET, a_r),
        anchor="lm",
    )
    draw.text(
        (rx0 + 44, ry0 + 126),
        "msg = adj @ W_msg(x)     sums reachability r across warp neighbors",
        font=_font("mr", 16),
        fill=_fade(TEXT_PRIMARY, a_r),
        anchor="lm",
    )

    # Step 2: 3 ReLU Neurons
    draw.rounded_rectangle(
        (rx0 + 26, ry0 + 184, rx1 - 26, ry0 + 394),
        radius=10,
        fill=_fade(CARD_INNER, a_r),
        outline=_fade(ACCENT_VIOLET, a_r * 0.7),
        width=1,
    )
    draw.text(
        (rx0 + 44, ry0 + 212),
        "2. 3-NEURON ReLU FFN  (fc1: 9p  +  fc2: 6p = 15 params)",
        font=_font("mb", 14),
        fill=_fade(ACCENT_VIOLET, a_r),
        anchor="lm",
    )
    for ni, (nl, ns, fml) in enumerate(
        (
            ("g0: z+", "4s - 2", "ReLU(4(r+msg)-2)"),
            ("g1: z-", "4s - 3", "ReLU(4(r+msg)-3)"),
            ("g2: r", "old r", "ReLU(r)"),
        )
    ):
        ncx = rx0 + 148 + ni * 242
        ncy = ry0 + 286
        g = 0.5 + 0.5 * math.sin(sec * 3.0 + ni * 1.1)
        _draw_neuron_node(draw, ncx, ncy, 38, nl, ns, ACCENT_VIOLET, a_r, glow=g)
        draw.text(
            (ncx, ncy + 56), fml, font=_font("mr", 14), fill=_fade(TEXT_SECONDARY, a_r), anchor="mm"
        )

    # Step 3: Readout
    draw.rounded_rectangle(
        (rx0 + 26, ry0 + 416, rx1 - 26, ry0 + 516),
        radius=10,
        fill=_fade(CARD_INNER, a_r),
        outline=_fade(ACCENT_CYAN, a_r * 0.7),
        width=1,
    )
    draw.text(
        (rx0 + 44, ry0 + 444),
        "3. NEIGHBOR READOUT  (readout_v: 2 params)",
        font=_font("mb", 14),
        fill=_fade(ACCENT_CYAN, a_r),
        anchor="lm",
    )
    draw.text(
        (rx0 + 44, ry0 + 480),
        "best_exit_map = argmax( neighbor wave values )  ->  zero Python BFS",
        font=_font("mr", 16),
        fill=_fade(TEXT_PRIMARY, a_r),
        anchor="lm",
    )

    # Key distinction note
    draw.rounded_rectangle(
        (rx0 + 26, ry1 - 82, rx1 - 26, ry1 - 20),
        radius=10,
        fill=_fade(ACCENT_VIOLET_BG, a_r),
        outline=_fade(ACCENT_VIOLET, a_r),
        width=1,
    )
    draw.text(
        ((rx0 + rx1) // 2, ry1 - 51),
        "2+9+6+2 = 19 dense params (14 non-zero, 76 B) • works on any map graph",
        font=_font("mb", 14),
        fill=_fade(TEXT_PRIMARY, a_r),
        anchor="mm",
    )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 6: card_384_neuron_circuit -- EVERY SINGLE NEURON of the 422-Param Model
# ---------------------------------------------------------------------------
def _render_card_384_neuron_circuit(sec: float, duration: float) -> np.ndarray:
    """Render all 5 submodules & all 24 ReLU neurons of the unified 422-parameter model."""
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    kx = 56
    kicker = "UNIFIED SINGLE PYTORCH NN.MODULE  •  ALL 5 SUBMODULES & ALL 24 NEURONS"
    kw = int(draw.textlength(kicker, font=_font("mb", 13))) + 22
    draw.rounded_rectangle(
        (kx, 42, kx + kw, 68),
        radius=6,
        fill=_fade(ACCENT_CYAN_BG, a_hdr, BG_DARK),
        outline=_fade(ACCENT_CYAN, a_hdr, BG_DARK),
        width=1,
    )
    draw.text(
        (kx + 11, 55),
        kicker,
        font=_font("mb", 13),
        fill=_fade(ACCENT_CYAN, a_hdr, BG_DARK),
        anchor="lm",
    )
    draw.text(
        (kx, 96),
        "UnifiedZeroTrainPokemonNet: Complete 422-Parameter Circuit",
        font=_font("sb", 35),
        fill=_fade(TEXT_PRIMARY, a_hdr, BG_DARK),
        anchor="lm",
    )
    draw.text(
        (kx, 130),
        "All 24 ReLU neurons, both 3x3 convolutions, and the 15x15 Gen 1 type matrix: 422 dense params (190 non-zero; 844 bytes fp16).",
        font=_font("sr", 18),
        fill=_fade(TEXT_SECONDARY, a_hdr, BG_DARK),
        anchor="lm",
    )
    draw.line((kx, 152, WIDTH - kx, 152), fill=_fade(BORDER_SUBTLE, a_hdr, BG_DARK), width=1)
    draw.line((kx, 152, kx + 260, 152), fill=_fade(ACCENT_CYAN, a_hdr, BG_DARK), width=3)

    in_x0, in_x1 = 56, 326
    mid_x0, mid_x1 = 374, 1546
    out_x0, out_x1 = 1594, 1864

    # 5 crisp rows across y = 166..924 (total 758px)
    r1_y0, r1_y1 = 166, 340  # 1. LoopedConvBFS (174px, 66p, 3 ReLUs)
    r2_y0, r2_y1 = 350, 452  # 2. WorldGraphGNN (102px, 19p, 3 ReLUs)
    r3_y0, r3_y1 = 462, 668  # 3. BattleMLP     (206px, 265p, 6 ReLUs)
    r4_y0, r4_y1 = 678, 796  # 4. GoalMuxNet    (118px, 20p, 6 ReLUs)
    r5_y0, r5_y1 = 806, 924  # 5. ModeGateMLP   (118px, 52p, 6 ReLUs)

    pulse_phase = sec * 0.72
    a_in = _stage(sec, 0.20, 0.45)
    a_m1 = _stage(sec, 0.30, 0.45)
    a_m2 = _stage(sec, 0.55, 0.45)
    a_m3 = _stage(sec, 0.80, 0.45)
    a_m4 = _stage(sec, 1.05, 0.45)
    a_m5 = _stage(sec, 1.30, 0.45)
    a_out = _stage(sec, 1.55, 0.45)

    # Column 1: Read-Only WRAM Input Bus (5 rows)
    input_cards = [
        (
            r1_y0,
            r1_y1,
            ACCENT_CYAN,
            "WRAM 9x10 VIEWPORT",
            "Fog-of-War Grid",
            ("4 ch: walk, goal, r, v", "frontier & warp mask", "visible NPCs in 9x10"),
        ),
        (
            r2_y0,
            r2_y1,
            ACCENT_VIOLET,
            "EPISODIC WARPS",
            "Warp Adjacency",
            ("adj: (M x M) map edges", "goal_map_mask: (M,)"),
        ),
        (
            r3_y0,
            r3_y1,
            ACCENT_AMBER,
            "BATTLE WRAM STATE",
            "Gen 1 Combat",
            ("enemy types (15-d)", "4 move slots + PP + STAB", "hp_ratio & has_potion"),
        ),
        (
            r4_y0,
            r4_y1,
            ACCENT_GOLD,
            "EXPLORATION TIERS",
            "Priority Masks",
            ("seen & walkable grids", "4 tile tiers + 2 map tiers"),
        ),
        (
            r5_y0,
            r5_y1,
            ACCENT_EMERALD,
            "MODE FLAGS (6-d)",
            "Game Context",
            ("BTL, DLG, IND, P0", "HP_LOW_FRESH, ACT"),
        ),
    ]
    for y0, y1, col, hdr, sub, bullets in input_cards:
        ch = y1 - y0
        draw.rounded_rectangle(
            (in_x0, y0, in_x1, y1),
            radius=10,
            fill=_fade(CARD_BG, a_in, BG_DARK),
            outline=_fade(col, a_in * 0.65, BG_DARK),
            width=1,
        )
        draw.text(
            (in_x0 + 14, y0 + 18), hdr, font=_font("mb", 12), fill=_fade(col, a_in), anchor="lm"
        )
        draw.text(
            (in_x0 + 14, y0 + 40),
            sub,
            font=_font("sb", 15),
            fill=_fade(TEXT_PRIMARY, a_in),
            anchor="lm",
        )
        step_b = 20 if ch < 130 else 26
        start_b = y0 + (64 if ch < 130 else 76)
        for bi, btxt in enumerate(bullets):
            draw.text(
                (in_x0 + 14, start_b + bi * step_b),
                f"• {btxt}",
                font=_font("mr", 12),
                fill=_fade(TEXT_SECONDARY, a_in),
                anchor="lm",
            )

    for ry0, ry1, col, am, ph in (
        (r1_y0, r1_y1, ACCENT_CYAN, a_m1, 0.00),
        (r2_y0, r2_y1, ACCENT_VIOLET, a_m2, 0.20),
        (r3_y0, r3_y1, ACCENT_AMBER, a_m3, 0.40),
        (r4_y0, r4_y1, ACCENT_GOLD, a_m4, 0.60),
        (r5_y0, r5_y1, ACCENT_EMERALD, a_m5, 0.80),
    ):
        _draw_circuit_wire(
            draw, (in_x1, (ry0 + ry1) // 2), (mid_x0, (ry0 + ry1) // 2), col, am, pulse_phase + ph
        )

    # Module 1: LoopedConvBFS (66 params, 24 nz, 3 ReLUs)
    draw.rounded_rectangle(
        (mid_x0, r1_y0, mid_x1, r1_y1),
        radius=11,
        fill=_fade(CARD_BG, a_m1, BG_DARK),
        outline=_fade(ACCENT_CYAN, a_m1 * 0.85, BG_DARK),
        width=2,
    )
    draw.text(
        (mid_x0 + 16, r1_y0 + 19),
        "1. LoopedConvBFS  (Looped ConvNet)",
        font=_font("sb", 17),
        fill=_fade(ACCENT_CYAN, a_m1),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 332, r1_y0 + 19),
        "66p (24 nz) • 264 B • 3 ReLUs",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, a_m1),
        anchor="lm",
    )

    ch_x0 = mid_x0 + 16
    draw.text(
        (ch_x0, r1_y0 + 44),
        "4 CHANNELS",
        font=_font("mb", 10),
        fill=_fade(TEXT_MUTED, a_m1),
        anchor="lm",
    )
    for ci, (cname, cc) in enumerate(
        (("walk", ACCENT_EMERALD), ("goal", ACCENT_GOLD), ("r", ACCENT_EMERALD), ("v", ACCENT_CYAN))
    ):
        rx = ch_x0 + (ci % 2) * 72
        ry = r1_y0 + 58 + (ci // 2) * 46
        draw.rounded_rectangle(
            (rx, ry, rx + 64, ry + 38),
            radius=6,
            fill=_fade(CARD_INNER, a_m1),
            outline=_fade(cc, a_m1 * 0.8),
            width=1,
        )
        draw.text(
            (rx + 32, ry + 19), cname, font=_font("mb", 14), fill=_fade(cc, a_m1), anchor="mm"
        )

    dw_x0, dw_w = mid_x0 + 206, 224
    _draw_circuit_wire(
        draw,
        (ch_x0 + 136, r1_y0 + 100),
        (dw_x0, r1_y0 + 100),
        ACCENT_CYAN,
        a_m1,
        pulse_phase + 0.12,
    )
    draw.rounded_rectangle(
        (dw_x0, r1_y0 + 42, dw_x0 + dw_w, r1_y1 - 12),
        radius=9,
        fill=_fade(CARD_INNER, a_m1),
        outline=_fade(ACCENT_CYAN, a_m1 * 0.65),
        width=1,
    )
    draw.text(
        (dw_x0 + dw_w // 2, r1_y0 + 57),
        "DEPTHWISE 3x3 CONV (9p)",
        font=_font("mb", 10),
        fill=_fade(ACCENT_CYAN, a_m1),
        anchor="mm",
    )
    kc = 24
    kx0 = dw_x0 + (dw_w - 3 * kc) // 2
    ky0 = r1_y0 + 70
    for rr in range(3):
        for cc in range(3):
            v = 1 if (rr + cc) % 2 == 1 else 0
            x0, y0 = kx0 + cc * kc, ky0 + rr * kc
            draw.rounded_rectangle(
                (x0 + 1, y0 + 1, x0 + kc - 2, y0 + kc - 2),
                radius=4,
                fill=_fade(ACCENT_CYAN_BG if v else CARD_BG, a_m1),
                outline=_fade(ACCENT_CYAN if v else BORDER_DIM, a_m1),
                width=1,
            )
            draw.text(
                (x0 + kc // 2, y0 + kc // 2),
                str(v),
                font=_font("mb", 12),
                fill=_fade(ACCENT_CYAN if v else TEXT_MUTED, a_m1),
                anchor="mm",
            )
    draw.text(
        (dw_x0 + dw_w // 2, r1_y1 - 22),
        "zero-pad OOB • O(HW) Σr",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, a_m1),
        anchor="mm",
    )

    pw_x0, pw_w = dw_x0 + dw_w + 46, 370
    _draw_circuit_wire(
        draw,
        (dw_x0 + dw_w, r1_y0 + 100),
        (pw_x0, r1_y0 + 100),
        ACCENT_EMERALD,
        a_m1,
        pulse_phase + 0.35,
    )
    draw.rounded_rectangle(
        (pw_x0, r1_y0 + 42, pw_x0 + pw_w, r1_y1 - 12),
        radius=9,
        fill=_fade(CARD_INNER, a_m1),
        outline=_fade(ACCENT_EMERALD, a_m1 * 0.65),
        width=1,
    )
    draw.text(
        (pw_x0 + pw_w // 2, r1_y0 + 57),
        "3 POINTWISE 1x1 ReLU NEURONS (21p)",
        font=_font("mb", 10),
        fill=_fade(ACCENT_EMERALD, a_m1),
        anchor="mm",
    )
    for ni, (nl, ns, nc) in enumerate(
        (
            ("z+", "4z-2", ACCENT_EMERALD),
            ("z-", "4z-3", ACCENT_EMERALD),
            ("r", "old r", ACCENT_CYAN),
        )
    ):
        ncx = pw_x0 + 72 + ni * 112
        ncy = r1_y0 + 104
        g = 0.5 + 0.5 * math.sin(sec * 3.4 + ni * 1.1)
        _draw_neuron_node(draw, ncx, ncy, 27, nl, ns, nc, a_m1, glow=g)
    draw.text(
        (pw_x0 + pw_w // 2, r1_y1 - 22),
        "pw_fc1 (15p) + pw_fc2 (6p) • r, v update",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, a_m1),
        anchor="mm",
    )

    loop_y = r1_y0 + 30
    lx_start = pw_x0 + pw_w - 28
    lx_end = dw_x0 + dw_w - 28
    draw.line(
        (lx_start, r1_y0 + 42, lx_start, loop_y), fill=_fade(ACCENT_CYAN, a_m1 * 0.85), width=2
    )
    draw.line((lx_start, loop_y, lx_end, loop_y), fill=_fade(ACCENT_CYAN, a_m1 * 0.85), width=2)
    draw.line((lx_end, loop_y, lx_end, r1_y0 + 38), fill=_fade(ACCENT_CYAN, a_m1 * 0.85), width=2)
    draw.polygon(
        [(lx_end, r1_y0 + 43), (lx_end - 5, r1_y0 + 35), (lx_end + 5, r1_y0 + 35)],
        fill=_fade(ACCENT_CYAN, a_m1),
    )
    lp_cx = (lx_start + lx_end) // 2
    draw.rounded_rectangle(
        (lp_cx - 44, loop_y - 9, lp_cx + 44, loop_y + 9),
        radius=5,
        fill=_fade(ACCENT_CYAN_BG, a_m1),
        outline=_fade(ACCENT_CYAN, a_m1),
        width=1,
    )
    draw.text(
        (lp_cx, loop_y),
        "× T LOOPS",
        font=_font("mb", 10),
        fill=_fade(ACCENT_CYAN, a_m1),
        anchor="mm",
    )

    ro1_x0 = pw_x0 + pw_w + 46
    ro1_x1 = mid_x1 - 16
    _draw_circuit_wire(
        draw,
        (pw_x0 + pw_w, r1_y0 + 100),
        (ro1_x0, r1_y0 + 100),
        ACCENT_CYAN,
        a_m1,
        pulse_phase + 0.60,
    )
    draw.rounded_rectangle(
        (ro1_x0, r1_y0 + 50, ro1_x1, r1_y1 - 20),
        radius=9,
        fill=_fade(CARD_INNER, a_m1),
        outline=_fade(ACCENT_CYAN, a_m1),
        width=1,
    )
    ro1_cx = (ro1_x0 + ro1_x1) // 2
    draw.text(
        (ro1_cx, r1_y0 + 78),
        "dir_readout",
        font=_font("mb", 14),
        fill=_fade(ACCENT_CYAN, a_m1),
        anchor="mm",
    )
    draw.text(
        (ro1_cx, r1_y0 + 100),
        "3x3 conv (36p)",
        font=_font("mr", 11),
        fill=_fade(TEXT_MUTED, a_m1),
        anchor="mm",
    )
    draw.text(
        (ro1_cx, r1_y0 + 126),
        "[v_U, v_D, v_L, v_R]",
        font=_font("mb", 11),
        fill=_fade(TEXT_PRIMARY, a_m1),
        anchor="mm",
    )

    # Module 2: WorldGraphGNN (19 params, 14 nz, 3 ReLUs)
    draw.rounded_rectangle(
        (mid_x0, r2_y0, mid_x1, r2_y1),
        radius=11,
        fill=_fade(CARD_BG, a_m2, BG_DARK),
        outline=_fade(ACCENT_VIOLET, a_m2 * 0.85, BG_DARK),
        width=2,
    )
    draw.text(
        (mid_x0 + 16, r2_y0 + 18),
        "2. WorldGraphGNN  (Looped GNN)",
        font=_font("sb", 16),
        fill=_fade(ACCENT_VIOLET, a_m2),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 306, r2_y0 + 18),
        "19p (14 nz) • 76 B • 3 ReLUs",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, a_m2),
        anchor="lm",
    )

    g_cy = r2_y0 + 64
    for gi, (gl, gc) in enumerate((("r", ACCENT_EMERALD), ("v", ACCENT_VIOLET))):
        gx = mid_x0 + 18 + gi * 58
        draw.rounded_rectangle(
            (gx, g_cy - 18, gx + 48, g_cy + 18),
            radius=6,
            fill=_fade(CARD_INNER, a_m2),
            outline=_fade(gc, a_m2),
            width=1,
        )
        draw.text((gx + 24, g_cy), gl, font=_font("mb", 14), fill=_fade(gc, a_m2), anchor="mm")

    msg_x0, msg_x1 = mid_x0 + 180, mid_x0 + 394
    _draw_circuit_wire(
        draw, (mid_x0 + 128, g_cy), (msg_x0, g_cy), ACCENT_VIOLET, a_m2, pulse_phase + 0.15
    )
    draw.rounded_rectangle(
        (msg_x0, g_cy - 24, msg_x1, g_cy + 24),
        radius=8,
        fill=_fade(CARD_INNER, a_m2),
        outline=_fade(ACCENT_VIOLET, a_m2 * 0.7),
        width=1,
    )
    draw.text(
        ((msg_x0 + msg_x1) // 2, g_cy - 7),
        "adj @ W_msg(x)",
        font=_font("mb", 13),
        fill=_fade(TEXT_PRIMARY, a_m2),
        anchor="mm",
    )
    draw.text(
        ((msg_x0 + msg_x1) // 2, g_cy + 11),
        "warp edges (2p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, a_m2),
        anchor="mm",
    )

    gfn_x0, gfn_x1 = msg_x1 + 48, msg_x1 + 432
    _draw_circuit_wire(
        draw, (msg_x1, g_cy), (gfn_x0, g_cy), ACCENT_VIOLET, a_m2, pulse_phase + 0.40
    )
    draw.rounded_rectangle(
        (gfn_x0, r2_y0 + 34, gfn_x1, r2_y1 - 10),
        radius=9,
        fill=_fade(CARD_INNER, a_m2),
        outline=_fade(ACCENT_VIOLET, a_m2 * 0.6),
        width=1,
    )
    draw.text(
        (gfn_x0 + 14, r2_y0 + 48),
        "3 GRAPH ReLUs (15p)",
        font=_font("mb", 10),
        fill=_fade(ACCENT_VIOLET, a_m2),
        anchor="lm",
    )
    for ni, (nl, ns) in enumerate((("z+", "4s-2"), ("z-", "4s-3"), ("r", "old"))):
        ncx = gfn_x0 + 180 + ni * 76
        g = 0.5 + 0.5 * math.sin(sec * 3.2 + ni * 1.2)
        _draw_neuron_node(draw, ncx, g_cy, 21, nl, ns, ACCENT_VIOLET, a_m2, glow=g)

    kl_x = (gfn_x0 + gfn_x1) // 2 + 54
    draw.line(
        (gfn_x1 - 22, r2_y0 + 34, gfn_x1 - 22, r2_y0 + 18),
        fill=_fade(ACCENT_VIOLET, a_m2 * 0.8),
        width=2,
    )
    draw.line(
        (gfn_x1 - 22, r2_y0 + 18, gfn_x0 + 132, r2_y0 + 18),
        fill=_fade(ACCENT_VIOLET, a_m2 * 0.8),
        width=2,
    )
    draw.line(
        (gfn_x0 + 132, r2_y0 + 18, gfn_x0 + 132, r2_y0 + 30),
        fill=_fade(ACCENT_VIOLET, a_m2 * 0.8),
        width=2,
    )
    draw.polygon(
        [(gfn_x0 + 132, r2_y0 + 34), (gfn_x0 + 127, r2_y0 + 26), (gfn_x0 + 137, r2_y0 + 26)],
        fill=_fade(ACCENT_VIOLET, a_m2),
    )
    draw.rounded_rectangle(
        (kl_x - 40, r2_y0 + 9, kl_x + 40, r2_y0 + 27),
        radius=5,
        fill=_fade(ACCENT_VIOLET_BG, a_m2),
        outline=_fade(ACCENT_VIOLET, a_m2),
        width=1,
    )
    draw.text(
        (kl_x, r2_y0 + 18),
        "× K HOPS",
        font=_font("mb", 10),
        fill=_fade(ACCENT_VIOLET, a_m2),
        anchor="mm",
    )

    ro2_x0 = gfn_x1 + 106
    ro2_x1 = mid_x1 - 16
    _draw_circuit_wire(
        draw, (gfn_x1, g_cy), (ro2_x0, g_cy), ACCENT_VIOLET, a_m2, pulse_phase + 0.65
    )
    draw.rounded_rectangle(
        (ro2_x0, g_cy - 24, ro2_x1, g_cy + 24),
        radius=8,
        fill=_fade(CARD_INNER, a_m2),
        outline=_fade(ACCENT_VIOLET, a_m2),
        width=1,
    )
    ro2_cx = (ro2_x0 + ro2_x1) // 2
    draw.text(
        (ro2_cx, g_cy - 7),
        "readout_v (2p)",
        font=_font("mb", 13),
        fill=_fade(ACCENT_VIOLET, a_m2),
        anchor="mm",
    )
    draw.text(
        (ro2_cx, g_cy + 11),
        "best exit map",
        font=_font("mr", 10),
        fill=_fade(TEXT_PRIMARY, a_m2),
        anchor="mm",
    )

    # Module 3: BattleMLP (265 params, 105 nz, 6 ReLUs)
    draw.rounded_rectangle(
        (mid_x0, r3_y0, mid_x1, r3_y1),
        radius=11,
        fill=_fade(CARD_BG, a_m3, BG_DARK),
        outline=_fade(ACCENT_AMBER, a_m3 * 0.85, BG_DARK),
        width=2,
    )
    draw.text(
        (mid_x0 + 16, r3_y0 + 19),
        "3. BattleMLP",
        font=_font("sb", 17),
        fill=_fade(ACCENT_AMBER, a_m3),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 150, r3_y0 + 19),
        "265p (105 nz) • 1.04 KB • 6 ReLUs",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, a_m3),
        anchor="lm",
    )

    mc = 9
    tc_x0, tc_y0 = mid_x0 + 36, r3_y0 + 40
    draw.rectangle(
        (tc_x0 - 2, tc_y0 - 2, tc_x0 + 15 * mc + 1, tc_y0 + 15 * mc + 1),
        fill=CARD_INNER,
        outline=_fade(ACCENT_AMBER, a_m3 * 0.7),
        width=1,
    )
    super_cells = {
        (9, 4),
        (9, 5),
        (9, 8),
        (10, 4),
        (10, 5),
        (10, 9),
        (8, 6),
        (8, 10),
        (8, 13),
        (1, 0),
        (1, 5),
        (1, 13),
        (4, 5),
        (4, 8),
        (4, 11),
        (4, 3),
        (5, 2),
        (5, 6),
        (5, 8),
        (5, 13),
        (11, 2),
        (11, 9),
        (13, 2),
        (13, 4),
        (13, 10),
        (13, 14),
        (12, 1),
        (12, 3),
        (2, 1),
        (2, 6),
        (2, 10),
        (6, 3),
        (6, 10),
        (6, 12),
        (3, 6),
        (3, 10),
        (14, 14),
    }
    resist_cells = {
        (0, 5),
        (8, 5),
        (8, 8),
        (8, 9),
        (8, 14),
        (9, 9),
        (9, 10),
        (9, 14),
        (10, 2),
        (10, 3),
        (10, 6),
        (10, 8),
        (10, 10),
        (10, 14),
        (11, 10),
        (11, 11),
        (11, 14),
        (1, 2),
        (1, 3),
        (1, 6),
        (1, 12),
    }
    immune_cells = {(0, 7), (1, 7), (4, 2), (7, 0), (7, 12), (11, 4)}
    for rr in range(15):
        for cc in range(15):
            x0, y0 = tc_x0 + cc * mc, tc_y0 + rr * mc
            if (rr, cc) in super_cells:
                cfill = (16, 185, 129) if cc in (4, 5) else (15, 118, 96)
            elif (rr, cc) in immune_cells:
                cfill = (98, 24, 44)
            elif (rr, cc) in resist_cells:
                cfill = (156, 68, 44) if cc in (4, 5) else (88, 42, 34)
            else:
                cfill = (30, 30, 36) if (cc in (4, 5) or rr == 9) else (16, 16, 20)
            draw.rectangle((x0 + 1, y0 + 1, x0 + mc - 1, y0 + mc - 1), fill=_fade(cfill, a_m3))
    draw.rectangle(
        (tc_x0 + 4 * mc, tc_y0, tc_x0 + 6 * mc - 1, tc_y0 + 15 * mc - 1),
        outline=_fade(ACCENT_AMBER, a_m3),
        width=1,
    )
    draw.rectangle(
        (tc_x0 + 4 * mc, tc_y0 + 9 * mc, tc_x0 + 6 * mc - 1, tc_y0 + 10 * mc - 1),
        outline=_fade(ACCENT_GOLD, a_m3),
        width=2,
    )
    draw.text(
        (tc_x0 + (15 * mc) // 2, tc_y0 + 15 * mc + 14),
        "15x15 Type Chart (225p)",
        font=_font("mb", 10),
        fill=_fade(ACCENT_AMBER, a_m3),
        anchor="mm",
    )

    mv_x0, mv_x1 = mid_x0 + 244, mid_x0 + 920
    mv_y0, mv_y1 = r3_y0 + 38, r3_y0 + 118
    _draw_circuit_wire(
        draw,
        (tc_x0 + 15 * mc + 2, (mv_y0 + mv_y1) // 2),
        (mv_x0, (mv_y0 + mv_y1) // 2),
        ACCENT_AMBER,
        a_m3,
        pulse_phase + 0.20,
    )
    draw.rounded_rectangle(
        (mv_x0, mv_y0, mv_x1, mv_y1),
        radius=9,
        fill=_fade(CARD_INNER, a_m3),
        outline=_fade(ACCENT_AMBER, a_m3 * 0.65),
        width=1,
    )
    draw.text(
        (mv_x0 + 14, mv_y0 + 18),
        "4 SHARED MOVE ReLUs",
        font=_font("mb", 11),
        fill=_fade(ACCENT_AMBER, a_m3),
        anchor="lm",
    )
    draw.text(
        (mv_x0 + 14, mv_y0 + 38),
        "(32p • applied x4 slots)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, a_m3),
        anchor="lm",
    )
    draw.text(
        (mv_x0 + 14, mv_y0 + 58),
        "STAB + log2(pwr) + mask",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, a_m3),
        anchor="lm",
    )

    for ni, (nl, ns, nc) in enumerate(
        (
            ("DMG", "x+1", ACCENT_EMERALD),
            ("STAT", "x+1", ACCENT_CYAN),
            ("INV", "x-1k", ACCENT_RED),
            ("IMM", "x-1", ACCENT_VIOLET),
        )
    ):
        ncx = mv_x0 + 252 + ni * 116
        ncy = (mv_y0 + mv_y1) // 2
        g = 0.5 + 0.5 * math.sin(sec * 3.0 + ni * 1.0)
        _draw_neuron_node(draw, ncx, ncy, 27, nl, ns, nc, a_m3, glow=g if ni == 0 else g * 0.5)

    hl_y0, hl_y1 = r3_y0 + 128, r3_y1 - 12
    draw.rounded_rectangle(
        (mv_x0, hl_y0, mv_x1, hl_y1),
        radius=9,
        fill=_fade(CARD_INNER, a_m3),
        outline=_fade(ACCENT_EMERALD, a_m3 * 0.65),
        width=1,
    )
    draw.text(
        (mv_x0 + 14, hl_y0 + 20),
        "2 HEAL-GATE ReLUs  (8p)",
        font=_font("mb", 11),
        fill=_fade(ACCENT_EMERALD, a_m3),
        anchor="lm",
    )
    draw.text(
        (mv_x0 + 14, hl_y0 + 44),
        "IF hp < 35% & potion → +30",
        font=_font("mr", 11),
        fill=_fade(TEXT_SECONDARY, a_m3),
        anchor="lm",
    )
    for ni, (nl, ns, nc) in enumerate(
        (("HP<35", "x+30", ACCENT_AMBER), ("SAT", "x-30", ACCENT_EMERALD))
    ):
        ncx = mv_x0 + 370 + ni * 150
        ncy = (hl_y0 + hl_y1) // 2
        g = 0.5 + 0.5 * math.sin(sec * 2.6 + ni * 1.5)
        _draw_neuron_node(draw, ncx, ncy, 24, nl, ns, nc, a_m3, glow=g * 0.7)

    ro3_x0 = mv_x1 + 42
    ro3_x1 = mid_x1 - 16
    _draw_circuit_wire(
        draw,
        (mv_x1, (mv_y0 + mv_y1) // 2),
        (ro3_x0, r3_y0 + 94),
        ACCENT_AMBER,
        a_m3,
        pulse_phase + 0.50,
    )
    _draw_circuit_wire(
        draw,
        (mv_x1, (hl_y0 + hl_y1) // 2),
        (ro3_x0, r3_y0 + 148),
        ACCENT_EMERALD,
        a_m3,
        pulse_phase + 0.65,
    )
    draw.rounded_rectangle(
        (ro3_x0, r3_y0 + 58, ro3_x1, r3_y1 - 30),
        radius=9,
        fill=_fade(CARD_INNER, a_m3),
        outline=_fade(ACCENT_AMBER, a_m3),
        width=1,
    )
    ro3_cx = (ro3_x0 + ro3_x1) // 2
    draw.text(
        (ro3_cx, r3_y0 + 90),
        "5 BATTLE",
        font=_font("mb", 14),
        fill=_fade(ACCENT_AMBER, a_m3),
        anchor="mm",
    )
    draw.text(
        (ro3_cx, r3_y0 + 112),
        "LOGITS",
        font=_font("mb", 14),
        fill=_fade(ACCENT_AMBER, a_m3),
        anchor="mm",
    )
    draw.text(
        (ro3_cx, r3_y0 + 140),
        "M1..M4 + HEAL",
        font=_font("mr", 11),
        fill=_fade(TEXT_PRIMARY, a_m3),
        anchor="mm",
    )

    # Module 4: GoalMuxNet (20 params, 17 nz, 6 ReLUs: 2 frontier + 3 tile mux + 1 world mux)
    draw.rounded_rectangle(
        (mid_x0, r4_y0, mid_x1, r4_y1),
        radius=11,
        fill=_fade(CARD_BG, a_m4, BG_DARK),
        outline=_fade(ACCENT_GOLD, a_m4 * 0.85, BG_DARK),
        width=2,
    )
    draw.text(
        (mid_x0 + 16, r4_y0 + 18),
        "4. GoalMuxNet  (Frontier & Priority Mux)",
        font=_font("sb", 16),
        fill=_fade(ACCENT_GOLD, a_m4),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 368, r4_y0 + 18),
        "20p (17 nz) • 80 B • 6 ReLUs (reuses 3x3 dw_conv)",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, a_m4),
        anchor="lm",
    )

    m4_cy = r4_y0 + 73
    # 4a. 2 Frontier ReLUs (10p: frontier_fc 8p + frontier_out 2p)
    fr_x0, fr_x1 = mid_x0 + 16, mid_x0 + 350
    draw.rounded_rectangle(
        (fr_x0, r4_y0 + 36, fr_x1, r4_y1 - 10),
        radius=9,
        fill=_fade(CARD_INNER, a_m4),
        outline=_fade(ACCENT_CYAN, a_m4 * 0.65),
        width=1,
    )
    draw.text(
        (fr_x0 + 12, r4_y0 + 52),
        "2 FRONTIER ReLUs",
        font=_font("mb", 10),
        fill=_fade(ACCENT_CYAN, a_m4),
        anchor="lm",
    )
    draw.text(
        (fr_x0 + 12, r4_y0 + 70),
        "frontier_fc+out (10p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, a_m4),
        anchor="lm",
    )
    draw.text(
        (fr_x0 + 12, r4_y0 + 88),
        "seen & walk & ~nbr",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, a_m4),
        anchor="lm",
    )
    for ni, (nl, ns) in enumerate((("FR+", "clamp"), ("FR-", "bin"))):
        ncx = fr_x0 + 216 + ni * 78
        g = 0.5 + 0.5 * math.sin(sec * 3.1 + ni * 1.2)
        _draw_neuron_node(draw, ncx, m4_cy, 22, nl, ns, ACCENT_CYAN, a_m4, glow=g)

    # 4b. 3 4-Tier Tile Priority ReLUs (9p)
    tm_x0, tm_x1 = fr_x1 + 26, fr_x1 + 480
    _draw_circuit_wire(draw, (fr_x1, m4_cy), (tm_x0, m4_cy), ACCENT_GOLD, a_m4, pulse_phase + 0.30)
    draw.rounded_rectangle(
        (tm_x0, r4_y0 + 36, tm_x1, r4_y1 - 10),
        radius=9,
        fill=_fade(CARD_INNER, a_m4),
        outline=_fade(ACCENT_GOLD, a_m4 * 0.65),
        width=1,
    )
    draw.text(
        (tm_x0 + 12, r4_y0 + 52),
        "3 TILE-PRIORITY ReLUs",
        font=_font("mb", 10),
        fill=_fade(ACCENT_GOLD, a_m4),
        anchor="lm",
    )
    draw.text(
        (tm_x0 + 12, r4_y0 + 70),
        "tile_suppress (9p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, a_m4),
        anchor="lm",
    )
    draw.text(
        (tm_x0 + 12, r4_y0 + 88),
        "NPC > FR/W > GNN > SW",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, a_m4),
        anchor="lm",
    )
    for ni, (nl, ns) in enumerate((("T1", "-2h0"), ("T2", "-2h1"), ("T3", "-2h2"))):
        ncx = tm_x0 + 240 + ni * 78
        g = 0.5 + 0.5 * math.sin(sec * 2.9 + ni * 1.1)
        _draw_neuron_node(draw, ncx, m4_cy, 22, nl, ns, ACCENT_GOLD, a_m4, glow=g)

    # 4c. 1 2-Tier World-Graph Mux ReLU (1p)
    wm_x0, wm_x1 = tm_x1 + 26, mid_x1 - 16
    _draw_circuit_wire(
        draw, (tm_x1, m4_cy), (wm_x0, m4_cy), ACCENT_VIOLET, a_m4, pulse_phase + 0.55
    )
    draw.rounded_rectangle(
        (wm_x0, r4_y0 + 36, wm_x1, r4_y1 - 10),
        radius=9,
        fill=_fade(CARD_INNER, a_m4),
        outline=_fade(ACCENT_VIOLET, a_m4 * 0.75),
        width=1,
    )
    draw.text(
        (wm_x0 + 12, r4_y0 + 52),
        "1 WORLD-MUX ReLU",
        font=_font("mb", 10),
        fill=_fade(ACCENT_VIOLET, a_m4),
        anchor="lm",
    )
    draw.text(
        (wm_x0 + 12, r4_y0 + 70),
        "world_suppress (1p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, a_m4),
        anchor="lm",
    )
    draw.text(
        (wm_x0 + 12, r4_y0 + 88),
        "t1 + ReLU(t2 - 2*h1)",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, a_m4),
        anchor="lm",
    )
    _draw_neuron_node(
        draw,
        wm_x1 - 40,
        m4_cy,
        22,
        "W2",
        "mux",
        ACCENT_VIOLET,
        a_m4,
        glow=0.5 + 0.5 * math.sin(sec * 2.7),
    )

    # Module 5: ModeGateMLP (52 params, 30 nz, 6 ReLUs: 5 arbiter + 1 dir_gate)
    draw.rounded_rectangle(
        (mid_x0, r5_y0, mid_x1, r5_y1),
        radius=11,
        fill=_fade(CARD_BG, a_m5, BG_DARK),
        outline=_fade(ACCENT_EMERALD, a_m5 * 0.85, BG_DARK),
        width=2,
    )
    draw.text(
        (mid_x0 + 16, r5_y0 + 18),
        "5. ModeGateMLP",
        font=_font("sb", 16),
        fill=_fade(ACCENT_EMERALD, a_m5),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 178, r5_y0 + 18),
        "52p (30 nz) • 208 B • 6 ReLUs (5 arbiter + 1 dir_gate)",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, a_m5),
        anchor="lm",
    )

    m5_cy = r5_y0 + 73
    for fi, ft in enumerate(("BTL", "DLG", "IND", "P0", "HP", "ACT")):
        fx = mid_x0 + 16 + (fi % 3) * 44
        fy = r5_y0 + 40 + (fi // 3) * 34
        draw.rounded_rectangle(
            (fx, fy, fx + 39, fy + 26),
            radius=5,
            fill=_fade(CARD_INNER, a_m5),
            outline=_fade(ACCENT_EMERALD, a_m5 * 0.65),
            width=1,
        )
        draw.text(
            (fx + 19, fy + 13),
            ft,
            font=_font("mb", 10),
            fill=_fade(TEXT_PRIMARY, a_m5),
            anchor="mm",
        )

    mg_x0, mg_x1 = mid_x0 + 176, mid_x0 + 834
    _draw_circuit_wire(
        draw, (mid_x0 + 146, m5_cy), (mg_x0, m5_cy), ACCENT_EMERALD, a_m5, pulse_phase + 0.25
    )
    draw.rounded_rectangle(
        (mg_x0, r5_y0 + 36, mg_x1, r5_y1 - 10),
        radius=9,
        fill=_fade(CARD_INNER, a_m5),
        outline=_fade(ACCENT_EMERALD, a_m5 * 0.6),
        width=1,
    )
    draw.text(
        (mg_x0 + 12, r5_y0 + 52),
        "5 MODE-ARBITER ReLUs",
        font=_font("mb", 10),
        fill=_fade(ACCENT_EMERALD, a_m5),
        anchor="lm",
    )
    draw.text(
        (mg_x0 + 12, r5_y0 + 70),
        "mode_fc1: 6→5+b (35p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, a_m5),
        anchor="lm",
    )
    draw.text(
        (mg_x0 + 12, r5_y0 + 88),
        "YES/heal & D-Pad gate",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, a_m5),
        anchor="lm",
    )

    for ni, (nl, ns) in enumerate(
        (("yes+", "d&i&y"), ("yes-", "sat"), ("act+", "b|a"), ("act-", "sat"), ("dlg", "pass"))
    ):
        ncx = mg_x0 + 214 + ni * 94
        g = 0.5 + 0.5 * math.sin(sec * 2.8 + ni * 1.1)
        _draw_neuron_node(draw, ncx, m5_cy, 22, nl, ns, ACCENT_EMERALD, a_m5, glow=g)

    dg_x0 = mg_x1 + 32
    dg_x1 = mid_x1 - 16
    _draw_circuit_wire(
        draw, (mg_x1, m5_cy), (dg_x0, m5_cy), ACCENT_EMERALD, a_m5, pulse_phase + 0.55
    )
    draw.rounded_rectangle(
        (dg_x0, r5_y0 + 36, dg_x1, r5_y1 - 10),
        radius=9,
        fill=_fade(CARD_INNER, a_m5),
        outline=_fade(ACCENT_EMERALD, a_m5),
        width=1,
    )
    draw.text(
        (dg_x0 + 12, r5_y0 + 52),
        "mode_fc2 + dir_gate",
        font=_font("mb", 11),
        fill=_fade(ACCENT_EMERALD, a_m5),
        anchor="lm",
    )
    draw.text(
        (dg_x0 + 12, r5_y0 + 70),
        "15p + 2p = 17p",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, a_m5),
        anchor="lm",
    )
    draw.text(
        (dg_x0 + 12, r5_y0 + 88),
        "ReLU(ov - suppress)",
        font=_font("mr", 10),
        fill=_fade(TEXT_PRIMARY, a_m5),
        anchor="lm",
    )
    g_dg = 0.5 + 0.5 * math.sin(sec * 3.1 + 2.2)
    _draw_neuron_node(draw, dg_x1 - 40, m5_cy, 22, "DIR_G", "ReLU", ACCENT_CYAN, a_m5, glow=g_dg)

    # Column 3: Output Bus
    ob1_y0, ob1_y1 = r1_y0, 580
    draw.rounded_rectangle(
        (out_x0, ob1_y0, out_x1, ob1_y1),
        radius=11,
        fill=_fade(CARD_BG, a_out, BG_DARK),
        outline=_fade(ACCENT_CYAN, a_out * 0.85, BG_DARK),
        width=2,
    )
    draw.text(
        (out_x0 + 16, ob1_y0 + 22),
        "6 GAME BOY BUTTONS",
        font=_font("mb", 14),
        fill=_fade(ACCENT_CYAN, a_out),
        anchor="lm",
    )
    draw.text(
        (out_x0 + 16, ob1_y0 + 44),
        "Overworld & dialogue argmax",
        font=_font("mr", 11),
        fill=_fade(TEXT_MUTED, a_out),
        anchor="lm",
    )

    active_btn = int(sec * 1.3) % 6
    for bi, (bname, bdesc, bcol) in enumerate(
        (
            ("UP", "D-Pad North", ACCENT_CYAN),
            ("DOWN", "D-Pad South", ACCENT_CYAN),
            ("LEFT", "D-Pad West", ACCENT_CYAN),
            ("RIGHT", "D-Pad East", ACCENT_CYAN),
            ("A", "Interact / Yes", ACCENT_EMERALD),
            ("B", "Advance / Back", ACCENT_CORAL),
        )
    ):
        by = ob1_y0 + 66 + bi * 54
        is_hi = bi == active_btn
        bfill = _lerp_color(CARD_INNER, bcol, 0.24) if is_hi else CARD_INNER
        bout = bcol if is_hi else BORDER_DIM
        draw.rounded_rectangle(
            (out_x0 + 14, by, out_x1 - 14, by + 44),
            radius=8,
            fill=_fade(bfill, a_out),
            outline=_fade(bout, a_out),
            width=2 if is_hi else 1,
        )
        draw.text(
            (out_x0 + 30, by + 22),
            bname,
            font=_font("mb", 16),
            fill=_fade(bcol if is_hi else TEXT_PRIMARY, a_out),
            anchor="lm",
        )
        draw.text(
            (out_x1 - 24, by + 22),
            bdesc,
            font=_font("mr", 11),
            fill=_fade(TEXT_SECONDARY, a_out),
            anchor="rm",
        )

    ob2_y0, ob2_y1 = 594, r5_y1
    draw.rounded_rectangle(
        (out_x0, ob2_y0, out_x1, ob2_y1),
        radius=11,
        fill=_fade(CARD_BG, a_out, BG_DARK),
        outline=_fade(ACCENT_AMBER, a_out * 0.85, BG_DARK),
        width=2,
    )
    draw.text(
        (out_x0 + 16, ob2_y0 + 22),
        "5 BATTLE ACTIONS",
        font=_font("mb", 14),
        fill=_fade(ACCENT_AMBER, a_out),
        anchor="lm",
    )
    draw.text(
        (out_x0 + 16, ob2_y0 + 44),
        "Active at battle menu",
        font=_font("mr", 11),
        fill=_fade(TEXT_MUTED, a_out),
        anchor="lm",
    )

    for bi, (bn, bd, bc) in enumerate(
        (
            ("MOVE 1", "e.g. SCRATCH", ACCENT_AMBER),
            ("MOVE 2", "e.g. GROWL", ACCENT_AMBER),
            ("MOVE 3", "e.g. EMBER (STAB)", ACCENT_GOLD),
            ("MOVE 4", "0-PP masked", TEXT_MUTED),
            ("HEAL/SW", "HP < 35% gate", ACCENT_EMERALD),
        )
    ):
        by = ob2_y0 + 64 + bi * 51
        is_hi = bi == 2
        bfill = _lerp_color(CARD_INNER, bc, 0.22) if is_hi else CARD_INNER
        bout = bc if is_hi else BORDER_DIM
        draw.rounded_rectangle(
            (out_x0 + 14, by, out_x1 - 14, by + 42),
            radius=7,
            fill=_fade(bfill, a_out),
            outline=_fade(bout, a_out),
            width=2 if is_hi else 1,
        )
        draw.text(
            (out_x0 + 26, by + 21),
            bn,
            font=_font("mb", 13),
            fill=_fade(bc if is_hi else TEXT_PRIMARY, a_out),
            anchor="lm",
        )
        draw.text(
            (out_x1 - 20, by + 21),
            bd,
            font=_font("mr", 10),
            fill=_fade(TEXT_SECONDARY, a_out),
            anchor="rm",
        )

    _draw_circuit_wire(
        draw,
        (mid_x1, (r1_y0 + r1_y1) // 2),
        (out_x0, (r1_y0 + r1_y1) // 2),
        ACCENT_CYAN,
        a_out,
        pulse_phase + 0.75,
    )
    _draw_circuit_wire(
        draw,
        (mid_x1, (r2_y0 + r2_y1) // 2),
        (out_x0, (r2_y0 + r2_y1) // 2),
        ACCENT_VIOLET,
        a_out,
        pulse_phase + 0.85,
    )
    _draw_circuit_wire(
        draw, (mid_x1, (r3_y0 + r3_y1) // 2), (out_x0, 650), ACCENT_AMBER, a_out, pulse_phase + 0.80
    )
    bus_x = mid_x1 + 24
    draw.line((mid_x1, m5_cy, bus_x, m5_cy), fill=_fade(ACCENT_EMERALD, a_out, BG_DARK), width=2)
    draw.line((bus_x, m5_cy, bus_x, 540), fill=_fade(ACCENT_EMERALD, a_out, BG_DARK), width=2)
    _draw_circuit_wire(draw, (bus_x, 540), (out_x0, 540), ACCENT_EMERALD, a_out, pulse_phase + 0.90)

    # Bottom Telemetry Callout Bar
    a_bar = _stage(sec, 1.75, 0.50)
    bar_y0, bar_y1 = 942, 996
    draw.rounded_rectangle(
        (kx, bar_y0, WIDTH - kx, bar_y1),
        radius=10,
        fill=_fade((15, 15, 19), a_bar, BG_DARK),
        outline=_fade(ACCENT_CYAN, a_bar * 0.75, BG_DARK),
        width=1,
    )
    draw.text(
        (WIDTH // 2, (bar_y0 + bar_y1) // 2),
        "24 RELU NEURONS • TWO 3x3 CONVS • 15x15 TYPE MATRIX • 422 PARAMS (190 NON-ZERO) • 844 BYTES FP16 • 0 TRAINING",
        font=_font("mb", 18),
        fill=_fade(ACCENT_CYAN, a_bar, BG_DARK),
        anchor="mm",
    )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 7: card_384_battle_mlp -- 265-Param Gen 1 BattleMLP Explainer
# ---------------------------------------------------------------------------
def _render_card_384_battle_mlp(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "BATTLE BRAIN  •  265 DENSE PARAMS (105 NON-ZERO)",
        "How 265 Parameters Handle Gen 1 Battles",
        "165 Gen 1 moves read directly from ROM (0x38000): 15x15 log2 type chart, STAB, 0-PP mask & 35% HP Potion gate.",
        ACCENT_AMBER,
        a_hdr,
    )

    y_top, y_bot = 258, 876

    # Col 1: Inputs
    a1 = _stage(sec, 0.25, 0.45)
    c1x0, c1x1 = 96, 396
    draw.rounded_rectangle(
        (c1x0, y_top, c1x1, y_bot),
        radius=14,
        fill=_fade(CARD_BG, a1, BG_DARK),
        outline=_fade(BORDER_SUBTLE, a1, BG_DARK),
        width=1,
    )
    draw.text(
        (c1x0 + 22, y_top + 30),
        "1. BATTLE INPUTS",
        font=_font("mb", 15),
        fill=_fade(TEXT_SECONDARY, a1),
        anchor="lm",
    )

    draw.rounded_rectangle(
        (c1x0 + 18, y_top + 58, c1x1 - 18, y_top + 190),
        radius=10,
        fill=_fade(CARD_INNER, a1),
        outline=_fade(ACCENT_AMBER, a1 * 0.6),
        width=1,
    )
    draw.text(
        (c1x0 + 32, y_top + 82),
        "ENEMY TYPES (15-d)",
        font=_font("mb", 12),
        fill=_fade(ACCENT_AMBER, a1),
        anchor="lm",
    )
    draw.text(
        (c1x0 + 32, y_top + 112),
        "Brock's Geodude / Onix",
        font=_font("sr", 16),
        fill=_fade(TEXT_PRIMARY, a1),
        anchor="lm",
    )
    for k, tlbl in enumerate(("GND", "RCK")):
        px0 = c1x0 + 32 + k * 84
        draw.rounded_rectangle(
            (px0, y_top + 138, px0 + 70, y_top + 172),
            radius=6,
            fill=_fade(ACCENT_AMBER_BG, a1),
            outline=_fade(ACCENT_AMBER, a1),
            width=1,
        )
        draw.text(
            (px0 + 35, y_top + 155),
            tlbl,
            font=_font("mb", 16),
            fill=_fade(ACCENT_AMBER, a1),
            anchor="mm",
        )

    draw.rounded_rectangle(
        (c1x0 + 18, y_top + 210, c1x1 - 18, y_top + 452),
        radius=10,
        fill=_fade(CARD_INNER, a1),
        outline=_fade(ACCENT_CYAN, a1 * 0.5),
        width=1,
    )
    draw.text(
        (c1x0 + 32, y_top + 234),
        "4 MOVE SLOTS (ROM 0x38000)",
        font=_font("mb", 12),
        fill=_fade(ACCENT_CYAN, a1),
        anchor="lm",
    )
    for si, (mn, md, mc) in enumerate(
        (
            ("BUBBLE", "WAT · 20 pwr", ACCENT_CYAN),
            ("TACKLE", "NOR · 35 pwr", TEXT_PRIMARY),
            ("TAIL WHIP", "NOR · status", TEXT_SECONDARY),
            ("---", "0 PP (masked)", TEXT_MUTED),
        )
    ):
        sy = y_top + 272 + si * 44
        draw.text((c1x0 + 32, sy), mn, font=_font("mb", 15), fill=_fade(mc, a1), anchor="lm")
        draw.text(
            (c1x1 - 30, sy), md, font=_font("mr", 13), fill=_fade(TEXT_MUTED, a1), anchor="rm"
        )

    draw.rounded_rectangle(
        (c1x0 + 18, y_top + 472, c1x1 - 18, y_bot - 18),
        radius=10,
        fill=_fade(CARD_INNER, a1),
        outline=_fade(ACCENT_EMERALD, a1 * 0.5),
        width=1,
    )
    draw.text(
        (c1x0 + 32, y_top + 498),
        "HP & BAG (2-d)",
        font=_font("mb", 12),
        fill=_fade(ACCENT_EMERALD, a1),
        anchor="lm",
    )
    draw.text(
        (c1x0 + 32, y_top + 534),
        "hp_ratio  in [0, 1]",
        font=_font("mr", 16),
        fill=_fade(TEXT_PRIMARY, a1),
        anchor="lm",
    )
    draw.text(
        (c1x0 + 32, y_top + 566),
        "has_potion  in {0, 1}",
        font=_font("mr", 16),
        fill=_fade(TEXT_SECONDARY, a1),
        anchor="lm",
    )

    # Col 2: 15x15 Type Chart
    a2 = _stage(sec, 0.70, 0.50)
    c2x0, c2x1 = 440, 872
    draw.rounded_rectangle(
        (c2x0, y_top, c2x1, y_bot),
        radius=14,
        fill=_fade(CARD_BG, a2, BG_DARK),
        outline=_fade(ACCENT_AMBER, a2 * 0.75, BG_DARK),
        width=2,
    )
    draw.text(
        (c2x0 + 22, y_top + 30),
        "2. TYPE_CHART  (15x15 = 225)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_AMBER, a2),
        anchor="lm",
    )

    mc = 22
    mx0 = c2x0 + (c2x1 - c2x0 - 15 * mc) // 2
    my0 = y_top + 66
    super_cells = {
        (9, 4),
        (9, 5),
        (9, 8),
        (10, 4),
        (10, 5),
        (10, 9),
        (8, 6),
        (8, 10),
        (8, 13),
        (1, 0),
        (1, 5),
        (1, 13),
        (4, 5),
        (4, 8),
        (4, 11),
        (4, 3),
        (5, 2),
        (5, 6),
        (5, 8),
        (5, 13),
        (11, 2),
        (11, 9),
        (13, 2),
        (13, 4),
        (13, 10),
        (13, 14),
        (12, 1),
        (12, 3),
        (2, 1),
        (2, 6),
        (2, 10),
        (6, 3),
        (6, 10),
        (6, 12),
        (3, 6),
        (3, 10),
        (14, 14),
    }
    resist_cells = {
        (0, 5),
        (8, 5),
        (8, 8),
        (8, 9),
        (8, 14),
        (9, 9),
        (9, 10),
        (9, 14),
        (10, 2),
        (10, 3),
        (10, 6),
        (10, 8),
        (10, 10),
        (10, 14),
        (11, 10),
        (11, 11),
        (11, 14),
        (1, 2),
        (1, 3),
        (1, 6),
        (1, 12),
    }
    immune_cells = {(0, 7), (1, 7), (4, 2), (7, 0), (7, 12), (11, 4)}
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
                col = (30, 30, 36) if (c in (4, 5) or r in (0, 9)) else (17, 17, 20)
            draw.rectangle((x0 + 1, y0 + 1, x0 + mc - 2, y0 + mc - 2), fill=_fade(col, a2))

    for c in (4, 5):
        draw.rectangle(
            (mx0 + c * mc, my0, mx0 + (c + 1) * mc - 1, my0 + 15 * mc - 1),
            outline=_fade(ACCENT_AMBER, a2),
            width=2,
        )
    for r in (0, 9):
        draw.rectangle(
            (mx0, my0 + r * mc, mx0 + 15 * mc - 1, my0 + (r + 1) * mc - 1),
            outline=_fade(ACCENT_CYAN, a2),
            width=1,
        )
    for c in (4, 5):
        draw.rectangle(
            (mx0 + c * mc, my0 + 9 * mc, mx0 + (c + 1) * mc - 1, my0 + 10 * mc - 1),
            outline=_fade(ACCENT_GOLD, a2),
            width=2,
        )

    sm_y = my0 + 15 * mc + 24
    draw.rounded_rectangle(
        (c2x0 + 20, sm_y, c2x1 - 20, y_bot - 20),
        radius=10,
        fill=_fade(CARD_INNER, a2),
        outline=_fade(BORDER_DIM, a2),
        width=1,
    )
    draw.text(
        (c2x0 + 36, sm_y + 28),
        "log2 weights: 2x=+1, 0.5x=-1, 0x=-50",
        font=_font("mr", 14),
        fill=_fade(TEXT_SECONDARY, a2),
        anchor="lm",
    )
    draw.text(
        (c2x0 + 36, sm_y + 66),
        "WAT vs GND(+1) + RCK(+1) = +2",
        font=_font("mb", 18),
        fill=_fade(ACCENT_GOLD, a2),
        anchor="lm",
    )
    draw.text(
        (c2x0 + 36, sm_y + 102),
        "→  4x super effective",
        font=_font("mb", 19),
        fill=_fade(ACCENT_EMERALD, a2),
        anchor="lm",
    )
    draw.text(
        (c2x0 + 36, sm_y + 140),
        "NOR vs GND(0) + RCK(-1) = -1 (0.5x)",
        font=_font("mr", 15),
        fill=_fade(ACCENT_CORAL, a2),
        anchor="lm",
    )

    # Col 3: Shared Move Scorer + Heal Gate
    a3 = _stage(sec, 1.25, 0.50)
    c3x0, c3x1 = 916, 1408
    draw.rounded_rectangle(
        (c3x0, y_top, c3x1, y_top + 382),
        radius=14,
        fill=_fade(CARD_BG, a3, BG_DARK),
        outline=_fade(ACCENT_CYAN, a3 * 0.75, BG_DARK),
        width=2,
    )
    draw.text(
        (c3x0 + 22, y_top + 30),
        "3A. SHARED MOVE SCORER  (32 PARAMS)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_CYAN, a3),
        anchor="lm",
    )
    draw.text(
        (c3x0 + 22, y_top + 58),
        "Same 2-layer ReLU runs across all 4 move slots",
        font=_font("sr", 15),
        fill=_fade(TEXT_SECONDARY, a3),
        anchor="lm",
    )

    neurons = (
        ("n0: DMG", "+1", "10 + eff + 0.58·STAB + log2(pwr)", ACCENT_EMERALD),
        ("n1: STAT", "+1", "Status fallback (+1.0 baseline)", ACCENT_CYAN),
        ("n2: INV", "-1000", "Masks 0-PP & empty move slots", ACCENT_RED),
        ("n3: IMM", "-1", "0x immunity: ReLU(50-10) → -40", ACCENT_VIOLET),
    )
    for ni, (nl, nw, nd, nc) in enumerate(neurons):
        ny = y_top + 86 + ni * 70
        draw.rounded_rectangle(
            (c3x0 + 20, ny, c3x1 - 20, ny + 58),
            radius=9,
            fill=_fade(CARD_INNER, a3),
            outline=_fade(nc, a3 * 0.7),
            width=1,
        )
        draw.text((c3x0 + 36, ny + 18), nl, font=_font("mb", 16), fill=_fade(nc, a3), anchor="lm")
        draw.text(
            (c3x1 - 36, ny + 18),
            f"fc2: {nw}",
            font=_font("mb", 15),
            fill=_fade(TEXT_PRIMARY, a3),
            anchor="rm",
        )
        draw.text(
            (c3x0 + 36, ny + 42),
            nd,
            font=_font("mr", 14),
            fill=_fade(TEXT_SECONDARY, a3),
            anchor="lm",
        )

    hy0 = y_top + 402
    draw.rounded_rectangle(
        (c3x0, hy0, c3x1, y_bot),
        radius=14,
        fill=_fade(CARD_BG, a3, BG_DARK),
        outline=_fade(ACCENT_EMERALD, a3 * 0.75, BG_DARK),
        width=2,
    )
    draw.text(
        (c3x0 + 22, hy0 + 30),
        "3B. POTION HEAL GATE  (8 PARAMS)",
        font=_font("mb", 15),
        fill=_fade(ACCENT_EMERALD, a3),
        anchor="lm",
    )
    draw.text(
        (c3x0 + 22, hy0 + 66),
        "2 saturated ReLU neurons:  HP<35%, SAT",
        font=_font("mr", 16),
        fill=_fade(TEXT_PRIMARY, a3),
        anchor="lm",
    )
    draw.rounded_rectangle(
        (c3x0 + 20, hy0 + 94, c3x1 - 20, y_bot - 20),
        radius=9,
        fill=_fade(CARD_INNER, a3),
        outline=_fade(BORDER_DIM, a3),
        width=1,
    )
    draw.text(
        (c3x0 + 36, hy0 + 124),
        "IF  hp_ratio < 35%  AND  has_potion == 1:",
        font=_font("mb", 15),
        fill=_fade(ACCENT_AMBER, a3),
        anchor="lm",
    )
    draw.text(
        (c3x0 + 36, hy0 + 160),
        "→  HEAL logit = +30.0  (above attack moves)",
        font=_font("mb", 16),
        fill=_fade(ACCENT_EMERALD, a3),
        anchor="lm",
    )

    # Col 4: Output
    a4 = _stage(sec, 1.80, 0.55)
    c4x0, c4x1 = 1452, 1824
    draw.rounded_rectangle(
        (c4x0, y_top, c4x1, y_bot),
        radius=14,
        fill=_fade(CARD_BG, a4, BG_DARK),
        outline=_fade(ACCENT_GOLD, a4 * 0.8, BG_DARK),
        width=2,
    )
    draw.text(
        (c4x0 + 22, y_top + 30),
        "4. ARGMAX OUTPUT",
        font=_font("mb", 15),
        fill=_fade(ACCENT_GOLD, a4),
        anchor="lm",
    )

    for bi, (lbl, vstr, frac, bcol, is_win) in enumerate(
        (
            ("BUBBLE", "+16.91", 1.00, ACCENT_AMBER, True),
            ("TACKLE", "+14.13", 0.78, (88, 102, 122), False),
            ("TAIL WHIP", "+1.00", 0.14, (71, 85, 105), False),
            ("---", "0 PP", 0.00, (52, 60, 72), False),
            ("HEAL/SW", "+0.00", 0.06, (71, 85, 105), False),
        )
    ):
        by = y_top + 78 + bi * 86
        if is_win:
            draw.rounded_rectangle(
                (c4x0 + 14, by - 10, c4x1 - 14, by + 64),
                radius=9,
                fill=_fade((40, 28, 14), a4),
                outline=_fade(ACCENT_AMBER, a4),
                width=1,
            )
        draw.text(
            (c4x0 + 26, by + 12),
            lbl,
            font=_font("mb", 17),
            fill=_fade(ACCENT_GOLD if is_win else TEXT_PRIMARY, a4),
            anchor="lm",
        )
        draw.text(
            (c4x1 - 26, by + 12),
            vstr,
            font=_font("mb", 17),
            fill=_fade(ACCENT_AMBER if is_win else TEXT_MUTED, a4),
            anchor="rm",
        )
        draw.rounded_rectangle(
            (c4x0 + 26, by + 32, c4x1 - 26, by + 50),
            radius=5,
            fill=_fade(CARD_INNER, a4),
            outline=_fade(BORDER_DIM, a4),
            width=1,
        )
        if frac > 0.0:
            fw = max(12, int(round((c4x1 - c4x0 - 56) * frac * a4)))
            draw.rounded_rectangle(
                (c4x0 + 28, by + 34, c4x0 + 28 + fw, by + 48), radius=4, fill=_fade(bcol, a4)
            )

    draw.rounded_rectangle(
        (c4x0 + 20, y_bot - 94, c4x1 - 20, y_bot - 20),
        radius=10,
        fill=_fade(CARD_INNER, a4),
        outline=_fade(ACCENT_AMBER, a4 * 0.6),
        width=1,
    )
    draw.text(
        ((c4x0 + c4x1) // 2, y_bot - 68),
        "265 dense  •  105 non-zero",
        font=_font("mb", 16),
        fill=_fade(TEXT_PRIMARY, a4),
        anchor="mm",
    )
    draw.text(
        ((c4x0 + c4x1) // 2, y_bot - 40),
        "530 B fp16  •  0.05 ms CPU",
        font=_font("mr", 15),
        fill=_fade(ACCENT_AMBER, a4),
        anchor="mm",
    )

    for ax0, ax1, ay, aa in (
        (402, 434, 420, a2),
        (878, 910, 420, a3),
        (1414, 1446, 420, a4),
        (1414, 1446, 750, a4),
    ):
        if aa > 0.1:
            _draw_circuit_wire(draw, (ax0, ay), (ax1, ay), ACCENT_AMBER, aa, width=3)

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 8: card_384_honest_verdict -- Candid Boundaries (Red & Blind Blue)
# ---------------------------------------------------------------------------
def _render_card_384_honest_verdict(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "WEIGHTS VS. HARNESS",
        "What Generalized  &  What We Handed It",
        "Clear boundaries between what the 422 weights compute and what the emulator harness provides.",
        ACCENT_EMERALD,
        a_hdr,
    )

    gen_items = (
        (
            "Any 2D Grid, Maze, or Fog-of-War Map",
            "66-param Looped ConvNet solves arbitrary grids & multi-source frontiers at O(HW) per loop.",
        ),
        (
            "Arbitrary Cross-Map Warp Graphs",
            "19-param Looped GNN plans shortest hops across any warp adjacency graph (zero hardcoded coords).",
        ),
        (
            "STAB Weight Drives Brock (BattleMLP)",
            "2/20 w/o STAB (0/20 <=14k); 20/20 w/o Type Chart (both 0.5x vs Rock).",
        ),
        (
            "94/100 (94%) Shifted-RNG (50 Red + 50 Blue)",
            "Red 47/50 (d=0: 5,701) & Blue 47/50 (d=0: 5,598) + 2/2 fp16 (844 B).",
        ),
    )
    given_items = (
        (
            "Read-Only WRAM + 165 ROM Moves (0x38000)",
            "9x10 viewport, wWarpEntries & 165 moves read from ROM (no Python dict).",
        ),
        (
            "880-Line Map Harness + PyBoy Wrapper",
            "PEP-8 Episodic Map harness builds tier masks & retries; GoalMuxNet picks tier via ReLU.",
        ),
        (
            "AI-Assisted Compiled Weights + Save Starts",
            "Compiled algorithms (zero training, zero gradients, AI-assisted) past the game intro.",
        ),
        (
            "Drop-In Compatibility (Same Maps & RAM)",
            "Blue shares Red's maps & RAM layout (0 Blue code): compatibility check, not new-world ML.",
        ),
    )

    # Left Card
    a_l = _stage(sec, 0.30, 0.50)
    lx0, ly0, lx1, ly1 = 96, 258, 944, 806
    draw.rounded_rectangle(
        (lx0, ly0, lx1, ly1),
        radius=14,
        fill=_fade(CARD_BG, a_l, BG_DARK),
        outline=_fade(ACCENT_EMERALD, a_l * 0.8, BG_DARK),
        width=2,
    )
    draw.line((lx0 + 28, ly0 + 35, lx0 + 34, ly0 + 41), fill=_fade(ACCENT_EMERALD, a_l), width=3)
    draw.line((lx0 + 34, ly0 + 41, lx0 + 44, ly0 + 27), fill=_fade(ACCENT_EMERALD, a_l), width=3)
    draw.text(
        (lx0 + 56, ly0 + 34),
        "WHAT GENERALIZED",
        font=_font("mb", 18),
        fill=_fade(ACCENT_EMERALD, a_l),
        anchor="lm",
    )
    for idx, (head, body) in enumerate(gen_items):
        ai = _stage(sec, 0.55 + idx * 0.32, 0.45)
        iy = ly0 + 78 + idx * 114
        draw.rounded_rectangle(
            (lx0 + 24, iy, lx1 - 24, iy + 98),
            radius=10,
            fill=_fade(CARD_INNER, ai),
            outline=_fade(BORDER_DIM, ai),
            width=1,
        )
        draw.text(
            (lx0 + 44, iy + 28),
            head,
            font=_font("sb", 21),
            fill=_fade(TEXT_PRIMARY, ai),
            anchor="lm",
        )
        _draw_wrap_text(
            draw,
            body,
            lx0 + 44,
            iy + 52,
            (lx1 - lx0) - 88,
            _font("sr", 16),
            _fade(TEXT_SECONDARY, ai),
            22,
        )

    # Right Card
    a_r = _stage(sec, 0.55, 0.50)
    rx0, ry0, rx1, ry1 = 976, 258, 1824, 806
    draw.rounded_rectangle(
        (rx0, ry0, rx1, ry1),
        radius=14,
        fill=_fade(CARD_BG, a_r, BG_DARK),
        outline=_fade(ACCENT_AMBER, a_r * 0.8, BG_DARK),
        width=2,
    )
    draw.text(
        (rx0 + 28, ry0 + 34),
        "•  WHAT WE HANDED IT",
        font=_font("mb", 18),
        fill=_fade(ACCENT_AMBER, a_r),
        anchor="lm",
    )
    for idx, (head, body) in enumerate(given_items):
        ai = _stage(sec, 0.85 + idx * 0.32, 0.45)
        iy = ry0 + 78 + idx * 114
        draw.rounded_rectangle(
            (rx0 + 24, iy, rx1 - 24, iy + 98),
            radius=10,
            fill=_fade(CARD_INNER, ai),
            outline=_fade(BORDER_DIM, ai),
            width=1,
        )
        draw.text(
            (rx0 + 44, iy + 28),
            head,
            font=_font("sb", 21),
            fill=_fade(TEXT_PRIMARY, ai),
            anchor="lm",
        )
        _draw_wrap_text(
            draw,
            body,
            rx0 + 44,
            iy + 52,
            (rx1 - rx0) - 88,
            _font("sr", 16),
            _fade(TEXT_SECONDARY, ai),
            22,
        )

    # Bottom Calm Closing Strip
    a_bot = _stage(sec, 2.0, 0.55)
    if a_bot > 0.02:
        draw.rounded_rectangle(
            (96, 826, 1824, 896),
            radius=12,
            fill=_fade((15, 15, 19), a_bot, BG_DARK),
            outline=_fade(ACCENT_CYAN, a_bot * 0.65, BG_DARK),
            width=1,
        )
        draw.text(
            (WIDTH // 2, 861),
            "422 PARAMETERS  •  190 NON-ZERO  •  844 BYTES FP16  •  94/100 (94%) SHIFTED-RNG  •  RED & BLUE",
            font=_font("mb", 20),
            fill=_fade(ACCENT_CYAN, a_bot, BG_DARK),
            anchor="mm",
        )

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Card 9: card_384_next -- Short Fresh Closing & Next Experiment Card
# ---------------------------------------------------------------------------
def _render_card_384_next(sec: float, duration: float) -> np.ndarray:
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    a_hdr = _stage(sec, 0.0, 0.45)
    _draw_header(
        draw,
        "OPEN SOURCE  •  NEXT EXPERIMENT",
        "Pushing Deeper Into Kanto Under 1,000 Weights",
        "Every weight, test, and benchmark is public on GitHub. Here is what we want to try next.",
        ACCENT_CYAN,
        a_hdr,
    )

    # 3 Fresh Next-Experiment Cards (y = 266..642)
    roadmap = (
        (
            "+12 PARAMS",
            "Pokeball Catching Gate",
            "A small ReLU threshold watching enemy HP ratio and Pokeball count to catch wild team counters automatically.",
            ACCENT_CYAN,
        ),
        (
            "+30 PARAMS",
            "6-Mon Party Switching",
            "Score all 6 party Pokemon through the same 225-param Gen 1 type chart and swap out of rough matchups like Misty.",
            ACCENT_AMBER,
        ),
        (
            "< 1,000 PARAMS",
            "Mt. Moon, Misty & 8 Gyms",
            "HM tiles (Cut, Flash, Surf, Strength), multi-floor cave mapping, and pushing toward the Elite Four with zero training.",
            ACCENT_EMERALD,
        ),
    )
    rw = 552
    rgap = 36
    ry0, ry1 = 268, 636
    for idx, (tag, title, body, col) in enumerate(roadmap):
        ar = _stage(sec, 0.30 + idx * 0.32, 0.50)
        if ar <= 0.01:
            continue
        rx0 = 96 + idx * (rw + rgap)
        dy = int(round((1.0 - ar) * 20))
        draw.rounded_rectangle(
            (rx0, ry0 + dy, rx0 + rw, ry1 + dy),
            radius=14,
            fill=_fade(CARD_BG, ar, BG_DARK),
            outline=_fade(col, ar * 0.8, BG_DARK),
            width=2,
        )
        draw.rounded_rectangle(
            (rx0 + 26, ry0 + 28 + dy, rx0 + 206, ry0 + 62 + dy),
            radius=8,
            fill=_fade(_lerp_color(CARD_INNER, col, 0.18), ar),
            outline=_fade(col, ar),
            width=1,
        )
        draw.text(
            (rx0 + 116, ry0 + 45 + dy), tag, font=_font("mb", 16), fill=_fade(col, ar), anchor="mm"
        )
        draw.text(
            (rx0 + 26, ry0 + 106 + dy),
            title,
            font=_font("sb", 28),
            fill=_fade(TEXT_PRIMARY, ar),
            anchor="lm",
        )
        _draw_wrap_text(
            draw,
            body,
            rx0 + 26,
            ry0 + 144 + dy,
            rw - 52,
            _font("sr", 20),
            _fade(TEXT_SECONDARY, ar),
            32,
        )

    # Bottom Clean Open-Source Repo Callout Card (y = 678..864)
    a_repo = _stage(sec, 1.35, 0.55)
    draw.rounded_rectangle(
        (96, 680, 1824, 864),
        radius=14,
        fill=_fade(CARD_INNER, a_repo, BG_DARK),
        outline=_fade(ACCENT_CYAN, a_repo * 0.75, BG_DARK),
        width=2,
    )
    draw.text(
        (WIDTH // 2, 728),
        "OPEN-SOURCE CODE & BENCHMARKS",
        font=_font("mb", 15),
        fill=_fade(ACCENT_CYAN, a_repo, BG_DARK),
        anchor="mm",
    )
    draw.text(
        (WIDTH // 2, 774),
        "github.com/swarmt/zero-training-pokemon-transformer",
        font=_font("mb", 30),
        fill=_fade(TEXT_PRIMARY, a_repo, BG_DARK),
        anchor="mm",
    )
    draw.text(
        (WIDTH // 2, 824),
        "MIT License  •  160/160 Tests & 162-Trial scripts/run_benchmark.py Public on GitHub",
        font=_font("sr", 18),
        fill=_fade(TEXT_SECONDARY, a_repo, BG_DARK),
        anchor="mm",
    )

    return np.array(img, dtype=np.uint8)


_CARD_RENDERERS_V2: dict[str, Callable[[float, float], np.ndarray]] = {
    "card_384_overview": _render_card_384_overview,
    "card_384_contrast": _render_card_384_contrast,
    "card_384_papers": _render_card_384_papers,
    "card_conv_bfs_math": _render_card_conv_bfs_math,
    "card_world_graph_gnn": _render_card_world_graph_gnn,
    "card_384_neuron_circuit": _render_card_384_neuron_circuit,
    "card_384_battle_mlp": _render_card_384_battle_mlp,
    "card_384_honest_verdict": _render_card_384_honest_verdict,
    "card_384_next": _render_card_384_next,
}


def render_graphic_clip(
    graphic_id: str,
    duration_sec: float,
    fps: int = 30,
) -> Iterator[np.ndarray]:
    """Yield animated `(1080, 1920, 3)` uint8 RGB frames for one of the 9 v2 422-param cards."""
    if graphic_id not in _CARD_RENDERERS_V2:
        raise ValueError(f"Unknown v2 graphic_id {graphic_id!r}; expected one of {GRAPHIC_IDS_V2}")
    renderer = _CARD_RENDERERS_V2[graphic_id]
    dur = max(0.1, float(duration_sec))
    fps_i = max(1, int(fps))
    n_frames = max(1, int(round(dur * fps_i)))

    for idx in range(n_frames):
        sec = idx / float(fps_i)
        yield renderer(sec, dur)


# ---------------------------------------------------------------------------
# Live 24-Neuron Oscilloscope Renderer (Real Tensor Activations + Game Boy PiP)
# ---------------------------------------------------------------------------
def _fmt_live_val(v: float) -> str:
    """Format a live neuron activation cleanly inside a compact circle."""
    av = abs(float(v))
    if av < 1e-3:
        return "0.0"
    if av >= 100.0:
        return f"{v:+.0f}"
    if av >= 10.0:
        return f"{v:+.1f}"
    return f"{v:+.1f}" if av < 9.95 else f"{v:+.0f}"


def _draw_live_neuron(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    r: int,
    label: str,
    val: float,
    color: tuple[int, int, int],
    module_active: bool,
    pulse: float = 0.0,
) -> bool:
    """Draw one live ReLU neuron circle that glows brightly iff val > 1e-4 & module active."""
    firing = module_active and (float(val) > 1e-4)
    if firing:
        intensity = min(1.0, 0.45 + 0.55 * min(1.0, float(val) / 2.0))
        glow_boost = 0.72 + 0.28 * math.sin(pulse * 5.0)
        # Radiant 2-ring outer halo so firing neurons pop dramatically in slow-mo
        halo2 = _lerp_color(BG_DARK, color, 0.22 * intensity * glow_boost)
        halo1 = _lerp_color(BG_DARK, color, 0.48 * intensity * glow_boost)
        draw.ellipse((cx - r - 7, cy - r - 7, cx + r + 7, cy + r + 7), fill=halo2)
        draw.ellipse((cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3), fill=halo1)
        fill_c = _lerp_color(CARD_INNER, color, 0.36 + 0.18 * intensity)
        out_c = _lerp_color(color, (255, 255, 255), 0.35 * glow_boost)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill_c, outline=out_c, width=2)
        lbl_col = (255, 255, 255)
        val_col = _lerp_color(color, (255, 255, 255), 0.55)
    else:
        fill_c = (13, 13, 16)
        out_c = (44, 44, 52) if module_active else (30, 30, 36)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill_c, outline=out_c, width=1)
        lbl_col = TEXT_SECONDARY if module_active else TEXT_MUTED
        val_col = TEXT_MUTED

    fs_lbl = max(10, int(round(r * 0.48)))
    fs_val = max(9, int(round(r * 0.43)))
    draw.text(
        (cx, cy - int(round(r * 0.28))), label, font=_font("mb", fs_lbl), fill=lbl_col, anchor="mm"
    )
    draw.text(
        (cx, cy + int(round(r * 0.30))),
        _fmt_live_val(val),
        font=_font("mb", fs_val),
        fill=val_col,
        anchor="mm",
    )
    return firing


def render_live_neuron_circuit_frame(
    snapshot: dict[str, Any],
    gb_screen: np.ndarray | None = None,
    phase: float = 0.0,
) -> np.ndarray:
    """Render a 1080p obsidian-black live oscilloscope frame of all 24 ReLU neurons firing.

    Every neuron circle, conv output, 15x15 type chart cell, 6-button readout, and 5-battle-action
    bar reflects genuine tensor activations from ``UnifiedZeroTrainPokemonNet(overworld_arch="conv")``.
    """
    img = Image.fromarray(_base_bg_canvas().copy())
    draw = ImageDraw.Draw(img)

    active_mods = set(snapshot.get("active_modules", ("conv", "mux", "mode")))
    stage_label = str(snapshot.get("stage_label", "OVERWORLD CONVNET")).upper()
    caption = str(
        snapshot.get(
            "caption", "Real forward pass through all 422 frozen parameters (24 ReLU neurons)"
        )
    )
    step_idx = int(snapshot.get("step_index", 0))
    map_name = str(snapshot.get("map_name", "VIRIDIAN FOREST")).upper()

    if "BATTLE" in stage_label:
        stage_col, stage_bg = ACCENT_AMBER, ACCENT_AMBER_BG
    elif "GNN" in stage_label or "GRAPH" in stage_label:
        stage_col, stage_bg = ACCENT_VIOLET, ACCENT_VIOLET_BG
    else:
        stage_col, stage_bg = ACCENT_CYAN, ACCENT_CYAN_BG

    # Header (y = 42..152)
    kx = 56
    kicker = f"LIVE NEURAL OSCILLOSCOPE  •  {stage_label}"
    kw = int(draw.textlength(kicker, font=_font("mb", 13))) + 24
    draw.rounded_rectangle(
        (kx, 42, kx + kw, 68), radius=6, fill=stage_bg, outline=stage_col, width=1
    )
    draw.text((kx + 12, 55), kicker, font=_font("mb", 13), fill=stage_col, anchor="lm")

    # Right header live pill (step + map)
    meta_txt = f"STEP {step_idx:,}  •  {map_name}  •  422 PARAMS (844 B FP16)"
    mw = int(draw.textlength(meta_txt, font=_font("mb", 13))) + 24
    draw.rounded_rectangle(
        (WIDTH - kx - mw, 42, WIDTH - kx, 68),
        radius=6,
        fill=CARD_BG,
        outline=BORDER_SUBTLE,
        width=1,
    )
    draw.text(
        (WIDTH - kx - mw // 2, 55), meta_txt, font=_font("mb", 13), fill=TEXT_PRIMARY, anchor="mm"
    )

    draw.text(
        (kx, 96),
        "All 24 ReLU Neurons in Slow Motion",
        font=_font("sb", 35),
        fill=TEXT_PRIMARY,
        anchor="lm",
    )
    draw.text((kx, 130), caption, font=_font("sr", 18), fill=TEXT_SECONDARY, anchor="lm")
    draw.line((kx, 152, WIDTH - kx, 152), fill=BORDER_SUBTLE, width=1)
    draw.line((kx, 152, kx + 300, 152), fill=stage_col, width=3)

    in_x0, in_x1 = 56, 326
    mid_x0, mid_x1 = 374, 1546
    out_x0, out_x1 = 1594, 1864

    r1_y0, r1_y1 = 166, 340
    r2_y0, r2_y1 = 350, 452
    r3_y0, r3_y1 = 462, 668
    r4_y0, r4_y1 = 678, 796
    r5_y0, r5_y1 = 806, 924

    # Column 1 Top: Crisp Nearest-Neighbor Game Boy PiP (1.5x -> 240x216 inside 270x266 card)
    pip_y0, pip_y1 = r1_y0, 434
    draw.rounded_rectangle(
        (in_x0, pip_y0, in_x1, pip_y1), radius=11, fill=CARD_BG, outline=stage_col, width=2
    )
    draw.ellipse((in_x0 + 14, pip_y0 + 14, in_x0 + 24, pip_y0 + 24), fill=stage_col)
    draw.text(
        (in_x0 + 32, pip_y0 + 19),
        "LIVE GAME BOY PIP",
        font=_font("mb", 12),
        fill=TEXT_PRIMARY,
        anchor="lm",
    )
    draw.text(
        (in_x1 - 14, pip_y0 + 19), "160x144", font=_font("mr", 10), fill=TEXT_MUTED, anchor="rm"
    )

    gb_w, gb_h = 240, 216
    gb_x0 = in_x0 + (in_x1 - in_x0 - gb_w) // 2
    gb_y0 = pip_y0 + 38
    draw.rounded_rectangle(
        (gb_x0 - 4, gb_y0 - 4, gb_x0 + gb_w + 4, gb_y0 + gb_h + 4),
        radius=6,
        fill=(6, 6, 8),
        outline=BORDER_SUBTLE,
        width=1,
    )
    if gb_screen is not None:
        arr = np.asarray(gb_screen)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        gb_pil = Image.fromarray(arr).resize((gb_w, gb_h), Image.Resampling.NEAREST)
        img.paste(gb_pil, (gb_x0, gb_y0))
    else:
        draw.rectangle((gb_x0, gb_y0, gb_x0 + gb_w, gb_y0 + gb_h), fill=(12, 12, 16))
        draw.text(
            (gb_x0 + gb_w // 2, gb_y0 + gb_h // 2),
            "GAME BOY FRAME",
            font=_font("mb", 12),
            fill=TEXT_MUTED,
            anchor="mm",
        )

    # Column 1 Middle: Active Signals & Live Flags (y = 446..668)
    s_y0, s_y1 = 446, 668
    draw.rounded_rectangle(
        (in_x0, s_y0, in_x1, s_y1), radius=10, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )
    draw.text(
        (in_x0 + 14, s_y0 + 18),
        "ACTIVE SUBMODULES",
        font=_font("mb", 11),
        fill=stage_col,
        anchor="lm",
    )
    mod_specs = (
        ("conv", "1. LoopedConvBFS", ACCENT_CYAN),
        ("gnn", "2. WorldGraphGNN", ACCENT_VIOLET),
        ("battle", "3. BattleMLP", ACCENT_AMBER),
        ("mux", "4. GoalMuxNet", ACCENT_GOLD),
        ("mode", "5. ModeGateMLP", ACCENT_EMERALD),
    )
    for mi, (mk, mlbl, mcol) in enumerate(mod_specs):
        my = s_y0 + 38 + mi * 34
        is_on = mk in active_mods
        draw.rounded_rectangle(
            (in_x0 + 12, my, in_x1 - 12, my + 26),
            radius=6,
            fill=_lerp_color(CARD_INNER, mcol, 0.20) if is_on else CARD_INNER,
            outline=mcol if is_on else BORDER_DIM,
            width=1,
        )
        draw.ellipse(
            (in_x0 + 22, my + 9, in_x0 + 30, my + 17), fill=mcol if is_on else (46, 46, 54)
        )
        draw.text(
            (in_x0 + 38, my + 13),
            mlbl,
            font=_font("mb", 12),
            fill=TEXT_PRIMARY if is_on else TEXT_MUTED,
            anchor="lm",
        )
        draw.text(
            (in_x1 - 20, my + 13),
            "LIVE" if is_on else "IDLE",
            font=_font("mb", 10),
            fill=mcol if is_on else TEXT_MUTED,
            anchor="rm",
        )

    # Column 1 Bottom: Live Decision Summary (y = 678..924)
    d_y0, d_y1 = r4_y0, r5_y1
    draw.rounded_rectangle(
        (in_x0, d_y0, in_x1, d_y1), radius=10, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
    )
    draw.text(
        (in_x0 + 14, d_y0 + 20),
        "LIVE STEP TELEMETRY",
        font=_font("mb", 11),
        fill=ACCENT_CYAN,
        anchor="lm",
    )
    mux_tier = str(snapshot.get("mux_tier_label", "T1: FRONTIER / WARP"))
    gnn_exit = str(snapshot.get("gnn_exit_label", "n/a"))
    hp_pct = snapshot.get("hp_pct")
    enemy_lbl = str(snapshot.get("enemy_label", "Overworld"))
    telem_rows = (
        ("MAP", map_name[:20], TEXT_PRIMARY),
        ("GOAL TIER", mux_tier[:20], ACCENT_GOLD if "mux" in active_mods else TEXT_MUTED),
        ("GNN EXIT", gnn_exit[:20], ACCENT_VIOLET if "gnn" in active_mods else TEXT_MUTED),
        ("ENEMY", enemy_lbl[:20], ACCENT_AMBER if "battle" in active_mods else TEXT_MUTED),
        ("PLAYER HP", f"{hp_pct:.0f}%" if hp_pct is not None else "100%", ACCENT_EMERALD),
    )
    for ti, (tk, tv, tc) in enumerate(telem_rows):
        ty = d_y0 + 48 + ti * 38
        draw.text((in_x0 + 14, ty), tk, font=_font("mb", 10), fill=TEXT_MUTED, anchor="lm")
        draw.text((in_x0 + 14, ty + 16), tv, font=_font("mb", 13), fill=tc, anchor="lm")

    # Input wires into active modules
    for mk, ry0, ry1, col, ph in (
        ("conv", r1_y0, r1_y1, ACCENT_CYAN, 0.00),
        ("gnn", r2_y0, r2_y1, ACCENT_VIOLET, 0.20),
        ("battle", r3_y0, r3_y1, ACCENT_AMBER, 0.40),
        ("mux", r4_y0, r4_y1, ACCENT_GOLD, 0.60),
        ("mode", r5_y0, r5_y1, ACCENT_EMERALD, 0.80),
    ):
        is_on = mk in active_mods
        _draw_circuit_wire(
            draw,
            (in_x1, (ry0 + ry1) // 2),
            (mid_x0, (ry0 + ry1) // 2),
            col if is_on else BORDER_DIM,
            1.0 if is_on else 0.35,
            phase + ph if is_on else 0.0,
        )

    firing_count = 0

    # --- Module 1: LoopedConvBFS (66p, 3 ReLUs) ---
    m1_on = "conv" in active_mods
    m1_a = 1.0 if m1_on else 0.38
    draw.rounded_rectangle(
        (mid_x0, r1_y0, mid_x1, r1_y1),
        radius=11,
        fill=CARD_BG,
        outline=_fade(ACCENT_CYAN, m1_a, BG_DARK),
        width=2 if m1_on else 1,
    )
    draw.text(
        (mid_x0 + 16, r1_y0 + 19),
        "1. LoopedConvBFS  (Looped ConvNet)",
        font=_font("sb", 17),
        fill=_fade(ACCENT_CYAN, m1_a),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 332, r1_y0 + 19),
        "66p (24 nz) • 3 ReLUs",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, m1_a),
        anchor="lm",
    )

    conv_ch = tuple(float(x) for x in snapshot.get("conv_channels", (1.0, 0.0, 1.0, 0.0)))
    ch_x0 = mid_x0 + 16
    draw.text(
        (ch_x0, r1_y0 + 44),
        "PLAYER h[P]",
        font=_font("mb", 10),
        fill=_fade(TEXT_MUTED, m1_a),
        anchor="lm",
    )
    for ci, (cname, cval, cc) in enumerate(
        zip(
            ("walk", "goal", "r", "v"),
            conv_ch,
            (ACCENT_EMERALD, ACCENT_GOLD, ACCENT_EMERALD, ACCENT_CYAN),
            strict=False,
        )
    ):
        rx = ch_x0 + (ci % 2) * 72
        ry = r1_y0 + 58 + (ci // 2) * 46
        hi = m1_on and abs(cval) > 1e-4
        draw.rounded_rectangle(
            (rx, ry, rx + 64, ry + 38),
            radius=6,
            fill=_lerp_color(CARD_INNER, cc, 0.22) if hi else CARD_INNER,
            outline=cc if hi else BORDER_DIM,
            width=1,
        )
        draw.text(
            (rx + 32, ry + 12),
            cname,
            font=_font("mb", 10),
            fill=_fade(cc, 1.0 if hi else 0.45),
            anchor="mm",
        )
        draw.text(
            (rx + 32, ry + 27),
            f"{cval:.0f}" if abs(cval) >= 10 else f"{cval:.1f}",
            font=_font("mb", 12),
            fill=TEXT_PRIMARY if hi else TEXT_MUTED,
            anchor="mm",
        )

    dw_x0, dw_w = mid_x0 + 206, 224
    sigma_r = float(snapshot.get("conv_sigma_r", 0.0))
    _draw_circuit_wire(
        draw,
        (ch_x0 + 136, r1_y0 + 100),
        (dw_x0, r1_y0 + 100),
        ACCENT_CYAN if m1_on else BORDER_DIM,
        m1_a,
        phase + 0.12 if m1_on else 0.0,
    )
    draw.rounded_rectangle(
        (dw_x0, r1_y0 + 42, dw_x0 + dw_w, r1_y1 - 12),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_CYAN, m1_a * 0.8),
        width=1,
    )
    draw.text(
        (dw_x0 + dw_w // 2, r1_y0 + 57),
        f"3x3 DW CONV  (Σr = {sigma_r:.0f})",
        font=_font("mb", 10),
        fill=_fade(ACCENT_CYAN, m1_a),
        anchor="mm",
    )
    kc = 24
    kx0 = dw_x0 + (dw_w - 3 * kc) // 2
    ky0 = r1_y0 + 70
    for rr in range(3):
        for cc in range(3):
            v = 1 if (rr + cc) % 2 == 1 else 0
            x0, y0 = kx0 + cc * kc, ky0 + rr * kc
            hi = m1_on and v == 1 and sigma_r > 0
            draw.rounded_rectangle(
                (x0 + 1, y0 + 1, x0 + kc - 2, y0 + kc - 2),
                radius=4,
                fill=ACCENT_CYAN_BG if hi else CARD_BG,
                outline=ACCENT_CYAN if hi else BORDER_DIM,
                width=1,
            )
            draw.text(
                (x0 + kc // 2, y0 + kc // 2),
                str(v),
                font=_font("mb", 12),
                fill=ACCENT_CYAN if hi else TEXT_MUTED,
                anchor="mm",
            )
    draw.text(
        (dw_x0 + dw_w // 2, r1_y1 - 22),
        "zero-pad OOB • O(HW)/loop",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, m1_a),
        anchor="mm",
    )

    pw_x0, pw_w = dw_x0 + dw_w + 46, 370
    _draw_circuit_wire(
        draw,
        (dw_x0 + dw_w, r1_y0 + 100),
        (pw_x0, r1_y0 + 100),
        ACCENT_EMERALD if m1_on else BORDER_DIM,
        m1_a,
        phase + 0.35 if m1_on else 0.0,
    )
    draw.rounded_rectangle(
        (pw_x0, r1_y0 + 42, pw_x0 + pw_w, r1_y1 - 12),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_EMERALD, m1_a * 0.75),
        width=1,
    )
    draw.text(
        (pw_x0 + pw_w // 2, r1_y0 + 57),
        "3 POINTWISE 1x1 ReLU NEURONS (21p)",
        font=_font("mb", 10),
        fill=_fade(ACCENT_EMERALD, m1_a),
        anchor="mm",
    )
    conv_relus = tuple(float(x) for x in snapshot.get("conv_relus", (0.0, 0.0, 0.0)))
    for ni, (nl, nv, nc) in enumerate(
        zip(
            ("z+", "z-", "r"),
            conv_relus,
            (ACCENT_EMERALD, ACCENT_EMERALD, ACCENT_CYAN),
            strict=False,
        )
    ):
        if _draw_live_neuron(
            draw, pw_x0 + 72 + ni * 112, r1_y0 + 104, 27, nl, nv, nc, m1_on, phase + ni * 0.2
        ):
            firing_count += 1
    draw.text(
        (pw_x0 + pw_w // 2, r1_y1 - 22),
        "pw_fc1 (15p) + pw_fc2 (6p) • live ReLU",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, m1_a),
        anchor="mm",
    )

    conv_dirs = tuple(float(x) for x in snapshot.get("conv_dir_logits", (0.0, 0.0, 0.0, 0.0)))
    ro1_x0 = pw_x0 + pw_w + 46
    ro1_x1 = mid_x1 - 16
    _draw_circuit_wire(
        draw,
        (pw_x0 + pw_w, r1_y0 + 100),
        (ro1_x0, r1_y0 + 100),
        ACCENT_CYAN if m1_on else BORDER_DIM,
        m1_a,
        phase + 0.60 if m1_on else 0.0,
    )
    draw.rounded_rectangle(
        (ro1_x0, r1_y0 + 46, ro1_x1, r1_y1 - 16),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_CYAN, m1_a),
        width=1,
    )
    ro1_cx = (ro1_x0 + ro1_x1) // 2
    draw.text(
        (ro1_cx, r1_y0 + 68),
        "dir_readout (36p)",
        font=_font("mb", 12),
        fill=_fade(ACCENT_CYAN, m1_a),
        anchor="mm",
    )
    draw.text(
        (ro1_cx, r1_y0 + 96),
        f"U:{conv_dirs[0]:.0f}  D:{conv_dirs[1]:.0f}",
        font=_font("mb", 12),
        fill=_fade(TEXT_PRIMARY, m1_a),
        anchor="mm",
    )
    draw.text(
        (ro1_cx, r1_y0 + 118),
        f"L:{conv_dirs[2]:.0f}  R:{conv_dirs[3]:.0f}",
        font=_font("mb", 12),
        fill=_fade(TEXT_PRIMARY, m1_a),
        anchor="mm",
    )

    # --- Module 2: WorldGraphGNN (19p, 3 ReLUs) ---
    m2_on = "gnn" in active_mods
    m2_a = 1.0 if m2_on else 0.38
    draw.rounded_rectangle(
        (mid_x0, r2_y0, mid_x1, r2_y1),
        radius=11,
        fill=CARD_BG,
        outline=_fade(ACCENT_VIOLET, m2_a, BG_DARK),
        width=2 if m2_on else 1,
    )
    draw.text(
        (mid_x0 + 16, r2_y0 + 18),
        "2. WorldGraphGNN  (Looped GNN)",
        font=_font("sb", 16),
        fill=_fade(ACCENT_VIOLET, m2_a),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 306, r2_y0 + 18),
        "19p (14 nz) • 3 ReLUs",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, m2_a),
        anchor="lm",
    )

    g_cy = r2_y0 + 64
    gnn_rv = tuple(float(x) for x in snapshot.get("gnn_rv", (0.0, 0.0)))
    for gi, (gl, gv, gc) in enumerate(
        zip(("r", "v"), gnn_rv, (ACCENT_EMERALD, ACCENT_VIOLET), strict=False)
    ):
        gx = mid_x0 + 18 + gi * 58
        hi = m2_on and abs(gv) > 1e-4
        draw.rounded_rectangle(
            (gx, g_cy - 18, gx + 48, g_cy + 18),
            radius=6,
            fill=_lerp_color(CARD_INNER, gc, 0.25) if hi else CARD_INNER,
            outline=gc if hi else BORDER_DIM,
            width=1,
        )
        draw.text((gx + 24, g_cy - 6), gl, font=_font("mb", 10), fill=_fade(gc, m2_a), anchor="mm")
        draw.text(
            (gx + 24, g_cy + 8),
            f"{gv:.0f}",
            font=_font("mb", 11),
            fill=TEXT_PRIMARY if hi else TEXT_MUTED,
            anchor="mm",
        )

    msg_x0, msg_x1 = mid_x0 + 180, mid_x0 + 394
    _draw_circuit_wire(
        draw,
        (mid_x0 + 128, g_cy),
        (msg_x0, g_cy),
        ACCENT_VIOLET if m2_on else BORDER_DIM,
        m2_a,
        phase + 0.15 if m2_on else 0.0,
    )
    draw.rounded_rectangle(
        (msg_x0, g_cy - 24, msg_x1, g_cy + 24),
        radius=8,
        fill=CARD_INNER,
        outline=_fade(ACCENT_VIOLET, m2_a * 0.75),
        width=1,
    )
    draw.text(
        ((msg_x0 + msg_x1) // 2, g_cy - 7),
        "adj @ W_msg(x)",
        font=_font("mb", 13),
        fill=_fade(TEXT_PRIMARY, m2_a),
        anchor="mm",
    )
    draw.text(
        ((msg_x0 + msg_x1) // 2, g_cy + 11),
        "warp edges (2p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, m2_a),
        anchor="mm",
    )

    gfn_x0, gfn_x1 = msg_x1 + 48, msg_x1 + 432
    _draw_circuit_wire(
        draw,
        (msg_x1, g_cy),
        (gfn_x0, g_cy),
        ACCENT_VIOLET if m2_on else BORDER_DIM,
        m2_a,
        phase + 0.40 if m2_on else 0.0,
    )
    draw.rounded_rectangle(
        (gfn_x0, r2_y0 + 34, gfn_x1, r2_y1 - 10),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_VIOLET, m2_a * 0.7),
        width=1,
    )
    draw.text(
        (gfn_x0 + 14, r2_y0 + 48),
        "3 GRAPH ReLUs (15p)",
        font=_font("mb", 10),
        fill=_fade(ACCENT_VIOLET, m2_a),
        anchor="lm",
    )
    gnn_relus = tuple(float(x) for x in snapshot.get("gnn_relus", (0.0, 0.0, 0.0)))
    for ni, (nl, nv) in enumerate(zip(("z+", "z-", "r"), gnn_relus, strict=False)):
        if _draw_live_neuron(
            draw, gfn_x0 + 180 + ni * 76, g_cy, 21, nl, nv, ACCENT_VIOLET, m2_on, phase + ni * 0.25
        ):
            firing_count += 1

    ro2_x0 = gfn_x1 + 106
    ro2_x1 = mid_x1 - 16
    _draw_circuit_wire(
        draw,
        (gfn_x1, g_cy),
        (ro2_x0, g_cy),
        ACCENT_VIOLET if m2_on else BORDER_DIM,
        m2_a,
        phase + 0.65 if m2_on else 0.0,
    )
    draw.rounded_rectangle(
        (ro2_x0, g_cy - 24, ro2_x1, g_cy + 24),
        radius=8,
        fill=CARD_INNER,
        outline=_fade(ACCENT_VIOLET, m2_a),
        width=1,
    )
    ro2_cx = (ro2_x0 + ro2_x1) // 2
    draw.text(
        (ro2_cx, g_cy - 7),
        "readout_v (2p)",
        font=_font("mb", 12),
        fill=_fade(ACCENT_VIOLET, m2_a),
        anchor="mm",
    )
    draw.text(
        (ro2_cx, g_cy + 11),
        gnn_exit[:15] if m2_on else "idle",
        font=_font("mb", 11),
        fill=TEXT_PRIMARY if m2_on else TEXT_MUTED,
        anchor="mm",
    )

    # --- Module 3: BattleMLP (265p, 6 ReLUs) ---
    m3_on = "battle" in active_mods
    m3_a = 1.0 if m3_on else 0.38
    draw.rounded_rectangle(
        (mid_x0, r3_y0, mid_x1, r3_y1),
        radius=11,
        fill=CARD_BG,
        outline=_fade(ACCENT_AMBER, m3_a, BG_DARK),
        width=2 if m3_on else 1,
    )
    draw.text(
        (mid_x0 + 16, r3_y0 + 19),
        "3. BattleMLP",
        font=_font("sb", 17),
        fill=_fade(ACCENT_AMBER, m3_a),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 150, r3_y0 + 19),
        "265p (105 nz) • 15x15 Type Matrix • 6 ReLUs",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, m3_a),
        anchor="lm",
    )

    mc = 9
    tc_x0, tc_y0 = mid_x0 + 36, r3_y0 + 40
    enemy_cols = set(int(c) for c in snapshot.get("battle_enemy_types", (4, 5)))
    move_row = int(snapshot.get("battle_move_type", 8))
    draw.rectangle(
        (tc_x0 - 2, tc_y0 - 2, tc_x0 + 15 * mc + 1, tc_y0 + 15 * mc + 1),
        fill=CARD_INNER,
        outline=_fade(ACCENT_AMBER, m3_a * 0.75),
        width=1,
    )
    super_cells = {
        (9, 4),
        (9, 5),
        (9, 8),
        (10, 4),
        (10, 5),
        (10, 9),
        (8, 6),
        (8, 10),
        (8, 13),
        (1, 0),
        (1, 5),
        (1, 13),
        (4, 5),
        (4, 8),
        (4, 11),
        (4, 3),
        (5, 2),
        (5, 6),
        (5, 8),
        (5, 13),
        (11, 2),
        (11, 9),
        (13, 2),
        (13, 4),
        (13, 10),
        (13, 14),
        (12, 1),
        (12, 3),
        (2, 1),
        (2, 6),
        (2, 10),
        (6, 3),
        (6, 10),
        (6, 12),
        (3, 6),
        (3, 10),
        (14, 14),
    }
    resist_cells = {
        (0, 5),
        (8, 5),
        (8, 8),
        (8, 9),
        (8, 14),
        (9, 9),
        (9, 10),
        (9, 14),
        (10, 2),
        (10, 3),
        (10, 6),
        (10, 8),
        (10, 10),
        (10, 14),
        (11, 10),
        (11, 11),
        (11, 14),
        (1, 2),
        (1, 3),
        (1, 6),
        (1, 12),
    }
    immune_cells = {(0, 7), (1, 7), (4, 2), (7, 0), (7, 12), (11, 4)}
    for rr in range(15):
        for cc in range(15):
            x0, y0 = tc_x0 + cc * mc, tc_y0 + rr * mc
            if (rr, cc) in super_cells:
                cfill = (16, 185, 129) if (m3_on and cc in enemy_cols) else (15, 118, 96)
            elif (rr, cc) in immune_cells:
                cfill = (98, 24, 44)
            elif (rr, cc) in resist_cells:
                cfill = (196, 86, 48) if (m3_on and cc in enemy_cols) else (88, 42, 34)
            else:
                cfill = (
                    (32, 32, 38)
                    if (m3_on and (cc in enemy_cols or rr == move_row))
                    else (16, 16, 20)
                )
            draw.rectangle((x0 + 1, y0 + 1, x0 + mc - 1, y0 + mc - 1), fill=_fade(cfill, m3_a))
    if m3_on:
        for ec in sorted(enemy_cols):
            if 0 <= ec < 15:
                draw.rectangle(
                    (tc_x0 + ec * mc, tc_y0, tc_x0 + (ec + 1) * mc - 1, tc_y0 + 15 * mc - 1),
                    outline=ACCENT_AMBER,
                    width=1,
                )
        if 0 <= move_row < 15:
            draw.rectangle(
                (
                    tc_x0,
                    tc_y0 + move_row * mc,
                    tc_x0 + 15 * mc - 1,
                    tc_y0 + (move_row + 1) * mc - 1,
                ),
                outline=ACCENT_GOLD,
                width=2,
            )
    draw.text(
        (tc_x0 + (15 * mc) // 2, tc_y0 + 15 * mc + 14),
        "15x15 Type Chart (225p)",
        font=_font("mb", 10),
        fill=_fade(ACCENT_AMBER, m3_a),
        anchor="mm",
    )

    mv_x0, mv_x1 = mid_x0 + 244, mid_x0 + 920
    mv_y0, mv_y1 = r3_y0 + 38, r3_y0 + 118
    _draw_circuit_wire(
        draw,
        (tc_x0 + 15 * mc + 2, (mv_y0 + mv_y1) // 2),
        (mv_x0, (mv_y0 + mv_y1) // 2),
        ACCENT_AMBER if m3_on else BORDER_DIM,
        m3_a,
        phase + 0.20 if m3_on else 0.0,
    )
    draw.rounded_rectangle(
        (mv_x0, mv_y0, mv_x1, mv_y1),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_AMBER, m3_a * 0.7),
        width=1,
    )
    draw.text(
        (mv_x0 + 14, mv_y0 + 18),
        "4 SHARED MOVE ReLUs",
        font=_font("mb", 11),
        fill=_fade(ACCENT_AMBER, m3_a),
        anchor="lm",
    )
    draw.text(
        (mv_x0 + 14, mv_y0 + 38),
        "(32p • winning move)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, m3_a),
        anchor="lm",
    )
    draw.text(
        (mv_x0 + 14, mv_y0 + 58),
        "STAB + log2(pwr) + mask",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, m3_a),
        anchor="lm",
    )
    b_mv_relus = tuple(float(x) for x in snapshot.get("battle_move_relus", (0.0, 0.0, 0.0, 0.0)))
    for ni, (nl, nv, nc) in enumerate(
        zip(
            ("DMG", "STAT", "INV", "IMM"),
            b_mv_relus,
            (ACCENT_EMERALD, ACCENT_CYAN, ACCENT_RED, ACCENT_VIOLET),
            strict=False,
        )
    ):
        if _draw_live_neuron(
            draw,
            mv_x0 + 252 + ni * 116,
            (mv_y0 + mv_y1) // 2,
            27,
            nl,
            nv,
            nc,
            m3_on,
            phase + ni * 0.2,
        ):
            firing_count += 1

    hl_y0, hl_y1 = r3_y0 + 128, r3_y1 - 12
    draw.rounded_rectangle(
        (mv_x0, hl_y0, mv_x1, hl_y1),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_EMERALD, m3_a * 0.7),
        width=1,
    )
    draw.text(
        (mv_x0 + 14, hl_y0 + 20),
        "2 HEAL-GATE ReLUs  (8p)",
        font=_font("mb", 11),
        fill=_fade(ACCENT_EMERALD, m3_a),
        anchor="lm",
    )
    draw.text(
        (mv_x0 + 14, hl_y0 + 44),
        "IF hp < 35% & potion → +30",
        font=_font("mr", 11),
        fill=_fade(TEXT_SECONDARY, m3_a),
        anchor="lm",
    )
    b_hl_relus = tuple(float(x) for x in snapshot.get("battle_heal_relus", (0.0, 0.0)))
    for ni, (nl, nv, nc) in enumerate(
        zip(("HP<35", "SAT"), b_hl_relus, (ACCENT_AMBER, ACCENT_EMERALD), strict=False)
    ):
        if _draw_live_neuron(
            draw,
            mv_x0 + 370 + ni * 150,
            (hl_y0 + hl_y1) // 2,
            24,
            nl,
            nv,
            nc,
            m3_on,
            phase + ni * 0.3,
        ):
            firing_count += 1

    ro3_x0 = mv_x1 + 42
    ro3_x1 = mid_x1 - 16
    _draw_circuit_wire(
        draw,
        (mv_x1, (mv_y0 + mv_y1) // 2),
        (ro3_x0, r3_y0 + 94),
        ACCENT_AMBER if m3_on else BORDER_DIM,
        m3_a,
        phase + 0.50 if m3_on else 0.0,
    )
    _draw_circuit_wire(
        draw,
        (mv_x1, (hl_y0 + hl_y1) // 2),
        (ro3_x0, r3_y0 + 148),
        ACCENT_EMERALD if m3_on else BORDER_DIM,
        m3_a,
        phase + 0.65 if m3_on else 0.0,
    )
    draw.rounded_rectangle(
        (ro3_x0, r3_y0 + 58, ro3_x1, r3_y1 - 30),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_AMBER, m3_a),
        width=1,
    )
    ro3_cx = (ro3_x0 + ro3_x1) // 2
    draw.text(
        (ro3_cx, r3_y0 + 90),
        "5 BATTLE",
        font=_font("mb", 14),
        fill=_fade(ACCENT_AMBER, m3_a),
        anchor="mm",
    )
    draw.text(
        (ro3_cx, r3_y0 + 112),
        "LOGITS",
        font=_font("mb", 14),
        fill=_fade(ACCENT_AMBER, m3_a),
        anchor="mm",
    )
    draw.text(
        (ro3_cx, r3_y0 + 140),
        "ACTIVE" if m3_on else "STANDBY",
        font=_font("mb", 11),
        fill=ACCENT_GOLD if m3_on else TEXT_MUTED,
        anchor="mm",
    )

    # --- Module 4: GoalMuxNet (20p, 6 ReLUs) ---
    m4_on = "mux" in active_mods
    m4_a = 1.0 if m4_on else 0.38
    draw.rounded_rectangle(
        (mid_x0, r4_y0, mid_x1, r4_y1),
        radius=11,
        fill=CARD_BG,
        outline=_fade(ACCENT_GOLD, m4_a, BG_DARK),
        width=2 if m4_on else 1,
    )
    draw.text(
        (mid_x0 + 16, r4_y0 + 18),
        "4. GoalMuxNet  (Frontier & Priority Mux)",
        font=_font("sb", 16),
        fill=_fade(ACCENT_GOLD, m4_a),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 368, r4_y0 + 18),
        "20p (17 nz) • 6 ReLUs • 10p + 9p + 1p",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, m4_a),
        anchor="lm",
    )

    m4_cy = r4_y0 + 73
    fr_x0, fr_x1 = mid_x0 + 16, mid_x0 + 350
    draw.rounded_rectangle(
        (fr_x0, r4_y0 + 36, fr_x1, r4_y1 - 10),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_CYAN, m4_a * 0.7),
        width=1,
    )
    draw.text(
        (fr_x0 + 12, r4_y0 + 52),
        "2 FRONTIER ReLUs",
        font=_font("mb", 10),
        fill=_fade(ACCENT_CYAN, m4_a),
        anchor="lm",
    )
    draw.text(
        (fr_x0 + 12, r4_y0 + 70),
        "frontier_fc+out (10p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, m4_a),
        anchor="lm",
    )
    draw.text(
        (fr_x0 + 12, r4_y0 + 88),
        "seen & walk & ~nbr",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, m4_a),
        anchor="lm",
    )
    fr_relus = tuple(float(x) for x in snapshot.get("mux_frontier_relus", (0.0, 0.0)))
    for ni, (nl, nv) in enumerate(zip(("FR+", "FR-"), fr_relus, strict=False)):
        if _draw_live_neuron(
            draw, fr_x0 + 216 + ni * 78, m4_cy, 22, nl, nv, ACCENT_CYAN, m4_on, phase + ni * 0.2
        ):
            firing_count += 1

    tm_x0, tm_x1 = fr_x1 + 26, fr_x1 + 480
    _draw_circuit_wire(
        draw,
        (fr_x1, m4_cy),
        (tm_x0, m4_cy),
        ACCENT_GOLD if m4_on else BORDER_DIM,
        m4_a,
        phase + 0.30 if m4_on else 0.0,
    )
    draw.rounded_rectangle(
        (tm_x0, r4_y0 + 36, tm_x1, r4_y1 - 10),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_GOLD, m4_a * 0.7),
        width=1,
    )
    draw.text(
        (tm_x0 + 12, r4_y0 + 52),
        "3 TILE-PRIORITY ReLUs",
        font=_font("mb", 10),
        fill=_fade(ACCENT_GOLD, m4_a),
        anchor="lm",
    )
    draw.text(
        (tm_x0 + 12, r4_y0 + 70),
        "tile_suppress (9p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, m4_a),
        anchor="lm",
    )
    draw.text(
        (tm_x0 + 12, r4_y0 + 88),
        "NPC > FR/W > GNN > SW",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, m4_a),
        anchor="lm",
    )
    tm_relus = tuple(float(x) for x in snapshot.get("mux_tile_relus", (0.0, 0.0, 0.0)))
    for ni, (nl, nv) in enumerate(zip(("T1", "T2", "T3"), tm_relus, strict=False)):
        if _draw_live_neuron(
            draw, tm_x0 + 240 + ni * 78, m4_cy, 22, nl, nv, ACCENT_GOLD, m4_on, phase + ni * 0.2
        ):
            firing_count += 1

    wm_x0, wm_x1 = tm_x1 + 26, mid_x1 - 16
    _draw_circuit_wire(
        draw,
        (tm_x1, m4_cy),
        (wm_x0, m4_cy),
        ACCENT_VIOLET if m4_on else BORDER_DIM,
        m4_a,
        phase + 0.55 if m4_on else 0.0,
    )
    draw.rounded_rectangle(
        (wm_x0, r4_y0 + 36, wm_x1, r4_y1 - 10),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_VIOLET, m4_a * 0.75),
        width=1,
    )
    draw.text(
        (wm_x0 + 12, r4_y0 + 52),
        "1 WORLD-MUX ReLU",
        font=_font("mb", 10),
        fill=_fade(ACCENT_VIOLET, m4_a),
        anchor="lm",
    )
    draw.text(
        (wm_x0 + 12, r4_y0 + 70),
        "world_suppress (1p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, m4_a),
        anchor="lm",
    )
    draw.text(
        (wm_x0 + 12, r4_y0 + 88),
        "t1 + ReLU(t2 - 2*h1)",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, m4_a),
        anchor="lm",
    )
    wm_val = float(snapshot.get("mux_world_relu", 0.0))
    if _draw_live_neuron(
        draw, wm_x1 - 40, m4_cy, 22, "W2", wm_val, ACCENT_VIOLET, m4_on, phase + 0.4
    ):
        firing_count += 1

    # --- Module 5: ModeGateMLP (52p, 6 ReLUs) ---
    m5_on = "mode" in active_mods
    m5_a = 1.0 if m5_on else 0.38
    draw.rounded_rectangle(
        (mid_x0, r5_y0, mid_x1, r5_y1),
        radius=11,
        fill=CARD_BG,
        outline=_fade(ACCENT_EMERALD, m5_a, BG_DARK),
        width=2 if m5_on else 1,
    )
    draw.text(
        (mid_x0 + 16, r5_y0 + 18),
        "5. ModeGateMLP",
        font=_font("sb", 16),
        fill=_fade(ACCENT_EMERALD, m5_a),
        anchor="lm",
    )
    draw.text(
        (mid_x0 + 178, r5_y0 + 18),
        "52p (30 nz) • 6 ReLUs (5 arbiter + 1 dir_gate)",
        font=_font("mb", 12),
        fill=_fade(TEXT_SECONDARY, m5_a),
        anchor="lm",
    )

    m5_cy = r5_y0 + 73
    mflags = tuple(float(x) for x in snapshot.get("mode_flags", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    for fi, (ft, fv) in enumerate(
        zip(("BTL", "DLG", "IND", "P0", "HP", "ACT"), mflags, strict=False)
    ):
        fx = mid_x0 + 16 + (fi % 3) * 44
        fy = r5_y0 + 40 + (fi // 3) * 34
        hi = m5_on and fv > 0.5
        draw.rounded_rectangle(
            (fx, fy, fx + 39, fy + 26),
            radius=5,
            fill=_lerp_color(CARD_INNER, ACCENT_EMERALD, 0.32) if hi else CARD_INNER,
            outline=ACCENT_EMERALD if hi else BORDER_DIM,
            width=1,
        )
        draw.text(
            (fx + 19, fy + 13),
            ft,
            font=_font("mb", 10),
            fill=TEXT_PRIMARY if hi else TEXT_MUTED,
            anchor="mm",
        )

    mg_x0, mg_x1 = mid_x0 + 176, mid_x0 + 834
    _draw_circuit_wire(
        draw,
        (mid_x0 + 146, m5_cy),
        (mg_x0, m5_cy),
        ACCENT_EMERALD if m5_on else BORDER_DIM,
        m5_a,
        phase + 0.25 if m5_on else 0.0,
    )
    draw.rounded_rectangle(
        (mg_x0, r5_y0 + 36, mg_x1, r5_y1 - 10),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_EMERALD, m5_a * 0.7),
        width=1,
    )
    draw.text(
        (mg_x0 + 12, r5_y0 + 52),
        "5 MODE-ARBITER ReLUs",
        font=_font("mb", 10),
        fill=_fade(ACCENT_EMERALD, m5_a),
        anchor="lm",
    )
    draw.text(
        (mg_x0 + 12, r5_y0 + 70),
        "mode_fc1: 6→5+b (35p)",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, m5_a),
        anchor="lm",
    )
    draw.text(
        (mg_x0 + 12, r5_y0 + 88),
        "YES/heal & D-Pad gate",
        font=_font("mr", 10),
        fill=_fade(TEXT_SECONDARY, m5_a),
        anchor="lm",
    )
    mode_relus = tuple(float(x) for x in snapshot.get("mode_relus", (0.0, 0.0, 0.0, 0.0, 0.0)))
    for ni, (nl, nv) in enumerate(
        zip(("yes+", "yes-", "act+", "act-", "dlg"), mode_relus, strict=False)
    ):
        if _draw_live_neuron(
            draw, mg_x0 + 214 + ni * 94, m5_cy, 22, nl, nv, ACCENT_EMERALD, m5_on, phase + ni * 0.2
        ):
            firing_count += 1

    dg_x0 = mg_x1 + 32
    dg_x1 = mid_x1 - 16
    _draw_circuit_wire(
        draw,
        (mg_x1, m5_cy),
        (dg_x0, m5_cy),
        ACCENT_EMERALD if m5_on else BORDER_DIM,
        m5_a,
        phase + 0.55 if m5_on else 0.0,
    )
    draw.rounded_rectangle(
        (dg_x0, r5_y0 + 36, dg_x1, r5_y1 - 10),
        radius=9,
        fill=CARD_INNER,
        outline=_fade(ACCENT_EMERALD, m5_a),
        width=1,
    )
    draw.text(
        (dg_x0 + 12, r5_y0 + 52),
        "mode_fc2 + dir_gate",
        font=_font("mb", 11),
        fill=_fade(ACCENT_EMERALD, m5_a),
        anchor="lm",
    )
    draw.text(
        (dg_x0 + 12, r5_y0 + 70),
        "15p + 2p = 17p",
        font=_font("mr", 10),
        fill=_fade(TEXT_MUTED, m5_a),
        anchor="lm",
    )
    draw.text(
        (dg_x0 + 12, r5_y0 + 88),
        "ReLU(ov - suppress)",
        font=_font("mr", 10),
        fill=_fade(TEXT_PRIMARY, m5_a),
        anchor="lm",
    )
    dg_val = float(snapshot.get("mode_dir_gate", 0.0))
    if _draw_live_neuron(
        draw, dg_x1 - 40, m5_cy, 22, "DIR_G", dg_val, ACCENT_CYAN, m5_on, phase + 0.35
    ):
        firing_count += 1

    # --- Column 3: Live Output Bus ---
    ob1_y0, ob1_y1 = r1_y0, 580
    draw.rounded_rectangle(
        (out_x0, ob1_y0, out_x1, ob1_y1),
        radius=11,
        fill=CARD_BG,
        outline=ACCENT_CYAN if not m3_on else BORDER_SUBTLE,
        width=2 if not m3_on else 1,
    )
    draw.text(
        (out_x0 + 16, ob1_y0 + 22),
        "6 GAME BOY BUTTONS",
        font=_font("mb", 14),
        fill=ACCENT_CYAN,
        anchor="lm",
    )
    draw.text(
        (out_x0 + 16, ob1_y0 + 44),
        "Live ModeGate logits",
        font=_font("mr", 11),
        fill=TEXT_MUTED,
        anchor="lm",
    )

    btn_logits = tuple(
        float(x) for x in snapshot.get("button_logits", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    )
    chosen_btn = int(snapshot.get("chosen_button", -1))
    for bi, (bname, bcol) in enumerate(
        (
            ("UP", ACCENT_CYAN),
            ("DOWN", ACCENT_CYAN),
            ("LEFT", ACCENT_CYAN),
            ("RIGHT", ACCENT_CYAN),
            ("A", ACCENT_EMERALD),
            ("B", ACCENT_CORAL),
        )
    ):
        by = ob1_y0 + 66 + bi * 54
        is_hi = bi == chosen_btn
        bfill = _lerp_color(CARD_INNER, bcol, 0.28) if is_hi else CARD_INNER
        bout = bcol if is_hi else BORDER_DIM
        draw.rounded_rectangle(
            (out_x0 + 14, by, out_x1 - 14, by + 44),
            radius=8,
            fill=bfill,
            outline=bout,
            width=2 if is_hi else 1,
        )
        draw.text(
            (out_x0 + 28, by + 22),
            bname,
            font=_font("mb", 16),
            fill=bcol if is_hi else TEXT_PRIMARY,
            anchor="lm",
        )
        vtxt = f"{btn_logits[bi]:+.1f}" if abs(btn_logits[bi]) < 1000 else f"{btn_logits[bi]:+.0f}"
        draw.text(
            (out_x1 - 24, by + 22),
            vtxt,
            font=_font("mb", 14),
            fill=TEXT_PRIMARY if is_hi else TEXT_MUTED,
            anchor="rm",
        )

    ob2_y0, ob2_y1 = 594, r5_y1
    draw.rounded_rectangle(
        (out_x0, ob2_y0, out_x1, ob2_y1),
        radius=11,
        fill=CARD_BG,
        outline=ACCENT_AMBER if m3_on else BORDER_SUBTLE,
        width=2 if m3_on else 1,
    )
    draw.text(
        (out_x0 + 16, ob2_y0 + 22),
        "5 BATTLE ACTIONS",
        font=_font("mb", 14),
        fill=ACCENT_AMBER if m3_on else TEXT_MUTED,
        anchor="lm",
    )
    draw.text(
        (out_x0 + 16, ob2_y0 + 44),
        "Live BattleMLP argmax" if m3_on else "Overworld (standby)",
        font=_font("mr", 11),
        fill=TEXT_MUTED,
        anchor="lm",
    )

    b_acts = list(
        snapshot.get(
            "battle_actions",
            (("SCRATCH", 0.0), ("GROWL", 0.0), ("EMBER", 0.0), ("---", -1000.0), ("HEAL/SW", 0.0)),
        )
    )
    b_chosen = int(snapshot.get("battle_chosen", -1)) if m3_on else -1
    for bi in range(5):
        bn, bv = b_acts[bi] if bi < len(b_acts) else ("---", -1000.0)
        by = ob2_y0 + 64 + bi * 51
        is_hi = bi == b_chosen
        bc = ACCENT_GOLD if (bi < 4) else ACCENT_EMERALD
        bfill = _lerp_color(CARD_INNER, bc, 0.28) if is_hi else CARD_INNER
        bout = bc if is_hi else BORDER_DIM
        draw.rounded_rectangle(
            (out_x0 + 14, by, out_x1 - 14, by + 42),
            radius=7,
            fill=bfill,
            outline=bout,
            width=2 if is_hi else 1,
        )
        draw.text(
            (out_x0 + 24, by + 21),
            str(bn)[:11],
            font=_font("mb", 13),
            fill=bc if is_hi else (TEXT_PRIMARY if m3_on else TEXT_MUTED),
            anchor="lm",
        )
        bval_txt = "0 PP" if float(bv) <= -500.0 else (f"{float(bv):+.2f}" if m3_on else "idle")
        draw.text(
            (out_x1 - 20, by + 21),
            bval_txt,
            font=_font("mb", 12),
            fill=TEXT_PRIMARY if is_hi else TEXT_MUTED,
            anchor="rm",
        )

    # Output wires
    _draw_circuit_wire(
        draw,
        (mid_x1, (r1_y0 + r1_y1) // 2),
        (out_x0, (r1_y0 + r1_y1) // 2),
        ACCENT_CYAN if m1_on else BORDER_DIM,
        m1_a,
        phase + 0.75 if m1_on else 0.0,
    )
    _draw_circuit_wire(
        draw,
        (mid_x1, (r2_y0 + r2_y1) // 2),
        (out_x0, (r2_y0 + r2_y1) // 2),
        ACCENT_VIOLET if m2_on else BORDER_DIM,
        m2_a,
        phase + 0.85 if m2_on else 0.0,
    )
    _draw_circuit_wire(
        draw,
        (mid_x1, (r3_y0 + r3_y1) // 2),
        (out_x0, 650),
        ACCENT_AMBER if m3_on else BORDER_DIM,
        m3_a,
        phase + 0.80 if m3_on else 0.0,
    )
    bus_x = mid_x1 + 24
    draw.line((mid_x1, m5_cy, bus_x, m5_cy), fill=_fade(ACCENT_EMERALD, m5_a, BG_DARK), width=2)
    draw.line((bus_x, m5_cy, bus_x, 540), fill=_fade(ACCENT_EMERALD, m5_a, BG_DARK), width=2)
    _draw_circuit_wire(
        draw,
        (bus_x, 540),
        (out_x0, 540),
        ACCENT_EMERALD if m5_on else BORDER_DIM,
        m5_a,
        phase + 0.90 if m5_on else 0.0,
    )

    # Bottom Live Telemetry Bar
    bar_y0, bar_y1 = 942, 996
    draw.rounded_rectangle(
        (kx, bar_y0, WIDTH - kx, bar_y1), radius=10, fill=(15, 15, 19), outline=stage_col, width=1
    )
    draw.text(
        (WIDTH // 2, (bar_y0 + bar_y1) // 2),
        f"{firing_count:2d} / 24 ReLU NEURONS FIRING LIVE  •  422 FROZEN PARAMS (190 NON-ZERO)  •  844 BYTES FP16  •  0 TRAINING",
        font=_font("mb", 18),
        fill=stage_col,
        anchor="mm",
    )

    return np.array(img, dtype=np.uint8)


__all__ = [
    "GRAPHIC_IDS",
    "GRAPHIC_IDS_V2",
    "burn_subtitle_overlay",
    "render_graphic_clip",
    "render_live_neuron_circuit_frame",
]
