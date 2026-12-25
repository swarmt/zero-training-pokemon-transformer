"""Real-time 1080p split-screen visualizer and video recorder for the Zero-Training Looped Transformer."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Color Palette (GitHub Dark / Technical Showcase HUD)
# ---------------------------------------------------------------------------
BG_DARK = (13, 17, 23)           # #0D1117
CARD_BG = (22, 27, 34)           # #161B22
CARD_INNER = (13, 17, 23)        # #0D1117
BORDER_SUBTLE = (48, 54, 61)     # #30363D
BORDER_DIM = (33, 38, 45)        # #21262D

TEXT_PRIMARY = (240, 246, 252)   # #F0F6FC
TEXT_SECONDARY = (139, 148, 158) # #8B949E
TEXT_MUTED = (110, 118, 129)     # #6E7681

ACCENT_CYAN = (34, 211, 238)     # #22D3EE
ACCENT_CYAN_SOFT = (56, 189, 248)# #38BDF8
ACCENT_CYAN_BG = (12, 45, 62)    # #0C2D3E

ACCENT_AMBER = (251, 191, 36)    # #FBBF24
ACCENT_CORAL = (251, 146, 60)    # #FB923C
ACCENT_AMBER_BG = (59, 35, 16)   # #3B2310

ACCENT_EMERALD = (52, 211, 153)  # #34D399
ACCENT_BLUE = (59, 130, 246)     # #3B82F6
ACCENT_GOLD = (250, 204, 21)     # #FACC15

WALL_COLOR = (28, 33, 40)        # #1C2128
WALL_HATCH = (39, 46, 56)        # #272E38
WALL_BORDER = (44, 51, 61)       # #2C333D
UNREACHED_COLOR = (15, 23, 42)   # #0F172A
UNREACHED_GRID = (27, 37, 56)    # #1B2538

ACTION_NAMES = ("UP", "DOWN", "LEFT", "RIGHT")
ACTION_ARROWS = ("▲", "▼", "◄", "►")


def _build_wave_colormap() -> np.ndarray:
    """Build a vivid 256-entry RGB scientific colormap (deep indigo -> azure -> cyan -> solar gold)."""
    stops = np.array([0.00, 0.20, 0.42, 0.66, 0.85, 1.00], dtype=np.float32)
    colors = np.array(
        [
            [36, 30, 98],     # Deep electric indigo (outer wavefront)
            [67, 45, 205],    # Vivid violet-indigo
            [8, 135, 212],    # Electric azure
            [14, 226, 214],   # Luminous cyan
            [196, 244, 68],   # Neon chartreuse-gold
            [255, 224, 72],   # Radiant solar gold (goal peak)
        ],
        dtype=np.float32,
    )
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.round(np.interp(t, stops, colors[:, c])), 0, 255).astype(np.uint8)
    return lut


WAVE_CMAP_LUT = _build_wave_colormap()


# ---------------------------------------------------------------------------
# Font Loading Helpers
# ---------------------------------------------------------------------------
_SANS_BOLD_CANDIDATES = (
    "/usr/share/fonts/opentype/fira/FiraSans-Bold.otf",
    "/usr/share/fonts/opentype/fira/FiraSans-SemiBold.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
)

_SANS_REG_CANDIDATES = (
    "/usr/share/fonts/opentype/fira/FiraSans-Medium.otf",
    "/usr/share/fonts/opentype/fira/FiraSans-Regular.otf",
    "/usr/share/fonts/opentype/fira/FiraSans-Book.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
)

_MONO_BOLD_CANDIDATES = (
    "/usr/share/fonts/opentype/fira/FiraMono-Bold.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
)

_MONO_REG_CANDIDATES = (
    "/usr/share/fonts/opentype/fira/FiraMono-Medium.otf",
    "/usr/share/fonts/opentype/fira/FiraMono-Regular.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)

_SYMBOL_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf",
)


def _find_font_path(candidates: tuple[str, ...]) -> str | None:
    for p in candidates:
        if Path(p).is_file():
            return p
    return None


def _load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(round(size)))
    if path is not None:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Public Data Contract
# ---------------------------------------------------------------------------
@dataclass
class VizFrameData:
    """Data payload required to render a single 1080p visualizer frame."""

    game_screen: np.ndarray
    walkable: np.ndarray
    wave: np.ndarray
    player_xy: tuple[int, int]
    goal_xy: tuple[int, int]
    logits: np.ndarray | None = None
    chosen_action: int | None = None
    optimal_path: list[tuple[int, int]] | None = None
    mode: str = "OVERWORLD_TRANSFORMER"
    param_count: int = 2017
    iteration: int = 0
    total_iterations: int = 0
    map_name: str = ""
    world_player_xy: tuple[int, int] | None = None
    world_goal_xy: tuple[int, int] | None = None
    badges: int = 0
    step_index: int = 0


# ---------------------------------------------------------------------------
# Split-Screen Visualizer & Video Recorder
# ---------------------------------------------------------------------------
class SplitScreenVisualizer:
    """1080p side-by-side YouTube-showcase visualizer and MP4 video recorder."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        output_video_path: str | Path | None = None,
        show_window: bool = False,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.output_video_path = Path(output_video_path) if output_video_path is not None else None
        self.show_window = bool(show_window)

        self._sx = self.width / 1920.0
        self._sy = self.height / 1080.0
        self._s = min(self._sx, self._sy)

        self._writer: Any = None
        self._writer_kind: str | None = None  # "imageio" or "cv2"
        self._window_name = "Zero-Training Looped Transformer // Pokemon Red"
        self._window_opened = False

        # Resolve font paths once
        sans_bold = _find_font_path(_SANS_BOLD_CANDIDATES)
        sans_reg = _find_font_path(_SANS_REG_CANDIDATES) or sans_bold
        mono_bold = _find_font_path(_MONO_BOLD_CANDIDATES) or sans_bold
        mono_reg = _find_font_path(_MONO_REG_CANDIDATES) or mono_bold
        symbol_font = _find_font_path(_SYMBOL_CANDIDATES) or sans_bold

        self._fonts = {
            "title": _load_font(sans_bold, int(24 * self._s)),
            "pill_bold": _load_font(sans_bold, int(14 * self._s)),
            "pill_mono": _load_font(mono_bold, int(15 * self._s)),
            "pill_label": _load_font(sans_reg, int(13 * self._s)),
            "subhead": _load_font(sans_bold, int(14 * self._s)),
            "subhead_mono": _load_font(mono_reg, int(13 * self._s)),
            "footer_label": _load_font(sans_bold, int(11 * self._s)),
            "footer_val": _load_font(mono_bold, int(20 * self._s)),
            "footer_map": _load_font(sans_bold, int(18 * self._s)),
            "legend": _load_font(sans_reg, int(12 * self._s)),
            "cbar": _load_font(mono_reg, int(11 * self._s)),
            "bar_label": _load_font(sans_bold, int(14 * self._s)),
            "bar_arrow": _load_font(symbol_font, int(14 * self._s)),
            "bar_val": _load_font(mono_bold, int(15 * self._s)),
            "marker": _load_font(sans_bold, int(15 * self._s)),
        }
        self._marker_font_path = sans_bold
        self._marker_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

        # Cache per-(grid_H, grid_W) hatch & grid masks for fast heatmap rendering
        self._grid_template_cache: dict[tuple[int, int, int], dict[str, np.ndarray]] = {}

        # Compute layout rectangles
        self._compute_layout()

        # Pre-render static HUD base canvas
        self._base_canvas = self._build_base_canvas()

    # -----------------------------------------------------------------------
    # Layout Computation
    # -----------------------------------------------------------------------
    def _rx(self, x: float) -> int:
        return int(round(x * self._sx))

    def _ry(self, y: float) -> int:
        return int(round(y * self._sy))

    def _rs(self, v: float) -> int:
        return max(1, int(round(v * self._s)))

    def _compute_layout(self) -> None:
        self._header_rect = (self._rx(28), self._ry(18), self._rx(1892), self._ry(94))
        self._left_card = (self._rx(28), self._ry(112), self._rx(948), self._ry(1060))
        self._right_card = (self._rx(972), self._ry(112), self._rx(1892), self._ry(1060))

        # Game Boy viewport (exact 800x720 = 5x 160x144 at 1080p)
        self._gb_box = (self._rx(88), self._ry(174), self._rx(888), self._ry(894))
        self._gb_bezel = (
            self._gb_box[0] - self._rs(10),
            self._gb_box[1] - self._rs(10),
            self._gb_box[2] + self._rs(10),
            self._gb_box[3] + self._rs(10),
        )

        # Left telemetry footer
        self._footer_rect = (self._rx(52), self._ry(922), self._rx(924), self._ry(1038))

        # Right BFS wave area + vertical colorbar + legend
        self._grid_area = (self._rx(996), self._ry(170), self._rx(1808), self._ry(824))
        self._cbar_rect = (self._rx(1826), self._ry(198), self._rx(1844), self._ry(796))
        self._legend_y = self._ry(834)

        # Right Readout Head panel
        self._readout_rect = (self._rx(996), self._ry(864), self._rx(1868), self._ry(1038))

        # Dynamic ROI rects for fast PIL overlay compositing
        self._header_dyn_rect = (self._rx(810), self._ry(22), self._rx(1888), self._ry(90))
        self._right_subhead_rect = (self._rx(988), self._ry(122), self._rx(1876), self._ry(162))

    # -----------------------------------------------------------------------
    # Static Base Canvas Pre-rendering
    # -----------------------------------------------------------------------
    def _build_base_canvas(self) -> np.ndarray:
        img = Image.new("RGB", (self.width, self.height), BG_DARK)
        draw = ImageDraw.Draw(img)

        rad_card = self._rs(14)
        rad_inner = self._rs(10)
        bw = max(1, self._rs(1.5))

        # Subtle background micro-dot grid for technical aesthetic
        arr = np.array(img, dtype=np.uint8)
        step = max(16, self._rs(28))
        arr[step // 2 :: step, step // 2 :: step] = (24, 31, 42)
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)

        # 1. Top Header Card
        draw.rounded_rectangle(
            self._header_rect,
            radius=rad_card,
            fill=CARD_BG,
            outline=BORDER_SUBTLE,
            width=bw,
        )
        hx0, hy0, hx1, hy1 = self._header_rect

        # Header Title
        title_y = (hy0 + hy1) // 2
        tx = hx0 + self._rs(26)
        p1 = "ZERO-TRAINING LOOPED TRANSFORMER"
        p2 = "  //  "
        p3 = "POKÉMON RED"
        draw.text((tx, title_y), p1, font=self._fonts["title"], fill=TEXT_PRIMARY, anchor="lm")
        w1 = draw.textlength(p1, font=self._fonts["title"])
        draw.text((tx + w1, title_y), p2, font=self._fonts["title"], fill=ACCENT_CYAN, anchor="lm")
        w2 = draw.textlength(p2, font=self._fonts["title"])
        draw.text((tx + w1 + w2, title_y), p3, font=self._fonts["title"], fill=(210, 220, 232), anchor="lm")

        # 2. Left Pane Card
        draw.rounded_rectangle(
            self._left_card,
            radius=rad_card,
            fill=CARD_BG,
            outline=BORDER_SUBTLE,
            width=bw,
        )
        lx0, ly0, lx1, ly1 = self._left_card
        sub_y = ly0 + self._rs(30)
        # Live indicator dot (drawn anti-aliased on final numpy array below)
        dot_cx = lx0 + self._rs(30)
        self._left_dot_pos = (dot_cx, sub_y)
        draw.text(
            (dot_cx + self._rs(14), sub_y),
            "LIVE GAME BOY EMULATOR",
            font=self._fonts["subhead"],
            fill=TEXT_SECONDARY,
            anchor="lm",
        )
        draw.text(
            (lx1 - self._rs(26), sub_y),
            "160 × 144  •  NEAREST-NEIGHBOR",
            font=self._fonts["subhead_mono"],
            fill=TEXT_MUTED,
            anchor="rm",
        )

        # Game Boy Bezel
        draw.rounded_rectangle(
            self._gb_bezel,
            radius=self._rs(10),
            fill=(8, 11, 16),
            outline=BORDER_SUBTLE,
            width=bw,
        )

        # Left Telemetry Footer Card
        draw.rounded_rectangle(
            self._footer_rect,
            radius=rad_inner,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=bw,
        )
        # Subtle vertical dividers inside footer
        fx0, fy0, fx1, fy1 = self._footer_rect
        fw = fx1 - fx0
        col_fracs = (0.0, 0.32, 0.51, 0.70, 0.84, 1.0)
        self._footer_cols = [
            (fx0 + int(fw * col_fracs[i]), fx0 + int(fw * col_fracs[i + 1])) for i in range(5)
        ]
        footer_labels = ("MAP", "WORLD POS", "TARGET", "BADGES", "STEP")
        for i, (cx0, cx1) in enumerate(self._footer_cols):
            if i > 0:
                draw.line(
                    (cx0, fy0 + self._rs(16), cx0, fy1 - self._rs(16)),
                    fill=BORDER_DIM,
                    width=1,
                )
            draw.text(
                (cx0 + self._rs(16), fy0 + self._rs(26)),
                footer_labels[i],
                font=self._fonts["footer_label"],
                fill=TEXT_MUTED,
                anchor="lm",
            )

        # 3. Right Pane Card
        draw.rounded_rectangle(
            self._right_card,
            radius=rad_card,
            fill=CARD_BG,
            outline=BORDER_SUBTLE,
            width=bw,
        )

        # Vertical Colorbar for BFS Wave Activation
        cx0, cy0, cx1, cy1 = self._cbar_rect
        draw.rounded_rectangle(
            (cx0 - 2, cy0 - 2, cx1 + 2, cy1 + 2),
            radius=self._rs(4),
            fill=CARD_INNER,
            outline=BORDER_SUBTLE,
            width=1,
        )
        cbar_h = max(2, cy1 - cy0)
        for dy in range(cbar_h):
            # Top = 1.0 (goal peak), Bottom = 0.0 (wavefront)
            lut_idx = int(round((1.0 - dy / max(1, cbar_h - 1)) * 255))
            col = tuple(int(v) for v in WAVE_CMAP_LUT[lut_idx])
            draw.line((cx0, cy0 + dy, cx1, cy0 + dy), fill=col)

        cbar_cx = (cx0 + cx1) // 2
        draw.text((cbar_cx, cy0 - self._rs(14)), "PEAK", font=self._fonts["cbar"], fill=ACCENT_GOLD, anchor="mm")
        draw.text((cbar_cx, cy1 + self._rs(14)), "WAVE", font=self._fonts["cbar"], fill=ACCENT_CYAN_SOFT, anchor="mm")

        # Compact Legend Row below Grid
        self._draw_static_legend(draw)

        # Right Readout Head Card
        draw.rounded_rectangle(
            self._readout_rect,
            radius=rad_inner,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=bw,
        )
        rx0, ry0, rx1, ry1 = self._readout_rect
        draw.text(
            (rx0 + self._rs(18), ry0 + self._rs(22)),
            "READOUT HEAD  •  ACTION LOGITS",
            font=self._fonts["subhead"],
            fill=TEXT_SECONDARY,
            anchor="lm",
        )

        out = np.array(img, dtype=np.uint8)
        cv2.circle(out, self._left_dot_pos, max(3, self._rs(4.5)), ACCENT_EMERALD, -1, cv2.LINE_AA)
        return out

    def _draw_static_legend(self, draw: ImageDraw.ImageDraw) -> None:
        gx0, _, gx1, _ = self._grid_area
        ly = self._legend_y + self._rs(8)
        items = [
            ("square", WALL_COLOR, WALL_BORDER, "Wall"),
            ("square", UNREACHED_COLOR, UNREACHED_GRID, "Unreached"),
            ("gradient", ACCENT_CYAN, ACCENT_GOLD, "BFS Wave"),
            ("line", (255, 255, 255), ACCENT_CYAN, "Optimal Path"),
            ("circle", ACCENT_BLUE, (255, 255, 255), "Player (P)"),
            ("circle", (6, 78, 59), ACCENT_GOLD, "Goal (G)"),
        ]
        # Lay out centered across grid_area width
        sw = self._rs(14)
        gap_item = self._rs(24)
        gap_text = self._rs(8)

        total_w = 0.0
        widths: list[float] = []
        for _, _, _, label in items:
            tw = draw.textlength(label, font=self._fonts["legend"])
            iw = sw + gap_text + tw
            widths.append(iw)
            total_w += iw
        total_w += gap_item * (len(items) - 1)

        cur_x = (gx0 + gx1) / 2.0 - total_w / 2.0
        for (kind, fill_c, out_c, label), iw in zip(items, widths):
            ix = int(round(cur_x))
            half = sw // 2
            if kind == "square":
                draw.rounded_rectangle(
                    (ix, ly - half, ix + sw, ly + half),
                    radius=self._rs(3),
                    fill=fill_c,
                    outline=out_c,
                    width=1,
                )
            elif kind == "gradient":
                draw.rounded_rectangle(
                    (ix, ly - half, ix + sw // 2, ly + half),
                    radius=self._rs(2),
                    fill=(67, 45, 205),
                )
                draw.rounded_rectangle(
                    (ix + sw // 2, ly - half, ix + sw, ly + half),
                    radius=self._rs(2),
                    fill=ACCENT_GOLD,
                )
            elif kind == "line":
                draw.line((ix, ly, ix + sw, ly), fill=out_c, width=self._rs(4))
                draw.line((ix, ly, ix + sw, ly), fill=fill_c, width=self._rs(2))
            elif kind == "circle":
                draw.ellipse(
                    (ix, ly - half, ix + sw, ly + half),
                    fill=fill_c,
                    outline=out_c,
                    width=max(1, self._rs(2)),
                )
            draw.text(
                (ix + sw + gap_text, ly),
                label,
                font=self._fonts["legend"],
                fill=TEXT_SECONDARY,
                anchor="lm",
            )
            cur_x += iw + gap_item

    # -----------------------------------------------------------------------
    # Dynamic Rendering Subsystems
    # -----------------------------------------------------------------------
    def _get_marker_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        size = max(9, min(42, int(size)))
        if size not in self._marker_font_cache:
            self._marker_font_cache[size] = _load_font(self._marker_font_path, size)
        return self._marker_font_cache[size]

    def _get_grid_templates(self, gh: int, gw: int, tile: int) -> dict[str, np.ndarray]:
        key = (gh, gw, tile)
        cached = self._grid_template_cache.get(key)
        if cached is not None:
            return cached

        ph = gh * tile
        pw = gw * tile

        # Diagonal hatch pattern for walls (every 7px scaled)
        yy, xx = np.ogrid[:ph, :pw]
        hatch_step = max(5, self._rs(7))
        hatch = ((xx + yy) % hatch_step == 0)

        # 1px gridline mask on top/left edge of every cell
        grid_mask = np.zeros((ph, pw), dtype=bool)
        if tile >= 6:
            grid_mask[::tile, :] = True
            grid_mask[:, ::tile] = True

        tpl = {"hatch": hatch, "grid_mask": grid_mask}
        # Bound cache size
        if len(self._grid_template_cache) > 16:
            self._grid_template_cache.clear()
        self._grid_template_cache[key] = tpl
        return tpl

    def _render_game_screen(self, canvas: np.ndarray, game_screen: np.ndarray) -> None:
        arr = np.asarray(game_screen)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            arr = np.zeros((144, 160, 3), dtype=np.uint8)

        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0:
                arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)

        bx0, by0, bx1, by1 = self._gb_box
        box_w = bx1 - bx0
        box_h = by1 - by0
        sh, sw = arr.shape[:2]

        # Fit preserving aspect ratio with razor-sharp nearest-neighbor scaling
        scale = min(box_w / max(1, sw), box_h / max(1, sh))
        dst_w = max(1, int(round(sw * scale)))
        dst_h = max(1, int(round(sh * scale)))
        resized = cv2.resize(arr, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)

        ox = bx0 + (box_w - dst_w) // 2
        oy = by0 + (box_h - dst_h) // 2
        canvas[oy : oy + dst_h, ox : ox + dst_w] = resized

    def _render_header_dynamic(self, canvas: np.ndarray, data: VizFrameData) -> None:
        rx0, ry0, rx1, ry1 = self._header_dyn_rect
        roi = Image.fromarray(canvas[ry0:ry1, rx0:rx1])
        draw = ImageDraw.Draw(roi)
        w = rx1 - rx0
        cy = (ry1 - ry0) // 2

        is_battle = "BATTLE" in data.mode.upper()
        mode_text = data.mode.upper() if data.mode else "OVERWORLD_TRANSFORMER"
        if is_battle:
            mode_fg = ACCENT_AMBER
            mode_bg = ACCENT_AMBER_BG
            mode_border = ACCENT_CORAL
        else:
            mode_fg = ACCENT_CYAN
            mode_bg = ACCENT_CYAN_BG
            mode_border = ACCENT_CYAN_SOFT

        iter_tot = data.total_iterations if data.total_iterations > 0 else max(data.iteration, 1)
        pills: list[tuple[str, str, tuple[int, int, int]]] = [
            ("PARAMS", f"{data.param_count:,}", ACCENT_CYAN_SOFT),
            ("GRADIENT STEPS", "0", ACCENT_EMERALD),
            ("WAVE ITER", f"{data.iteration} / {iter_tot}", ACCENT_AMBER if is_battle else ACCENT_GOLD),
        ]

        pill_h = self._rs(38)
        pill_r = self._rs(9)
        pad_x = self._rs(14)
        gap = self._rs(10)

        # Draw from right to left so everything is crisp and right-aligned
        cur_right = w - self._rs(14)

        for label, value, val_col in reversed(pills):
            lw = draw.textlength(label + ": ", font=self._fonts["pill_label"])
            vw = draw.textlength(value, font=self._fonts["pill_mono"])
            pw = int(round(lw + vw + 2 * pad_x))
            px0 = cur_right - pw
            py0 = cy - pill_h // 2
            py1 = py0 + pill_h
            draw.rounded_rectangle(
                (px0, py0, cur_right, py1),
                radius=pill_r,
                fill=CARD_INNER,
                outline=BORDER_SUBTLE,
                width=max(1, self._rs(1)),
            )
            draw.text(
                (px0 + pad_x, cy),
                label + ": ",
                font=self._fonts["pill_label"],
                fill=TEXT_SECONDARY,
                anchor="lm",
            )
            draw.text(
                (px0 + pad_x + lw, cy),
                value,
                font=self._fonts["pill_mono"],
                fill=val_col,
                anchor="lm",
            )
            cur_right = px0 - gap

        # Mode Pill (left of telemetry pills)
        dot_r = max(3, self._rs(4.5))
        dot_gap = self._rs(10)
        mw = draw.textlength(mode_text, font=self._fonts["pill_bold"])
        mpw = int(round(mw + 2 * pad_x + 2 * dot_r + dot_gap))
        mpx0 = cur_right - mpw
        mpy0 = cy - pill_h // 2
        mpy1 = mpy0 + pill_h
        draw.rounded_rectangle(
            (mpx0, mpy0, cur_right, mpy1),
            radius=pill_r,
            fill=mode_bg,
            outline=mode_border,
            width=max(1, self._rs(1.5)),
        )
        dot_cx = int(round(mpx0 + pad_x + dot_r))
        draw.text(
            (dot_cx + dot_r + dot_gap, cy),
            mode_text,
            font=self._fonts["pill_bold"],
            fill=mode_fg,
            anchor="lm",
        )

        roi_arr = np.array(roi, dtype=np.uint8)
        cv2.circle(roi_arr, (dot_cx, cy), dot_r, mode_fg, -1, cv2.LINE_AA)
        canvas[ry0:ry1, rx0:rx1] = roi_arr

        # Dynamic top-left accent bar reflecting active mode
        hx0, hy0, _, _ = self._header_rect
        ax0 = hx0 + self._rs(16)
        ax1 = hx0 + self._rs(280)
        ay1 = hy0 + max(2, self._rs(3))
        canvas[hy0:ay1, ax0:ax1] = ACCENT_AMBER if is_battle else ACCENT_CYAN

    def _render_left_footer(self, canvas: np.ndarray, data: VizFrameData) -> None:
        fx0, fy0, fx1, fy1 = self._footer_rect
        roi = Image.fromarray(canvas[fy0:fy1, fx0:fx1])
        draw = ImageDraw.Draw(roi)
        val_y = self._rs(68)

        map_str = (data.map_name.strip() or "UNKNOWN MAP").upper()
        # Truncate map name cleanly if too wide
        max_map_w = (self._footer_cols[0][1] - self._footer_cols[0][0]) - self._rs(28)
        while len(map_str) > 4 and draw.textlength(map_str, font=self._fonts["footer_map"]) > max_map_w:
            map_str = map_str[:-2] + "…"

        wpos = data.world_player_xy if data.world_player_xy is not None else data.player_xy
        wgoal = data.world_goal_xy if data.world_goal_xy is not None else data.goal_xy

        col_values = [
            (map_str, self._fonts["footer_map"], TEXT_PRIMARY),
            (f"({int(wpos[0])}, {int(wpos[1])})", self._fonts["footer_val"], ACCENT_CYAN_SOFT),
            (f"({int(wgoal[0])}, {int(wgoal[1])})", self._fonts["footer_val"], ACCENT_GOLD),
            (f"{int(data.badges)} / 8", self._fonts["footer_val"], ACCENT_EMERALD if data.badges > 0 else TEXT_PRIMARY),
            (f"{int(data.step_index):,}", self._fonts["footer_val"], TEXT_PRIMARY),
        ]

        for (cx0, _), (txt, font, color) in zip(self._footer_cols, col_values):
            local_x = (cx0 - fx0) + self._rs(16)
            draw.text((local_x, val_y), txt, font=font, fill=color, anchor="lm")

        # Subtle anti-aliased badge progress pips in the BADGES column
        roi_arr = np.array(roi, dtype=np.uint8)
        bx0 = (self._footer_cols[3][0] - fx0) + self._rs(16)
        pip_y = self._rs(94)
        pip_r = max(2, self._rs(3.5))
        pip_step = self._rs(11)
        earned = max(0, min(8, int(data.badges)))
        for b in range(8):
            pcx = int(bx0 + b * pip_step + pip_r)
            col = ACCENT_GOLD if b < earned else (44, 52, 64)
            cv2.circle(roi_arr, (pcx, pip_y), pip_r, col, -1, cv2.LINE_AA)

        canvas[fy0:fy1, fx0:fx1] = roi_arr

    def _render_right_subhead(self, canvas: np.ndarray, data: VizFrameData) -> None:
        rx0, ry0, rx1, ry1 = self._right_subhead_rect
        roi = Image.fromarray(canvas[ry0:ry1, rx0:rx1])
        draw = ImageDraw.Draw(roi)
        w = rx1 - rx0
        cy = (ry1 - ry0) // 2

        is_battle = "BATTLE" in data.mode.upper()
        dot_col = ACCENT_AMBER if is_battle else ACCENT_CYAN
        dot_r = max(3, self._rs(4.5))
        dot_cx = self._rs(14)

        title = (
            "BATTLE MLP ACTIVE  •  OVERWORLD GRID SNAPSHOT"
            if is_battle
            else "TRANSFORMER INTERNAL STATE  •  BFS WAVEFRONT"
        )
        draw.text((dot_cx + self._rs(14), cy), title, font=self._fonts["subhead"], fill=TEXT_SECONDARY, anchor="lm")

        gh, gw = data.walkable.shape[:2]
        meta = f"{gh} × {gw} GRID  •  {gh * gw} TOKENS"
        draw.text((w - self._rs(12), cy), meta, font=self._fonts["subhead_mono"], fill=TEXT_MUTED, anchor="rm")

        roi_arr = np.array(roi, dtype=np.uint8)
        cv2.circle(roi_arr, (dot_cx, cy), dot_r, dot_col, -1, cv2.LINE_AA)
        canvas[ry0:ry1, rx0:rx1] = roi_arr

    def _render_bfs_grid(self, canvas: np.ndarray, data: VizFrameData) -> None:
        walkable = np.asarray(data.walkable, dtype=np.float32) > 0.5
        wave = np.asarray(data.wave, dtype=np.float32)
        if walkable.ndim != 2:
            walkable = np.ones((9, 10), dtype=bool)
        gh, gw = walkable.shape
        if wave.shape != (gh, gw):
            wave = np.zeros((gh, gw), dtype=np.float32)

        ax0, ay0, ax1, ay1 = self._grid_area
        avail_w = ax1 - ax0
        avail_h = ay1 - ay0

        tile = max(2, min(avail_w // max(1, gw), avail_h // max(1, gh)))
        grid_w_px = gw * tile
        grid_h_px = gh * tile
        ox = ax0 + (avail_w - grid_w_px) // 2
        oy = ay0 + (avail_h - grid_h_px) // 2

        # 1. Compute cell-level RGB (gh, gw, 3)
        cell_rgb = np.empty((gh, gw, 3), dtype=np.uint8)
        cell_rgb[~walkable] = WALL_COLOR
        cell_rgb[walkable] = UNREACHED_COLOR

        reached = walkable & (wave > 1e-9)
        if np.any(reached):
            w_vals = wave[reached]
            w_max = float(np.max(w_vals))
            if w_max > 1e-12:
                norm = np.clip(w_vals / w_max, 0.0, 1.0)
                # Temporally consistent gamma curve so both linear and exponential BFS decays shine
                curved = 0.06 + 0.94 * np.power(norm, 0.55)
                lut_idx = np.clip(np.round(curved * 255.0), 0, 255).astype(np.int32)
                cell_rgb[reached] = WAVE_CMAP_LUT[lut_idx]

        # 2. Upscale cleanly to square tiles
        grid_img = np.repeat(np.repeat(cell_rgb, tile, axis=0), tile, axis=1)

        # 3. Wall diagonal hatch + subtle gridlines
        tpl = self._get_grid_templates(gh, gw, tile)
        wall_px = np.repeat(np.repeat(~walkable, tile, axis=0), tile, axis=1)
        grid_img[wall_px & tpl["hatch"]] = WALL_HATCH

        if tile >= 6:
            gm = tpl["grid_mask"]
            unreached_px = np.repeat(np.repeat(walkable & ~reached, tile, axis=0), tile, axis=1)
            reached_px = np.repeat(np.repeat(reached, tile, axis=0), tile, axis=1)
            grid_img[gm & wall_px] = WALL_BORDER
            grid_img[gm & unreached_px] = UNREACHED_GRID
            # Subtle darkened gridline inside reached region so discrete cells remain crisp
            if np.any(reached):
                gm_r = gm & reached_px
                grid_img[gm_r] = (grid_img[gm_r].astype(np.uint16) * 72 // 100).astype(np.uint8)

        # 4. Highlight expanding wavefront edge (reached cells touching unreached walkable cells)
        if np.any(reached) and tile >= 8:
            unreached_walk = walkable & ~reached
            front = np.zeros_like(reached)
            if gh > 1:
                front[1:, :] |= reached[1:, :] & unreached_walk[:-1, :]
                front[:-1, :] |= reached[:-1, :] & unreached_walk[1:, :]
            if gw > 1:
                front[:, 1:] |= reached[:, 1:] & unreached_walk[:, :-1]
                front[:, :-1] |= reached[:, :-1] & unreached_walk[:, 1:]
            if np.any(front):
                ys, xs = np.nonzero(front)
                for y, x in zip(ys, xs):
                    x0, y0 = int(x * tile), int(y * tile)
                    cv2.rectangle(
                        grid_img,
                        (x0 + 1, y0 + 1),
                        (x0 + tile - 2, y0 + tile - 2),
                        (125, 211, 252),
                        1,
                    )

        # 5. Optimal Path (glowing cyan halo + crisp white core + directional arrowheads)
        if data.optimal_path and len(data.optimal_path) >= 2:
            pts = np.array(
                [
                    (
                        int(round((int(px) + 0.5) * tile)),
                        int(round((int(py) + 0.5) * tile)),
                    )
                    for px, py in data.optimal_path
                    if 0 <= int(px) < gw and 0 <= int(py) < gh
                ],
                dtype=np.int32,
            )
            if len(pts) >= 2:
                glow_layer = grid_img.copy()
                outer_thick = max(4, int(round(tile * 0.28)))
                mid_thick = max(2, int(round(tile * 0.16)))
                core_thick = max(1, int(round(tile * 0.08)))

                cv2.polylines(glow_layer, [pts], False, ACCENT_CYAN, outer_thick, cv2.LINE_AA)
                cv2.addWeighted(glow_layer, 0.38, grid_img, 0.62, 0.0, dst=grid_img)

                cv2.polylines(grid_img, [pts], False, (103, 232, 249), mid_thick, cv2.LINE_AA)
                cv2.polylines(grid_img, [pts], False, (255, 255, 255), core_thick, cv2.LINE_AA)

                # Directional arrowheads along path segments
                arrow_step = 1 if len(pts) <= 14 else 2
                arrow_len = max(5.0, tile * 0.30)
                for idx in range(0, len(pts) - 1, arrow_step):
                    p0 = pts[idx].astype(np.float32)
                    p1 = pts[idx + 1].astype(np.float32)
                    vec = p1 - p0
                    norm = float(np.linalg.norm(vec))
                    if norm < 2.0:
                        continue
                    u = vec / norm
                    perp = np.array([-u[1], u[0]], dtype=np.float32)
                    tip = p0 + vec * 0.64
                    left = tip - u * arrow_len + perp * (arrow_len * 0.56)
                    right = tip - u * arrow_len - perp * (arrow_len * 0.56)
                    tri = np.array([tip, left, right], dtype=np.int32)
                    cv2.polylines(grid_img, [tri], True, ACCENT_CYAN, 2, cv2.LINE_AA)
                    cv2.fillConvexPoly(grid_img, tri, (255, 255, 255), cv2.LINE_AA)

        # 6. Player (P) and Goal (G) Markers
        markers_to_label: list[tuple[int, int, str, tuple[int, int, int]]] = []

        # Goal Marker (G) - Emerald & Radiant Gold Target Ring
        gx, gy = int(data.goal_xy[0]), int(data.goal_xy[1])
        if 0 <= gx < gw and 0 <= gy < gh:
            gcx = int(round((gx + 0.5) * tile))
            gcy = int(round((gy + 0.5) * tile))
            r_outer = max(4, int(round(tile * 0.43)))
            r_inner = max(3, int(round(tile * 0.31)))
            # Dark contrast halo + bold radiant gold ring + deep emerald core
            cv2.circle(grid_img, (gcx, gcy), r_outer + 2, (10, 14, 20), -1, cv2.LINE_AA)
            cv2.circle(grid_img, (gcx, gcy), r_outer, ACCENT_GOLD, -1, cv2.LINE_AA)
            cv2.circle(grid_img, (gcx, gcy), r_inner + 1, ACCENT_EMERALD, -1, cv2.LINE_AA)
            cv2.circle(grid_img, (gcx, gcy), max(2, r_inner - 1), (6, 78, 59), -1, cv2.LINE_AA)
            if tile >= 16:
                markers_to_label.append((gcx, gcy, "G", (255, 255, 255)))

        # Player Marker (P) - Electric Blue Beacon with Crisp White Ring
        px, py = int(data.player_xy[0]), int(data.player_xy[1])
        if 0 <= px < gw and 0 <= py < gh:
            pcx = int(round((px + 0.5) * tile))
            pcy = int(round((py + 0.5) * tile))
            r_outer = max(4, int(round(tile * 0.40)))
            r_inner = max(3, int(round(tile * 0.31)))
            cv2.circle(grid_img, (pcx, pcy), r_outer + 2, (10, 14, 20), -1, cv2.LINE_AA)
            cv2.circle(grid_img, (pcx, pcy), r_outer, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(grid_img, (pcx, pcy), r_inner, ACCENT_BLUE, -1, cv2.LINE_AA)
            if tile >= 16:
                markers_to_label.append((pcx, pcy, "P", (255, 255, 255)))

        # Crisp FreeType letters on P and G markers using tiny local PIL patches
        if markers_to_label:
            mfont = self._get_marker_font(int(round(tile * 0.44)))
            patch_half = max(8, int(round(tile * 0.45)))
            for mcx, mcy, ch, col in markers_to_label:
                px0 = max(0, mcx - patch_half)
                py0 = max(0, mcy - patch_half)
                px1 = min(grid_w_px, mcx + patch_half)
                py1 = min(grid_h_px, mcy + patch_half)
                patch = Image.fromarray(grid_img[py0:py1, px0:px1])
                pdraw = ImageDraw.Draw(patch)
                pdraw.text((mcx - px0, mcy - py0), ch, font=mfont, fill=col, anchor="mm")
                grid_img[py0:py1, px0:px1] = np.asarray(patch)

        # Draw crisp outer border around the grid and paste into canvas
        b_pad = self._rs(3)
        cv2.rectangle(
            canvas,
            (ox - b_pad, oy - b_pad),
            (ox + grid_w_px + b_pad - 1, oy + grid_h_px + b_pad - 1),
            BORDER_SUBTLE,
            max(1, self._rs(1.5)),
        )
        canvas[oy : oy + grid_h_px, ox : ox + grid_w_px] = grid_img

    def _render_readout_head(self, canvas: np.ndarray, data: VizFrameData) -> None:
        rx0, ry0, rx1, ry1 = self._readout_rect
        roi = Image.fromarray(canvas[ry0:ry1, rx0:rx1])
        draw = ImageDraw.Draw(roi)
        w = rx1 - rx0

        is_battle = "BATTLE" in data.mode.upper()
        active_bar_col = ACCENT_AMBER if is_battle else ACCENT_CYAN
        active_bg_col = ACCENT_AMBER_BG if is_battle else ACCENT_CYAN_BG

        logits_arr: np.ndarray | None = None
        if data.logits is not None:
            tmp = np.asarray(data.logits, dtype=np.float32).reshape(-1)
            if tmp.size >= 4:
                logits_arr = tmp[:4]

        chosen: int | None = None
        if data.chosen_action is not None and 0 <= int(data.chosen_action) < 4:
            chosen = int(data.chosen_action)
        elif logits_arr is not None:
            chosen = int(np.argmax(logits_arr))

        # Top-right chosen action badge inside Readout Head card
        badge_y = self._rs(22)
        if chosen is not None:
            badge_txt = f"ARGMAX: {ACTION_NAMES[chosen]}"
            bw = int(round(draw.textlength(badge_txt, font=self._fonts["pill_bold"]) + self._rs(24)))
            bh = self._rs(24)
            bx1 = w - self._rs(16)
            bx0 = bx1 - bw
            draw.rounded_rectangle(
                (bx0, badge_y - bh // 2, bx1, badge_y + bh // 2),
                radius=self._rs(6),
                fill=active_bg_col,
                outline=active_bar_col,
                width=1,
            )
            draw.text(
                ((bx0 + bx1) // 2, badge_y),
                badge_txt,
                font=self._fonts["pill_bold"],
                fill=active_bar_col,
                anchor="mm",
            )
        else:
            draw.text(
                (w - self._rs(18), badge_y),
                "AWAITING READOUT",
                font=self._fonts["subhead_mono"],
                fill=TEXT_MUTED,
                anchor="rm",
            )

        # Compute bar fill ratios in [0, 1]
        if logits_arr is not None:
            vmin = float(np.min(logits_arr))
            vmax = float(np.max(logits_arr))
            span = vmax - vmin
            if span < 1e-6:
                ratios = [0.5, 0.5, 0.5, 0.5]
            else:
                ratios = [0.06 + 0.94 * float((v - vmin) / span) for v in logits_arr]
        else:
            ratios = [1.0 if (chosen == i) else 0.0 for i in range(4)]

        # Draw 4 horizontal action bars
        top_y = self._rs(44)
        row_h = self._rs(26)
        row_gap = self._rs(6)
        left_pad = self._rs(18)
        label_w = self._rs(92)
        val_w = self._rs(86)
        right_pad = self._rs(18)

        track_x0 = left_pad + label_w
        track_x1 = w - right_pad - val_w
        track_w = max(20, track_x1 - track_x0)
        bar_h = self._rs(18)
        bar_r = self._rs(5)

        for i in range(4):
            y0 = top_y + i * (row_h + row_gap)
            cy = y0 + row_h // 2
            is_active = chosen == i

            # Subtle highlight strip behind active row
            if is_active:
                draw.rounded_rectangle(
                    (self._rs(10), y0, w - self._rs(10), y0 + row_h),
                    radius=self._rs(6),
                    fill=(20, 32, 44) if not is_battle else (38, 28, 18),
                )

            # Uniform geometric directional arrow + Action Name
            lbl_col = active_bar_col if is_active else TEXT_SECONDARY
            acx = left_pad + self._rs(6)
            ar = self._rs(5)
            if i == 0:  # UP
                tri = [(acx, cy - ar), (acx - ar, cy + ar - 1), (acx + ar, cy + ar - 1)]
            elif i == 1:  # DOWN
                tri = [(acx, cy + ar), (acx - ar, cy - ar + 1), (acx + ar, cy - ar + 1)]
            elif i == 2:  # LEFT
                tri = [(acx - ar, cy), (acx + ar - 1, cy - ar), (acx + ar - 1, cy + ar)]
            else:  # RIGHT
                tri = [(acx + ar, cy), (acx - ar + 1, cy - ar), (acx - ar + 1, cy + ar)]
            draw.polygon(tri, fill=lbl_col)
            draw.text(
                (left_pad + self._rs(22), cy),
                ACTION_NAMES[i],
                font=self._fonts["bar_label"],
                fill=TEXT_PRIMARY if is_active else TEXT_SECONDARY,
                anchor="lm",
            )

            # Bar track
            by0 = cy - bar_h // 2
            by1 = by0 + bar_h
            draw.rounded_rectangle(
                (track_x0, by0, track_x1, by1),
                radius=bar_r,
                fill=(22, 27, 34),
                outline=(38, 48, 60) if not is_active else active_bar_col,
                width=1,
            )

            # Filled bar
            ratio = ratios[i]
            if ratio > 0.0:
                fill_w = max(bar_r * 2, int(round(track_w * ratio)))
                fill_col = active_bar_col if is_active else (71, 85, 105)
                draw.rounded_rectangle(
                    (track_x0 + 1, by0 + 1, min(track_x1 - 1, track_x0 + fill_w), by1 - 1),
                    radius=max(1, bar_r - 1),
                    fill=fill_col,
                )

            # Numeric logit value
            if logits_arr is not None:
                val_str = f"{float(logits_arr[i]):+.2f}"
            elif is_active:
                val_str = "ACT"
            else:
                val_str = "—"
            draw.text(
                (w - right_pad, cy),
                val_str,
                font=self._fonts["bar_val"],
                fill=active_bar_col if is_active else TEXT_MUTED,
                anchor="rm",
            )

        canvas[ry0:ry1, rx0:rx1] = np.asarray(roi)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------
    def render_frame(self, data: VizFrameData) -> np.ndarray:
        """Render a single `(height, width, 3)` uint8 RGB showcase frame."""
        canvas = self._base_canvas.copy()
        self._render_header_dynamic(canvas, data)
        self._render_game_screen(canvas, data.game_screen)
        self._render_left_footer(canvas, data)
        self._render_right_subhead(canvas, data)
        self._render_bfs_grid(canvas, data)
        self._render_readout_head(canvas, data)

        if self.show_window:
            try:
                bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
                cv2.imshow(self._window_name, bgr)
                cv2.waitKey(1)
                self._window_opened = True
            except cv2.error:
                pass

        return canvas

    def _ensure_writer(self, frame_shape: tuple[int, int]) -> None:
        if self._writer is not None or self.output_video_path is None:
            return
        self.output_video_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frame_shape
        try:
            self._writer = imageio.get_writer(
                str(self.output_video_path),
                fps=self.fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=1,
            )
            self._writer_kind = "imageio"
        except Exception:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(self.output_video_path), fourcc, float(self.fps), (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open video writer for {self.output_video_path}")
            self._writer = writer
            self._writer_kind = "cv2"

    def record_frame(self, frame_rgb: np.ndarray) -> None:
        """Append an RGB frame to the configured MP4 output video."""
        if self.output_video_path is None:
            return
        frame = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        self._ensure_writer((frame.shape[0], frame.shape[1]))
        if self._writer_kind == "imageio":
            self._writer.append_data(frame)
        elif self._writer_kind == "cv2":
            self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def render_and_record(self, data: VizFrameData) -> np.ndarray:
        """Render a frame and immediately write it to the video stream if configured."""
        frame = self.render_frame(data)
        self.record_frame(frame)
        return frame

    def render_wave_animation(
        self,
        base_data: VizFrameData,
        wave_history: np.ndarray,
        stride: int = 1,
        hold_final_frames: int = 10,
        record: bool = False,
    ) -> list[np.ndarray]:
        """Animate BFS wave propagation across iterations `0..T-1`."""
        history = np.asarray(wave_history, dtype=np.float32)
        if history.ndim != 3 or history.shape[0] == 0:
            return []

        total_t = history.shape[0]
        step = max(1, int(stride))
        indices = list(range(0, total_t, step))
        if indices[-1] != total_t - 1:
            indices.append(total_t - 1)

        total_iters = base_data.total_iterations if base_data.total_iterations > 0 else total_t
        px, py = int(base_data.player_xy[0]), int(base_data.player_xy[1])
        gh, gw = history.shape[1], history.shape[2]

        frames: list[np.ndarray] = []
        for idx in indices:
            wave_t = history[idx]
            is_final = idx == total_t - 1
            player_reached = 0 <= px < gw and 0 <= py < gh and float(wave_t[py, px]) > 1e-9

            frame_data = replace(
                base_data,
                wave=wave_t,
                iteration=idx + 1,
                total_iterations=total_iters,
                optimal_path=base_data.optimal_path if (is_final or player_reached) else None,
            )
            frame = self.render_frame(frame_data)
            if record:
                self.record_frame(frame)
            frames.append(frame)

        if frames and hold_final_frames > 0:
            final_frame = frames[-1]
            for _ in range(int(hold_final_frames)):
                if record:
                    self.record_frame(final_frame)
                frames.append(final_frame)

        return frames

    def save_screenshot(self, frame_rgb: np.ndarray, path: str | Path) -> None:
        """Save an RGB frame as a lossless PNG image."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).save(out_path, format="PNG")

    def close(self) -> None:
        """Finalize and close any open video writer or preview window."""
        if self._writer is not None:
            if self._writer_kind == "imageio":
                self._writer.close()
            elif self._writer_kind == "cv2":
                self._writer.release()
            self._writer = None
            self._writer_kind = None

        if self._window_opened:
            try:
                cv2.destroyWindow(self._window_name)
            except cv2.error:
                pass
            self._window_opened = False

    def __enter__(self) -> SplitScreenVisualizer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
