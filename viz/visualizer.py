"""Real-time 1080p split-screen visualizer and video recorder for the Zero-Training Looped Transformer."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Color Palette (Antigravity UI Obsidian-Black Technical Showcase HUD)
# ---------------------------------------------------------------------------
BG_DARK = (9, 9, 11)  # #09090B true obsidian black
CARD_BG = (17, 17, 20)  # #111114 matte charcoal
CARD_INNER = (11, 11, 14)  # #0B0B0E deep well
BORDER_SUBTLE = (38, 38, 44)  # #26262C crisp neutral graphite
BORDER_DIM = (26, 26, 31)  # #1A1A1F

TEXT_PRIMARY = (244, 244, 246)  # #F4F4F6
TEXT_SECONDARY = (156, 158, 166)  # #9C9EA6
TEXT_MUTED = (113, 115, 124)  # #71737C

ACCENT_CYAN = (34, 211, 238)  # #22D3EE
ACCENT_CYAN_SOFT = (56, 189, 248)  # #38BDF8
ACCENT_CYAN_BG = (12, 34, 42)  # #0C222A

ACCENT_AMBER = (251, 191, 36)  # #FBBF24
ACCENT_CORAL = (251, 146, 60)  # #FB923C
ACCENT_AMBER_BG = (44, 28, 14)  # #2C1C0E

ACCENT_EMERALD = (52, 211, 153)  # #34D399
ACCENT_BLUE = (59, 130, 246)  # #3B82F6
ACCENT_GOLD = (250, 204, 21)  # #FACC15

WALL_COLOR = (22, 22, 26)  # #16161A
WALL_HATCH = (34, 34, 40)  # #222228
WALL_BORDER = (38, 38, 44)  # #26262C
UNREACHED_COLOR = (13, 13, 16)  # #0D0D10
UNREACHED_GRID = (24, 24, 29)  # #18181D
FOG_COLOR = (6, 6, 8)  # #060608 (unseen Fog of War)
FOG_CROSS = (14, 14, 18)  # #0E0E12 (dim fog crosshatch)
FOG_EDGE = (44, 48, 56)  # #2C3038 (revealed-to-fog boundary)
VISITED_UNREACHED = (18, 28, 34)  # #121C22 (subtle walked floor)

ACTION_NAMES = ("UP", "DOWN", "LEFT", "RIGHT")
SIX_BUTTON_NAMES = ("UP", "DOWN", "LEFT", "RIGHT", "A", "B")
ACTION_ARROWS = ("▲", "▼", "◄", "►")

# Exact 0..14 Gen1Type order matching models/battle_mlp.py type_chart.weight
GEN1_TYPE_ABBR: tuple[str, ...] = (
    "NOR",
    "FGT",
    "FLY",
    "PSN",
    "GND",
    "RCK",
    "BUG",
    "GHO",
    "FIR",
    "WAT",
    "GRS",
    "ELC",
    "PSY",
    "ICE",
    "DRG",
)
OVERWORLD_RESIDUAL_LABELS: tuple[str, ...] = (
    "x",
    "y",
    "r²",
    "grd",
    "oob",
    "wlk",
    "gol",
    "r",
    "v",
    "Σr",
)
OVERWORLD_FFN_LABELS: tuple[str, ...] = ("z+", "z-", "r", "Σr")
OVERWORLD_HEAD_LABELS: tuple[str, ...] = ("U", "D", "L", "R")
BATTLE_NEURON_LABELS: tuple[str, ...] = ("DMG", "STAT", "INV", "IMM")
BATTLE_NEURON_FC2: tuple[str, ...] = ("×+1", "×+1", "×-1k", "×-1")


def _build_wave_colormap() -> np.ndarray:
    """Build a vivid 256-entry RGB scientific colormap (deep indigo -> azure -> cyan -> solar gold)."""
    stops = np.array([0.00, 0.20, 0.42, 0.66, 0.85, 1.00], dtype=np.float32)
    colors = np.array(
        [
            [36, 30, 98],  # Deep electric indigo (outer wavefront)
            [67, 45, 205],  # Vivid violet-indigo
            [8, 135, 212],  # Electric azure
            [14, 226, 214],  # Luminous cyan
            [196, 244, 68],  # Neon chartreuse-gold
            [255, 224, 72],  # Radiant solar gold (goal peak)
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
    goal_xy: tuple[int, int] | None = None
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
    action_labels: tuple[str, ...] | None = None
    quest_label: str = ""
    activations: dict[str, Any] | None = None
    seen_mask: np.ndarray | None = None
    visited_mask: np.ndarray | None = None
    warp_positions: list[tuple[int, int]] | None = None
    frontier_mask: np.ndarray | None = None
    world_graph: dict[str, Any] | None = None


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
        self.video_backend: str | None = None  # "ffmpeg", "opencv", or None
        self._window_name = "Zero-Training Looped Transformer // Pokemon Red"
        self._window_opened = False
        self._window_failed = False
        self._pending_key: str | None = None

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
            "bar_label_sm": _load_font(sans_bold, int(13 * self._s)),
            "bar_arrow": _load_font(symbol_font, int(14 * self._s)),
            "bar_val": _load_font(mono_bold, int(15 * self._s)),
            "bar_val_sm": _load_font(mono_bold, int(14 * self._s)),
            "bar_slot": _load_font(mono_bold, int(11 * self._s)),
            "quest_badge": _load_font(sans_bold, int(11 * self._s)),
            "quest_text": _load_font(sans_bold, int(14 * self._s)),
            "act_head": _load_font(sans_bold, int(11 * self._s)),
            "act_micro": _load_font(sans_bold, int(10 * self._s)),
            "act_mono": _load_font(mono_bold, int(11 * self._s)),
            "act_mono_sm": _load_font(mono_bold, int(10 * self._s)),
            "act_mono_lg": _load_font(mono_bold, int(13 * self._s)),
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
        self._gb_box = (self._rx(88), self._ry(162), self._rx(888), self._ry(882))
        self._gb_bezel = (
            self._gb_box[0] - self._rs(10),
            self._gb_box[1] - self._rs(10),
            self._gb_box[2] + self._rs(10),
            self._gb_box[3] + self._rs(10),
        )

        # Left telemetry footer (bottom aligned with right readout card at y=1044)
        self._footer_rect = (self._rx(52), self._ry(906), self._rx(924), self._ry(1044))

        # Right BFS wave area + vertical colorbar + legend (default, when activations is None)
        self._grid_area = (self._rx(996), self._ry(166), self._rx(1808), self._ry(818))
        self._cbar_rect = (self._rx(1826), self._ry(194), self._rx(1844), self._ry(790))
        self._legend_y = self._ry(828)

        # Compact right-pane areas when live neural activations and/or world_graph are supplied
        self._right_inner_clear = (self._rx(980), self._ry(162), self._rx(1884), self._ry(852))
        self._grid_area_compact = (self._rx(996), self._ry(164), self._rx(1808), self._ry(714))
        self._cbar_rect_compact = (self._rx(1826), self._ry(188), self._rx(1844), self._ry(690))
        self._legend_y_compact = self._ry(722)
        self._ow_act_rect = (self._rx(996), self._ry(748), self._rx(1868), self._ry(846))
        self._battle_act_rect = (self._rx(996), self._ry(166), self._rx(1868), self._ry(846))

        # Split layout when discovered Kanto world_graph card is docked on the right side
        self._grid_area_with_graph = (self._rx(996), self._ry(166), self._rx(1556), self._ry(818))
        self._cbar_rect_with_graph = (self._rx(1568), self._ry(194), self._rx(1582), self._ry(790))
        self._graph_rect_full = (self._rx(1600), self._ry(166), self._rx(1868), self._ry(846))

        self._grid_area_compact_with_graph = (
            self._rx(996),
            self._ry(164),
            self._rx(1556),
            self._ry(714),
        )
        self._cbar_rect_compact_with_graph = (
            self._rx(1568),
            self._ry(188),
            self._rx(1582),
            self._ry(690),
        )
        self._graph_rect_compact = (self._rx(1600), self._ry(164), self._rx(1868), self._ry(738))

        # Right Readout Head panel (188px tall to cleanly fit 4 or 5+ bars)
        self._readout_rect = (self._rx(996), self._ry(856), self._rx(1868), self._ry(1044))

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
        arr[step // 2 :: step, step // 2 :: step] = (22, 22, 26)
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

        # Header Title (static default for >400p Transformer; dynamically overridden for <=400p ConvNet+GNN)
        self._header_title_rect = (
            hx0 + self._rs(14),
            hy0 + self._rs(6),
            self._rx(806),
            hy1 - self._rs(6),
        )
        title_y = (hy0 + hy1) // 2
        tx = hx0 + self._rs(26)
        p1 = "ZERO-TRAINING LOOPED TRANSFORMER"
        p2 = "  //  "
        p3 = "POKÉMON RED"
        draw.text((tx, title_y), p1, font=self._fonts["title"], fill=TEXT_PRIMARY, anchor="lm")
        w1 = draw.textlength(p1, font=self._fonts["title"])
        draw.text((tx + w1, title_y), p2, font=self._fonts["title"], fill=ACCENT_CYAN, anchor="lm")
        w2 = draw.textlength(p2, font=self._fonts["title"])
        draw.text(
            (tx + w1 + w2, title_y),
            p3,
            font=self._fonts["title"],
            fill=(210, 220, 232),
            anchor="lm",
        )

        # 2. Left Pane Card
        draw.rounded_rectangle(
            self._left_card,
            radius=rad_card,
            fill=CARD_BG,
            outline=BORDER_SUBTLE,
            width=bw,
        )
        lx0, ly0, lx1, ly1 = self._left_card
        sub_y = ly0 + self._rs(25)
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
            fill=(6, 6, 8),
            outline=BORDER_SUBTLE,
            width=bw,
        )

        # Left Telemetry Footer Card (columns & optional objective strip rendered dynamically)
        draw.rounded_rectangle(
            self._footer_rect,
            radius=rad_inner,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=bw,
        )
        fx0, _, fx1, _ = self._footer_rect
        fw = fx1 - fx0
        col_fracs = (0.0, 0.32, 0.51, 0.70, 0.84, 1.0)
        self._footer_cols = [
            (fx0 + int(fw * col_fracs[i]), fx0 + int(fw * col_fracs[i + 1])) for i in range(5)
        ]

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
        draw.text(
            (cbar_cx, cy0 - self._rs(14)),
            "PEAK",
            font=self._fonts["cbar"],
            fill=ACCENT_GOLD,
            anchor="mm",
        )
        draw.text(
            (cbar_cx, cy1 + self._rs(14)),
            "WAVE",
            font=self._fonts["cbar"],
            fill=ACCENT_CYAN_SOFT,
            anchor="mm",
        )

        # Compact Legend Row below Grid
        self._draw_static_legend(draw)

        # Right Readout Head Card (title rendered dynamically for OVERWORLD vs BATTLE_MLP)
        draw.rounded_rectangle(
            self._readout_rect,
            radius=rad_inner,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=bw,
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
        for (kind, fill_c, out_c, label), iw in zip(items, widths, strict=False):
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

        # Diagonal hatch pattern for walls + crosshatch for Fog of War
        yy, xx = np.ogrid[:ph, :pw]
        hatch_step = max(5, self._rs(6 if tile < 16 else 7))
        hatch = (xx + yy) % hatch_step == 0
        fog_step = max(7, self._rs(10))
        fog_cross = ((xx + yy) % fog_step == 0) | ((xx - yy) % fog_step == 0)

        # 1px gridline mask on top/left edge of every cell
        grid_mask = np.zeros((ph, pw), dtype=bool)
        if tile >= 6:
            grid_mask[::tile, :] = True
            grid_mask[:, ::tile] = True

        tpl = {"hatch": hatch, "fog_cross": fog_cross, "grid_mask": grid_mask}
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
        if data.param_count <= 450 and mode_text == "OVERWORLD_TRANSFORMER":
            mode_text = "OVERWORLD_CONVNET"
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
            (
                "WAVE ITER",
                f"{data.iteration} / {iter_tot}",
                ACCENT_AMBER if is_battle else ACCENT_GOLD,
            ),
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

        # Dynamic top-left header title when running <=400p Looped ConvNet + GNN
        hx0, hy0, _, hy1 = self._header_rect
        if data.param_count <= 450:
            tx0, ty0, tx1, ty1 = self._header_title_rect
            t_roi = Image.new("RGB", (tx1 - tx0, ty1 - ty0), CARD_BG)
            tdraw = ImageDraw.Draw(t_roi)
            t_cy = (hy0 + hy1) // 2 - ty0
            t_x = (hx0 + self._rs(26)) - tx0
            ctx_txt = f"{data.quest_label or ''} {data.map_name or ''}".lower()
            p1 = "ZERO-TRAINING LOOPED CONVNET + GNN"
            p2 = "  //  "
            p3 = "POKÉMON BLUE" if "blue" in ctx_txt else "POKÉMON RED"
            tdraw.text((t_x, t_cy), p1, font=self._fonts["title"], fill=TEXT_PRIMARY, anchor="lm")
            w1 = tdraw.textlength(p1, font=self._fonts["title"])
            tdraw.text(
                (t_x + w1, t_cy), p2, font=self._fonts["title"], fill=ACCENT_CYAN, anchor="lm"
            )
            w2 = tdraw.textlength(p2, font=self._fonts["title"])
            tdraw.text(
                (t_x + w1 + w2, t_cy),
                p3,
                font=self._fonts["title"],
                fill=(210, 220, 232),
                anchor="lm",
            )
            canvas[ty0:ty1, tx0:tx1] = np.asarray(t_roi, dtype=np.uint8)

        # Dynamic top-left accent bar reflecting active mode
        ax0 = hx0 + self._rs(16)
        ax1 = hx0 + self._rs(280)
        ay1 = hy0 + max(2, self._rs(3))
        canvas[hy0:ay1, ax0:ax1] = ACCENT_AMBER if is_battle else ACCENT_CYAN

    def _render_left_footer(self, canvas: np.ndarray, data: VizFrameData) -> None:
        fx0, fy0, fx1, fy1 = self._footer_rect
        roi = Image.fromarray(canvas[fy0:fy1, fx0:fx1])
        draw = ImageDraw.Draw(roi)
        fw = fx1 - fx0
        fh = fy1 - fy0

        quest = data.quest_label.strip() if data.quest_label else ""
        has_quest = bool(quest)
        is_battle = "BATTLE" in data.mode.upper()

        if has_quest:
            quest_h = self._rs(38)
            stats_h = fh - quest_h
            lbl_y = self._rs(22)
            val_y = self._rs(55)
            pip_y = self._rs(80)
            div_y0 = self._rs(14)
            div_y1 = stats_h - self._rs(12)
        else:
            stats_h = fh
            lbl_y = self._rs(30)
            val_y = self._rs(72)
            pip_y = self._rs(104)
            div_y0 = self._rs(18)
            div_y1 = fh - self._rs(18)

        footer_labels = ("MAP", "WORLD POS", "TARGET", "BADGES", "STEP")
        for i, (cx0, _) in enumerate(self._footer_cols):
            lx = cx0 - fx0
            if i > 0:
                draw.line((lx, div_y0, lx, div_y1), fill=BORDER_DIM, width=1)
            draw.text(
                (lx + self._rs(16), lbl_y),
                footer_labels[i],
                font=self._fonts["footer_label"],
                fill=TEXT_MUTED,
                anchor="lm",
            )

        map_str = (data.map_name.strip() or "UNKNOWN MAP").upper()
        # Truncate map name cleanly if too wide
        max_map_w = (self._footer_cols[0][1] - self._footer_cols[0][0]) - self._rs(28)
        while (
            len(map_str) > 4
            and draw.textlength(map_str, font=self._fonts["footer_map"]) > max_map_w
        ):
            map_str = map_str[:-2] + "…"

        wpos = data.world_player_xy if data.world_player_xy is not None else data.player_xy
        wgoal = data.world_goal_xy if data.world_goal_xy is not None else data.goal_xy
        if wgoal is not None:
            goal_str = f"({int(wgoal[0])}, {int(wgoal[1])})"
            goal_col = ACCENT_GOLD
        elif data.frontier_mask is not None:
            n_front = int(np.sum(np.asarray(data.frontier_mask) > 0.5))
            goal_str = f"{n_front} FRONT." if n_front > 0 else "EXPLORE"
            goal_col = ACCENT_EMERALD
        else:
            goal_str = "EXPLORE"
            goal_col = ACCENT_EMERALD

        col_values = [
            (map_str, self._fonts["footer_map"], TEXT_PRIMARY),
            (f"({int(wpos[0])}, {int(wpos[1])})", self._fonts["footer_val"], ACCENT_CYAN_SOFT),
            (goal_str, self._fonts["footer_val"], goal_col),
            (
                f"{int(data.badges)} / 8",
                self._fonts["footer_val"],
                ACCENT_EMERALD if data.badges > 0 else TEXT_PRIMARY,
            ),
            (f"{int(data.step_index):,}", self._fonts["footer_val"], TEXT_PRIMARY),
        ]

        for (cx0, _), (txt, font, color) in zip(self._footer_cols, col_values, strict=False):
            local_x = (cx0 - fx0) + self._rs(16)
            draw.text((local_x, val_y), txt, font=font, fill=color, anchor="lm")

        # Optional Quest / Objective Banner Strip
        if has_quest:
            accent = ACCENT_AMBER if is_battle else ACCENT_CYAN
            pill_bg = ACCENT_AMBER_BG if is_battle else ACCENT_CYAN_BG
            strip_bg = (26, 22, 16) if is_battle else (15, 24, 34)
            draw.rounded_rectangle(
                (self._rs(1), stats_h, fw - self._rs(2), fh - self._rs(2)),
                radius=self._rs(9),
                fill=strip_bg,
                corners=(False, False, True, True),
            )
            draw.line((self._rs(1), stats_h, fw - self._rs(2), stats_h), fill=BORDER_DIM, width=1)

            qcy = stats_h + (fh - stats_h) // 2
            badge_txt = "OBJECTIVE"
            bw = int(
                round(draw.textlength(badge_txt, font=self._fonts["quest_badge"]) + self._rs(16))
            )
            bh = self._rs(22)
            bx0 = self._rs(14)
            bx1 = bx0 + bw
            draw.rounded_rectangle(
                (bx0, qcy - bh // 2, bx1, qcy + bh // 2),
                radius=self._rs(5),
                fill=pill_bg,
                outline=accent,
                width=1,
            )
            draw.text(
                ((bx0 + bx1) // 2, qcy),
                badge_txt,
                font=self._fonts["quest_badge"],
                fill=accent,
                anchor="mm",
            )

            q_text = quest.upper()
            q_x = bx1 + self._rs(12)
            max_qw = fw - q_x - self._rs(16)
            while (
                len(q_text) > 4 and draw.textlength(q_text, font=self._fonts["quest_text"]) > max_qw
            ):
                q_text = q_text[:-2] + "…"
            draw.text(
                (q_x, qcy), q_text, font=self._fonts["quest_text"], fill=TEXT_PRIMARY, anchor="lm"
            )

        # Subtle anti-aliased badge progress pips in the BADGES column
        roi_arr = np.array(roi, dtype=np.uint8)
        bx0 = (self._footer_cols[3][0] - fx0) + self._rs(16)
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
        has_battle_act = is_battle and self._has_battle_activations(data.activations)
        dot_col = ACCENT_AMBER if is_battle else ACCENT_CYAN
        dot_r = max(3, self._rs(4.5))
        dot_cx = self._rs(14)

        unit_lbl = "TILES" if data.param_count <= 450 else "TOKENS"
        if has_battle_act:
            title = "BATTLE MLP INTERNAL ACTIVATIONS  •  265 PARAMS"
            meta = "225 TYPE CHART  +  32 MOVE  +  8 HEAL"
        elif is_battle:
            title = "BATTLE MLP ACTIVE  •  OVERWORLD GRID SNAPSHOT"
            gh, gw = data.walkable.shape[:2]
            meta = f"{gh} × {gw} MAP  •  {gh * gw:,} {unit_lbl}"
        elif data.seen_mask is not None:
            title = "EPISODIC MAP MEMORY  •  FOG-OF-WAR BFS WAVEFRONT"
            gh, gw = data.walkable.shape[:2]
            seen_arr = np.asarray(data.seen_mask) > 0.5
            seen_pct = 100.0 * float(np.mean(seen_arr)) if seen_arr.size > 0 else 0.0
            meta = f"{gh} × {gw} MAP  •  {seen_pct:.0f}% SEEN  •  {gh * gw:,} {unit_lbl}"
        else:
            title = (
                "CONVNET INTERNAL STATE  •  BFS WAVEFRONT"
                if data.param_count <= 450
                else "TRANSFORMER INTERNAL STATE  •  BFS WAVEFRONT"
            )
            gh, gw = data.walkable.shape[:2]
            meta = f"{gh} × {gw} MAP  •  {gh * gw:,} {unit_lbl}"

        draw.text(
            (dot_cx + self._rs(14), cy),
            title,
            font=self._fonts["subhead"],
            fill=TEXT_SECONDARY,
            anchor="lm",
        )
        draw.text(
            (w - self._rs(12), cy),
            meta,
            font=self._fonts["subhead_mono"],
            fill=TEXT_MUTED,
            anchor="rm",
        )

        roi_arr = np.array(roi, dtype=np.uint8)
        cv2.circle(roi_arr, (dot_cx, cy), dot_r, dot_col, -1, cv2.LINE_AA)
        canvas[ry0:ry1, rx0:rx1] = roi_arr

    def _render_bfs_grid(
        self,
        canvas: np.ndarray,
        data: VizFrameData,
        grid_area: tuple[int, int, int, int] | None = None,
    ) -> None:
        walkable = np.asarray(data.walkable, dtype=np.float32) > 0.5
        wave = np.asarray(data.wave, dtype=np.float32)
        if walkable.ndim != 2:
            walkable = np.ones((9, 10), dtype=bool)
        gh, gw = walkable.shape
        if wave.shape != (gh, gw):
            wave = np.zeros((gh, gw), dtype=np.float32)

        ax0, ay0, ax1, ay1 = grid_area if grid_area is not None else self._grid_area
        avail_w = ax1 - ax0
        avail_h = ay1 - ay0

        tile = max(2, min(avail_w // max(1, gw), avail_h // max(1, gh)))
        grid_w_px = gw * tile
        grid_h_px = gh * tile
        ox = ax0 + (avail_w - grid_w_px) // 2
        oy = ay0 + (avail_h - grid_h_px) // 2

        # Optional Episodic Map masks (all 100% backwards-compatible when None)
        seen_mask: np.ndarray | None = None
        if data.seen_mask is not None:
            sm = np.asarray(data.seen_mask, dtype=np.float32) > 0.5
            if sm.shape == (gh, gw):
                seen_mask = sm

        visited_mask: np.ndarray | None = None
        if data.visited_mask is not None:
            vm = np.asarray(data.visited_mask, dtype=np.float32) > 0.5
            if vm.shape == (gh, gw):
                visited_mask = vm

        frontier_mask: np.ndarray | None = None
        if data.frontier_mask is not None:
            fm = np.asarray(data.frontier_mask, dtype=np.float32) > 0.5
            if fm.shape == (gh, gw):
                frontier_mask = fm

        # 1. Compute cell-level RGB (gh, gw, 3)
        cell_rgb = np.empty((gh, gw, 3), dtype=np.uint8)
        cell_rgb[~walkable] = WALL_COLOR
        cell_rgb[walkable] = UNREACHED_COLOR

        if visited_mask is not None:
            vis_unreached = walkable & visited_mask
            if seen_mask is not None:
                vis_unreached &= seen_mask
            cell_rgb[vis_unreached] = VISITED_UNREACHED

        reached = walkable & (wave > 1e-9)
        if seen_mask is not None:
            reached &= seen_mask
        if np.any(reached):
            w_vals = wave[reached]
            w_max = float(np.max(w_vals))
            if w_max > 1e-12:
                norm = np.clip(w_vals / w_max, 0.0, 1.0)
                # Temporally consistent gamma curve so both linear and exponential BFS decays shine
                curved = 0.06 + 0.94 * np.power(norm, 0.55)
                lut_idx = np.clip(np.round(curved * 255.0), 0, 255).astype(np.int32)
                cell_rgb[reached] = WAVE_CMAP_LUT[lut_idx]

        # Shroud unseen Fog-of-War tiles in deep obsidian
        fog_mask = (~seen_mask) if seen_mask is not None else None
        if fog_mask is not None:
            cell_rgb[fog_mask] = FOG_COLOR

        # 2. Upscale cleanly to square tiles
        grid_img = np.repeat(np.repeat(cell_rgb, tile, axis=0), tile, axis=1)

        # 3. Wall diagonal hatch, Fog-of-War dim crosshatch, + subtle gridlines
        tpl = self._get_grid_templates(gh, gw, tile)
        revealed_wall = (~walkable) & (~fog_mask) if fog_mask is not None else (~walkable)
        wall_px = np.repeat(np.repeat(revealed_wall, tile, axis=0), tile, axis=1)
        grid_img[wall_px & tpl["hatch"]] = WALL_HATCH

        fog_px: np.ndarray | None = None
        if fog_mask is not None:
            fog_px = np.repeat(np.repeat(fog_mask, tile, axis=0), tile, axis=1)
            grid_img[fog_px & tpl["fog_cross"]] = FOG_CROSS

        if tile >= 6:
            gm = tpl["grid_mask"]
            revealed_unreached = walkable & ~reached
            if fog_mask is not None:
                revealed_unreached &= ~fog_mask
            unreached_px = np.repeat(np.repeat(revealed_unreached, tile, axis=0), tile, axis=1)
            reached_px = np.repeat(np.repeat(reached, tile, axis=0), tile, axis=1)
            grid_img[gm & wall_px] = WALL_BORDER
            grid_img[gm & unreached_px] = UNREACHED_GRID
            # Subtle darkened gridline inside reached region (gentler on small full-map tiles)
            if np.any(reached):
                gm_r = gm & reached_px
                shade_pct = 82 if tile < 16 else 72
                grid_img[gm_r] = (grid_img[gm_r].astype(np.uint16) * shade_pct // 100).astype(
                    np.uint8
                )

        # 3b. Subtle Fog-of-War boundary contour + visited tile footprints
        if fog_mask is not None and tile >= 6:
            rev = ~fog_mask
            edge_col = np.array(FOG_EDGE, dtype=np.uint8)
            if gh > 1:
                ys, xs = np.nonzero(rev[1:, :] & fog_mask[:-1, :])
                if ys.size:
                    row_idx = (ys + 1) * tile
                    for dx in range(tile):
                        grid_img[row_idx, xs * tile + dx] = edge_col
                ys, xs = np.nonzero(rev[:-1, :] & fog_mask[1:, :])
                if ys.size:
                    row_idx = (ys + 1) * tile - 1
                    for dx in range(tile):
                        grid_img[row_idx, xs * tile + dx] = edge_col
            if gw > 1:
                ys, xs = np.nonzero(rev[:, 1:] & fog_mask[:, :-1])
                if ys.size:
                    col_idx = (xs + 1) * tile
                    for dy in range(tile):
                        grid_img[ys * tile + dy, col_idx] = edge_col
                ys, xs = np.nonzero(rev[:, :-1] & fog_mask[:, 1:])
                if ys.size:
                    col_idx = (xs + 1) * tile - 1
                    for dy in range(tile):
                        grid_img[ys * tile + dy, col_idx] = edge_col

        if visited_mask is not None and tile >= 7:
            vis_draw = walkable & visited_mask
            if seen_mask is not None:
                vis_draw &= seen_mask
            vy, vx = np.nonzero(vis_draw)
            dot_r = max(1, min(self._rs(3), tile // 7))
            for y, x in zip(vy, vx, strict=False):
                cx_p = int(round((int(x) + 0.5) * tile))
                cy_p = int(round((int(y) + 0.5) * tile))
                dcol = (210, 248, 255) if reached[y, x] else (56, 189, 248)
                cv2.circle(grid_img, (cx_p, cy_p), dot_r, dcol, -1, cv2.LINE_AA)

        # 4. Vectorized wavefront contour highlight along edges bordering revealed unreached walkable cells
        if np.any(reached) and tile >= 6:
            unreached_walk = walkable & ~reached
            if fog_mask is not None:
                unreached_walk &= ~fog_mask
            edge_w = 2 if tile >= 24 else 1
            front_color = np.array([125, 211, 252], dtype=np.uint8)
            if gh > 1:
                top_edge = reached[1:, :] & unreached_walk[:-1, :]
                if np.any(top_edge):
                    ys, xs = np.nonzero(top_edge)
                    for dy in range(edge_w):
                        row_idx = (ys + 1) * tile + dy
                        for dx in range(tile):
                            grid_img[row_idx, xs * tile + dx] = front_color
                bot_edge = reached[:-1, :] & unreached_walk[1:, :]
                if np.any(bot_edge):
                    ys, xs = np.nonzero(bot_edge)
                    for dy in range(edge_w):
                        row_idx = (ys + 1) * tile - 1 - dy
                        for dx in range(tile):
                            grid_img[row_idx, xs * tile + dx] = front_color
            if gw > 1:
                left_edge = reached[:, 1:] & unreached_walk[:, :-1]
                if np.any(left_edge):
                    ys, xs = np.nonzero(left_edge)
                    for dx in range(edge_w):
                        col_idx = (xs + 1) * tile + dx
                        for dy in range(tile):
                            grid_img[ys * tile + dy, col_idx] = front_color
                right_edge = reached[:, :-1] & unreached_walk[:, 1:]
                if np.any(right_edge):
                    ys, xs = np.nonzero(right_edge)
                    for dx in range(edge_w):
                        col_idx = (xs + 1) * tile - 1 - dx
                        for dy in range(tile):
                            grid_img[ys * tile + dy, col_idx] = front_color

        # 4b. Multi-source Frontier Goal Glow (emerald/gold beacon frames on frontier_mask cells)
        if frontier_mask is not None and np.any(frontier_mask):
            f_draw = frontier_mask if seen_mask is None else (frontier_mask & seen_mask)
            fy, fx = np.nonzero(f_draw)
            if fy.size:
                thick = 2 if tile >= 16 else 1
                dot_r = max(1, min(self._rs(4), tile // 5))
                for y, x in zip(fy, fx, strict=False):
                    x0, y0 = int(x * tile), int(y * tile)
                    cv2.rectangle(
                        grid_img,
                        (x0 + 1, y0 + 1),
                        (x0 + tile - 2, y0 + tile - 2),
                        ACCENT_EMERALD,
                        thick,
                    )
                    if tile >= 10:
                        cv2.circle(
                            grid_img,
                            (x0 + tile // 2, y0 + tile // 2),
                            dot_r,
                            ACCENT_GOLD,
                            -1,
                            cv2.LINE_AA,
                        )

        # 4c. Revealed Warp Doorway Diamonds (crisp amber/gold diamonds)
        if data.warp_positions:
            d_rad = max(3, min(self._rs(11), int(round(tile * 0.36))))
            for wx_raw, wy_raw in data.warp_positions:
                wx, wy = int(wx_raw), int(wy_raw)
                if not (0 <= wx < gw and 0 <= wy < gh):
                    continue
                if seen_mask is not None and not seen_mask[wy, wx]:
                    continue
                wcx = int(round((wx + 0.5) * tile))
                wcy = int(round((wy + 0.5) * tile))
                outer_d = np.array(
                    [
                        (wcx, wcy - d_rad - 2),
                        (wcx + d_rad + 2, wcy),
                        (wcx, wcy + d_rad + 2),
                        (wcx - d_rad - 2, wcy),
                    ],
                    dtype=np.int32,
                )
                inner_d = np.array(
                    [
                        (wcx, wcy - d_rad),
                        (wcx + d_rad, wcy),
                        (wcx, wcy + d_rad),
                        (wcx - d_rad, wcy),
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(grid_img, outer_d, (10, 14, 20), cv2.LINE_AA)
                cv2.fillConvexPoly(grid_img, inner_d, ACCENT_AMBER, cv2.LINE_AA)
                cv2.polylines(grid_img, [inner_d], True, (255, 248, 200), 1, cv2.LINE_AA)

        # 5. Optimal Path (glowing cyan halo + crisp white core + cleanly spaced directional arrowheads)
        has_goal = data.goal_xy is not None
        gx = int(data.goal_xy[0]) if has_goal else -1
        gy = int(data.goal_xy[1]) if has_goal else -1
        px, py = int(data.player_xy[0]), int(data.player_xy[1])
        if data.optimal_path and len(data.optimal_path) >= 2:
            pts = np.array(
                [
                    (
                        int(round((int(cx) + 0.5) * tile)),
                        int(round((int(cy) + 0.5) * tile)),
                    )
                    for cx, cy in data.optimal_path
                    if 0 <= int(cx) < gw and 0 <= int(cy) < gh
                ],
                dtype=np.int32,
            )
            if len(pts) >= 2:
                glow_layer = grid_img.copy()
                outer_thick = max(4, min(self._rs(14), int(round(tile * 0.30))))
                mid_thick = max(2, min(self._rs(8), int(round(tile * 0.18))))
                core_thick = max(1, min(self._rs(4), int(round(tile * 0.09))))

                cv2.polylines(glow_layer, [pts], False, ACCENT_CYAN, outer_thick, cv2.LINE_AA)
                cv2.addWeighted(glow_layer, 0.42, grid_img, 0.58, 0.0, dst=grid_img)

                cv2.polylines(grid_img, [pts], False, (103, 232, 249), mid_thick, cv2.LINE_AA)
                cv2.polylines(grid_img, [pts], False, (255, 255, 255), core_thick, cv2.LINE_AA)

                # Space directional arrowheads by screen pixels (~64px) so 120-step full-map paths stay crisp
                if len(pts) <= 14:
                    arrow_step = 1
                else:
                    arrow_step = max(2, int(round(self._rs(64) / max(1, tile))))
                arrow_len = max(5.5, min(float(self._rs(12)), tile * 0.34))
                outline_w = 1 if tile < 16 else 2
                p_center = np.array([(px + 0.5) * tile, (py + 0.5) * tile], dtype=np.float32)
                g_center = (
                    np.array([(gx + 0.5) * tile, (gy + 0.5) * tile], dtype=np.float32)
                    if has_goal
                    else None
                )
                marker_clear_dist = max(float(self._rs(13)), tile * 0.9)

                for idx in range(0, len(pts) - 1, arrow_step):
                    p0 = pts[idx].astype(np.float32)
                    p1 = pts[idx + 1].astype(np.float32)
                    vec = p1 - p0
                    norm = float(np.linalg.norm(vec))
                    if norm < 2.0:
                        continue
                    tip = p0 + vec * 0.64
                    if float(np.linalg.norm(tip - p_center)) < marker_clear_dist:
                        continue
                    if (
                        g_center is not None
                        and float(np.linalg.norm(tip - g_center)) < marker_clear_dist
                    ):
                        continue
                    u = vec / norm
                    perp = np.array([-u[1], u[0]], dtype=np.float32)
                    left = tip - u * arrow_len + perp * (arrow_len * 0.56)
                    right = tip - u * arrow_len - perp * (arrow_len * 0.56)
                    tri = np.array([tip, left, right], dtype=np.int32)
                    cv2.polylines(grid_img, [tri], True, ACCENT_CYAN, outline_w, cv2.LINE_AA)
                    cv2.fillConvexPoly(grid_img, tri, (255, 255, 255), cv2.LINE_AA)

        # Draw crisp outer border around the grid and paste into canvas before markers
        # (so border-cell P/G beacons on full maps like (1, 0) are never clipped!)
        b_pad = self._rs(3)
        cv2.rectangle(
            canvas,
            (ox - b_pad, oy - b_pad),
            (ox + grid_w_px + b_pad - 1, oy + grid_h_px + b_pad - 1),
            BORDER_SUBTLE,
            max(1, self._rs(1.5)),
        )
        canvas[oy : oy + grid_h_px, ox : ox + grid_w_px] = grid_img

        # 6. Player (P) and Goal (G) Markers (screen-space floor keeps them readable even on 72x20 maps)
        markers_to_label: list[tuple[int, int, str, tuple[int, int, int], int]] = []
        min_r_outer = self._rs(9 if tile < 11 else 10)

        # Goal Marker (G) - Emerald & Radiant Gold Target Ring (only when single goal_xy is provided)
        if has_goal and 0 <= gx < gw and 0 <= gy < gh:
            gcx = ox + int(round((gx + 0.5) * tile))
            gcy = oy + int(round((gy + 0.5) * tile))
            r_outer = max(min_r_outer, int(round(tile * 0.43)))
            r_inner = max(min_r_outer - self._rs(3), int(round(tile * 0.31)))
            cv2.circle(canvas, (gcx, gcy), r_outer + 2, (10, 14, 20), -1, cv2.LINE_AA)
            cv2.circle(canvas, (gcx, gcy), r_outer, ACCENT_GOLD, -1, cv2.LINE_AA)
            cv2.circle(canvas, (gcx, gcy), r_inner + 1, ACCENT_EMERALD, -1, cv2.LINE_AA)
            cv2.circle(canvas, (gcx, gcy), max(2, r_inner - 1), (6, 78, 59), -1, cv2.LINE_AA)
            markers_to_label.append((gcx, gcy, "G", (255, 255, 255), r_outer))

        # Player Marker (P) - Electric Blue Beacon with Crisp White Ring
        if 0 <= px < gw and 0 <= py < gh:
            pcx = ox + int(round((px + 0.5) * tile))
            pcy = oy + int(round((py + 0.5) * tile))
            r_outer = max(min_r_outer, int(round(tile * 0.40)))
            r_inner = max(min_r_outer - self._rs(2.5), int(round(tile * 0.31)))
            cv2.circle(canvas, (pcx, pcy), r_outer + 2, (10, 14, 20), -1, cv2.LINE_AA)
            cv2.circle(canvas, (pcx, pcy), r_outer, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (pcx, pcy), r_inner, ACCENT_BLUE, -1, cv2.LINE_AA)
            markers_to_label.append((pcx, pcy, "P", (255, 255, 255), r_outer))

        # Crisp FreeType letters on P and G markers using tiny local PIL patches on canvas
        if markers_to_label:
            for mcx, mcy, ch, col, rad in markers_to_label:
                mfont = self._get_marker_font(int(round(rad * 1.12)))
                patch_half = max(10, rad + 2)
                px0 = max(0, mcx - patch_half)
                py0 = max(0, mcy - patch_half)
                px1 = min(self.width, mcx + patch_half)
                py1 = min(self.height, mcy + patch_half)
                patch = Image.fromarray(canvas[py0:py1, px0:px1])
                pdraw = ImageDraw.Draw(patch)
                pdraw.text((mcx - px0, mcy - py0), ch, font=mfont, fill=col, anchor="mm")
                canvas[py0:py1, px0:px1] = np.asarray(patch)

    def _render_readout_head(self, canvas: np.ndarray, data: VizFrameData) -> None:
        rx0, ry0, rx1, ry1 = self._readout_rect
        roi = Image.fromarray(canvas[ry0:ry1, rx0:rx1])
        draw = ImageDraw.Draw(roi)
        w = rx1 - rx0
        h = ry1 - ry0

        is_battle = "BATTLE" in data.mode.upper()
        active_bar_col = ACCENT_AMBER if is_battle else ACCENT_CYAN
        active_bg_col = ACCENT_AMBER_BG if is_battle else ACCENT_CYAN_BG

        # Dynamic header title
        head_y = self._rs(21)
        head_title = "BATTLE MLP  •  MOVE LOGITS" if is_battle else "READOUT HEAD  •  ACTION LOGITS"
        head_col = ACCENT_AMBER if is_battle else TEXT_SECONDARY
        draw.text(
            (self._rs(18), head_y),
            head_title,
            font=self._fonts["subhead"],
            fill=head_col,
            anchor="lm",
        )

        logits_arr: np.ndarray | None = None
        if data.logits is not None:
            tmp = np.asarray(data.logits, dtype=np.float32).reshape(-1)
            if tmp.size > 0:
                logits_arr = tmp

        custom_labels: tuple[str, ...] | None = None
        if data.action_labels is not None and len(data.action_labels) > 0:
            custom_labels = tuple(str(lbl) for lbl in data.action_labels)

        if logits_arr is not None:
            n_bars = int(logits_arr.size)
        elif custom_labels is not None:
            n_bars = len(custom_labels)
        else:
            n_bars = 4

        if custom_labels is not None:
            labels = [
                custom_labels[i] if i < len(custom_labels) else f"ACT {i + 1}"
                for i in range(n_bars)
            ]
        else:
            labels = [
                ACTION_NAMES[i] if i < len(ACTION_NAMES) else f"ACT {i + 1}" for i in range(n_bars)
            ]

        upper_labels = tuple(s.upper() for s in labels)
        use_dir_arrows = n_bars == 4 and upper_labels == ACTION_NAMES
        use_six_buttons = n_bars == 6 and upper_labels == SIX_BUTTON_NAMES

        chosen: int | None = None
        if data.chosen_action is not None and 0 <= int(data.chosen_action) < n_bars:
            chosen = int(data.chosen_action)
        elif logits_arr is not None:
            chosen = int(np.argmax(logits_arr))

        # Top-right chosen action badge inside Readout Head card
        if chosen is not None:
            chosen_lbl = labels[chosen].upper()
            if len(chosen_lbl) > 16:
                chosen_lbl = chosen_lbl[:15] + "…"
            badge_txt = f"ARGMAX: {chosen_lbl}"
            bw = int(
                round(draw.textlength(badge_txt, font=self._fonts["pill_bold"]) + self._rs(24))
            )
            bh = self._rs(24)
            bx1 = w - self._rs(16)
            bx0 = bx1 - bw
            draw.rounded_rectangle(
                (bx0, head_y - bh // 2, bx1, head_y + bh // 2),
                radius=self._rs(6),
                fill=active_bg_col,
                outline=active_bar_col,
                width=1,
            )
            draw.text(
                ((bx0 + bx1) // 2, head_y),
                badge_txt,
                font=self._fonts["pill_bold"],
                fill=active_bar_col,
                anchor="mm",
            )
        else:
            draw.text(
                (w - self._rs(18), head_y),
                "AWAITING READOUT",
                font=self._fonts["subhead_mono"],
                fill=TEXT_MUTED,
                anchor="rm",
            )

        # Compute bar fill ratios in [0, 1], cleanly handling masked-out 0-PP logits (e.g. -1000)
        masked_flags = [False] * n_bars
        if logits_arr is not None:
            finite = np.isfinite(logits_arr)
            has_unmasked = bool(np.any(finite & (logits_arr > -500.0)))
            if has_unmasked:
                valid_mask = finite & (logits_arr > -500.0)
            else:
                valid_mask = finite
            if np.any(valid_mask):
                valid_vals = logits_arr[valid_mask]
                vmin = float(np.min(valid_vals))
                vmax = float(np.max(valid_vals))
                span = vmax - vmin
                ratios = []
                for i in range(n_bars):
                    if not valid_mask[i]:
                        masked_flags[i] = True
                        ratios.append(0.0)
                    elif span < 1e-6:
                        ratios.append(0.5)
                    else:
                        ratios.append(0.06 + 0.94 * float((logits_arr[i] - vmin) / span))
            else:
                ratios = [0.0] * n_bars
        else:
            ratios = [1.0 if (chosen == i) else 0.0 for i in range(n_bars)]

        # Dynamic vertical layout so 4, 5, or 6+ bars never clip or overlap
        top_y = self._rs(38 if n_bars >= 6 else 42)
        bottom_pad = self._rs(8 if n_bars >= 6 else 10)
        avail_h = max(self._rs(40), h - top_y - bottom_pad)
        row_gap = self._rs(6 if n_bars <= 4 else (4 if n_bars == 5 else 3))
        row_h = max(
            self._rs(14),
            min(self._rs(28), (avail_h - row_gap * max(0, n_bars - 1)) // max(1, n_bars)),
        )
        total_rows_h = n_bars * row_h + max(0, n_bars - 1) * row_gap
        start_y = top_y + max(0, (avail_h - total_rows_h) // 2)

        left_pad = self._rs(18)
        label_w = self._rs(92 if (use_dir_arrows or use_six_buttons) else 164)
        val_w = self._rs(90)
        right_pad = self._rs(18)

        track_x0 = left_pad + label_w
        track_x1 = w - right_pad - val_w
        track_w = max(20, track_x1 - track_x0)
        bar_h = max(self._rs(10), min(self._rs(18), row_h - self._rs(6 if n_bars >= 6 else 7)))
        bar_r = max(2, min(self._rs(5), bar_h // 3))

        lbl_font = (
            self._fonts["bar_label"]
            if n_bars <= 4
            else (self._fonts["bar_label_sm"] if n_bars == 5 else self._fonts["act_mono"])
        )
        val_font = (
            self._fonts["bar_val"]
            if n_bars <= 4
            else (self._fonts["bar_val_sm"] if n_bars == 5 else self._fonts["act_mono_lg"])
        )

        for i in range(n_bars):
            y0 = start_y + i * (row_h + row_gap)
            cy = y0 + row_h // 2
            is_active = chosen == i
            is_masked = masked_flags[i]

            # Subtle highlight strip behind active row
            if is_active:
                draw.rounded_rectangle(
                    (self._rs(10), y0, w - self._rs(10), y0 + row_h),
                    radius=self._rs(6),
                    fill=(20, 32, 44) if not is_battle else (42, 30, 16),
                )

            # Action indicator + label
            lbl_col = active_bar_col if is_active else (TEXT_MUTED if is_masked else TEXT_SECONDARY)
            if use_dir_arrows or (use_six_buttons and i < 4):
                acx = left_pad + self._rs(6)
                ar = self._rs(4.5 if use_six_buttons else 5)
                if i == 0:  # UP
                    tri = [(acx, cy - ar), (acx - ar, cy + ar - 1), (acx + ar, cy + ar - 1)]
                elif i == 1:  # DOWN
                    tri = [(acx, cy + ar), (acx - ar, cy - ar + 1), (acx + ar, cy - ar + 1)]
                elif i == 2:  # LEFT
                    tri = [(acx - ar, cy), (acx + ar - 1, cy - ar), (acx + ar - 1, cy + ar)]
                else:  # RIGHT
                    tri = [(acx + ar, cy), (acx - ar + 1, cy - ar), (acx - ar + 1, cy + ar)]
                draw.polygon(tri, fill=lbl_col)
                txt_x = left_pad + self._rs(22)
            elif use_six_buttons:
                # Game Boy circular A / B button badge
                br = self._rs(7)
                bcx = left_pad + self._rs(6)
                btn_accent = ACCENT_EMERALD if i == 4 else ACCENT_CORAL
                draw.ellipse(
                    (bcx - br, cy - br, bcx + br, cy + br),
                    fill=active_bg_col if is_active else (18, 18, 22),
                    outline=active_bar_col if is_active else btn_accent,
                    width=1,
                )
                draw.text(
                    (bcx, cy),
                    "A" if i == 4 else "B",
                    font=self._fonts["act_micro"],
                    fill=active_bar_col if is_active else btn_accent,
                    anchor="mm",
                )
                txt_x = left_pad + self._rs(22)
            else:
                # Compact slot pill ("1".."4", "+" for heal/switch or last slot in battle)
                slot_txt = "+" if (is_battle and i == n_bars - 1 and n_bars >= 5) else str(i + 1)
                sw = self._rs(17)
                sh = self._rs(15)
                sx0 = left_pad
                sy0 = cy - sh // 2
                draw.rounded_rectangle(
                    (sx0, sy0, sx0 + sw, sy0 + sh),
                    radius=self._rs(3),
                    fill=active_bg_col if is_active else (18, 18, 22),
                    outline=active_bar_col if is_active else (44, 44, 52),
                    width=1,
                )
                draw.text(
                    (sx0 + sw // 2, cy),
                    slot_txt,
                    font=self._fonts["bar_slot"],
                    fill=active_bar_col if is_active else TEXT_MUTED,
                    anchor="mm",
                )
                txt_x = left_pad + sw + self._rs(8)

            disp_lbl = labels[i].upper()
            max_lbl_w = (track_x0 - txt_x) - self._rs(8)
            while len(disp_lbl) > 3 and draw.textlength(disp_lbl, font=lbl_font) > max_lbl_w:
                disp_lbl = disp_lbl[:-2] + "…"

            draw.text(
                (txt_x, cy),
                disp_lbl,
                font=lbl_font,
                fill=TEXT_PRIMARY if is_active else (TEXT_MUTED if is_masked else TEXT_SECONDARY),
                anchor="lm",
            )

            # Bar track
            by0 = cy - bar_h // 2
            by1 = by0 + bar_h
            draw.rounded_rectangle(
                (track_x0, by0, track_x1, by1),
                radius=bar_r,
                fill=(17, 17, 20),
                outline=(34, 34, 40) if not is_active else active_bar_col,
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
                v = float(logits_arr[i])
                if is_masked:
                    val_str = "0 PP" if v <= -500.0 else f"{v:+.0f}"
                elif abs(v) >= 100.0:
                    val_str = f"{v:+.1f}"
                else:
                    val_str = f"{v:+.2f}"
            elif is_active:
                val_str = "ACT"
            else:
                val_str = "—"
            draw.text(
                (w - right_pad, cy),
                val_str,
                font=val_font,
                fill=active_bar_col if is_active else TEXT_MUTED,
                anchor="rm",
            )

        canvas[ry0:ry1, rx0:rx1] = np.asarray(roi)

    # -----------------------------------------------------------------------
    # Live Neural Activation Panels (394-param Overworld & 265-param Battle)
    # -----------------------------------------------------------------------
    @staticmethod
    def _has_overworld_activations(activations: dict[str, Any] | None) -> bool:
        if not activations:
            return False
        return any(
            activations.get(k) is not None
            for k in ("player_residual", "player_ffn_hidden", "player_head_oob_weights")
        )

    @staticmethod
    def _has_battle_activations(activations: dict[str, Any] | None) -> bool:
        if not activations:
            return False
        return any(
            activations.get(k) is not None
            for k in ("type_chart_weights", "move_hidden", "heal_hidden")
        )

    @staticmethod
    def _fmt_compact(val: float) -> str:
        if not np.isfinite(val):
            return "—"
        av = abs(val)
        if av < 0.005:
            return "0"
        if av >= 1000.0:
            return f"{val / 1000.0:.1f}k"
        if av >= 100.0 or abs(val - round(val)) < 0.02:
            return f"{int(round(val))}"
        if av >= 10.0:
            return f"{val:.1f}"
        return f"{val:.1f}"

    @staticmethod
    def _has_world_graph(world_graph: dict[str, Any] | None) -> bool:
        if not world_graph or not isinstance(world_graph, dict):
            return False
        nodes = world_graph.get("nodes")
        return bool(nodes)

    @staticmethod
    def _has_episodic_overlays(data: VizFrameData) -> bool:
        return (
            data.seen_mask is not None
            or data.frontier_mask is not None
            or bool(data.warp_positions)
            or data.visited_mask is not None
        )

    def _draw_colorbar_and_legend_dynamic(
        self,
        canvas: np.ndarray,
        cbar_rect: tuple[int, int, int, int] | None = None,
        legend_area: tuple[int, int, int, int] | None = None,
        legend_y: int | None = None,
        episodic_mode: bool = False,
    ) -> None:
        """Render the dynamic vertical colorbar and legend for compact/episodic/world-graph layouts."""
        cx0, cy0, cx1, cy1 = cbar_rect if cbar_rect is not None else self._cbar_rect_compact
        pad_y = self._rs(24)
        pad_x = self._rs(18)
        bx0 = max(0, cx0 - pad_x)
        by0 = max(0, cy0 - pad_y)
        bx1 = min(self.width, cx1 + pad_x)
        by1 = min(self.height, cy1 + pad_y)
        cbar_roi = Image.fromarray(canvas[by0:by1, bx0:bx1])
        cdraw = ImageDraw.Draw(cbar_roi)
        lcx0, lcy0, lcx1, lcy1 = cx0 - bx0, cy0 - by0, cx1 - bx0, cy1 - by0
        cdraw.rounded_rectangle(
            (lcx0 - 2, lcy0 - 2, lcx1 + 2, lcy1 + 2),
            radius=self._rs(4),
            fill=CARD_INNER,
            outline=BORDER_SUBTLE,
            width=1,
        )
        cbar_h = max(2, lcy1 - lcy0)
        for dy in range(cbar_h):
            lut_idx = int(round((1.0 - dy / max(1, cbar_h - 1)) * 255))
            col = tuple(int(v) for v in WAVE_CMAP_LUT[lut_idx])
            cdraw.line((lcx0, lcy0 + dy, lcx1, lcy0 + dy), fill=col)
        cbar_mid = (lcx0 + lcx1) // 2
        cdraw.text(
            (cbar_mid, lcy0 - self._rs(13)),
            "PEAK",
            font=self._fonts["cbar"],
            fill=ACCENT_GOLD,
            anchor="mm",
        )
        cdraw.text(
            (cbar_mid, lcy1 + self._rs(13)),
            "WAVE",
            font=self._fonts["cbar"],
            fill=ACCENT_CYAN_SOFT,
            anchor="mm",
        )
        canvas[by0:by1, bx0:bx1] = np.asarray(cbar_roi)

        # Compact legend strip ROI
        gx0, _, gx1, _ = legend_area if legend_area is not None else self._grid_area_compact
        ly_base = legend_y if legend_y is not None else self._legend_y_compact
        ly0 = ly_base - self._rs(4)
        ly1 = ly_base + self._rs(22)
        lroi = Image.fromarray(canvas[ly0:ly1, gx0:gx1])
        ldraw = ImageDraw.Draw(lroi)
        if episodic_mode:
            self._draw_episodic_legend(ldraw, gx1 - gx0, self._rs(12))
        else:
            saved_ly = self._legend_y
            saved_ga = self._grid_area
            try:
                self._legend_y = self._rs(4)
                self._grid_area = (0, 0, gx1 - gx0, ly1 - ly0)
                self._draw_static_legend(ldraw)
            finally:
                self._legend_y = saved_ly
                self._grid_area = saved_ga
        canvas[ly0:ly1, gx0:gx1] = np.asarray(lroi)

    def _draw_episodic_legend(self, draw: ImageDraw.ImageDraw, width: int, ly: int) -> None:
        items = [
            ("square", FOG_COLOR, FOG_EDGE, "Fog"),
            ("square", WALL_COLOR, WALL_BORDER, "Wall"),
            ("gradient", ACCENT_CYAN, ACCENT_GOLD, "Wave"),
            ("frontier", ACCENT_GOLD, ACCENT_EMERALD, "Frontier"),
            ("diamond", ACCENT_AMBER, (255, 248, 200), "Warp"),
            ("circle", ACCENT_BLUE, (255, 255, 255), "P"),
        ]
        sw = self._rs(12)
        gap_text = self._rs(6)
        gap_item = self._rs(15 if width < self._rs(620) else 22)
        widths = [
            sw + gap_text + draw.textlength(lbl, font=self._fonts["legend"])
            for _, _, _, lbl in items
        ]
        total_w = sum(widths) + gap_item * (len(items) - 1)
        cur_x = max(self._rs(4), (width - total_w) / 2.0)
        half = sw // 2
        for (kind, fill_c, out_c, label), iw in zip(items, widths, strict=False):
            ix = int(round(cur_x))
            if kind == "square":
                draw.rounded_rectangle(
                    (ix, ly - half, ix + sw, ly + half),
                    radius=self._rs(2),
                    fill=fill_c,
                    outline=out_c,
                    width=1,
                )
            elif kind == "gradient":
                draw.rounded_rectangle(
                    (ix, ly - half, ix + sw // 2, ly + half), radius=self._rs(2), fill=(67, 45, 205)
                )
                draw.rounded_rectangle(
                    (ix + sw // 2, ly - half, ix + sw, ly + half),
                    radius=self._rs(2),
                    fill=ACCENT_GOLD,
                )
            elif kind == "frontier":
                draw.rounded_rectangle(
                    (ix, ly - half, ix + sw, ly + half),
                    radius=self._rs(2),
                    fill=(14, 46, 38),
                    outline=out_c,
                    width=2,
                )
                draw.ellipse((ix + half - 2, ly - 2, ix + half + 2, ly + 2), fill=fill_c)
            elif kind == "diamond":
                cx_d = ix + half
                draw.polygon(
                    [(cx_d, ly - half), (cx_d + half, ly), (cx_d, ly + half), (cx_d - half, ly)],
                    fill=fill_c,
                    outline=out_c,
                )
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

    def _render_world_graph(
        self,
        canvas: np.ndarray,
        world_graph: dict[str, Any],
        rect: tuple[int, int, int, int],
    ) -> None:
        """Render the discovered Kanto cross-map warp graph card (deterministic, zero-overlap)."""
        rx0, ry0, rx1, ry1 = rect
        w = rx1 - rx0
        h = ry1 - ry0
        roi = Image.fromarray(canvas[ry0:ry1, rx0:rx1])
        draw = ImageDraw.Draw(roi)

        draw.rounded_rectangle(
            (0, 0, w - 1, h - 1),
            radius=self._rs(10),
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=max(1, self._rs(1.5)),
        )

        raw_nodes = world_graph.get("nodes") or []
        raw_edges = world_graph.get("edges") or []

        # Normalize node entries: (id, label, has_frontier, is_current, wave_val)
        nodes: list[tuple[Any, str, bool, bool, float]] = []
        for entry in raw_nodes:
            if isinstance(entry, dict):
                nodes.append(
                    (
                        entry.get("id"),
                        str(entry.get("label", entry.get("id", "?"))),
                        bool(entry.get("has_frontier", False)),
                        bool(entry.get("is_current", False)),
                        float(entry.get("wave_val", 0.0)),
                    )
                )
            elif isinstance(entry, (tuple, list)) and len(entry) >= 5:
                nodes.append(
                    (entry[0], str(entry[1]), bool(entry[2]), bool(entry[3]), float(entry[4]))
                )
            elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                nodes.append((entry[0], str(entry[1]), False, False, 0.0))

        # Header
        draw.text(
            (self._rs(12), self._rs(18)),
            "KANTO WARP GRAPH",
            font=self._fonts["act_head"],
            fill=ACCENT_CYAN,
            anchor="lm",
        )
        draw.text(
            (w - self._rs(12), self._rs(18)),
            f"{len(nodes)} MAPS",
            font=self._fonts["act_mono_sm"],
            fill=TEXT_MUTED,
            anchor="rm",
        )
        draw.line(
            (self._rs(10), self._rs(33), w - self._rs(10), self._rs(33)), fill=BORDER_DIM, width=1
        )

        if not nodes:
            draw.text(
                (w // 2, h // 2),
                "Exploring...",
                font=self._fonts["act_mono"],
                fill=TEXT_MUTED,
                anchor="mm",
            )
            canvas[ry0:ry1, rx0:rx1] = np.asarray(roi)
            return

        # Deterministic staggered vertical flow (zero jitter, zero Python BFS/deque)
        top_y = self._rs(50)
        bot_y = h - self._rs(42)
        avail_h = max(self._rs(60), bot_y - top_y)
        n_nodes = len(nodes)
        max_wave = max([1e-6] + [abs(nv[4]) for nv in nodes])

        # Compute clean node centers
        pos_map: dict[Any, tuple[int, int]] = {}
        x_left = int(round(w * 0.28))
        x_mid = int(round(w * 0.50))
        x_right = int(round(w * 0.72))
        for idx, (nid, _, _, _, _) in enumerate(nodes):
            if n_nodes == 1:
                ny = top_y + avail_h // 2
                nx = x_mid
            else:
                frac = idx / float(n_nodes - 1)
                ny = top_y + int(round(frac * avail_h))
                nx = x_left if (idx % 2 == 0) else x_right
            pos_map[nid] = (nx, ny)

        # Draw edges first
        for edge in raw_edges:
            if not isinstance(edge, (tuple, list)) or len(edge) < 2:
                continue
            a, b = edge[0], edge[1]
            if a not in pos_map or b not in pos_map:
                continue
            pa, pb = pos_map[a], pos_map[b]
            draw.line((pa[0], pa[1], pb[0], pb[1]), fill=(62, 84, 112), width=max(1, self._rs(2)))

        # Draw nodes as sleek labeled pill badges
        pill_h = self._rs(24 if n_nodes <= 10 else 20)
        pill_w = min(self._rs(124), int(round(w * 0.52)))
        half_w = pill_w // 2
        half_h = pill_h // 2
        lbl_font = self._fonts["act_micro"] if n_nodes > 8 else self._fonts["act_mono_sm"]

        n_frontiers = 0
        for nid, label, has_front, is_cur, wval in nodes:
            if has_front:
                n_frontiers += 1
            nx, ny = pos_map[nid]
            # Keep pill cleanly within card bounds
            px0 = max(self._rs(8), min(w - self._rs(8) - pill_w, nx - half_w))
            py0 = max(self._rs(38), min(bot_y + self._rs(10) - pill_h, ny - half_h))
            px1 = px0 + pill_w
            py1 = py0 + pill_h
            pcy = (py0 + py1) // 2

            if is_cur:
                fill_c = ACCENT_CYAN_BG
                out_c = ACCENT_CYAN
                txt_c = TEXT_PRIMARY
                bw_n = max(1, self._rs(2))
            elif wval > 1e-6:
                norm = min(1.0, max(0.0, wval / max_wave))
                lut_i = int(np.clip(round((0.12 + 0.88 * (norm**0.6)) * 255), 0, 255))
                wc = tuple(int(v) for v in WAVE_CMAP_LUT[lut_i])
                # Tinted dark fill so text remains 100% legible
                fill_c = (
                    int(16 + wc[0] * 0.26),
                    int(20 + wc[1] * 0.26),
                    int(28 + wc[2] * 0.26),
                )
                out_c = wc
                txt_c = TEXT_PRIMARY
                bw_n = 1
            else:
                fill_c = (20, 25, 34)
                out_c = BORDER_SUBTLE
                txt_c = TEXT_SECONDARY
                bw_n = 1

            draw.rounded_rectangle(
                (px0, py0, px1, py1), radius=self._rs(6), fill=fill_c, outline=out_c, width=bw_n
            )

            # Left indicator dot: cyan for current, emerald for frontier, muted otherwise
            dr = self._rs(3.5)
            dcx = px0 + self._rs(10)
            if is_cur:
                draw.ellipse((dcx - dr, pcy - dr, dcx + dr, pcy + dr), fill=ACCENT_CYAN)
            elif has_front:
                draw.ellipse((dcx - dr, pcy - dr, dcx + dr, pcy + dr), fill=ACCENT_EMERALD)
            else:
                draw.ellipse(
                    (dcx - dr + 1, pcy - dr + 1, dcx + dr - 1, pcy + dr - 1), fill=TEXT_MUTED
                )

            # Truncated map name + optional wave value badge
            val_tag = f" {int(round(wval))}" if (wval > 0.5 and n_nodes <= 12) else ""
            val_w_px = draw.textlength(val_tag, font=self._fonts["act_micro"]) if val_tag else 0
            max_tw = px1 - (px0 + self._rs(20)) - self._rs(8) - val_w_px
            disp = label.strip() or str(nid)
            while len(disp) > 3 and draw.textlength(disp, font=lbl_font) > max_tw:
                disp = disp[:-2] + "…"
            draw.text((px0 + self._rs(18), pcy), disp, font=lbl_font, fill=txt_c, anchor="lm")
            if val_tag:
                draw.text(
                    (px1 - self._rs(6), pcy),
                    val_tag.strip(),
                    font=self._fonts["act_micro"],
                    fill=ACCENT_GOLD if has_front else ACCENT_CYAN_SOFT,
                    anchor="rm",
                )

        # Bottom summary bar
        draw.line(
            (self._rs(10), h - self._rs(28), w - self._rs(10), h - self._rs(28)),
            fill=BORDER_DIM,
            width=1,
        )
        draw.text(
            (w // 2, h - self._rs(14)),
            f"EDGES: {len(raw_edges)}  •  FRONTIERS: {n_frontiers}",
            font=self._fonts["act_micro"],
            fill=ACCENT_EMERALD if n_frontiers > 0 else TEXT_MUTED,
            anchor="mm",
        )

        canvas[ry0:ry1, rx0:rx1] = np.asarray(roi)

    def _render_overworld_activations(
        self,
        canvas: np.ndarray,
        activations: dict[str, Any],
        param_count: int = 394,
    ) -> None:
        rx0, ry0, rx1, ry1 = self._ow_act_rect
        w = rx1 - rx0
        h = ry1 - ry0
        roi = Image.fromarray(canvas[ry0:ry1, rx0:rx1])
        draw = ImageDraw.Draw(roi)

        draw.rounded_rectangle(
            (0, 0, w - 1, h - 1),
            radius=self._rs(10),
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=max(1, self._rs(1.5)),
        )

        # Top micro-headers for the 3 zones
        is_conv = param_count <= 450
        hdr_y = self._rs(15)
        draw.text(
            (self._rs(14), hdr_y),
            (
                "LIVE ACTIVATIONS  •  66-PARAM CONVNET   |   STATE h[P]"
                if is_conv
                else "LIVE ACTIVATIONS  •  394 PARAMS   |   RESIDUAL h[P] (d=10)"
            ),
            font=self._fonts["act_head"],
            fill=ACCENT_CYAN,
            anchor="lm",
        )
        z2_x0 = self._rs(494)
        z3_x0 = self._rs(696)
        draw.line(
            (z2_x0 - self._rs(9), self._rs(10), z2_x0 - self._rs(9), h - self._rs(10)),
            fill=BORDER_DIM,
            width=1,
        )
        draw.line(
            (z3_x0 - self._rs(9), self._rs(10), z3_x0 - self._rs(9), h - self._rs(10)),
            fill=BORDER_DIM,
            width=1,
        )

        draw.text(
            (z2_x0, hdr_y),
            "1×1 ReLU" if is_conv else "FFN ReLU (d=4)",
            font=self._fonts["act_head"],
            fill=ACCENT_EMERALD,
            anchor="lm",
        )
        draw.text(
            (z3_x0, hdr_y),
            "3×3 CONV (4×)" if is_conv else "MQA HEADS (4×)",
            font=self._fonts["act_head"],
            fill=ACCENT_CYAN_SOFT,
            anchor="lm",
        )

        # 1. Residual h[P] (d=10)
        res_raw = activations.get("player_residual")
        res = (
            np.asarray(res_raw, dtype=np.float32).reshape(-1)
            if res_raw is not None
            else np.zeros(10, dtype=np.float32)
        )
        cell_w = self._rs(43)
        cell_gap = self._rs(3)
        cell_y0 = self._rs(30)
        cell_y1 = h - self._rs(10)
        base_x = self._rs(14)
        for i in range(10):
            v = float(res[i]) if i < res.size else 0.0
            cx0 = base_x + i * (cell_w + cell_gap)
            cx1 = cx0 + cell_w
            cxm = (cx0 + cx1) // 2
            av = abs(v)
            if av < 1e-4:
                fill_c = (16, 16, 20)
                out_c = (34, 34, 40)
                val_c = TEXT_MUTED
            elif i == 6 and v > 0.5:  # is_goal
                fill_c = (56, 46, 14)
                out_c = ACCENT_GOLD
                val_c = ACCENT_GOLD
            elif i in (5, 7) and v > 0.5:  # is_walkable / r
                fill_c = (12, 46, 42)
                out_c = ACCENT_EMERALD
                val_c = ACCENT_EMERALD
            elif i == 8 and v > 0.0:  # wave accumulator v
                fill_c = (12, 45, 62)
                out_c = ACCENT_CYAN
                val_c = ACCENT_CYAN
            elif v > 0.0:
                fill_c = (18, 36, 54)
                out_c = (56, 130, 180)
                val_c = TEXT_PRIMARY
            else:
                fill_c = (34, 24, 58)
                out_c = (112, 82, 200)
                val_c = (196, 181, 253)

            draw.rounded_rectangle(
                (cx0, cell_y0, cx1, cell_y1),
                radius=self._rs(5),
                fill=fill_c,
                outline=out_c,
                width=1,
            )
            draw.text(
                (cxm, cell_y0 + self._rs(13)),
                OVERWORLD_RESIDUAL_LABELS[i],
                font=self._fonts["act_micro"],
                fill=TEXT_SECONDARY,
                anchor="mm",
            )
            draw.text(
                (cxm, cell_y1 - self._rs(15)),
                self._fmt_compact(v),
                font=self._fonts["act_mono"],
                fill=val_c,
                anchor="mm",
            )

        # 2. FFN ReLU Hidden (d=4)
        ffn_raw = activations.get("player_ffn_hidden")
        ffn = (
            np.asarray(ffn_raw, dtype=np.float32).reshape(-1)
            if ffn_raw is not None
            else np.zeros(4, dtype=np.float32)
        )
        fmax = max(1.0, float(np.max(np.abs(ffn[:4])))) if ffn.size >= 4 else 1.0
        fw = self._rs(39)
        fgap = self._rs(7)
        track_top = self._rs(42)
        track_bot = h - self._rs(24)
        track_h = max(8, track_bot - track_top)
        for i in range(4):
            v = float(ffn[i]) if i < ffn.size else 0.0
            fx0 = z2_x0 + i * (fw + fgap)
            fx1 = fx0 + fw
            fxm = (fx0 + fx1) // 2
            active = v > 1e-4
            draw.text(
                (fxm, self._rs(33)),
                self._fmt_compact(v),
                font=self._fonts["act_mono_sm"],
                fill=ACCENT_EMERALD if active else TEXT_MUTED,
                anchor="mm",
            )
            draw.rounded_rectangle(
                (fx0 + self._rs(6), track_top, fx1 - self._rs(6), track_bot),
                radius=self._rs(4),
                fill=(17, 17, 20),
                outline=ACCENT_EMERALD if active else (34, 34, 40),
                width=1,
            )
            if active:
                ratio = min(1.0, max(0.18, v / fmax))
                bh = max(self._rs(4), int(round(track_h * ratio)))
                draw.rounded_rectangle(
                    (fx0 + self._rs(7), track_bot - bh + 1, fx1 - self._rs(7), track_bot - 1),
                    radius=self._rs(3),
                    fill=ACCENT_EMERALD,
                )
            draw.text(
                (fxm, h - self._rs(12)),
                OVERWORLD_FFN_LABELS[i],
                font=self._fonts["act_micro"],
                fill=TEXT_SECONDARY,
                anchor="mm",
            )

        # 3. MQA Heads (4x OOB vs Neighbor)
        oob_raw = activations.get("player_head_oob_weights")
        oob = (
            np.asarray(oob_raw, dtype=np.float32).reshape(-1)
            if oob_raw is not None
            else np.zeros(4, dtype=np.float32)
        )
        hw = self._rs(36)
        hgap = self._rs(5)
        for i in range(4):
            w_oob = float(oob[i]) if i < oob.size else 0.0
            is_oob = w_oob >= 0.5
            hx0 = z3_x0 + i * (hw + hgap)
            hx1 = hx0 + hw
            hxm = (hx0 + hx1) // 2
            if is_oob:
                fill_c = (56, 26, 26)
                out_c = (248, 113, 113)
                txt_c = (252, 165, 165)
                sub_t = "OOB"
            else:
                fill_c = ACCENT_CYAN_BG
                out_c = ACCENT_CYAN
                txt_c = ACCENT_CYAN
                sub_t = "NBR"
            draw.rounded_rectangle(
                (hx0, cell_y0, hx1, cell_y1),
                radius=self._rs(6),
                fill=fill_c,
                outline=out_c,
                width=1,
            )
            draw.text(
                (hxm, cell_y0 + self._rs(16)),
                OVERWORLD_HEAD_LABELS[i],
                font=self._fonts["act_mono_lg"],
                fill=TEXT_PRIMARY if not is_oob else txt_c,
                anchor="mm",
            )
            draw.text(
                (hxm, cell_y1 - self._rs(14)),
                sub_t,
                font=self._fonts["act_micro"],
                fill=txt_c,
                anchor="mm",
            )

        canvas[ry0:ry1, rx0:rx1] = np.asarray(roi)

    def _render_battle_activations(
        self,
        canvas: np.ndarray,
        data: VizFrameData,
        activations: dict[str, Any],
    ) -> None:
        bx0, by0, bx1, by1 = self._battle_act_rect
        total_w = bx1 - bx0
        total_h = by1 - by0
        roi = Image.fromarray(canvas[by0:by1, bx0:bx1])
        draw = ImageDraw.Draw(roi)

        gutter = self._rs(14)
        left_w = self._rs(510)
        right_x0 = left_w + gutter
        right_w = total_w - right_x0
        rad = self._rs(10)
        bw = max(1, self._rs(1.5))

        # -------------------------------------------------------------------
        # LEFT PANEL: 15x15 Gen 1 Type-Chart Weight Matrix (225 params)
        # -------------------------------------------------------------------
        draw.rounded_rectangle(
            (0, 0, left_w - 1, total_h - 1),
            radius=rad,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=bw,
        )

        tc_raw = activations.get("type_chart_weights")
        tc = (
            np.asarray(tc_raw, dtype=np.float32)
            if tc_raw is not None
            else np.zeros((15, 15), dtype=np.float32)
        )
        if tc.shape != (15, 15):
            tc = np.zeros((15, 15), dtype=np.float32)

        enemy_raw = activations.get("enemy_type_vec")
        enemy_vec = (
            np.asarray(enemy_raw, dtype=np.float32).reshape(-1)
            if enemy_raw is not None
            else np.zeros(15, dtype=np.float32)
        )
        enemy_cols = {i for i in range(min(15, enemy_vec.size)) if float(enemy_vec[i]) > 0.5}

        mv_raw = activations.get("move_type_onehot")
        mv_oh = (
            np.asarray(mv_raw, dtype=np.float32)
            if mv_raw is not None
            else np.zeros((4, 15), dtype=np.float32)
        )
        if mv_oh.shape != (4, 15):
            mv_oh = np.zeros((4, 15), dtype=np.float32)
        move_rows = {i for i in range(15) if float(np.max(mv_oh[:, i])) > 0.5}

        eff_raw = activations.get("enemy_type_eff")
        if eff_raw is not None:
            enemy_eff = np.asarray(eff_raw, dtype=np.float32).reshape(-1)
        else:
            enemy_eff = (
                (tc @ enemy_vec[:15]) if enemy_vec.size >= 15 else np.zeros(15, dtype=np.float32)
            )

        # Panel header + active enemy type pill
        draw.text(
            (self._rs(14), self._rs(20)),
            "TYPE_CHART.WEIGHT  (15 × 15 = 225 PARAMS)",
            font=self._fonts["act_head"],
            fill=ACCENT_AMBER,
            anchor="lm",
        )
        if enemy_cols:
            vs_txt = "VS " + " / ".join(GEN1_TYPE_ABBR[c] for c in sorted(enemy_cols))
        else:
            vs_txt = "DEFENDER: —"
        vsw = int(round(draw.textlength(vs_txt, font=self._fonts["act_head"]) + self._rs(16)))
        vsh = self._rs(20)
        vsx1 = left_w - self._rs(12)
        vsx0 = vsx1 - vsw
        draw.rounded_rectangle(
            (vsx0, self._rs(20) - vsh // 2, vsx1, self._rs(20) + vsh // 2),
            radius=self._rs(5),
            fill=ACCENT_AMBER_BG,
            outline=ACCENT_AMBER,
            width=1,
        )
        draw.text(
            ((vsx0 + vsx1) // 2, self._rs(20)),
            vs_txt,
            font=self._fonts["act_head"],
            fill=ACCENT_AMBER,
            anchor="mm",
        )

        # Axis subtitle
        cell = self._rs(29)
        mat_w = 15 * cell
        mat_x0 = self._rs(50)
        mat_y0 = self._rs(70)
        draw.text(
            (mat_x0 + mat_w // 2, self._rs(42)),
            "DEFENDING ENEMY TYPE  (COLUMNS)  →",
            font=self._fonts["act_micro"],
            fill=TEXT_MUTED,
            anchor="mm",
        )

        # Column headers (0..14)
        for c in range(15):
            cxm = mat_x0 + c * cell + cell // 2
            is_ec = c in enemy_cols
            draw.text(
                (cxm, mat_y0 - self._rs(11)),
                GEN1_TYPE_ABBR[c],
                font=self._fonts["act_mono_sm"],
                fill=ACCENT_AMBER if is_ec else TEXT_MUTED,
                anchor="mm",
            )

        # Draw 15x15 matrix cells
        for r in range(15):
            ry_top = mat_y0 + r * cell
            rym = ry_top + cell // 2
            is_mr = r in move_rows
            draw.text(
                (mat_x0 - self._rs(8), rym),
                GEN1_TYPE_ABBR[r],
                font=self._fonts["act_mono_sm"],
                fill=ACCENT_CYAN if is_mr else TEXT_MUTED,
                anchor="rm",
            )
            for c in range(15):
                rx_left = mat_x0 + c * cell
                wval = float(tc[r, c])
                is_ec = c in enemy_cols
                if wval > 0.5:
                    cfill = (16, 185, 129) if (is_mr or is_ec) else (15, 118, 96)
                elif wval < -10.0:
                    cfill = (128, 28, 52) if (is_mr or is_ec) else (62, 20, 32)
                elif wval < -0.5:
                    cfill = (168, 72, 48) if (is_mr or is_ec) else (98, 46, 36)
                else:
                    if is_mr and is_ec:
                        cfill = (44, 56, 74)
                    elif is_mr:
                        cfill = (20, 42, 56)
                    elif is_ec:
                        cfill = (42, 34, 22)
                    else:
                        cfill = (17, 17, 20)

                draw.rectangle(
                    (rx_left + 1, ry_top + 1, rx_left + cell - 2, ry_top + cell - 2), fill=cfill
                )

        # Cyan row outlines for active move types
        for r in sorted(move_rows):
            ry_top = mat_y0 + r * cell
            draw.rectangle(
                (mat_x0, ry_top, mat_x0 + mat_w - 1, ry_top + cell - 1),
                outline=(34, 211, 238),
                width=1,
            )

        # Glowing amber column outlines for active enemy types
        for c in sorted(enemy_cols):
            rx_left = mat_x0 + c * cell
            draw.rectangle(
                (rx_left, mat_y0, rx_left + cell - 1, mat_y0 + mat_w - 1),
                outline=ACCENT_AMBER,
                width=2,
            )

        # Radiant gold/white highlight + multiplier text on active (move_type, enemy_type) intersections
        for r in sorted(move_rows):
            for c in sorted(enemy_cols):
                rx_left = mat_x0 + c * cell
                ry_top = mat_y0 + r * cell
                wval = float(tc[r, c])
                draw.rectangle(
                    (rx_left, ry_top, rx_left + cell - 1, ry_top + cell - 1),
                    outline=ACCENT_GOLD,
                    width=2,
                )
                draw.rectangle(
                    (rx_left + 2, ry_top + 2, rx_left + cell - 3, ry_top + cell - 3),
                    outline=(255, 255, 255),
                    width=1,
                )
                if wval > 0.5:
                    itxt = "+1"
                elif wval < -10.0:
                    itxt = "0×"
                elif wval < -0.5:
                    itxt = "-1"
                else:
                    itxt = "0"
                draw.text(
                    (rx_left + cell // 2, ry_top + cell // 2),
                    itxt,
                    font=self._fonts["act_mono_sm"],
                    fill=(255, 255, 255),
                    anchor="mm",
                )

        # Compact matrix legend strip below matrix
        leg_y = mat_y0 + mat_w + self._rs(18)
        legend_entries = [
            ((16, 185, 129), "2× (+1)"),
            ((17, 17, 20), "1× (0)"),
            ((150, 64, 44), "0.5× (-1)"),
            ((108, 24, 44), "0× (-50)"),
            (ACCENT_GOLD, "Active Hit"),
        ]
        lx = self._rs(18)
        sw = self._rs(11)
        for col, lbl in legend_entries:
            draw.rounded_rectangle(
                (lx, leg_y - sw // 2, lx + sw, leg_y + sw // 2),
                radius=self._rs(2),
                fill=col if lbl != "Active Hit" else (24, 34, 48),
                outline=ACCENT_GOLD if lbl == "Active Hit" else BORDER_SUBTLE,
                width=2 if lbl == "Active Hit" else 1,
            )
            draw.text(
                (lx + sw + self._rs(5), leg_y),
                lbl,
                font=self._fonts["act_micro"],
                fill=TEXT_SECONDARY,
                anchor="lm",
            )
            lx += int(
                round(
                    sw
                    + self._rs(5)
                    + draw.textlength(lbl, font=self._fonts["act_micro"])
                    + self._rs(14)
                )
            )

        # Live stacked matchup summary box (shows e.g. WAT -> 4x SUPER EFFECTIVE!)
        sum_y0 = leg_y + self._rs(16)
        sum_y1 = total_h - self._rs(12)
        draw.rounded_rectangle(
            (self._rs(14), sum_y0, left_w - self._rs(14), sum_y1),
            radius=self._rs(7),
            fill=(16, 22, 30),
            outline=BORDER_DIM,
            width=1,
        )
        draw.text(
            (self._rs(24), sum_y0 + self._rs(16)),
            "STACKED LOG2 MULTIPLIER  (type_chart @ enemy_types)",
            font=self._fonts["act_micro"],
            fill=TEXT_MUTED,
            anchor="lm",
        )
        if move_rows and enemy_cols:
            row_summaries: list[tuple[str, float]] = []
            for r in sorted(move_rows):
                val = float(enemy_eff[r]) if r < enemy_eff.size else 0.0
                row_summaries.append((GEN1_TYPE_ABBR[r], val))
            row_summaries.sort(key=lambda kv: kv[1], reverse=True)
            pill_x = self._rs(24)
            pill_y = sum_y0 + self._rs(48)
            for tname, eval_v in row_summaries[:4]:
                if eval_v <= -10.0:
                    mult_s, pcol, pbg = "0× IMMUNE", (248, 113, 113), (58, 20, 30)
                else:
                    mult = 2.0**eval_v
                    if mult >= 3.5:
                        mult_s, pcol, pbg = f"{mult:.0f}× SUPER", ACCENT_GOLD, (56, 44, 14)
                    elif mult >= 1.5:
                        mult_s, pcol, pbg = f"{mult:.0f}× SUPER", ACCENT_EMERALD, (14, 48, 40)
                    elif mult <= 0.6:
                        mult_s, pcol, pbg = f"{mult:.2g}× RESIST", ACCENT_CORAL, (54, 28, 18)
                    else:
                        mult_s, pcol, pbg = "1× NEUTRAL", TEXT_SECONDARY, (24, 30, 40)
                ptxt = f"{tname}: {eval_v:+.0f} ({mult_s})"
                pw = int(
                    round(draw.textlength(ptxt, font=self._fonts["act_mono_sm"]) + self._rs(16))
                )
                ph = self._rs(24)
                if pill_x + pw > left_w - self._rs(20):
                    break
                draw.rounded_rectangle(
                    (pill_x, pill_y - ph // 2, pill_x + pw, pill_y + ph // 2),
                    radius=self._rs(5),
                    fill=pbg,
                    outline=pcol,
                    width=1,
                )
                draw.text(
                    (pill_x + pw // 2, pill_y),
                    ptxt,
                    font=self._fonts["act_mono_sm"],
                    fill=pcol,
                    anchor="mm",
                )
                pill_x += pw + self._rs(8)
        else:
            draw.text(
                (self._rs(24), sum_y0 + self._rs(48)),
                "Awaiting active move & enemy types...",
                font=self._fonts["act_mono_sm"],
                fill=TEXT_MUTED,
                anchor="lm",
            )

        # -------------------------------------------------------------------
        # RIGHT TOP PANEL: move_fc1 ReLU Neurons (4 moves x 4 neurons, 32 params)
        # -------------------------------------------------------------------
        top_h = self._rs(424)
        draw.rounded_rectangle(
            (right_x0, 0, total_w - 1, top_h - 1),
            radius=rad,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=bw,
        )
        draw.text(
            (right_x0 + self._rs(14), self._rs(20)),
            "MOVE_FC1 ReLU NEURONS  (4 × 4 • 32 PARAMS)",
            font=self._fonts["act_head"],
            fill=ACCENT_AMBER,
            anchor="lm",
        )

        mh_raw = activations.get("move_hidden")
        mh = (
            np.asarray(mh_raw, dtype=np.float32)
            if mh_raw is not None
            else np.zeros((4, 4), dtype=np.float32)
        )
        if mh.shape != (4, 4):
            mh = np.zeros((4, 4), dtype=np.float32)

        move_names = [
            (
                data.action_labels[i]
                if (data.action_labels and i < len(data.action_labels))
                else f"MOVE {i + 1}"
            ).upper()
            for i in range(4)
        ]
        chosen_act = data.chosen_action
        if chosen_act is None and data.logits is not None and np.asarray(data.logits).size > 0:
            chosen_act = int(np.argmax(np.asarray(data.logits)))

        col_x0 = right_x0 + self._rs(104)
        nw = self._rs(52)
        ngap = self._rs(7)
        for j in range(4):
            nxm = col_x0 + j * (nw + ngap) + nw // 2
            draw.text(
                (nxm, self._rs(46)),
                BATTLE_NEURON_LABELS[j],
                font=self._fonts["act_head"],
                fill=TEXT_SECONDARY,
                anchor="mm",
            )
            draw.text(
                (nxm, self._rs(60)),
                BATTLE_NEURON_FC2[j],
                font=self._fonts["act_micro"],
                fill=TEXT_MUTED,
                anchor="mm",
            )

        row_start_y = self._rs(76)
        row_step = self._rs(84)
        nh = self._rs(62)
        dmg_max = max(20.0, float(np.max(mh[:, 0])))

        for i in range(4):
            ry = row_start_y + i * row_step
            rcy = ry + nh // 2
            is_win = chosen_act == i
            if is_win:
                draw.rounded_rectangle(
                    (
                        right_x0 + self._rs(8),
                        ry - self._rs(5),
                        total_w - self._rs(8),
                        ry + nh + self._rs(5),
                    ),
                    radius=self._rs(7),
                    fill=(38, 28, 16),
                    outline=(120, 84, 24),
                    width=1,
                )

            mtxt = move_names[i]
            max_mw = self._rs(84)
            while len(mtxt) > 3 and draw.textlength(mtxt, font=self._fonts["act_mono"]) > max_mw:
                mtxt = mtxt[:-2] + "…"
            draw.text(
                (right_x0 + self._rs(14), rcy - self._rs(7)),
                mtxt,
                font=self._fonts["act_mono"],
                fill=ACCENT_AMBER if is_win else (TEXT_MUTED if mtxt == "---" else TEXT_PRIMARY),
                anchor="lm",
            )
            sub_tag = "SELECTED" if is_win else f"SLOT {i + 1}"
            draw.text(
                (right_x0 + self._rs(14), rcy + self._rs(10)),
                sub_tag,
                font=self._fonts["act_micro"],
                fill=ACCENT_AMBER if is_win else TEXT_MUTED,
                anchor="lm",
            )

            for j in range(4):
                v = float(mh[i, j])
                nx0 = col_x0 + j * (nw + ngap)
                nx1 = nx0 + nw
                active = v > 1e-4
                if not active:
                    nfill = (16, 16, 20)
                    nout = (34, 34, 40)
                    ntxt = TEXT_MUTED
                elif j == 0:  # DMG
                    t = min(1.0, max(0.2, v / dmg_max))
                    if is_win:
                        nfill = (int(40 + 48 * t), int(34 + 34 * t), int(12 + 8 * t))
                        nout = ACCENT_AMBER
                        ntxt = ACCENT_GOLD
                    else:
                        nfill = (int(14 + 12 * t), int(38 + 44 * t), int(38 + 32 * t))
                        nout = ACCENT_EMERALD
                        ntxt = ACCENT_EMERALD
                elif j == 1:  # STAT
                    nfill = ACCENT_CYAN_BG
                    nout = ACCENT_CYAN
                    ntxt = ACCENT_CYAN
                elif j == 2:  # INV (0-PP mask)
                    nfill = (64, 22, 28)
                    nout = (248, 113, 113)
                    ntxt = (252, 165, 165)
                else:  # IMM (0x immunity)
                    nfill = (68, 20, 56)
                    nout = (232, 121, 249)
                    ntxt = (240, 171, 252)

                draw.rounded_rectangle(
                    (nx0, ry, nx1, ry + nh),
                    radius=self._rs(7),
                    fill=nfill,
                    outline=nout,
                    width=max(1, self._rs(1.5)) if active else 1,
                )
                draw.text(
                    ((nx0 + nx1) // 2, rcy),
                    self._fmt_compact(v),
                    font=self._fonts["act_mono_lg"],
                    fill=ntxt,
                    anchor="mm",
                )

        # -------------------------------------------------------------------
        # RIGHT BOTTOM PANEL: heal_fc1 ReLU Gate (2 neurons, 8 params)
        # -------------------------------------------------------------------
        bot_y0 = top_h + gutter
        draw.rounded_rectangle(
            (right_x0, bot_y0, total_w - 1, total_h - 1),
            radius=rad,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=bw,
        )
        draw.text(
            (right_x0 + self._rs(14), bot_y0 + self._rs(20)),
            "HEAL_FC1 ReLU GATE  (8 PARAMS)",
            font=self._fonts["act_head"],
            fill=ACCENT_AMBER,
            anchor="lm",
        )

        hp_ratio = float(np.clip(activations.get("hp_ratio", 1.0), 0.0, 1.0))
        has_potion = bool(activations.get("has_potion", False))
        heal_thresh = float(np.clip(activations.get("heal_threshold", 0.35), 0.05, 0.95))
        hh_raw = activations.get("heal_hidden")
        hh = (
            np.asarray(hh_raw, dtype=np.float32).reshape(-1)
            if hh_raw is not None
            else np.zeros(2, dtype=np.float32)
        )
        h0 = float(hh[0]) if hh.size > 0 else 0.0
        h1 = float(hh[1]) if hh.size > 1 else 0.0
        gate_fired = (h0 - h1) > 1e-4

        # Potion badge
        pot_txt = "POTION: YES" if has_potion else "POTION: NONE"
        pot_col = ACCENT_EMERALD if has_potion else TEXT_MUTED
        pot_bg = (14, 46, 38) if has_potion else (24, 28, 36)
        pw = int(round(draw.textlength(pot_txt, font=self._fonts["act_micro"]) + self._rs(14)))
        ph = self._rs(20)
        px1 = total_w - self._rs(12)
        px0 = px1 - pw
        draw.rounded_rectangle(
            (px0, bot_y0 + self._rs(20) - ph // 2, px1, bot_y0 + self._rs(20) + ph // 2),
            radius=self._rs(5),
            fill=pot_bg,
            outline=pot_col,
            width=1,
        )
        draw.text(
            ((px0 + px1) // 2, bot_y0 + self._rs(20)),
            pot_txt,
            font=self._fonts["act_micro"],
            fill=pot_col,
            anchor="mm",
        )

        # HP Bar + 35% threshold tick
        hp_lbl_y = bot_y0 + self._rs(48)
        hp_col = (
            (248, 113, 113)
            if hp_ratio < heal_thresh
            else (ACCENT_AMBER if hp_ratio < 0.55 else ACCENT_EMERALD)
        )
        draw.text(
            (right_x0 + self._rs(14), hp_lbl_y),
            "ACTIVE MON HP",
            font=self._fonts["act_micro"],
            fill=TEXT_SECONDARY,
            anchor="lm",
        )
        draw.text(
            (total_w - self._rs(14), hp_lbl_y),
            f"{hp_ratio * 100.0:.0f}%",
            font=self._fonts["act_mono_lg"],
            fill=hp_col,
            anchor="rm",
        )

        bar_x0 = right_x0 + self._rs(14)
        bar_x1 = total_w - self._rs(14)
        bar_w = bar_x1 - bar_x0
        bar_y0 = bot_y0 + self._rs(62)
        bar_y1 = bar_y0 + self._rs(22)
        draw.rounded_rectangle(
            (bar_x0, bar_y0, bar_x1, bar_y1),
            radius=self._rs(6),
            fill=(17, 17, 20),
            outline=BORDER_SUBTLE,
            width=1,
        )
        if hp_ratio > 0.0:
            fw_hp = max(self._rs(8), int(round(bar_w * hp_ratio)))
            draw.rounded_rectangle(
                (bar_x0 + 1, bar_y0 + 1, min(bar_x1 - 1, bar_x0 + fw_hp), bar_y1 - 1),
                radius=self._rs(5),
                fill=hp_col,
            )

        # Threshold marker tick at 35%
        tx = bar_x0 + int(round(bar_w * heal_thresh))
        draw.line((tx, bar_y0 - self._rs(3), tx, bar_y1 + self._rs(3)), fill=ACCENT_AMBER, width=2)
        draw.text(
            (tx, bar_y1 + self._rs(12)),
            f"{int(round(heal_thresh * 100))}% THRESH",
            font=self._fonts["act_micro"],
            fill=ACCENT_AMBER,
            anchor="mm",
        )

        # 2 ReLU Neuron Cards: LOW_HP and SAT
        ncard_y0 = bot_y0 + self._rs(112)
        ncard_y1 = total_h - self._rs(38)
        ncard_gap = self._rs(12)
        ncard_w = (right_w - self._rs(28) - ncard_gap) // 2
        for k, (nname, nval, fc2w) in enumerate((("LOW_HP", h0, "+30"), ("SAT", h1, "-30"))):
            nx0 = right_x0 + self._rs(14) + k * (ncard_w + ncard_gap)
            nx1 = nx0 + ncard_w
            nxm = (nx0 + nx1) // 2
            active = nval > 1e-4
            draw.rounded_rectangle(
                (nx0, ncard_y0, nx1, ncard_y1),
                radius=self._rs(7),
                fill=ACCENT_AMBER_BG if active else (16, 16, 20),
                outline=ACCENT_AMBER if active else (34, 34, 40),
                width=max(1, self._rs(1.5)) if active else 1,
            )
            draw.text(
                (nxm, ncard_y0 + self._rs(18)),
                f"{nname}  (×{fc2w})",
                font=self._fonts["act_micro"],
                fill=ACCENT_AMBER if active else TEXT_SECONDARY,
                anchor="mm",
            )
            draw.text(
                (nxm, ncard_y1 - self._rs(24)),
                self._fmt_compact(nval),
                font=self._fonts["footer_val"],
                fill=ACCENT_GOLD if active else TEXT_MUTED,
                anchor="mm",
            )

        # Gate Output Status Strip
        gate_txt = "GATE: TRIGGERED (+30.0 HEAL)" if gate_fired else "GATE: STANDBY (0.0)"
        draw.text(
            (right_x0 + right_w // 2, total_h - self._rs(18)),
            gate_txt,
            font=self._fonts["act_head"],
            fill=ACCENT_AMBER if gate_fired else TEXT_MUTED,
            anchor="mm",
        )

        canvas[by0:by1, bx0:bx1] = np.asarray(roi)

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

        is_battle = "BATTLE" in data.mode.upper()
        has_graph = (not is_battle) and self._has_world_graph(data.world_graph)
        has_ow_act = (not is_battle) and self._has_overworld_activations(data.activations)
        has_episodic = (not is_battle) and self._has_episodic_overlays(data)

        if is_battle and self._has_battle_activations(data.activations):
            cx0, cy0, cx1, cy1 = self._right_inner_clear
            canvas[cy0:cy1, cx0:cx1] = CARD_BG
            self._render_battle_activations(canvas, data, data.activations or {})
        elif has_ow_act and has_graph:
            cx0, cy0, cx1, cy1 = self._right_inner_clear
            canvas[cy0:cy1, cx0:cx1] = CARD_BG
            self._draw_colorbar_and_legend_dynamic(
                canvas,
                cbar_rect=self._cbar_rect_compact_with_graph,
                legend_area=self._grid_area_compact_with_graph,
                legend_y=self._legend_y_compact,
                episodic_mode=has_episodic,
            )
            self._render_bfs_grid(canvas, data, grid_area=self._grid_area_compact_with_graph)
            self._render_world_graph(canvas, data.world_graph or {}, self._graph_rect_compact)
            self._render_overworld_activations(
                canvas, data.activations or {}, param_count=data.param_count
            )
        elif has_ow_act:
            cx0, cy0, cx1, cy1 = self._right_inner_clear
            canvas[cy0:cy1, cx0:cx1] = CARD_BG
            self._draw_colorbar_and_legend_dynamic(canvas, episodic_mode=has_episodic)
            self._render_bfs_grid(canvas, data, grid_area=self._grid_area_compact)
            self._render_overworld_activations(
                canvas, data.activations or {}, param_count=data.param_count
            )
        elif has_graph:
            cx0, cy0, cx1, cy1 = self._right_inner_clear
            canvas[cy0:cy1, cx0:cx1] = CARD_BG
            self._draw_colorbar_and_legend_dynamic(
                canvas,
                cbar_rect=self._cbar_rect_with_graph,
                legend_area=self._grid_area_with_graph,
                legend_y=self._legend_y,
                episodic_mode=has_episodic,
            )
            self._render_bfs_grid(canvas, data, grid_area=self._grid_area_with_graph)
            self._render_world_graph(canvas, data.world_graph or {}, self._graph_rect_full)
        elif has_episodic:
            cx0, cy0, cx1, cy1 = self._right_inner_clear
            canvas[cy0:cy1, cx0:cx1] = CARD_BG
            self._draw_colorbar_and_legend_dynamic(
                canvas,
                cbar_rect=self._cbar_rect,
                legend_area=self._grid_area,
                legend_y=self._legend_y,
                episodic_mode=True,
            )
            self._render_bfs_grid(canvas, data)
        else:
            self._render_bfs_grid(canvas, data)

        self._render_readout_head(canvas, data)

        if self.show_window and not self._window_failed:
            try:
                bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
                cv2.imshow(self._window_name, bgr)
                self._window_opened = True
                code = cv2.waitKey(1) & 0xFF
                if 0 < code < 128 and code != 255:
                    self._pending_key = chr(code).lower()
            except cv2.error as exc:
                self._window_failed = True
                logger.warning(
                    "Disabling live OpenCV window (headless/no display available): %s",
                    exc,
                )

        return canvas

    def poll_key(self) -> str | None:
        """Poll the live OpenCV preview window for a hotkey (e.g. 's' or 'q').

        Cleanly returns ``None`` in headless mode or when ``show_window=False``.
        """
        if not self.show_window or self._window_failed:
            return None
        if self._pending_key is not None:
            key = self._pending_key
            self._pending_key = None
            return key
        if not self._window_opened:
            return None
        try:
            code = cv2.waitKey(1) & 0xFF
            if 0 < code < 128 and code != 255:
                return chr(code).lower()
            return None
        except cv2.error as exc:
            self._window_failed = True
            logger.warning(
                "Disabling live OpenCV key polling (headless/no display available): %s",
                exc,
            )
            return None

    def _ensure_video_writer(self, frame_shape: tuple[int, int]) -> None:
        if self._writer is not None or self.output_video_path is None:
            return
        self.output_video_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frame_shape
        try:
            self._writer = imageio.get_writer(
                str(self.output_video_path),
                fps=self.fps,
                codec="libx264",
                quality=None,
                pixelformat="yuv420p",
                output_params=["-crf", "18", "-movflags", "+faststart"],
                macro_block_size=1,
            )
            self._writer_kind = "imageio"
            self.video_backend = "ffmpeg"
        except Exception as exc:
            logger.warning(
                "imageio-ffmpeg writer unavailable (%s); falling back to OpenCV mp4v.",
                exc,
            )
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(self.output_video_path), fourcc, float(self.fps), (w, h))
            if not writer.isOpened():
                raise RuntimeError(
                    f"Failed to open video writer for {self.output_video_path}"
                ) from exc
            self._writer = writer
            self._writer_kind = "cv2"
            self.video_backend = "opencv"

    _ensure_writer = _ensure_video_writer

    def record_frame(self, frame_rgb: np.ndarray) -> None:
        """Append an RGB frame to the configured MP4 output video."""
        if self.output_video_path is None:
            return
        frame = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        self._ensure_video_writer((frame.shape[0], frame.shape[1]))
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
        """Finalize and close any open video writer or preview window (idempotent)."""
        writer = self._writer
        kind = self._writer_kind
        self._writer = None
        self._writer_kind = None
        if writer is not None:
            try:
                if kind == "imageio":
                    writer.close()
                elif kind == "cv2":
                    writer.release()
            except Exception as exc:
                logger.warning("Error while finalizing video writer: %s", exc)

        self._pending_key = None
        if self._window_opened:
            self._window_opened = False
            try:
                cv2.destroyWindow(self._window_name)
            except cv2.error:
                pass

    def __enter__(self) -> SplitScreenVisualizer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
