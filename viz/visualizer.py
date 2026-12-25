"""Real-time 1080p obsidian-black dashboard and video recorder for the 17-param WaveBrain.

Renders live frames directly from ``WaveBrain`` (17 parameters / 34 bytes fp16,
4,688 bytes persistent ``uint8`` state) with zero legacy model dependencies:
  - Nearest-neighbor Game Boy screen (160x144 -> 640x576)
  - Live Tropical (Max-Plus) Scent Wave heatmap (or 2x2 / 4x1 Battle Menu Wave)
  - Live ``uint8`` Boredom & Surprise memory heatmap + 4.58 KB RAM breakdown
  - Live readout of all 17 frozen ``nn.Parameter`` weights
  - Live 6 raw Game Boy button logits ``[UP, DOWN, LEFT, RIGHT, A, B]``
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from env.ram_map import EnvObservation
from models.wave_brain import (
    BORDER_BASE,
    BUTTON_NAMES,
    EMPTY_SLOT,
    LOCKED_DST,
    LOCKED_MIN,
    MAX_SLOTS,
    UNCROSSED_DST,
    WaveBrain,
    WaveMemory,
    WaveStepOutput,
    encode_wave_obs,
    wave,
)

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
ACCENT_EMERALD_BG = (12, 36, 30)  # #0C241E
ACCENT_BLUE = (59, 130, 246)  # #3B82F6
ACCENT_GOLD = (250, 204, 21)  # #FACC15
ACCENT_VIOLET = (167, 139, 250)  # #A78BFA
ACCENT_RED = (248, 113, 113)  # #F87171

WALL_COLOR = (22, 22, 26)  # #16161A
WALL_HATCH = (34, 34, 40)  # #222228
WALL_BORDER = (38, 38, 44)  # #26262C
UNREACHED_COLOR = (13, 13, 16)  # #0D0D10
FOG_COLOR = (6, 6, 8)  # #060608


def _build_wave_colormap() -> np.ndarray:
    """Build a 256-entry RGB colormap (deep indigo -> electric azure -> cyan -> solar gold)."""
    stops = np.array([0.00, 0.22, 0.46, 0.70, 0.88, 1.00], dtype=np.float32)
    colors = np.array(
        [
            [32, 26, 86],
            [67, 45, 205],
            [8, 135, 212],
            [14, 226, 214],
            [196, 244, 68],
            [255, 224, 72],
        ],
        dtype=np.float32,
    )
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.round(np.interp(t, stops, colors[:, c])), 0, 255).astype(np.uint8)
    return lut


def _build_boredom_colormap() -> np.ndarray:
    """Build a 256-entry RGB colormap for ``uint8`` tile boredom (cool slate -> rose -> amber)."""
    stops = np.array([0.00, 0.08, 0.30, 0.65, 1.00], dtype=np.float32)
    colors = np.array(
        [
            [16, 22, 28],
            [62, 28, 52],
            [158, 38, 68],
            [232, 92, 54],
            [251, 191, 36],
        ],
        dtype=np.float32,
    )
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.round(np.interp(t, stops, colors[:, c])), 0, 255).astype(np.uint8)
    return lut


WAVE_CMAP_LUT = _build_wave_colormap()
BOREDOM_CMAP_LUT = _build_boredom_colormap()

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
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
)
_MONO_REG_CANDIDATES = (
    "/usr/share/fonts/opentype/fira/FiraMono-Regular.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)


def _find_font_path(candidates: tuple[str, ...]) -> str | None:
    for p in candidates:
        if Path(p).is_file():
            return p
    return None


def _load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path is not None:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


# Named labels for all 17 causally active parameters in WaveBrain
_PARAM_GROUPS: tuple[tuple[str, str, tuple[int, int, int], tuple[str, ...]], ...] = (
    ("smell_w", "SMELLS (2)", ACCENT_CYAN, ("w_base", "w_rem")),
    ("wave_w", "WAVE (3)", ACCENT_BLUE, ("step", "hop", "pass")),
    (
        "mem_w",
        "BOREDOM & DECAY (8)",
        ACCENT_CORAL,
        ("vis_b", "surp_b", "push_b", "npc_b", "edge_b", "tile_d", "edge_d", "npc_d"),
    ),
    ("move_w", "BATTLE (2)", ACCENT_AMBER, ("log2p", "stab")),
    ("policy_w", "DIALOGUE (2)", ACCENT_EMERALD, ("hp_th", "dlg_n")),
)


@dataclass(frozen=True)
class WaveDiagnostics:
    """Read-only visualization snapshot derived from ``WaveBrain``, ``obs``, and ``mem``."""

    cur_grid: np.ndarray  # (h, w) uint8: 0=unseen, 1=wall, 2..255=walkable+boredom
    boredom: np.ndarray  # (h, w) uint8
    scent: np.ndarray  # (h, w) float32 tropical wave field
    mode: str
    menu_wave: np.ndarray | None  # (2, 2) or (4, 1) float32 in battle menus
    move_scores: tuple[tuple[str, float, int], ...]
    door_coords: tuple[tuple[int, int, bool], ...]  # (x, y, is_uncrossed)
    npc_coords: tuple[tuple[int, int, int], ...]  # (x, y, boredom)
    visited_maps: int
    known_doors: int
    known_edges: int
    known_npcs: int
    fog_pct: float
    persistent_bytes: int
    scratch_bytes: int
    weight_bytes: int
    param_count: int
    dtype_label: str
    param_values: dict[str, tuple[float, ...]]


@torch.no_grad()
def compute_wave_diagnostics(
    brain: WaveBrain,
    obs: EnvObservation,
    mem: WaveMemory,
) -> WaveDiagnostics:
    """Compute live tropical scent, boredom, and memory telemetry without mutating ``mem``."""
    dev = brain.smell_w.device
    weight_dtype = brain.smell_w.dtype
    # Run read-only visualization wave in float32 on CPU for fast AVX2 rendering (zero mutation to brain/mem)
    dtype = torch.float32 if dev.type == "cpu" else weight_dtype
    ow = encode_wave_obs(obs, dev, dtype)
    h_dim, w_dim = ow.h_dim, ow.w_dim
    ph, pw = h_dim + 2, w_dim + 2

    grid_s = mem.cur_grid[:ph, :pw].detach()
    cur_grid = grid_s[1 : h_dim + 1, 1 : w_dim + 1].cpu().numpy().astype(np.uint8, copy=True)
    boredom = np.where(cur_grid >= 2, cur_grid - 2, 0).astype(np.uint8)
    fog_pct = 100.0 * float((cur_grid > 0).mean()) if cur_grid.size else 0.0

    slot_match = torch.nonzero(mem.slot_map_id == ow.raw_map_id, as_tuple=False)
    mid = int(slot_match[0].item()) if slot_match.numel() > 0 else -1

    # Battle mode classification & unified menu wave (2x2 or 4x1)
    step_cost = brain.wave_w[0].to(dtype)
    scores_t = (1.0 - ow.move_feats[:, 2]) * torch.relu(
        ow.move_feats[:, :2] @ brain.move_w.to(dtype) + 4.0 * step_cost
    )
    move_scores = tuple(
        (
            str(obs.move_names[i]) if i < len(obs.move_names) and obs.move_names[i] else "---",
            float(scores_t[i].float().item()),
            int(obs.move_pps[i]) if i < len(obs.move_pps) else 0,
        )
        for i in range(4)
    )

    menu_wave: np.ndarray | None = None
    if obs.in_battle:
        if obs.battle_main_menu:
            mode = "BATTLE_MAIN_WAVE (2x2)"
            src_m = torch.zeros((1, 1, 2, 2), dtype=dtype, device=dev)
            src_m[0, 0, 0, 0] = 4.0 * step_cost
            menu_wave = (
                wave(src_m, torch.ones_like(src_m), step_cost, iters=2)[0, 0]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
        elif obs.battle_move_menu:
            mode = "BATTLE_MOVE_WAVE (4x1)"
            src_mv = scores_t.view(1, 1, 4, 1)
            menu_wave = (
                wave(src_mv, torch.ones_like(src_mv), step_cost, iters=4)[0, 0]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
        else:
            mode = "BATTLE_TEXT"
    elif obs.dialogue_active:
        mode = "DIALOGUE"
    else:
        mode = "OVERWORLD_WAVE"

    # Reconstruct live 2D Tropical Scent Wave for the active map (read-only)
    doors_out: list[tuple[int, int, bool]] = []
    npcs_out: list[tuple[int, int, int]] = []
    scent_np = np.zeros((h_dim, w_dim), dtype=np.float32)

    if mid >= 0:
        w_base = brain.smell_w[0].to(dtype)
        wall_f, walk_f = (grid_s == 1).to(dtype), (grid_s >= 2).to(dtype)
        bore_f = torch.relu(grid_s.to(dtype) - 2.0) * walk_f
        inside_f = torch.zeros((ph, pw), dtype=dtype, device=dev)
        inside_f[1 : h_dim + 1, 1 : w_dim + 1] = 1.0

        npc_src = torch.zeros((1, 1, ph, pw), dtype=dtype, device=dev)
        all_npc_f = torch.zeros((ph, pw), dtype=dtype, device=dev)
        for i in torch.nonzero(mem.known_npcs[:, 0] == mid, as_tuple=False).flatten().tolist():
            ix, iy = int(mem.known_npcs[i, 2].item()), int(mem.known_npcs[i, 3].item())
            nb = int(mem.known_npcs[i, 4].item())
            if 0 <= ix < w_dim and 0 <= iy < h_dim:
                npcs_out.append((ix, iy, nb))
                all_npc_f[iy + 1, ix + 1] = 1.0
                if ow.is_indoor:
                    alive = torch.relu(w_base - float(nb))
                    if float(alive.item()) > 0.0:
                        npc_src[0, 0, iy + 1, ix + 1] = torch.maximum(
                            npc_src[0, 0, iy + 1, ix + 1], alive
                        )

        coarse_exp = brain._sector_mask(h_dim, w_dim, mem.coarse_seen[mid], dtype, dev)
        frt_scent = torch.zeros((ph, pw), dtype=dtype, device=dev)
        frt_scent[1 : h_dim + 1, 1 : w_dim + 1] = (
            (1.0 - wall_f[1 : h_dim + 1, 1 : w_dim + 1]) * (1.0 - coarse_exp) * w_base
        )

        world_scent = brain._world_scent(mem, mid, dtype, dev)
        door_src = torch.zeros((ph, pw), dtype=dtype, device=dev)
        door_open = torch.zeros((ph, pw), dtype=dtype, device=dev)
        warp_tile = torch.zeros((ph, pw), dtype=dtype, device=dev)
        bdr_slices = (
            ((0, slice(1, w_dim + 1)), 1.0 - wall_f[1, 1 : w_dim + 1]),
            ((h_dim + 1, slice(1, w_dim + 1)), 1.0 - wall_f[h_dim, 1 : w_dim + 1]),
            ((slice(1, h_dim + 1), 0), 1.0 - wall_f[1 : h_dim + 1, 1]),
            ((slice(1, h_dim + 1), w_dim + 1), 1.0 - wall_f[1 : h_dim + 1, w_dim]),
        )
        for i in torch.nonzero(mem.known_doors[:, 0] == mid, as_tuple=False).flatten().tolist():
            dx_c, dy_c, dm = (int(mem.known_doors[i, k].item()) for k in (1, 2, 3))
            if LOCKED_MIN <= dm <= LOCKED_DST:
                continue
            ds = (
                torch.relu(w_base - (float(dy_c) if dx_c >= BORDER_BASE else 0.0))
                if dm == UNCROSSED_DST
                else brain._door_scent(world_scent[dm], brain._edge_cost(mem, mid, dm), dtype)
            )
            if dx_c < BORDER_BASE and dx_c < w_dim and dy_c < h_dim:
                doors_out.append((dx_c, dy_c, dm == UNCROSSED_DST))
                if int(grid_s[dy_c + 1, dx_c + 1].item()) != 1:
                    brain._emit_door_tile(
                        dx_c, dy_c, ds, grid_s, ow, door_src, door_open, warp_tile
                    )
            elif BORDER_BASE <= dx_c <= BORDER_BASE + 3:
                sl_b, ew = bdr_slices[dx_c - BORDER_BASE]
                door_src[sl_b] = torch.maximum(door_src[sl_b], ew * ds)
                door_open[sl_b] = torch.maximum(door_open[sl_b], ew)

        is_p = torch.zeros((ph, pw), dtype=dtype, device=dev)
        is_p[ow.py + 1, ow.px + 1] = 1.0
        _, _, _, scent_pad, _ = brain.spatial_wave(
            npc_src,
            all_npc_f,
            wall_f,
            walk_f,
            inside_f,
            bore_f,
            frt_scent,
            door_src,
            door_open,
            warp_tile,
            is_p,
            ow.py,
            ow.px,
            min(brain.grid_iters, 3 * (h_dim + w_dim)),
        )
        scent_np = scent_pad[1 : h_dim + 1, 1 : w_dim + 1].detach().float().cpu().numpy()

    visited_maps = int(((mem.slot_map_id != EMPTY_SLOT) & ((mem.map_flags & 1) != 0)).sum().item())
    known_doors = int((mem.known_doors[:, 0] != EMPTY_SLOT).sum().item())
    known_edges = int((mem.edges[:, 0] != EMPTY_SLOT).sum().item())
    known_npcs = int((mem.known_npcs[:, 0] != EMPTY_SLOT).sum().item())
    elem_bytes = brain.smell_w.element_size()
    dtype_lbl = "fp16" if weight_dtype == torch.float16 else "fp32"
    param_values = {
        name: tuple(float(v) for v in getattr(brain, name).detach().float().cpu().tolist())
        for name, _, _, _ in _PARAM_GROUPS
    }

    return WaveDiagnostics(
        cur_grid=cur_grid,
        boredom=boredom,
        scent=scent_np,
        mode=mode,
        menu_wave=menu_wave,
        move_scores=move_scores,
        door_coords=tuple(doors_out),
        npc_coords=tuple(npcs_out),
        visited_maps=visited_maps,
        known_doors=known_doors,
        known_edges=known_edges,
        known_npcs=known_npcs,
        fog_pct=fog_pct,
        persistent_bytes=mem.nbytes(),
        scratch_bytes=brain.scratch_nbytes(h_dim, w_dim, elem_bytes=elem_bytes),
        weight_bytes=brain.weight_nbytes(),
        param_count=brain.parameter_count(),
        dtype_label=dtype_lbl,
        param_values=param_values,
    )


def _fmt_param(val: float) -> str:
    if abs(val - round(val)) < 1e-4:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _render_grid_panel(
    grid_rgb: np.ndarray,
    box_w: int,
    box_h: int,
) -> tuple[np.ndarray, int, int, int]:
    """Scale a ``(h, w, 3)`` tile grid with crisp nearest-neighbor square tiles centered in box."""
    gh, gw = grid_rgb.shape[:2]
    tile = max(1, min(box_w // max(1, gw), box_h // max(1, gh)))
    rw, rh = gw * tile, gh * tile
    ox = (box_w - rw) // 2
    oy = (box_h - rh) // 2
    scaled = cv2.resize(grid_rgb, (rw, rh), interpolation=cv2.INTER_NEAREST)
    return scaled, ox, oy, tile


class WaveDashboardRenderer:
    """1080p Antigravity Obsidian-Black dashboard & MP4 recorder for ``WaveBrain``."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        output_video_path: str | Path | None = None,
        *,
        auto_record: bool = True,
        title: str = "TROPICAL VALUE ITERATION  //  POKÉMON RED",
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.output_video_path = Path(output_video_path) if output_video_path is not None else None
        self.auto_record = bool(auto_record)
        self.title = str(title)

        self._default_brain: WaveBrain | None = None
        self._writer: Any = None
        self._cv_writer: cv2.VideoWriter | None = None

        self._sb_path = _find_font_path(_SANS_BOLD_CANDIDATES)
        self._sr_path = _find_font_path(_SANS_REG_CANDIDATES)
        self._mb_path = _find_font_path(_MONO_BOLD_CANDIDATES)
        self._mr_path = _find_font_path(_MONO_REG_CANDIDATES)
        self._fonts: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        self._base_canvas = self._build_static_canvas()

    def _font(self, style: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        key = (style, size)
        if key not in self._fonts:
            path = {
                "sb": self._sb_path,
                "sr": self._sr_path,
                "mb": self._mb_path,
                "mr": self._mr_path,
            }.get(style)
            self._fonts[key] = _load_font(path, size)
        return self._fonts[key]

    def _build_static_canvas(self) -> np.ndarray:
        """Pre-render static 1920x1080 obsidian card frames once for <10ms per-frame updates."""
        img = Image.new("RGB", (1920, 1080), BG_DARK)
        draw = ImageDraw.Draw(img)

        # Header bar
        draw.rounded_rectangle(
            (24, 16, 1896, 86), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
        )
        draw.line((36, 16, 290, 16), fill=ACCENT_CYAN, width=3)
        parts = self.title.split("//", 1)
        tx = 46
        draw.text(
            (tx, 51), parts[0].strip(), font=self._font("sb", 23), fill=TEXT_PRIMARY, anchor="lm"
        )
        if len(parts) == 2:
            w0 = draw.textlength(parts[0].strip(), font=self._font("sb", 23))
            draw.text(
                (tx + w0 + 12, 51), "//", font=self._font("sb", 23), fill=ACCENT_CYAN, anchor="lm"
            )
            w1 = draw.textlength("//", font=self._font("sb", 23))
            draw.text(
                (tx + w0 + 24 + w1, 51),
                parts[1].strip(),
                font=self._font("sb", 23),
                fill=TEXT_PRIMARY,
                anchor="lm",
            )

        # Left column cards: Game Boy screen, Telemetry, 6 Raw Buttons
        draw.rounded_rectangle(
            (24, 102, 712, 718), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
        )
        draw.ellipse((42, 118, 50, 126), fill=ACCENT_EMERALD)
        draw.text(
            (58, 122),
            "LIVE GAME BOY EMULATOR",
            font=self._font("mb", 13),
            fill=TEXT_SECONDARY,
            anchor="lm",
        )
        draw.text(
            (694, 122),
            "160x144 • NEAREST-NEIGHBOR",
            font=self._font("mr", 12),
            fill=TEXT_MUTED,
            anchor="rm",
        )
        draw.rounded_rectangle(
            (40, 134, 696, 714), radius=8, fill=(4, 4, 6), outline=BORDER_DIM, width=1
        )

        draw.rounded_rectangle(
            (24, 732, 712, 848), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
        )
        draw.rounded_rectangle(
            (24, 862, 712, 1056), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
        )
        draw.text(
            (44, 884),
            "RAW GAME BOY BUTTONS  (0 MACROS)",
            font=self._font("mb", 13),
            fill=ACCENT_CYAN,
            anchor="lm",
        )

        # Right top dual spatial cards: Tropical Scent Wave | uint8 Boredom Memory
        draw.rounded_rectangle(
            (728, 102, 1304, 718), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
        )
        draw.rounded_rectangle(
            (1320, 102, 1896, 718), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
        )
        draw.ellipse((1338, 118, 1346, 126), fill=ACCENT_CORAL)
        draw.text(
            (1354, 122),
            "UINT8 BOREDOM & SURPRISE MEMORY",
            font=self._font("mb", 13),
            fill=TEXT_PRIMARY,
            anchor="lm",
        )

        # Right bottom card: All 17 Hand-Set Weights
        draw.rounded_rectangle(
            (728, 732, 1896, 1056), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=1
        )
        draw.ellipse((746, 750, 754, 758), fill=ACCENT_GOLD)
        draw.text(
            (762, 754),
            "ALL 17 HAND-SET WEIGHTS  •  0 BUFFERS  •  0 GRADIENT STEPS",
            font=self._font("mb", 13),
            fill=TEXT_PRIMARY,
            anchor="lm",
        )
        return np.array(img, dtype=np.uint8)

    def _draw_header_pills(self, draw: ImageDraw.ImageDraw, diag: WaveDiagnostics) -> None:
        is_btl = diag.mode.startswith("BATTLE")
        is_dlg = diag.mode == "DIALOGUE"
        mode_col = ACCENT_AMBER if is_btl else (ACCENT_EMERALD if is_dlg else ACCENT_CYAN)
        mode_bg = ACCENT_AMBER_BG if is_btl else (ACCENT_EMERALD_BG if is_dlg else ACCENT_CYAN_BG)

        pills = [
            (diag.mode, mode_col, mode_bg, True),
            (
                f"PARAMS: {diag.param_count} ({diag.weight_bytes} B {diag.dtype_label})",
                ACCENT_GOLD,
                CARD_INNER,
                False,
            ),
            (
                f"STATE: {diag.persistent_bytes / 1024:.2f} KB (< 8 KB GB)",
                ACCENT_CYAN,
                CARD_INNER,
                False,
            ),
            ("GRAD STEPS: 0", ACCENT_EMERALD, CARD_INNER, False),
        ]
        rx = 1882
        fnt = self._font("mb", 13)
        for text, col, bg, has_dot in reversed(pills):
            tw = int(draw.textlength(text, font=fnt))
            pw = tw + (36 if has_dot else 24)
            x0, x1 = rx - pw, rx
            draw.rounded_rectangle(
                (x0, 34, x1, 68),
                radius=8,
                fill=bg,
                outline=col if has_dot else BORDER_SUBTLE,
                width=1,
            )
            if has_dot:
                draw.ellipse((x0 + 11, 47, x0 + 19, 55), fill=col)
                draw.text((x0 + 26, 51), text, font=fnt, fill=TEXT_PRIMARY, anchor="lm")
            else:
                draw.text((x0 + pw // 2, 51), text, font=fnt, fill=col, anchor="mm")
            rx = x0 - 10

    def _draw_battle_menu_panel(
        self,
        draw: ImageDraw.ImageDraw,
        obs: EnvObservation,
        diag: WaveDiagnostics,
    ) -> None:
        """Render the unified 2x2 Main Menu or 4x1 Move Menu wave inside the left spatial card."""
        px0, py0, px1, py1 = 728, 102, 1304, 718
        assert diag.menu_wave is not None
        draw.ellipse((px0 + 18, py0 + 16, px0 + 26, py0 + 24), fill=ACCENT_AMBER)
        draw.text(
            (px0 + 34, py0 + 20),
            f"UNIFIED MENU WAVE  ({diag.mode})",
            font=self._font("mb", 13),
            fill=ACCENT_AMBER,
            anchor="lm",
        )
        draw.text(
            (px1 - 18, py0 + 20),
            "SAME wave() OPERATOR",
            font=self._font("mr", 12),
            fill=TEXT_MUTED,
            anchor="rm",
        )
        mw = diag.menu_wave
        mh, mc = mw.shape
        vmax = max(1e-3, float(mw.max()))
        if (mh, mc) == (2, 2):
            labels = (("FIGHT", "PKMN"), ("ITEM", "RUN"))
            cw, ch = 220, 128
            gx0 = px0 + (px1 - px0 - 2 * cw - 16) // 2
            gy0 = py0 + 72
            for r in range(2):
                for c in range(2):
                    val = float(mw[r, c])
                    frac = min(1.0, max(0.0, val / vmax))
                    lut_c = tuple(int(v) for v in WAVE_CMAP_LUT[int(frac * 255)])
                    is_cur = (r == obs.battle_menu_row) and (c == obs.battle_menu_col)
                    x0 = gx0 + c * (cw + 16)
                    y0 = gy0 + r * (ch + 16)
                    draw.rounded_rectangle(
                        (x0, y0, x0 + cw, y0 + ch),
                        radius=10,
                        fill=CARD_INNER,
                        outline=ACCENT_GOLD if is_cur else lut_c,
                        width=3 if is_cur else 2,
                    )
                    draw.text(
                        (x0 + 18, y0 + 28),
                        labels[r][c],
                        font=self._font("mb", 20),
                        fill=TEXT_PRIMARY,
                        anchor="lm",
                    )
                    draw.text(
                        (x0 + 18, y0 + 68),
                        f"wave = {val:.2f}",
                        font=self._font("mr", 15),
                        fill=lut_c,
                        anchor="lm",
                    )
                    if is_cur:
                        draw.text(
                            (x0 + cw - 16, y0 + 28),
                            "CURSOR",
                            font=self._font("mb", 12),
                            fill=ACCENT_GOLD,
                            anchor="rm",
                        )
        else:
            cw, ch = 496, 68
            gx0 = px0 + (px1 - px0 - cw) // 2
            gy0 = py0 + 60
            for r in range(4):
                val = float(mw[r, 0])
                frac = min(1.0, max(0.0, val / vmax))
                lut_c = tuple(int(v) for v in WAVE_CMAP_LUT[int(frac * 255)])
                is_cur = r == obs.battle_move_cursor
                mname, mscore, mpp = diag.move_scores[r]
                y0 = gy0 + r * (ch + 12)
                draw.rounded_rectangle(
                    (gx0, y0, gx0 + cw, y0 + ch),
                    radius=9,
                    fill=CARD_INNER,
                    outline=ACCENT_GOLD if is_cur else lut_c,
                    width=3 if is_cur else 1,
                )
                draw.text(
                    (gx0 + 18, y0 + 24),
                    f"{r + 1}. {mname}",
                    font=self._font("mb", 17),
                    fill=TEXT_PRIMARY,
                    anchor="lm",
                )
                draw.text(
                    (gx0 + 18, y0 + 48),
                    f"wave={val:.2f} • score={mscore:.2f} • PP={mpp}",
                    font=self._font("mr", 13),
                    fill=lut_c if mpp > 0 else TEXT_MUTED,
                    anchor="lm",
                )
                if is_cur:
                    draw.text(
                        (gx0 + cw - 18, y0 + 34),
                        "◄ CURSOR",
                        font=self._font("mb", 13),
                        fill=ACCENT_GOLD,
                        anchor="rm",
                    )

        ry0 = py0 + 392
        draw.rounded_rectangle(
            (px0 + 20, ry0, px1 - 20, py1 - 18),
            radius=10,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=1,
        )
        draw.text(
            (px0 + 36, ry0 + 24),
            "2-PARAM MOVE SCORER  (ROM 0x38000 • 0 TYPE CHART)",
            font=self._font("mb", 12),
            fill=ACCENT_AMBER,
            anchor="lm",
        )
        best_sc = max((s for _, s, _ in diag.move_scores), default=1.0)
        best_sc = max(best_sc, 1.0)
        for i, (mn, sc, pp) in enumerate(diag.move_scores):
            my = ry0 + 54 + i * 36
            draw.text(
                (px0 + 36, my + 8),
                mn[:11],
                font=self._font("mb", 13),
                fill=TEXT_PRIMARY if pp > 0 else TEXT_MUTED,
                anchor="lm",
            )
            bx0, bx1 = px0 + 172, px1 - 110
            draw.rounded_rectangle((bx0, my, bx1, my + 16), radius=4, fill=(20, 20, 26))
            if sc > 0.0:
                fw = max(6, int(round((bx1 - bx0) * min(1.0, sc / best_sc))))
                draw.rounded_rectangle(
                    (bx0, my, bx0 + fw, my + 16),
                    radius=4,
                    fill=ACCENT_AMBER if sc >= best_sc - 1e-3 else ACCENT_CYAN,
                )
            draw.text(
                (px1 - 36, my + 8),
                f"{sc:5.2f}" if pp > 0 else "0 PP",
                font=self._font("mr", 13),
                fill=TEXT_SECONDARY,
                anchor="rm",
            )

    def _draw_telemetry_and_buttons(
        self,
        draw: ImageDraw.ImageDraw,
        obs: EnvObservation,
        out: WaveStepOutput,
        diag: WaveDiagnostics,
        step: int,
    ) -> None:
        # Telemetry strip (24, 732, 712, 848)
        # wBattleMon (obs.player_hp) stays stale in overworld after blackout+heal; use party[0] outside battle
        if not obs.in_battle and obs.party:
            hp_cur = int(obs.party[0].hp)
            hp_max = int(obs.party[0].max_hp)
        else:
            hp_cur = int(obs.player_hp)
            hp_max = int(obs.player_max_hp)
        items = (
            ("MAP", obs.map_name.upper()[:18], TEXT_PRIMARY),
            ("POS", f"({obs.player_x}, {obs.player_y})", ACCENT_CYAN),
            (
                "HP",
                f"{hp_cur}/{hp_max}",
                ACCENT_EMERALD if obs.party_hp_ratio > 0.5 else ACCENT_CORAL,
            ),
            (
                "BADGES",
                f"{obs.badge_count} / 8",
                ACCENT_GOLD if obs.badge_count else TEXT_SECONDARY,
            ),
            ("STEP", f"{step:,}", TEXT_PRIMARY),
        )
        col_x = (44, 248, 366, 488, 594)
        for (lbl, val, col), x in zip(items, col_x, strict=True):
            draw.text((x, 756), lbl, font=self._font("mb", 11), fill=TEXT_MUTED, anchor="lm")
            draw.text((x, 782), val, font=self._font("mb", 18), fill=col, anchor="lm")
        draw.line((44, 804, 692, 804), fill=BORDER_DIM, width=1)
        draw.text(
            (44, 826),
            f"MAPS {diag.visited_maps}/{MAX_SLOTS}  •  FOG {diag.fog_pct:.0f}%  •  PARTY {obs.party_count}  •  DESTINATION-BLIND",
            font=self._font("mr", 13),
            fill=TEXT_SECONDARY,
            anchor="lm",
        )

        # 6 Raw Game Boy Button Bars (24, 862, 712, 1056)
        logits = [float(v) for v in out.button_logits.detach().float().cpu().tolist()]
        chosen = int(out.button)
        draw.text(
            (694, 884),
            f"ARGMAX: {out.button_name}",
            font=self._font("mb", 13),
            fill=ACCENT_GOLD,
            anchor="rm",
        )
        max_abs = max((abs(v) for v in logits), default=1.0)
        max_abs = max(max_abs, 1.0)
        for i, bname in enumerate(BUTTON_NAMES):
            row = i % 3
            col_i = i // 3
            bx0 = 44 + col_i * 334
            by0 = 908 + row * 46
            is_win = i == chosen
            val = logits[i] if i < len(logits) else 0.0
            draw.rounded_rectangle(
                (bx0, by0, bx0 + 314, by0 + 36),
                radius=7,
                fill=ACCENT_CYAN_BG if is_win else CARD_INNER,
                outline=ACCENT_CYAN if is_win else BORDER_DIM,
                width=2 if is_win else 1,
            )
            draw.text(
                (bx0 + 12, by0 + 18),
                bname,
                font=self._font("mb", 13),
                fill=ACCENT_GOLD if is_win else TEXT_PRIMARY,
                anchor="lm",
            )
            bar_x0, bar_x1 = bx0 + 78, bx0 + 236
            draw.rounded_rectangle(
                (bar_x0, by0 + 12, bar_x1, by0 + 24), radius=3, fill=(20, 20, 26)
            )
            if val > 0.0:
                fw = max(4, int(round((bar_x1 - bar_x0) * min(1.0, val / max_abs))))
                draw.rounded_rectangle(
                    (bar_x0, by0 + 12, bar_x0 + fw, by0 + 24),
                    radius=3,
                    fill=ACCENT_GOLD if is_win else ACCENT_CYAN,
                )
            draw.text(
                (bx0 + 302, by0 + 18),
                f"{val:+.1f}",
                font=self._font("mr", 12),
                fill=TEXT_PRIMARY if is_win else TEXT_MUTED,
                anchor="rm",
            )

    def _draw_17_params_panel(self, draw: ImageDraw.ImageDraw, diag: WaveDiagnostics) -> None:
        # Bottom right card: (728, 732, 1896, 1056)
        draw.text(
            (1878, 754),
            f"{diag.param_count} SCALARS • {diag.weight_bytes} BYTES ({diag.dtype_label.upper()})",
            font=self._font("mb", 13),
            fill=ACCENT_GOLD,
            anchor="rm",
        )

        # Row 1: smell_w (2), wave_w (3), move_w (2), policy_w (2) = 9 params (fits cleanly in 746..1878)
        row1_groups = (_PARAM_GROUPS[0], _PARAM_GROUPS[1], _PARAM_GROUPS[3], _PARAM_GROUPS[4])
        gx = 746
        y1 = 778
        cw = 104
        cgap = 8
        for gname, gtitle, gcol, labels in row1_groups:
            vals = diag.param_values[gname]
            gw = len(vals) * cw + (len(vals) - 1) * cgap + 24
            draw.rounded_rectangle(
                (gx, y1, gx + gw, y1 + 114), radius=10, fill=CARD_INNER, outline=BORDER_DIM, width=1
            )
            draw.text((gx + 12, y1 + 20), gtitle, font=self._font("mb", 12), fill=gcol, anchor="lm")
            for i, (lbl, val) in enumerate(zip(labels, vals, strict=True)):
                cx0 = gx + 12 + i * (cw + cgap)
                draw.rounded_rectangle(
                    (cx0, y1 + 38, cx0 + cw, y1 + 102),
                    radius=7,
                    fill=CARD_BG,
                    outline=gcol,
                    width=1,
                )
                draw.text(
                    (cx0 + cw // 2, y1 + 56),
                    lbl,
                    font=self._font("mr", 12),
                    fill=TEXT_SECONDARY,
                    anchor="mm",
                )
                draw.text(
                    (cx0 + cw // 2, y1 + 82),
                    _fmt_param(val),
                    font=self._font("mb", 19),
                    fill=TEXT_PRIMARY,
                    anchor="mm",
                )
            gx += gw + 13

        # Row 2: mem_w (8 params spanning full width)
        gname, gtitle, gcol, labels = _PARAM_GROUPS[2]
        vals = diag.param_values[gname]
        y2 = 906
        draw.rounded_rectangle(
            (746, y2, 1878, y2 + 132), radius=10, fill=CARD_INNER, outline=BORDER_DIM, width=1
        )
        draw.text((760, y2 + 22), gtitle, font=self._font("mb", 12), fill=gcol, anchor="lm")
        draw.text(
            (1864, y2 + 22),
            "INTEGER-TICK UINT8 DECAY • BIT-EXACT FP32 == FP16",
            font=self._font("mr", 12),
            fill=TEXT_MUTED,
            anchor="rm",
        )
        cw = 128
        gap = 12
        for i, (lbl, val) in enumerate(zip(labels, vals, strict=True)):
            cx0 = 760 + i * (cw + gap)
            draw.rounded_rectangle(
                (cx0, y2 + 42, cx0 + cw, y2 + 116), radius=7, fill=CARD_BG, outline=gcol, width=1
            )
            draw.text(
                (cx0 + cw // 2, y2 + 62),
                lbl,
                font=self._font("mr", 13),
                fill=TEXT_SECONDARY,
                anchor="mm",
            )
            draw.text(
                (cx0 + cw // 2, y2 + 94),
                _fmt_param(val),
                font=self._font("mb", 21),
                fill=TEXT_PRIMARY,
                anchor="mm",
            )

    def render_frame(
        self,
        gb_frame: np.ndarray,
        obs: EnvObservation,
        out: WaveStepOutput,
        mem: WaveMemory,
        *,
        step: int = 0,
        brain: WaveBrain | None = None,
    ) -> np.ndarray:
        """Render a crisp 1080p RGB frame for one ``WaveBrain`` step (and auto-record if enabled)."""
        if brain is None:
            if self._default_brain is None:
                self._default_brain = WaveBrain()
            brain = self._default_brain

        diag = compute_wave_diagnostics(brain, obs, mem)
        canvas = self._base_canvas.copy()

        # Blit exact 4x integer nearest-neighbor Game Boy screen (160x144 -> 640x576)
        gb_arr = np.asarray(gb_frame, dtype=np.uint8)
        if gb_arr.ndim == 3 and gb_arr.shape[2] == 4:
            gb_arr = gb_arr[:, :, :3]
        gb_up = cv2.resize(gb_arr, (640, 576), interpolation=cv2.INTER_NEAREST)
        canvas[136 : 136 + 576, 48 : 48 + 640] = gb_up

        # Blit heatmaps directly onto numpy buffer, then render all crisp PIL text/vectors in ONE pass
        scent_meta = self._blit_heatmaps(canvas, diag)
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        self._draw_header_pills(draw, diag)
        self._draw_telemetry_and_buttons(draw, obs, out, diag, step)
        self._draw_17_params_panel(draw, diag)
        self._draw_map_overlays(draw, obs, out, diag, scent_meta)
        final_arr = np.asarray(img, dtype=np.uint8).copy()

        if (self.width, self.height) != (1920, 1080):
            final_arr = cv2.resize(
                final_arr, (self.width, self.height), interpolation=cv2.INTER_AREA
            )

        if self.auto_record and self.output_video_path is not None:
            self.record_frame(final_arr)
        return final_arr

    def _blit_heatmaps(
        self,
        frame: np.ndarray,
        diag: WaveDiagnostics,
    ) -> tuple[tuple[int, int, int, int, int] | None, tuple[int, int, int, int, int]]:
        """Blit overworld scent & boredom heatmaps directly into ``frame`` via vectorized NumPy."""
        gh, gw = diag.cur_grid.shape
        scent_meta: tuple[int, int, int, int, int] | None = None
        if diag.menu_wave is None:
            px0, py0, px1, py1 = 728, 102, 1304, 718
            rgb = np.empty((gh, gw, 3), dtype=np.uint8)
            rgb[:, :] = FOG_COLOR
            rgb[diag.cur_grid == 1] = WALL_COLOR
            rgb[diag.cur_grid >= 2] = UNREACHED_COLOR
            pos = diag.scent > 1e-3
            if np.any(pos):
                vmax = float(diag.scent[pos].max())
                vmin = float(diag.scent[pos].min())
                span = max(3.0, vmax - vmin)
                lo = vmax - span
                norm = np.clip(((diag.scent - lo) / span) * 255.0, 0, 255).astype(np.uint8)
                rgb[pos] = WAVE_CMAP_LUT[norm[pos]]
                fog_pos = pos & (diag.cur_grid == 0)
                if np.any(fog_pos):
                    rgb[fog_pos] = (rgb[fog_pos].astype(np.uint16) * 42 // 100).astype(np.uint8)
            inner_x0, inner_y0, inner_w, inner_h = (
                px0 + 18,
                py0 + 44,
                (px1 - px0) - 36,
                (py1 - py0) - 94,
            )
            scaled, ox, oy, tile = _render_grid_panel(rgb, inner_w, inner_h)
            ax0, ay0 = inner_x0 + ox, inner_y0 + oy
            frame[ay0 : ay0 + scaled.shape[0], ax0 : ax0 + scaled.shape[1]] = scaled
            scent_meta = (ax0, ay0, scaled.shape[1], scaled.shape[0], tile)

        bx0, by0, bx1, by1 = 1320, 102, 1896, 718
        brgb = np.empty((gh, gw, 3), dtype=np.uint8)
        brgb[:, :] = FOG_COLOR
        brgb[diag.cur_grid == 1] = WALL_COLOR
        walk = diag.cur_grid >= 2
        if np.any(walk):
            b_max = max(16.0, float(diag.boredom[walk].max()))
            b_idx = np.clip(
                np.sqrt(diag.boredom.astype(np.float32) / b_max) * 255.0, 0, 255
            ).astype(np.uint8)
            brgb[walk] = BOREDOM_CMAP_LUT[b_idx[walk]]
        b_ix0, b_iy0, b_iw, b_ih = bx0 + 18, by0 + 44, (bx1 - bx0) - 36, (by1 - by0) - 118
        b_scaled, box, boy, btile = _render_grid_panel(brgb, b_iw, b_ih)
        b_ax0, b_ay0 = b_ix0 + box, b_iy0 + boy
        frame[b_ay0 : b_ay0 + b_scaled.shape[0], b_ax0 : b_ax0 + b_scaled.shape[1]] = b_scaled
        boredom_meta = (b_ax0, b_ay0, b_scaled.shape[1], b_scaled.shape[0], btile)
        return scent_meta, boredom_meta

    def _draw_map_overlays(
        self,
        draw: ImageDraw.ImageDraw,
        obs: EnvObservation,
        out: WaveStepOutput,
        diag: WaveDiagnostics,
        meta: tuple[tuple[int, int, int, int, int] | None, tuple[int, int, int, int, int]],
    ) -> None:
        """Draw crisp vector borders, markers, legends, or battle menu waves in one PIL pass."""
        scent_meta, (b_ax0, b_ay0, b_sw, b_sh, btile) = meta
        gh, gw = diag.cur_grid.shape

        if diag.menu_wave is not None:
            self._draw_battle_menu_panel(draw, obs, diag)
        else:
            assert scent_meta is not None
            ax0, ay0, sw, sh, tile = scent_meta
            px0, py0, px1, py1 = 728, 102, 1304, 718
            draw.ellipse((px0 + 18, py0 + 16, px0 + 26, py0 + 24), fill=ACCENT_CYAN)
            draw.text(
                (px0 + 34, py0 + 20),
                "TROPICAL SCENT WAVE  (MAX-PLUS)",
                font=self._font("mb", 13),
                fill=TEXT_PRIMARY,
                anchor="lm",
            )
            if obs.in_battle:
                wave_hdr_txt = "BATTLE TEXT  •  PRESS A/B"
                wave_hdr_col = ACCENT_AMBER
            else:
                live_peak = max(
                    float(out.peak_scent),
                    float(diag.scent.max()) if diag.scent.size else 0.0,
                )
                wave_hdr_txt = f"PEAK {live_peak:.1f}  •  0-PARAM wave()"
                wave_hdr_col = ACCENT_CYAN
            draw.text(
                (px1 - 18, py0 + 20),
                wave_hdr_txt,
                font=self._font("mr", 12),
                fill=wave_hdr_col,
                anchor="rm",
            )
            draw.rectangle((ax0 - 1, ay0 - 1, ax0 + sw, ay0 + sh), outline=BORDER_SUBTLE, width=1)
            for dx, dy, is_unc in diag.door_coords:
                cx, cy = ax0 + dx * tile + tile // 2, ay0 + dy * tile + tile // 2
                r = max(3, tile // 3)
                draw.rectangle(
                    (cx - r, cy - r, cx + r, cy + r),
                    outline=ACCENT_GOLD if is_unc else ACCENT_VIOLET,
                    width=2,
                )
            for nx, ny, nb in diag.npc_coords:
                cx, cy = ax0 + nx * tile + tile // 2, ay0 + ny * tile + tile // 2
                r = max(3, tile // 3)
                draw.ellipse(
                    (cx - r, cy - r, cx + r, cy + r),
                    fill=ACCENT_EMERALD if nb < 180 else TEXT_MUTED,
                    outline=BG_DARK,
                    width=1,
                )
            px_c, py_c = (
                max(0, min(gw - 1, int(obs.player_x))),
                max(0, min(gh - 1, int(obs.player_y))),
            )
            pcx, pcy = ax0 + px_c * tile + tile // 2, ay0 + py_c * tile + tile // 2
            pr = max(5, min(11, tile // 2 + 1))
            draw.ellipse(
                (pcx - pr, pcy - pr, pcx + pr, pcy + pr),
                fill=ACCENT_BLUE,
                outline=TEXT_PRIMARY,
                width=2,
            )

            ly = py1 - 24
            draw.text(
                (px0 + 22, ly), "LOW", font=self._font("mr", 11), fill=TEXT_MUTED, anchor="lm"
            )
            for bi in range(44):
                cx = px0 + 54 + bi * 3
                c = tuple(int(v) for v in WAVE_CMAP_LUT[int(bi * 255 / 43)])
                draw.rectangle((cx, ly - 5, cx + 2, ly + 5), fill=c)
            draw.text(
                (px0 + 194, ly), "PEAK", font=self._font("mr", 11), fill=ACCENT_GOLD, anchor="lm"
            )
            draw.text(
                (px1 - 22, ly),
                "● PLAYER  □ DOOR  ● NPC",
                font=self._font("mr", 11),
                fill=TEXT_SECONDARY,
                anchor="rm",
            )

        bx0, by0, bx1, by1 = 1320, 102, 1896, 718
        max_b = int(diag.boredom.max()) if diag.boredom.size else 0
        draw.text(
            (bx1 - 18, by0 + 20),
            f"MAX {max_b}/253  •  FOG {diag.fog_pct:.0f}%",
            font=self._font("mr", 12),
            fill=ACCENT_CORAL,
            anchor="rm",
        )
        draw.rectangle(
            (b_ax0 - 1, b_ay0 - 1, b_ax0 + b_sw, b_ay0 + b_sh), outline=BORDER_SUBTLE, width=1
        )
        px_c, py_c = max(0, min(gw - 1, int(obs.player_x))), max(0, min(gh - 1, int(obs.player_y)))
        bpcx, bpcy = b_ax0 + px_c * btile + btile // 2, b_ay0 + py_c * btile + btile // 2
        bpr = max(5, min(11, btile // 2 + 1))
        draw.ellipse(
            (bpcx - bpr, bpcy - bpr, bpcx + bpr, bpcy + bpr),
            fill=ACCENT_CYAN,
            outline=TEXT_PRIMARY,
            width=2,
        )

        ry0 = by1 - 58
        draw.rounded_rectangle(
            (bx0 + 18, ry0, bx1 - 18, by1 - 14),
            radius=8,
            fill=CARD_INNER,
            outline=BORDER_DIM,
            width=1,
        )
        draw.text(
            (bx0 + 30, ry0 + 14),
            f"PERSISTENT STATE: {diag.persistent_bytes:,} B ({diag.persistent_bytes / 1024:.2f} KB)  •  SCRATCH: {diag.scratch_bytes / 1024:.0f} KB",
            font=self._font("mb", 11),
            fill=TEXT_PRIMARY,
            anchor="lm",
        )
        draw.text(
            (bx0 + 30, ry0 + 32),
            f"MAPS {diag.visited_maps}/{MAX_SLOTS}  •  DOORS {diag.known_doors}/128  •  EDGES {diag.known_edges}/128  •  NPCS {diag.known_npcs}/64",
            font=self._font("mr", 11),
            fill=TEXT_SECONDARY,
            anchor="lm",
        )

    def _ensure_writer(self, frame_shape: tuple[int, int]) -> None:
        if (
            self.output_video_path is None
            or self._writer is not None
            or self._cv_writer is not None
        ):
            return
        self.output_video_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._writer = imageio.get_writer(
                str(self.output_video_path),
                fps=self.fps,
                codec="libx264",
                quality=None,
                pixelformat="yuv420p",
                macro_block_size=1,
                ffmpeg_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"],
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("imageio libx264 writer unavailable (%s); falling back to cv2 mp4v", exc)
            h, w = frame_shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_video_path), fourcc, float(self.fps), (w, h)
            )

    def record_frame(self, frame_rgb: np.ndarray) -> None:
        """Append one ``(H, W, 3)`` uint8 RGB frame to ``output_video_path``."""
        if self.output_video_path is None:
            return
        arr = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        self._ensure_writer((arr.shape[0], arr.shape[1]))
        if self._writer is not None:
            self._writer.append_data(arr)
        elif self._cv_writer is not None:
            self._cv_writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

    def save_screenshot(self, frame_rgb: np.ndarray, path: str | Path) -> None:
        """Save an RGB frame as a lossless PNG."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).save(out_p, format="PNG")

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
            finally:
                self._writer = None
        if self._cv_writer is not None:
            try:
                self._cv_writer.release()
            finally:
                self._cv_writer = None

    def __enter__(self) -> WaveDashboardRenderer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
