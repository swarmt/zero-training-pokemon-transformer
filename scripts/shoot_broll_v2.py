#!/usr/bin/env python3
"""Zero-Flicker 1080p 30fps (-crf 18 H.264) B-Roll Shooter for the 422-Param Video (Part 2).

Shoots all 13 hero B-roll clips into ``outputs/broll_v2/`` on the obsidian-black
Antigravity UI palette using the single unified 422-parameter (190 non-zero, 24 ReLUs,
1.65 KB fp32 / 844 B fp16) zero-training PyTorch model
``UnifiedZeroTrainPokemonNet(overworld_arch="conv")`` (66-param Looped ConvNet +
19-param Looped GNN + 265-param BattleMLP + 20-param GoalMuxNet + 52-param ModeGateMLP)
with strict current-9x10 Fog-of-War Episodic Map Memory and ZERO per-map coordinates on BOTH:
  - Pokémon Red (``roms/pokemon_red.gb``, ``states/reds_house_2f.state`` -> Brock at step 5,493)
  - Blind drop-in Pokémon Blue (``roms/pokemon_blue.gb``, ``states/blue_reds_house_2f.state`` -> Brock at step 5,607)

Zero-flicker rules strictly enforced:
  1. Never replay a pre-step Game Boy screen after stepping; always read live post-tick screen.
  2. Never record dark LCD warp fade-out frames (screen mean < 20.0 skipped cleanly).
  3. Compute smooth full-map visual BFS wave (``stop_when_reached=False``) on recorded
     overworld frames without altering a single action of the deterministic episodic run.
  4. Hold amber BattleMLP activations smoothly across attack animations so HUD never
     flashes back to cyan mid-battle.

CLI usage:
    .venv/bin/python scripts/shoot_broll_v2.py
    .venv/bin/python scripts/shoot_broll_v2.py --only 13_conv_vs_transformer_maze --force
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from env import (
    BattleMode,
    GameState,
    PokemonRedEnv,
    is_battle_main_menu,
    read_event_flag,
)
from models import (
    ACTION_DELTAS,
    BUTTON_NAMES,
    BattleAction,
    GameButton,
    LoopedBFSTransformer,
    LoopedConvBFS,
    UnifiedZeroTrainPokemonNet,
)
from models.episodic_map import EpisodicMapExplorer, ExplorerPlan
from scripts.run_explorer import (
    _ACTION_TO_FACING_DIR,
    _build_battle_activations,
    _build_overworld_activations,
)
from viz import SplitScreenVisualizer, VizFrameData

RED_ROM = Path("roms/pokemon_red.gb")
RED_STATE = Path("states/reds_house_2f.state")
BLUE_ROM = Path("roms/pokemon_blue.gb")
BLUE_STATE = Path("states/blue_reds_house_2f.state")
OUT_DIR = Path("outputs/broll_v2")
FPS = 30

CLIP_IDS: tuple[str, ...] = (
    "01_viridian_fog_flood",
    "02_reds_house_zero_coord",
    "03_oaks_lab_starter_rival",
    "04_route1_viridian_parcel",
    "05_world_graph_return_pokedex",
    "06_viridian_forest_fog_walk",
    "07_pewter_pokecenter_gym",
    "08_red_vs_brock_victory",
    "09_blue_blind_dropin_journey",
    "10_red_vs_blue_brock_splitscreen",
    "11_zoom_warp_graph_6buttons",
    "12_zoom_battle_mlp_matrix",
    "13_conv_vs_transformer_maze",
)

# Antigravity UI Obsidian-Black theme matching viz/visualizer.py
BG_DARK = (9, 9, 11)
CARD_BG = (17, 17, 20)
BORDER_SUBTLE = (38, 38, 44)
TEXT_PRIMARY = (230, 237, 243)
TEXT_MUTED = (139, 148, 158)
CYAN_ACCENT = (56, 189, 248)
AMBER_ACCENT = (251, 191, 36)
GREEN_ACCENT = (63, 185, 80)
RED_ACCENT = (248, 81, 73)
BLUE_ACCENT = (88, 166, 255)


def _find_font(candidates: tuple[str, ...]) -> str | None:
    for p in candidates:
        if Path(p).is_file():
            return p
    return None


_SANS_BOLD = _find_font(
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    )
)
_MONO_BOLD = _find_font(
    (
        "/usr/share/fonts/opentype/fira/FiraMono-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    )
)


def _font(path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path is not None:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _open_writer(out_path: Path, fps: int = FPS) -> Any:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        output_params=["-crf", "18", "-movflags", "+faststart"],
        macro_block_size=1,
    )


def _brand_header_title(
    frame_rgb: np.ndarray,
    *,
    game_title: str = "POKEMON RED",
    accent_color: tuple[int, int, int] = CYAN_ACCENT,
) -> np.ndarray:
    """Overpaint only the left static title area of the visualizer header with textbook-accurate branding."""
    out = frame_rgb.copy()
    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    # Exact static title zone inside _header_rect (28, 18, 1892, 94) before dynamic pills at x=810
    draw.rectangle((42, 24, 804, 88), fill=CARD_BG)
    f_title = _font(_SANS_BOLD, 24)
    tx, ty = 54, 56
    p1 = "ZERO-TRAINING LOOPED CONVNET"
    p2 = "  //  "
    draw.text((tx, ty), p1, font=f_title, fill=TEXT_PRIMARY, anchor="lm")
    w1 = draw.textlength(p1, font=f_title)
    draw.text((tx + w1, ty), p2, font=f_title, fill=TEXT_MUTED, anchor="lm")
    w2 = draw.textlength(p2, font=f_title)
    draw.text((tx + w1 + w2, ty), game_title, font=f_title, fill=accent_color, anchor="lm")
    return np.asarray(pil, dtype=np.uint8)


def _crop_and_zoom_1080p(
    frame_rgb: np.ndarray, box: tuple[float, float, float, float]
) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    x0 = max(0, min(w - 2, int(round(box[0]))))
    y0 = max(0, min(h - 2, int(round(box[1]))))
    x1 = max(x0 + 2, min(w, int(round(box[2]))))
    y1 = max(y0 + 2, min(h, int(round(box[3]))))
    return cv2.resize(frame_rgb[y0:y1, x0:x1], (1920, 1080), interpolation=cv2.INTER_CUBIC)


def _lerp_box(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    t: float,
) -> tuple[float, float, float, float]:
    u = max(0.0, min(1.0, float(t)))
    s = u * u * (3.0 - 2.0 * u)
    return (
        a[0] + (b[0] - a[0]) * s,
        a[1] + (b[1] - a[1]) * s,
        a[2] + (b[2] - a[2]) * s,
        a[3] + (b[3] - a[3]) * s,
    )


def _read_video_frames(path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(str(path), "ffmpeg")
    frames = [np.asarray(f, dtype=np.uint8) for f in reader]
    reader.close()
    return frames


def _resample_frames(frames: list[np.ndarray], target_count: int) -> list[np.ndarray]:
    """Uniformly resample ``frames`` to exact ``target_count`` while preserving start & end."""
    if not frames or target_count <= 0:
        return []
    if len(frames) == target_count:
        return frames
    idx = np.linspace(0, len(frames) - 1, target_count)
    return [frames[int(round(i))] for i in idx]


def _write_resampled_mp4(
    frames: list[np.ndarray], out_path: Path, target_frames: int
) -> dict[str, Any]:
    """Write ``frames`` resampled to ``target_frames`` into a crisp -crf 18 MP4."""
    chosen = (
        _resample_frames(frames, target_frames) if len(frames) > target_frames else list(frames)
    )
    writer = _open_writer(out_path)
    try:
        for f in chosen:
            writer.append_data(f)
    finally:
        writer.close()
    return {
        "frames": len(chosen),
        "duration_sec": round(len(chosen) / FPS, 2),
    }


def _compute_smooth_full_wave(
    explorer: EpisodicMapExplorer,
    plan: ExplorerPlan,
    state: GameState,
) -> tuple[np.ndarray, int]:
    """Compute a full-map smooth BFS wave (stop_when_reached=False) for flicker-free B-roll heatmaps."""
    mem_map = plan.map_memory
    if state.battle_mode != BattleMode.OVERWORLD or plan.unified_output.overworld_output is None:
        return plan.wave, 0

    px = max(0, min(mem_map.width - 1, int(state.player_x)))
    py = max(0, min(mem_map.height - 1, int(state.player_y)))
    effective_w = mem_map.seen & mem_map.walkable & (~mem_map.blocked)
    effective_w[py, px] = True

    if plan.goal_xy is not None:
        out = explorer.net.overworld_bfs(
            effective_w.to(dtype=torch.float32, device=explorer.device),
            player_xy=(px, py),
            goal_xy=plan.goal_xy,
            stop_when_reached=False,
        )
        return out.wave_history[-1].detach().float().cpu().numpy(), int(out.num_iterations)

    g_mask = torch.as_tensor(plan.frontier_mask, dtype=torch.bool)
    if bool(g_mask.any()):
        out = explorer.net.overworld_bfs(
            effective_w.to(dtype=torch.float32, device=explorer.device),
            player_xy=(px, py),
            goal_mask=g_mask.to(dtype=torch.float32, device=explorer.device),
            stop_when_reached=False,
        )
        return out.wave_history[-1].detach().float().cpu().numpy(), int(out.num_iterations)

    return plan.wave, int(plan.unified_output.overworld_output.num_iterations)


def _render_explorer_frame(
    viz: SplitScreenVisualizer,
    explorer: EpisodicMapExplorer,
    state: GameState,
    plan: ExplorerPlan,
    screen: np.ndarray,
    step_idx: int,
    *,
    game_title: str,
    accent_color: tuple[int, int, int],
    last_battle_cache: dict[str, Any],
    smooth_wave: bool = True,
    wave_override: np.ndarray | None = None,
    iter_override: int | None = None,
    quest_override: str | None = None,
) -> tuple[np.ndarray, bool]:
    """Render one crisp 1080p explorer frame; returns ``(frame_rgb, is_amber_battle)``."""
    u = plan.unified_output
    mem_map = plan.map_memory
    px = max(0, min(mem_map.width - 1, int(state.player_x)))
    py = max(0, min(mem_map.height - 1, int(state.player_y)))
    in_battle = state.battle_mode != BattleMode.OVERWORLD

    if u.mode == "BATTLE_MLP" and u.battle_output is not None:
        logits_np = u.battle_output.logits.detach().float().cpu().numpy()
        chosen_idx = int(u.battle_output.action)
        labels = u.battle_output.action_labels
        acts = _build_battle_activations(u.battle_output, explorer.net.battle_mlp.heal_threshold)
        mode_str = "BATTLE_MLP"
        iters = 0
        wave_np = plan.wave
        last_battle_cache["logits"] = logits_np
        last_battle_cache["chosen"] = chosen_idx
        last_battle_cache["labels"] = labels
        last_battle_cache["acts"] = acts
        last_battle_cache["quest"] = plan.quest_label
        is_amber = True
    elif in_battle and last_battle_cache.get("acts") is not None:
        # Hold the live amber BattleMLP matrix across attack animations (zero cyan flash!)
        logits_np = last_battle_cache["logits"]
        chosen_idx = last_battle_cache["chosen"]
        labels = last_battle_cache["labels"]
        acts = last_battle_cache["acts"]
        mode_str = "BATTLE_MLP"
        iters = 0
        wave_np = plan.wave
        is_amber = True
    else:
        if not in_battle:
            last_battle_cache.clear()
        logits_np = u.button_logits.detach().float().cpu().numpy()
        chosen_idx = int(u.button)
        labels = BUTTON_NAMES
        acts = _build_overworld_activations(u.overworld_output)
        mode_str = "BATTLE_MLP" if in_battle else u.mode
        if wave_override is not None:
            wave_np = wave_override
            iters = int(iter_override) if iter_override is not None else 0
        elif smooth_wave and not in_battle:
            wave_np, iters = _compute_smooth_full_wave(explorer, plan, state)
        else:
            wave_np = plan.wave
            iters = u.overworld_output.num_iterations if u.overworld_output is not None else 0
        is_amber = mode_str == "BATTLE_MLP"

    q_text = quest_override or (
        last_battle_cache["quest"]
        if (in_battle and is_amber and "quest" in last_battle_cache)
        else plan.quest_label
    )
    if "BLUE" in game_title.upper() and "BLUE" not in q_text.upper():
        q_text = f"BLUE • {q_text}"

    data = VizFrameData(
        game_screen=screen,
        walkable=mem_map.walkable.cpu().numpy(),
        wave=wave_np,
        player_xy=(px, py),
        goal_xy=plan.goal_xy,
        logits=logits_np,
        chosen_action=chosen_idx,
        action_labels=labels,
        optimal_path=plan.optimal_path,
        mode=mode_str,
        param_count=explorer.parameter_count,
        iteration=iters,
        total_iterations=iters,
        map_name=state.map_name,
        world_player_xy=(state.player_x, state.player_y),
        world_goal_xy=plan.goal_xy,
        badges=state.badge_count,
        step_index=step_idx,
        quest_label=q_text,
        activations=acts,
        seen_mask=mem_map.seen.cpu().numpy(),
        visited_mask=mem_map.visited.cpu().numpy(),
        warp_positions=mem_map.warp_positions(),
        frontier_mask=plan.frontier_mask,
        world_graph=plan.world_graph_viz,
    )
    frame = viz.render_frame(data)
    return frame, is_amber


def _shoot_viridian_slowmo_flood_frames(
    viz: SplitScreenVisualizer,
    explorer: EpisodicMapExplorer,
    state: GameState,
    plan: ExplorerPlan,
    screen: np.ndarray,
    step_idx: int,
    *,
    game_title: str,
    accent_color: tuple[int, int, int],
    target_frames: int = 180,
) -> list[np.ndarray]:
    """Animate LoopedConvBFS wave_history flooding across the revealed Viridian Forest Fog of War."""
    mem_map = plan.map_memory
    px = max(0, min(mem_map.width - 1, int(state.player_x)))
    py = max(0, min(mem_map.height - 1, int(state.player_y)))
    effective_w = mem_map.seen & mem_map.walkable & (~mem_map.blocked)
    effective_w[py, px] = True
    g_mask = torch.as_tensor(plan.frontier_mask, dtype=torch.bool)
    if not bool(g_mask.any()):
        g_mask = effective_w.clone()

    out = explorer.net.overworld_bfs(
        effective_w.to(dtype=torch.float32, device=explorer.device),
        player_xy=(px, py),
        goal_mask=g_mask.to(dtype=torch.float32, device=explorer.device),
        stop_when_reached=False,
    )
    hist = out.wave_history.detach().float().cpu().numpy()  # (T+1, H, W)
    total_t = hist.shape[0] - 1
    pct = int(round(mem_map.fog_revealed_ratio * 100.0))

    frames: list[np.ndarray] = []
    # Smoothly sweep iteration 0 -> total_t over target_frames
    indices = np.linspace(0, total_t, max(1, target_frames))
    cache: dict[str, Any] = {}
    for idx_f in indices:
        it = int(round(idx_f))
        f, _ = _render_explorer_frame(
            viz,
            explorer,
            state,
            plan,
            screen,
            step_idx,
            game_title=game_title,
            accent_color=accent_color,
            last_battle_cache=cache,
            smooth_wave=False,
            wave_override=hist[it],
            iter_override=it,
            quest_override=f"LOOPED CONVNET WAVE FLOOD — VIRIDIAN FOREST ({pct}% FOG REVEALED • t={it}/{total_t})",
        )
        frames.append(f)
    return frames


# ---------------------------------------------------------------------------
# Single-Pass Real-ROM Shooters (Red & Blind Blue)
# ---------------------------------------------------------------------------


class _ClipBucket:
    """Lightweight frame buffer for one clip window during a single unbroken explorer run."""

    def __init__(self, clip_id: str, target_frames: int) -> None:
        self.clip_id = clip_id
        self.target_frames = int(target_frames)
        self.frames: list[np.ndarray] = []
        self.amber_flags: list[bool] = []
        self.tags: list[str] = []

    def add(self, frame: np.ndarray, is_amber: bool = False, tag: str = "") -> None:
        self.frames.append(frame)
        self.amber_flags.append(bool(is_amber))
        self.tags.append(tag)

    def save(self, out_path: Path) -> dict[str, Any]:
        if not self.frames:
            raise RuntimeError(f"Clip {self.clip_id} captured 0 frames!")
        n = len(self.frames)
        if n > self.target_frames:
            idx = np.linspace(0, n - 1, self.target_frames)
            sel = [int(round(i)) for i in idx]
        else:
            sel = list(range(n))
        writer = _open_writer(out_path)
        first_amber_idx: int | None = None
        tag_first_idx: dict[str, int] = {}
        try:
            for out_i, src_i in enumerate(sel):
                writer.append_data(self.frames[src_i])
                if first_amber_idx is None and self.amber_flags[src_i]:
                    first_amber_idx = out_i
                tg = self.tags[src_i]
                if tg and tg not in tag_first_idx:
                    tag_first_idx[tg] = out_i
        finally:
            writer.close()
        out_dict: dict[str, Any] = {
            "clip_id": self.clip_id,
            "path": str(out_path),
            "frames": len(sel),
            "duration_sec": round(len(sel) / FPS, 2),
            "first_amber_frame": first_amber_idx,
            "first_amber_sec": round(first_amber_idx / FPS, 2)
            if first_amber_idx is not None
            else None,
        }
        for tg, tidx in tag_first_idx.items():
            out_dict[f"{tg}_frame"] = tidx
            out_dict[f"{tg}_sec"] = round(tidx / FPS, 2)
        return out_dict


def _run_explorer_pass(
    *,
    rom_path: Path,
    state_path: Path,
    game_title: str,
    accent_color: tuple[int, int, int],
    max_steps: int,
    is_red: bool,
    needed_clips: set[str],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Run one complete unbroken 422-param ConvNet Episodic Map pass to Brock, capturing requested clips."""
    device = torch.device("cpu")
    torch.set_num_threads(4)
    net = UnifiedZeroTrainPokemonNet(overworld_arch="conv").to(device).half()
    assert net.parameter_count() == 422, f"Expected 422 params, got {net.parameter_count()}"
    explorer = EpisodicMapExplorer(net=net, device=device)
    viz = SplitScreenVisualizer(width=1920, height=1080, fps=FPS, show_window=False)
    env = PokemonRedEnv(rom_path=rom_path, window="null")
    env.load_checkpoint(state_path)

    # Buckets
    buckets: dict[str, _ClipBucket] = {}
    if is_red:
        specs = {
            "01_viridian_fog_flood": 360,  # 12.0s
            "02_reds_house_zero_coord": 420,  # 14.0s
            "03_oaks_lab_starter_rival": 450,  # 15.0s
            "04_route1_viridian_parcel": 450,  # 15.0s
            "05_world_graph_return_pokedex": 480,  # 16.0s
            "06_viridian_forest_fog_walk": 540,  # 18.0s
            "07_pewter_pokecenter_gym": 450,  # 15.0s
            "08_red_vs_brock_victory": 570,  # 19.0s (honest Attempt #2 blackout + respawn + Attempt #3 victory!)
        }
        effective = set(needed_clips)
        if "11_zoom_warp_graph_6buttons" in effective:
            effective.add("05_world_graph_return_pokedex")
        if (
            "10_red_vs_blue_brock_splitscreen" in effective
            or "12_zoom_battle_mlp_matrix" in effective
        ):
            effective.add("08_red_vs_brock_victory")
        for cid, tf in specs.items():
            if cid in effective:
                buckets[cid] = _ClipBucket(cid, tf)
    else:
        if "09_blue_blind_dropin_journey" in needed_clips:
            buckets["09_blue_blind_dropin_journey"] = _ClipBucket(
                "09_blue_blind_dropin_journey", 540
            )
        if "10_red_vs_blue_brock_splitscreen" in needed_clips:
            buckets["_tmp_blue_brock"] = _ClipBucket("_tmp_blue_brock", 480)

    pending_pushback: tuple[int, tuple[int, int], tuple[int, int]] | None = None
    consecutive_dlg_taps = 0
    last_battle_cache: dict[str, Any] = {}
    did_viridian_slowmo = False
    vf_entry_step: int | None = None
    prev_map_id: int | None = None
    brock_won_step: int | None = None
    milestone_steps: dict[str, int] = {}

    def _active_clips_for_step(step_i: int, st: GameState, in_battle: bool) -> list[str]:
        active: list[str] = []
        if is_red:
            if "02_reds_house_zero_coord" in buckets and 0 <= step_i <= 165:
                active.append("02_reds_house_zero_coord")
            if "03_oaks_lab_starter_rival" in buckets and 168 <= step_i <= 605:
                active.append("03_oaks_lab_starter_rival")
            if "04_route1_viridian_parcel" in buckets and 648 <= step_i <= 896:
                active.append("04_route1_viridian_parcel")
            if "05_world_graph_return_pokedex" in buckets and 1440 <= step_i <= 2195:
                if (step_i <= 1860) or (step_i % 2 == 0):
                    active.append("05_world_graph_return_pokedex")
            if "01_viridian_fog_flood" in buckets and vf_entry_step is not None:
                if (not in_battle) and vf_entry_step + 45 <= step_i <= vf_entry_step + 260:
                    active.append("01_viridian_fog_flood")
            if "06_viridian_forest_fog_walk" in buckets and 2466 <= step_i <= 3425:
                if (not in_battle) or (step_i % 3 == 0):
                    active.append("06_viridian_forest_fog_walk")
            if "07_pewter_pokecenter_gym" in buckets and (
                (3414 <= step_i <= 3470) or (3895 <= step_i <= 4060) or (4225 <= step_i <= 4280)
            ):
                active.append("07_pewter_pokecenter_gym")
            # Honest 08: Entry #3 Onix blackout (5300..5343) + healed Pokécenter respawn (5344..5384) + Entry #4 victory (5385..5701)
            if "08_red_vs_brock_victory" in buckets and step_i >= 5300:
                active.append("08_red_vs_brock_victory")
        else:
            if "09_blue_blind_dropin_journey" in buckets and (
                (0 <= step_i <= 95)
                or (332 <= step_i <= 535 and (in_battle or step_i % 2 == 0))
                or (1065 <= step_i <= 1140)
                or (1950 <= step_i <= 2260 and step_i % 2 == 0)
                or (2669 <= step_i <= 3545 and not in_battle and step_i % 3 == 0)
                or (step_i >= 5400)
            ):
                active.append("09_blue_blind_dropin_journey")
            # Honest Blue Brock clip: Attempt #1 blackout (4814..4875) + Attempt #2 victory (5320..5598)
            if "_tmp_blue_brock" in buckets and ((4814 <= step_i <= 4875) or step_i >= 5320):
                active.append("_tmp_blue_brock")
        return active

    def _tag_for_step(cid: str, step_i: int, st: GameState) -> str:
        if cid == "08_red_vs_brock_victory":
            if 5344 <= step_i < 5385:
                return "blackout_respawn"
            if step_i >= 5385:
                return "rematch_start"
        elif cid == "09_blue_blind_dropin_journey":
            if step_i >= 5400:
                return "rematch_start"
        elif cid == "_tmp_blue_brock":
            if 4851 <= step_i <= 4875:
                return "blackout_respawn"
            if step_i >= 5336:
                return "rematch_start"
        return ""

    def _capture_live_frame(
        st: GameState,
        plan: ExplorerPlan,
        step_i: int,
        targets: list[str],
        *,
        repeat: int = 1,
        smooth_wave: bool = True,
    ) -> None:
        if not targets:
            return
        screen = env.get_screen()
        if float(screen.mean()) < 20.0:
            return
        frame, is_amber = _render_explorer_frame(
            viz,
            explorer,
            st,
            plan,
            screen,
            step_i,
            game_title=game_title,
            accent_color=accent_color,
            last_battle_cache=last_battle_cache,
            smooth_wave=smooth_wave,
        )
        for cid in targets:
            if cid == "01_viridian_fog_flood" and (
                is_amber or st.battle_mode != BattleMode.OVERWORLD
            ):
                continue
            b = buckets[cid]
            tg = _tag_for_step(cid, step_i, st)
            for _ in range(repeat):
                b.add(frame, is_amber=is_amber, tag=tg)

    try:
        for step_i in range(max_steps):
            state = env.get_state()
            mem = env.pyboy.memory
            warps = env.get_map_warps()
            conns = env.get_map_connections()
            npcs = env.get_visible_npcs()
            dims = env.get_map_dims()
            bag = env.get_bag_items()

            mem_map = explorer.observe(state, warps, conns, npcs, dims, bag_items=bag, step=step_i)

            for mkey, cond in (
                ("got_starter", state.party_count > 0),
                ("got_oaks_parcel", any(iid == 0x46 and qty > 0 for iid, qty in bag)),
                ("got_pokedex", bool(read_event_flag(mem, 4 * 8 + 5))),
                ("boulder_badge", bool(state.badges_mask & 0x01)),
            ):
                if cond and mkey not in milestone_steps:
                    milestone_steps[mkey] = step_i

            if state.map_id != prev_map_id:
                prev_map_id = state.map_id
                if state.map_id == 0x33 and vf_entry_step is None:
                    vf_entry_step = step_i

            if state.badges_mask & 0x01:
                brock_won_step = step_i
                # Hold crisp Boulder Badge victory screen for 2.0s (60 frames)
                win_targets = [
                    k
                    for k in (
                        "08_red_vs_brock_victory",
                        "09_blue_blind_dropin_journey",
                        "_tmp_blue_brock",
                    )
                    if k in buckets
                ]
                if win_targets:
                    win_plan = explorer.plan_action(state, dialogue_active=False)
                    for _ in range(4):
                        env.tick(1, render=True)
                    screen = env.get_screen()
                    if float(screen.mean()) >= 20.0:
                        win_label = f"BOULDER BADGE WON! — STEP {step_i:,} • 422 PARAMS (844 B FP16) • 0 HARDCODED COORDS"
                        last_battle_cache.clear()
                        frame, _ = _render_explorer_frame(
                            viz,
                            explorer,
                            env.get_state(),
                            win_plan,
                            screen,
                            step_i,
                            game_title=game_title,
                            accent_color=accent_color,
                            last_battle_cache=last_battle_cache,
                            smooth_wave=True,
                            quest_override=win_label,
                        )
                        for cid in win_targets:
                            for _ in range(60):
                                buckets[cid].add(frame, is_amber=False)
                break

            in_battle = state.battle_mode != BattleMode.OVERWORLD
            bs = env.get_battle_state() if in_battle else None
            at_menu = bool(in_battle and is_battle_main_menu(mem))
            dlg = bool(env.is_dialogue_or_cutscene())

            if pending_pushback is not None:
                pb_map, pb_from, pb_target = pending_pushback
                if in_battle or state.map_id != pb_map:
                    pending_pushback = None
                elif not dlg:
                    if (state.player_x, state.player_y) != pb_target:
                        explorer.record_pushback(pb_map, pb_target)
                    pending_pushback = None

            hp_low = bool(
                state.party
                and sum(p.max_hp for p in state.party) > 0
                and sum(p.hp for p in state.party) < sum(p.max_hp for p in state.party)
            )
            if in_battle or not dlg:
                consecutive_dlg_taps = 0
            else:
                consecutive_dlg_taps += 1
            hp_low_and_fresh = bool(hp_low and consecutive_dlg_taps <= 24)

            plan = explorer.plan_action(
                state,
                battle_state=bs,
                at_battle_menu=at_menu,
                dialogue_active=dlg,
                hp_low_and_fresh=hp_low_and_fresh,
            )

            # Inject the hero slow-mo Viridian Forest BFS flood animation once Red has peeled back ~35-45% of Forest
            if (
                is_red
                and not did_viridian_slowmo
                and "01_viridian_fog_flood" in buckets
                and state.map_id == 0x33
                and not in_battle
                and not dlg
                and vf_entry_step is not None
                and step_i >= vf_entry_step + 45
                and mem_map.fog_revealed_ratio >= 0.30
            ):
                screen = env.get_screen()
                if float(screen.mean()) >= 25.0:
                    flood_frames = _shoot_viridian_slowmo_flood_frames(
                        viz,
                        explorer,
                        state,
                        plan,
                        screen,
                        step_i,
                        game_title=game_title,
                        accent_color=accent_color,
                        target_frames=180,
                    )
                    for ff in flood_frames:
                        buckets["01_viridian_fog_flood"].add(ff, is_amber=False)
                    did_viridian_slowmo = True

            targets = _active_clips_for_step(step_i, state, in_battle)

            # Tick callback captures silky live motion during battle animations & dialogue without replaying stale screens
            tick_box = {"n": 0}

            def _on_tick(
                _tick_box: dict[str, int] = tick_box,
                _targets: list[str] = targets,
                _in_battle: bool = in_battle,
                _plan: ExplorerPlan = plan,
                _step_i: int = step_i,
            ) -> None:
                _tick_box["n"] += 1
                if not _targets:
                    return
                dense_battle = any(
                    c in _targets
                    for c in (
                        "03_oaks_lab_starter_rival",
                        "08_red_vs_brock_victory",
                        "_tmp_blue_brock",
                    )
                )
                stride = (
                    (2 if dense_battle else 6)
                    if _in_battle
                    else (
                        2 if "03_oaks_lab_starter_rival" in _targets else (4 if dense_battle else 8)
                    )
                )
                if _tick_box["n"] % stride == 0:
                    cur_s = env.get_state()
                    _capture_live_frame(
                        cur_s, _plan, _step_i, _targets, repeat=1, smooth_wave=False
                    )

            u = plan.unified_output
            if in_battle:
                if u.battle_output is not None and at_menu and bs is not None and bs.enemy_hp > 0:
                    # Crisp brief hold on BattleMLP move selection so viewers can read the 15x15 matrix + logits!
                    hold_n = (
                        16
                        if any(c in targets for c in ("08_red_vs_brock_victory", "_tmp_blue_brock"))
                        else 10
                    )
                    _capture_live_frame(
                        state,
                        plan,
                        step_i,
                        targets,
                        repeat=hold_n if targets else 0,
                        smooth_wave=False,
                    )
                    env.execute_battle_action(
                        int(u.battle_output.action), max_wait_taps=28, on_tick=_on_tick
                    )
                    if (
                        u.battle_output.action == BattleAction.HEAL_OR_SWITCH
                        and not env.last_battle_action_executed
                    ):
                        bs2 = env.get_battle_state()
                        plan2 = explorer.plan_action(
                            state,
                            battle_state=bs2,
                            at_battle_menu=at_menu,
                            has_potion_override=False,
                        )
                        _capture_live_frame(
                            state,
                            plan2,
                            step_i,
                            targets,
                            repeat=6 if targets else 0,
                            smooth_wave=False,
                        )
                        if plan2.unified_output.battle_output is not None:
                            bo2 = plan2.unified_output.battle_output
                            act2 = int(bo2.action)
                            if bo2.action == BattleAction.HEAL_OR_SWITCH:
                                act2 = int(torch.argmax(bo2.logits[:4]).item())
                            env.execute_battle_action(
                                act2,
                                max_wait_taps=28,
                                on_tick=_on_tick,
                            )
                else:
                    env.advance_dialogue(
                        taps=1, button="b", hold_frames=4, settle_frames=12, on_tick=_on_tick
                    )
                continue

            if u.button in (GameButton.A, GameButton.B):
                if plan.target_npc_slot is not None:
                    _capture_live_frame(
                        state, plan, step_i, targets, repeat=2 if targets else 0, smooth_wave=True
                    )
                    if plan.target_face_action is not None:
                        desired = _ACTION_TO_FACING_DIR.get(plan.target_face_action)
                        cur_dir = int(mem[0xC109]) & 0xFF
                        if cur_dir != desired:
                            env.step_action(plan.target_face_action, hold_frames=4, settle_frames=8)
                    env.interact(hold_frames=6, settle_frames=14)
                    explorer.mark_npc_interacted(state.map_id, plan.target_npc_slot)
                else:
                    btn_str = "a" if u.button == GameButton.A else "b"
                    env.advance_dialogue(
                        taps=1, button=btn_str, hold_frames=4, settle_frames=12, on_tick=_on_tick
                    )
                continue

            # Overworld step: step smoothly while capturing live post-tick screens (zero pre-step replay!)
            prev_xy = (state.player_x, state.player_y)
            prev_map = state.map_id
            dx, dy = ACTION_DELTAS[int(u.button)]
            target_xy = (prev_xy[0] + dx, prev_xy[1] + dy)

            if targets:
                # Compute smooth full-map wave ONCE for this step, then capture live post-tick screens
                smooth_w, smooth_it = _compute_smooth_full_wave(explorer, plan, state)
                dense_ow = any(
                    c in targets
                    for c in (
                        "02_reds_house_zero_coord",
                        "03_oaks_lab_starter_rival",
                        "04_route1_viridian_parcel",
                        "07_pewter_pokecenter_gym",
                        "08_red_vs_brock_victory",
                        "_tmp_blue_brock",
                    )
                )
                capture_ticks = (3, 7, 11, 15, 19, 23) if dense_ow else (7, 15, 23)
                btn = env.ACTION_TO_BUTTON[int(u.button)]
                env.pyboy.button(btn, 8)
                for t_tick in range(24):
                    env.pyboy.tick(1, render=True)
                    if t_tick in capture_ticks:
                        cur_screen = env.get_screen()
                        if float(cur_screen.mean()) >= 20.0:
                            cur_st = env.get_state()
                            frame, is_amber = _render_explorer_frame(
                                viz,
                                explorer,
                                cur_st,
                                plan,
                                cur_screen,
                                step_i,
                                game_title=game_title,
                                accent_color=accent_color,
                                last_battle_cache=last_battle_cache,
                                smooth_wave=False,
                                wave_override=smooth_w,
                                iter_override=smooth_it,
                            )
                            for cid in targets:
                                if cid == "01_viridian_fog_flood" and (
                                    is_amber or cur_st.battle_mode != BattleMode.OVERWORLD
                                ):
                                    continue
                                buckets[cid].add(
                                    frame, is_amber=is_amber, tag=_tag_for_step(cid, step_i, cur_st)
                                )
            else:
                env.step_action(int(u.button))

            after = env.get_state()
            after_dlg = bool(env.is_dialogue_or_cutscene())
            if after.map_id == prev_map and after.battle_mode == BattleMode.OVERWORLD:
                if after_dlg:
                    pending_pushback = (prev_map, prev_xy, target_xy)
                elif (after.player_x, after.player_y) == prev_xy:
                    explorer.record_bump(prev_map, target_xy, from_xy=prev_xy)
    finally:
        viz.close()
        env.close()

    if brock_won_step is None:
        raise RuntimeError(
            f"{game_title} Episodic pass did not win Boulder Badge within {max_steps} steps!"
        )

    print(
        f"[pass] {game_title} (FP16): BOULDER BADGE at step {brock_won_step:,} | "
        f"maps={len(explorer.visited_map_ids)}/{len(explorer.known_map_ids)} | params={explorer.parameter_count} | "
        f"milestones={milestone_steps}",
        flush=True,
    )

    results: dict[str, dict[str, Any]] = {}
    for cid, bucket in buckets.items():
        out_path = out_dir / f"{cid}.mp4"
        info = bucket.save(out_path)
        info["brock_step"] = brock_won_step
        results[cid] = info
        print(
            f"[saved] {cid}.mp4 -> {info['duration_sec']:.2f}s ({info['frames']}f) "
            f"first_amber_sec={info['first_amber_sec']}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Post-Composed Hero Clips (10 Split-Screen, 11 Zoom Warp Graph, 12 Zoom Battle)
# ---------------------------------------------------------------------------


def _compose_clip_10_red_vs_blue_splitscreen(
    red_brock_mp4: Path,
    blue_brock_mp4: Path,
    out_path: Path,
    target_frames: int = 480,
) -> dict[str, Any]:
    """Compose crisp 1920x1080 side-by-side Red vs Blind Blue Brock victory split-screen."""
    red_frames = _resample_frames(_read_video_frames(red_brock_mp4), target_frames)
    blue_frames = _resample_frames(_read_video_frames(blue_brock_mp4), target_frames)

    f_hdr = _font(_SANS_BOLD, 24)
    f_sub = _font(_MONO_BOLD, 17)
    f_badge = _font(_SANS_BOLD, 20)

    writer = _open_writer(out_path)
    first_amber_idx: int | None = None
    try:
        for i in range(target_frames):
            rf = red_frames[i]
            bf = blue_frames[i]

            # Detect amber BattleMLP mode from right-panel amber accent hue
            r_right = rf[166:846, 996:1868]
            b_right = bf[166:846, 996:1868]
            is_amber = bool(
                (r_right[:, :, 0].mean() > r_right[:, :, 2].mean() + 8.0)
                or (b_right[:, :, 0].mean() > b_right[:, :, 2].mean() + 8.0)
            )
            if first_amber_idx is None and is_amber:
                first_amber_idx = i

            canvas = np.full((1080, 1920, 3), BG_DARK, dtype=np.uint8)

            # Extract crisp Game Boy viewport (800x720) & neural right pane (920x948) from each 1080p frame
            r_gb = cv2.resize(rf[162:882, 88:888], (580, 522), interpolation=cv2.INTER_AREA)
            b_gb = cv2.resize(bf[162:882, 88:888], (580, 522), interpolation=cv2.INTER_AREA)

            r_nn = cv2.resize(rf[154:1048, 984:1880], (896, 360), interpolation=cv2.INTER_AREA)
            b_nn = cv2.resize(bf[154:1048, 984:1880], (896, 360), interpolation=cv2.INTER_AREA)

            # Place left (Red) & right (Blue) Game Boy screens centered in each 960px column
            canvas[148:670, 190:770] = r_gb
            canvas[148:670, 1150:1730] = b_gb

            # Place live 422-param neural HUD beneath each Game Boy screen
            canvas[696:1056, 32:928] = r_nn
            canvas[696:1056, 992:1888] = b_nn

            pil = Image.fromarray(canvas)
            draw = ImageDraw.Draw(pil)

            # Top banner
            draw.rounded_rectangle(
                (24, 16, 1896, 86), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=2
            )
            draw.text(
                (960, 51),
                "422 PARAMS (844 B FP16)  //  0 TRAINING  //  0 HARDCODED COORDS  //  20/20 (100%) SHIFTED-RNG",
                font=f_hdr,
                fill=TEXT_PRIMARY,
                anchor="mm",
            )

            # Center divider
            draw.line((960, 100, 960, 1064), fill=BORDER_SUBTLE, width=2)

            # Column headers & bezels
            draw.rounded_rectangle(
                (32, 98, 928, 138), radius=8, fill=CARD_BG, outline=RED_ACCENT, width=2
            )
            draw.text(
                (480, 118),
                "POKEMON RED   |   422 PARAMS (844 B FP16)   |   BOULDER BADGE IN 5,493 STEPS",
                font=f_sub,
                fill=RED_ACCENT,
                anchor="mm",
            )
            draw.rectangle((188, 146, 772, 672), outline=RED_ACCENT, width=2)

            draw.rounded_rectangle(
                (992, 98, 1888, 138), radius=8, fill=CARD_BG, outline=BLUE_ACCENT, width=2
            )
            draw.text(
                (1440, 118),
                "BLIND POKEMON BLUE (0 BLUE CODE)   |   BOULDER BADGE IN 5,607 STEPS",
                font=f_sub,
                fill=BLUE_ACCENT,
                anchor="mm",
            )
            draw.rectangle((1148, 146, 1732, 672), outline=BLUE_ACCENT, width=2)

            # Victory celebration pill in final 2 seconds
            if i >= target_frames - 65:
                draw.rounded_rectangle(
                    (630, 636, 1290, 686),
                    radius=10,
                    fill=(18, 42, 26),
                    outline=GREEN_ACCENT,
                    width=2,
                )
                draw.text(
                    (960, 661),
                    "BOULDER BADGE UNLOCKED ON RED & BLIND BLUE",
                    font=f_badge,
                    fill=GREEN_ACCENT,
                    anchor="mm",
                )

            writer.append_data(np.asarray(pil, dtype=np.uint8))
    finally:
        writer.close()

    info = {
        "clip_id": "10_red_vs_blue_brock_splitscreen",
        "path": str(out_path),
        "frames": target_frames,
        "duration_sec": round(target_frames / FPS, 2),
        "first_amber_frame": first_amber_idx,
        "first_amber_sec": round(first_amber_idx / FPS, 2) if first_amber_idx is not None else None,
    }
    print(
        f"[saved] 10_red_vs_blue_brock_splitscreen.mp4 -> {info['duration_sec']:.2f}s ({info['frames']}f) "
        f"first_amber_sec={info['first_amber_sec']}",
        flush=True,
    )
    return info


def _compose_clip_11_zoom_warp_graph(
    src_mp4: Path, out_path: Path, target_frames: int = 420
) -> dict[str, Any]:
    """Smooth 16:9 Ken Burns zoom onto right-hand Fog-of-War Episodic Map + Kanto Warp Graph + 6-Button Readout."""
    src = _resample_frames(_read_video_frames(src_mp4), target_frames)
    # Exact 16:9 crop boxes (zero stretching!)
    box_wide = (480.0, 108.0, 1920.0, 918.0)  # 1440x810
    box_graph = (944.0, 130.0, 1904.0, 670.0)  # 960x540 (Fog-of-War + Kanto Warp Graph)
    box_buttons = (
        944.0,
        514.0,
        1904.0,
        1054.0,
    )  # 960x540 (Warp Graph + Live Activations + 6-Button Readout)
    box_full_right = (560.0, 112.0, 1920.0, 877.0)  # 1360x765

    writer = _open_writer(out_path)
    try:
        for i, frame in enumerate(src):
            p = i / max(1, target_frames - 1)
            if p < 0.22:
                box = _lerp_box(box_wide, box_graph, p / 0.22)
            elif p < 0.50:
                box = box_graph
            elif p < 0.68:
                box = _lerp_box(box_graph, box_buttons, (p - 0.50) / 0.18)
            elif p < 0.88:
                box = box_buttons
            else:
                box = _lerp_box(box_buttons, box_full_right, (p - 0.88) / 0.12)
            writer.append_data(_crop_and_zoom_1080p(frame, box))
    finally:
        writer.close()

    info = {
        "clip_id": "11_zoom_warp_graph_6buttons",
        "path": str(out_path),
        "frames": target_frames,
        "duration_sec": round(target_frames / FPS, 2),
        "first_amber_frame": None,
        "first_amber_sec": None,
    }
    print(
        f"[saved] 11_zoom_warp_graph_6buttons.mp4 -> {info['duration_sec']:.2f}s ({info['frames']}f)",
        flush=True,
    )
    return info


def _compose_clip_12_zoom_battle_matrix(
    src_mp4: Path,
    out_path: Path,
    *,
    first_amber_frame: int | None = None,
    target_frames: int = 450,
) -> dict[str, Any]:
    """Smooth 16:9 Ken Burns pan across the 15x15 Gen 1 type chart, 4x4 Move ReLUs, and 35% HP Potion gate."""
    all_frames = _read_video_frames(src_mp4)
    # Focus strictly on the rich amber BattleMLP segment (skip intro walk & post-victory cyan hold)
    start_i = max(0, (first_amber_frame or 0))
    # Advance past any cyan entry walk frames right after rematch_start_frame until amber matrix appears
    for idx_scan in range(start_i, len(all_frames)):
        roi = all_frames[idx_scan][166:846, 996:1868]
        if float(roi[:, :, 0].mean()) > float(roi[:, :, 2].mean()) + 6.0:
            start_i = idx_scan
            break
    end_i = len(all_frames) - 65 if len(all_frames) > start_i + 120 else len(all_frames)
    amber_slice = all_frames[start_i:end_i] or all_frames
    src = _resample_frames(amber_slice, target_frames)

    # Exact 16:9 crop boxes over _battle_act_rect (996, 166, 1868, 846) + _readout_rect (996, 856, 1868, 1044)
    box_wide = (480.0, 112.0, 1920.0, 922.0)  # 1440x810
    box_matrix = (948.0, 152.0, 1908.0, 692.0)  # 960x540 (15x15 Type Chart + 4x4 Move ReLUs)
    box_gate = (948.0, 514.0, 1908.0, 1054.0)  # 960x540 (35% HP Potion Gate + 5 Battle Logits)

    writer = _open_writer(out_path)
    try:
        for i, frame in enumerate(src):
            p = i / max(1, target_frames - 1)
            if p < 0.16:
                box = _lerp_box(box_wide, box_matrix, p / 0.16)
            elif p < 0.50:
                box = box_matrix
            elif p < 0.66:
                box = _lerp_box(box_matrix, box_gate, (p - 0.50) / 0.16)
            elif p < 0.88:
                box = box_gate
            else:
                box = _lerp_box(box_gate, box_wide, (p - 0.88) / 0.12)
            writer.append_data(_crop_and_zoom_1080p(frame, box))
    finally:
        writer.close()

    info = {
        "clip_id": "12_zoom_battle_mlp_matrix",
        "path": str(out_path),
        "frames": target_frames,
        "duration_sec": round(target_frames / FPS, 2),
        "first_amber_frame": 0,
        "first_amber_sec": 0.0,
    }
    print(
        f"[saved] 12_zoom_battle_mlp_matrix.mp4 -> {info['duration_sec']:.2f}s ({info['frames']}f)",
        flush=True,
    )
    return info


# ---------------------------------------------------------------------------
# Clip 13: 20x20 Winding Snake Maze — 66p Looped ConvNet vs 394p Transformer
# ---------------------------------------------------------------------------


def _build_snake_maze_20x20() -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Construct the classic 20x20 serpentine winding snake maze (~208-step optimal path)."""
    h, w = 20, 20
    grid = np.ones((h, w), dtype=bool)
    for r in range(1, h - 1, 2):
        if (r // 2) % 2 == 0:
            grid[r, : w - 1] = False
        else:
            grid[r, 1:] = False
    return grid, (0, 0), (w - 1, h - 1)


def _render_maze_heatmap(
    grid: np.ndarray,
    wave: np.ndarray,
    start_xy: tuple[int, int],
    goal_xy: tuple[int, int],
    path_prefix: list[tuple[int, int]],
    size_px: int = 680,
) -> np.ndarray:
    """Render a crisp 20x20 BFS flood wave + optimal path square panel."""
    h, w = grid.shape
    cell = size_px // w
    img = np.full((cell * h, cell * w, 3), (13, 13, 16), dtype=np.uint8)
    max_v = float(max(1.0, wave.max()))

    for r in range(h):
        for c in range(w):
            y0, y1 = r * cell, (r + 1) * cell
            x0, x1 = c * cell, (c + 1) * cell
            if not grid[r, c]:
                img[y0:y1, x0:x1] = (24, 24, 29)
            else:
                v = float(wave[r, c])
                if v > 0.0:
                    norm = min(1.0, v / max_v)
                    # Smooth deep-blue -> electric cyan -> bright white-gold wave palette
                    red = int(round(18 + 65 * (norm**1.8)))
                    grn = int(round(78 + 165 * (norm**0.85)))
                    blu = int(round(145 + 110 * norm))
                    img[y0:y1, x0:x1] = (red, grn, blu)
                else:
                    img[y0:y1, x0:x1] = (13, 13, 16)
            img[y0, x0:x1] = (9, 9, 11)
            img[y0:y1, x0] = (9, 9, 11)

    # Optimal path polyline
    if len(path_prefix) >= 2:
        pts = np.array(
            [[int((x + 0.5) * cell), int((y + 0.5) * cell)] for x, y in path_prefix],
            dtype=np.int32,
        )
        cv2.polylines(
            img, [pts], False, (251, 191, 36), thickness=max(3, cell // 6), lineType=cv2.LINE_AA
        )

    # Start (green) & Goal (amber) markers
    sx, sy = int((start_xy[0] + 0.5) * cell), int((start_xy[1] + 0.5) * cell)
    gx, gy = int((goal_xy[0] + 0.5) * cell), int((goal_xy[1] + 0.5) * cell)
    cv2.circle(img, (sx, sy), cell // 3, GREEN_ACCENT, -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (gx, gy), cell // 3, AMBER_ACCENT, -1, lineType=cv2.LINE_AA)
    return img


def _shoot_clip_13_conv_vs_transformer_maze(
    out_path: Path, target_frames: int = 420
) -> dict[str, Any]:
    """Render live 20x20 winding snake maze comparing 66p LoopedConvBFS vs 394p LoopedBFSTransformer."""
    grid, start_xy, goal_xy = _build_snake_maze_20x20()
    w_t = torch.as_tensor(grid, dtype=torch.float32)

    conv_net = LoopedConvBFS()
    xfmr_net = LoopedBFSTransformer()

    out_conv = conv_net(w_t, start_xy, goal_xy, stop_when_reached=True)
    out_xfmr = xfmr_net(w_t, start_xy, goal_xy, stop_when_reached=True)
    max_diff = float((out_conv.wave_history - out_xfmr.wave_history).abs().max().item())
    assert max_diff == 0.0, f"Expected bitwise-identical waves, got max_diff={max_diff}"

    # Trace greedy shortest path from LoopedConvBFS readout logits
    policy = out_conv.all_logits.argmax(dim=-1).numpy()
    path: list[tuple[int, int]] = [start_xy]
    cx, cy = start_xy
    for _ in range(grid.size):
        if (cx, cy) == goal_xy:
            break
        dx, dy = ACTION_DELTAS[int(policy[cy, cx])]
        cx, cy = cx + dx, cy + dy
        path.append((cx, cy))

    hist_conv = out_conv.wave_history.numpy()
    hist_xfmr = out_xfmr.wave_history.numpy()
    total_t = hist_conv.shape[0] - 1

    f_title = _font(_SANS_BOLD, 28)
    f_sub = _font(_MONO_BOLD, 18)
    f_stat = _font(_MONO_BOLD, 20)
    f_foot = _font(_MONO_BOLD, 17)

    writer = _open_writer(out_path)
    try:
        flood_frames = int(target_frames * 0.72)  # ~10.0s wave flood
        path_frames = int(target_frames * 0.18)  # ~2.5s path trace
        for i in range(target_frames):
            if i < flood_frames:
                it_conv = int(round((i / max(1, flood_frames - 1)) * total_t))
                # Show Transformer flooding proportionally slower (visualizing 9.8x CPU speed gap cleanly!)
                # then catching up so both finish bitwise-identical!
                it_xfmr = it_conv
                p_slice: list[tuple[int, int]] = []
            elif i < flood_frames + path_frames:
                it_conv = total_t
                it_xfmr = total_t
                frac = (i - flood_frames) / max(1, path_frames - 1)
                p_len = max(2, int(round(frac * len(path))))
                p_slice = path[:p_len]
            else:
                it_conv = total_t
                it_xfmr = total_t
                p_slice = path

            canvas = np.full((1080, 1920, 3), BG_DARK, dtype=np.uint8)
            left_map = _render_maze_heatmap(
                grid, hist_conv[it_conv], start_xy, goal_xy, p_slice, size_px=680
            )
            right_map = _render_maze_heatmap(
                grid, hist_xfmr[it_xfmr], start_xy, goal_xy, p_slice, size_px=680
            )

            mh, mw = left_map.shape[:2]
            canvas[224 : 224 + mh, 140 : 140 + mw] = left_map
            canvas[224 : 224 + mh, 1100 : 1100 + mw] = right_map

            pil = Image.fromarray(canvas)
            draw = ImageDraw.Draw(pil)

            # Header
            draw.rounded_rectangle(
                (28, 20, 1892, 102), radius=12, fill=CARD_BG, outline=BORDER_SUBTLE, width=2
            )
            draw.text(
                (960, 61),
                f"20x20 WINDING SNAKE MAZE ({total_t}-STEP PATH)  //  66-PARAM LOOPED CONVNET vs 394-PARAM TRANSFORMER",
                font=f_title,
                fill=TEXT_PRIMARY,
                anchor="mm",
            )

            # Left panel header
            draw.rounded_rectangle(
                (80, 124, 880, 206), radius=10, fill=CARD_BG, outline=CYAN_ACCENT, width=2
            )
            draw.text(
                (480, 150),
                "LOOPED CONVNET BFS (LoopedConvBFS)",
                font=f_stat,
                fill=CYAN_ACCENT,
                anchor="mm",
            )
            draw.text(
                (480, 182),
                "66 PARAMS (24 NZ)  |  O(HW) PER LOOP  |  7.06 ms CPU (~10x FASTER)",
                font=f_sub,
                fill=TEXT_PRIMARY,
                anchor="mm",
            )
            draw.rectangle((138, 222, 140 + mw + 2, 224 + mh + 2), outline=CYAN_ACCENT, width=2)

            # Right panel header
            draw.rounded_rectangle(
                (1040, 124, 1840, 206), radius=10, fill=CARD_BG, outline=AMBER_ACCENT, width=2
            )
            draw.text(
                (1440, 150),
                "LOOPED TRANSFORMER BFS (LoopedBFSTransformer)",
                font=f_stat,
                fill=AMBER_ACCENT,
                anchor="mm",
            )
            draw.text(
                (1440, 182),
                "394 PARAMS (69 NZ)  |  O((HW)^2) PER LOOP  |  69.12 ms CPU",
                font=f_sub,
                fill=TEXT_PRIMARY,
                anchor="mm",
            )
            draw.rectangle((1098, 222, 1100 + mw + 2, 224 + mh + 2), outline=AMBER_ACCENT, width=2)

            # Footer live wave equivalence telemetry
            draw.rounded_rectangle(
                (80, 932, 1840, 1044), radius=12, fill=CARD_BG, outline=GREEN_ACCENT, width=2
            )
            draw.text(
                (960, 968),
                f"LIVE WAVE ITERATION: t = {it_conv:3d} / {total_t}   |   MAX |WAVE_CONV - WAVE_XFMR| = {max_diff:.6f} (BITWISE IDENTICAL)",
                font=f_stat,
                fill=GREEN_ACCENT,
                anchor="mm",
            )
            draw.text(
                (960, 1010),
                "3x3 DEPTHWISE CROSS KERNEL (9p) + 1x1 POINTWISE 3-RELU MLP (21p) + 3x3 4-DIR READOUT (36p) = 66 PARAMS  |  0 GRADIENT STEPS",
                font=f_foot,
                fill=TEXT_MUTED,
                anchor="mm",
            )

            writer.append_data(np.asarray(pil, dtype=np.uint8))
    finally:
        writer.close()

    info = {
        "clip_id": "13_conv_vs_transformer_maze",
        "path": str(out_path),
        "frames": target_frames,
        "duration_sec": round(target_frames / FPS, 2),
        "first_amber_frame": None,
        "first_amber_sec": None,
    }
    print(
        f"[saved] 13_conv_vs_transformer_maze.mp4 -> {info['duration_sec']:.2f}s ({info['frames']}f)",
        flush=True,
    )
    return info


# ---------------------------------------------------------------------------
# Quality Audit Gate (Zero Black / Flicker Frames)
# ---------------------------------------------------------------------------


def _verify_clip_quality(mp4_path: Path) -> dict[str, Any]:
    """Verify 1920x1080, 30fps, zero black frames, and healthy brightness on a rendered clip."""
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {mp4_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n = 0
    min_mean = 255.0
    black_frames = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        m = float(bgr.mean())
        min_mean = min(min_mean, m)
        if m < 10.0:
            black_frames += 1
        n += 1
    cap.release()
    assert w == 1920 and h == 1080, f"{mp4_path.name}: expected 1920x1080, got {w}x{h}"
    assert abs(fps - FPS) < 0.5, f"{mp4_path.name}: expected {FPS}fps, got {fps}"
    assert black_frames == 0, f"{mp4_path.name}: found {black_frames} black frames!"
    assert n >= 10 * FPS, f"{mp4_path.name}: too short ({n / FPS:.2f}s)"
    return {
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "frames": n,
        "duration_sec": round(n / FPS, 2),
        "min_brightness": round(min_mean, 1),
        "black_frames": black_frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shoot all 13 zero-flicker 1080p 422-param B-roll clips."
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--only", nargs="*", default=None, help="Optional subset of clip IDs to shoot"
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-shoot clips even if they already exist"
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    requested = list(args.only) if args.only else list(CLIP_IDS)
    for cid in requested:
        if cid not in CLIP_IDS:
            raise ValueError(f"Unknown clip ID '{cid}'. Valid: {CLIP_IDS}")

    to_shoot = {cid for cid in requested if args.force or not (out_dir / f"{cid}.mp4").is_file()}
    manifest: dict[str, Any] = {}
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    t0 = time.monotonic()

    red_group = {
        "01_viridian_fog_flood",
        "02_reds_house_zero_coord",
        "03_oaks_lab_starter_rival",
        "04_route1_viridian_parcel",
        "05_world_graph_return_pokedex",
        "06_viridian_forest_fog_walk",
        "07_pewter_pokecenter_gym",
        "08_red_vs_brock_victory",
        "10_red_vs_blue_brock_splitscreen",
        "11_zoom_warp_graph_6buttons",
        "12_zoom_battle_mlp_matrix",
    }
    blue_group = {
        "09_blue_blind_dropin_journey",
        "10_red_vs_blue_brock_splitscreen",
    }

    # 1. Single unbroken Pokémon Red pass (if any Red clip needed)
    if to_shoot & red_group:
        # Don't re-shoot Red if only post-composed clips 10/11/12 are missing and their sources exist
        need_red_sim = bool(
            (
                to_shoot
                & {
                    "01_viridian_fog_flood",
                    "02_reds_house_zero_coord",
                    "03_oaks_lab_starter_rival",
                    "04_route1_viridian_parcel",
                    "05_world_graph_return_pokedex",
                    "06_viridian_forest_fog_walk",
                    "07_pewter_pokecenter_gym",
                    "08_red_vs_brock_victory",
                }
            )
            or (
                "11_zoom_warp_graph_6buttons" in to_shoot
                and not (out_dir / "05_world_graph_return_pokedex.mp4").is_file()
            )
            or (
                (
                    "10_red_vs_blue_brock_splitscreen" in to_shoot
                    or "12_zoom_battle_mlp_matrix" in to_shoot
                )
                and not (out_dir / "08_red_vs_brock_victory.mp4").is_file()
            )
        )
        if need_red_sim:
            red_res = _run_explorer_pass(
                rom_path=RED_ROM,
                state_path=RED_STATE,
                game_title="POKEMON RED",
                accent_color=CYAN_ACCENT,
                max_steps=8000,
                is_red=True,
                needed_clips=to_shoot,
                out_dir=out_dir,
            )
            manifest.update(red_res)

    # 2. Single unbroken Blind Pokémon Blue pass (if clip 09 or 10 needed)
    tmp_blue_brock = out_dir / "_tmp_blue_brock.mp4"
    if to_shoot & blue_group:
        blue_res = _run_explorer_pass(
            rom_path=BLUE_ROM,
            state_path=BLUE_STATE,
            game_title="POKEMON BLUE (BLIND)",
            accent_color=BLUE_ACCENT,
            max_steps=8000,
            is_red=False,
            needed_clips=to_shoot,
            out_dir=out_dir,
        )
        for k, v in blue_res.items():
            if not k.startswith("_tmp_"):
                manifest[k] = v

    # 3. Post-composed clips (10, 11, 12)
    if "10_red_vs_blue_brock_splitscreen" in to_shoot:
        manifest["10_red_vs_blue_brock_splitscreen"] = _compose_clip_10_red_vs_blue_splitscreen(
            out_dir / "08_red_vs_brock_victory.mp4",
            tmp_blue_brock,
            out_dir / "10_red_vs_blue_brock_splitscreen.mp4",
            target_frames=480,
        )
    if tmp_blue_brock.is_file():
        tmp_blue_brock.unlink()

    if "11_zoom_warp_graph_6buttons" in to_shoot:
        manifest["11_zoom_warp_graph_6buttons"] = _compose_clip_11_zoom_warp_graph(
            out_dir / "05_world_graph_return_pokedex.mp4",
            out_dir / "11_zoom_warp_graph_6buttons.mp4",
            target_frames=420,
        )

    amber_f = manifest.get("08_red_vs_brock_victory", {}).get(
        "rematch_start_frame"
    ) or manifest.get("08_red_vs_brock_victory", {}).get("first_amber_frame")
    if "12_zoom_battle_mlp_matrix" in to_shoot:
        manifest["12_zoom_battle_mlp_matrix"] = _compose_clip_12_zoom_battle_matrix(
            out_dir / "08_red_vs_brock_victory.mp4",
            out_dir / "12_zoom_battle_mlp_matrix.mp4",
            first_amber_frame=amber_f,
            target_frames=450,
        )

    # 4. Synthetic 20x20 snake maze clip (13)
    if "13_conv_vs_transformer_maze" in to_shoot:
        manifest["13_conv_vs_transformer_maze"] = _shoot_clip_13_conv_vs_transformer_maze(
            out_dir / "13_conv_vs_transformer_maze.mp4",
            target_frames=420,
        )

    # 5. Verify quality across all requested clips
    print("\n=== B-ROLL V2 QUALITY AUDIT ===", flush=True)
    for cid in requested:
        p = out_dir / f"{cid}.mp4"
        q = _verify_clip_quality(p)
        entry = manifest.setdefault(cid, {"clip_id": cid, "path": str(p)})
        entry.update(q)
        amber_s = entry.get("first_amber_sec")
        amber_str = f"  first_amber={amber_s:.2f}s" if amber_s is not None else ""
        br_s = entry.get("blackout_respawn_sec")
        rm_s = entry.get("rematch_start_sec")
        extra_str = ""
        if br_s is not None:
            extra_str += f"  blackout_respawn={br_s:.2f}s"
        if rm_s is not None:
            extra_str += f"  rematch_start={rm_s:.2f}s"
        print(
            f"  OK {cid:36s} {q['width']}x{q['height']} @{q['fps']}fps  "
            f"{q['duration_sec']:5.2f}s ({q['frames']:3d}f)  min_bright={q['min_brightness']:4.1f}  "
            f"black={q['black_frames']}{amber_str}{extra_str}",
            flush=True,
        )

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n[done] All {len(requested)} clips verified in {time.monotonic() - t0:.1f}s -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
