"""Unit tests for v2 422-param motion graphic cards, thumbnail composer, and dynamic HUD labels."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from video.graphics_v2 import (
    GRAPHIC_IDS_V2,
    burn_subtitle_overlay,
    render_graphic_clip,
    render_live_neuron_circuit_frame,
)
from viz.visualizer import (
    _MONO_BOLD_CANDIDATES,
    _MONO_REG_CANDIDATES,
    _SANS_BOLD_CANDIDATES,
    _SANS_REG_CANDIDATES,
    SplitScreenVisualizer,
    VizFrameData,
    _find_font_path,
    _load_font,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_V2_IDS = (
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


def _load_thumbnail_v2_module():
    path = REPO_ROOT / "scripts" / "make_thumbnail_v2.py"
    spec = importlib.util.spec_from_file_location("make_thumbnail_v2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_graphic_ids_v2_exact_set() -> None:
    assert GRAPHIC_IDS_V2 == EXPECTED_V2_IDS
    assert len(GRAPHIC_IDS_V2) == 9


@pytest.mark.parametrize("graphic_id", EXPECTED_V2_IDS)
def test_render_v2_card_animates_and_matches_1080p(graphic_id: str) -> None:
    frames = list(render_graphic_clip(graphic_id, duration_sec=0.8, fps=5))
    assert len(frames) == 4
    first, last = frames[0], frames[-1]
    assert first.shape == (1080, 1920, 3) and first.dtype == np.uint8
    assert last.shape == (1080, 1920, 3) and last.dtype == np.uint8
    assert not np.array_equal(first, last), f"{graphic_id} did not animate between start and end"
    assert float(last.std()) > 10.0


def test_unknown_v2_graphic_id_raises() -> None:
    with pytest.raises(ValueError, match="Unknown v2 graphic_id"):
        list(render_graphic_clip("card_nonexistent", duration_sec=0.5, fps=5))


def test_burn_subtitle_overlay_on_v2_card_non_mutating() -> None:
    frame = next(render_graphic_clip("card_384_neuron_circuit", duration_sec=0.5, fps=2))
    orig = frame.copy()
    burned = burn_subtitle_overlay(
        frame,
        lines=[
            "Three hundred eighty-four frozen floats.",
            "Zero training steps and zero map coordinates.",
        ],
        act_label="ACT 4",
        badge_text="384 PARAMS  •  768 BYTES FP16",
    )
    assert np.array_equal(frame, orig), "burn_subtitle_overlay mutated input frame"
    assert burned.shape == (1080, 1920, 3) and burned.dtype == np.uint8
    assert not np.array_equal(burned, orig)


def test_graphics_v2_editorial_and_glyph_audit() -> None:
    src_path = REPO_ROOT / "video" / "graphics_v2.py"
    src = src_path.read_text(encoding="utf-8")

    # Zero em-dashes, zero SLAM terminology, zero forbidden v1/error tokens or Python BFS
    assert "\u2014" not in src, "Found em-dash in video/graphics_v2.py"
    assert "slam" not in src.lower(), "Found 'SLAM' in video/graphics_v2.py"
    for forbidden in (
        "25,506",
        "25506",
        "659",
        "self-audit",
        "deque",
        "torch.optim",
        "16 relu neurons",
    ):
        assert forbidden not in src.lower(), (
            f"Found forbidden token {forbidden!r} in video/graphics_v2.py"
        )

    # Adversarial audit & 422-param accuracy locks (#146 + #156 + #164 + #183)
    for required in (
        "24 RELU NEURONS",
        "422 PARAMS",
        "844 BYTES FP16",
        "GoalMuxNet",
        "Abdelrahman Elsayed",
        "LLM-Written Transformers",
        "Chaohao Yang",
        "O(HW)/loop",
        "wWarpEntries",
        "Pallet Town",
        "94/100",
        "880-Line",
        "0x38000",
        "160/160",
        "scripts/run_benchmark.py",
    ):
        assert required in src, (
            f"Missing required audit string {required!r} in video/graphics_v2.py"
        )

    # Extract all string literals and verify 0 missing glyphs across all 4 fonts
    tree = ast.parse(src)
    str_lits = [
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    fonts = [
        _load_font(_find_font_path(_SANS_BOLD_CANDIDATES), 28),
        _load_font(_find_font_path(_SANS_REG_CANDIDATES), 28),
        _load_font(_find_font_path(_MONO_BOLD_CANDIDATES), 28),
        _load_font(_find_font_path(_MONO_REG_CANDIDATES), 28),
    ]
    notdefs = [bytes(f.getmask("\u0378")) for f in fonts]

    missing: list[tuple[str, str]] = []
    for ch in sorted(set("".join(str_lits))):
        if ord(ch) < 32 or ch == " ":
            continue
        for idx, fnt in enumerate(fonts):
            if bytes(fnt.getmask(ch)) == notdefs[idx]:
                missing.append((ch, hex(ord(ch))))
                break
    assert missing == [], f"Missing font glyphs in video/graphics_v2.py: {missing}"


def test_make_thumbnail_v2_synthetic_720p_and_1080p() -> None:
    src = (REPO_ROOT / "scripts" / "make_thumbnail_v2.py").read_text(encoding="utf-8")
    assert "slam" not in src.lower()
    assert "deque" not in src.lower()

    mod = _load_thumbnail_v2_module()
    gh, gw = 24, 18
    walkable = np.ones((gh, gw), dtype=np.float32)
    walkable[:, 0] = 0.0
    walkable[:, -1] = 0.0
    seen = np.zeros((gh, gw), dtype=bool)
    seen[6:22, 3:15] = True
    frontier = mod._compute_frontier_mask(walkable, seen)
    assert frontier.shape == (gh, gw) and np.any(frontier)

    wave = np.zeros((gh, gw), dtype=np.float32)
    wave[6:22, 3:15] = np.linspace(1.0, 20.0, 16 * 12, dtype=np.float32).reshape(16, 12)
    gb = np.full((144, 160, 3), 196, dtype=np.uint8)
    gb[20:120, 30:130] = (64, 96, 72)

    path = [(8, 18), (8, 14), (8, 10), (8, 6)]
    t720 = mod.compose_thumbnail_v2(
        gb_screen=gb,
        walkable=walkable,
        seen_mask=seen,
        frontier_mask=frontier,
        wave=wave,
        player_xy=(8, 18),
        optimal_path=path,
        warp_positions=[(8, 21)],
        width=1280,
        height=720,
    )
    assert t720.shape == (720, 1280, 3) and t720.dtype == np.uint8
    assert float(t720.std()) > 25.0

    t1080 = mod.compose_thumbnail_v2(
        gb_screen=gb,
        walkable=walkable,
        seen_mask=seen,
        frontier_mask=frontier,
        wave=wave,
        player_xy=(8, 18),
        optimal_path=path,
        warp_positions=[(8, 21)],
        width=1920,
        height=1080,
    )
    assert t1080.shape == (1080, 1920, 3) and t1080.dtype == np.uint8


def test_visualizer_dynamic_384_convnet_header_and_activations() -> None:
    viz = SplitScreenVisualizer(width=1920, height=1080)
    walk = np.ones((12, 12), dtype=np.float32)
    seen = np.ones((12, 12), dtype=bool)
    wave = np.linspace(1.0, 10.0, 144, dtype=np.float32).reshape(12, 12)
    gb = np.full((144, 160, 3), 160, dtype=np.uint8)
    acts = {
        "player_residual": np.ones(10, dtype=np.float32),
        "player_ffn_hidden": np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
        "player_head_oob_weights": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    }

    f_conv = viz.render_frame(
        VizFrameData(
            game_screen=gb,
            walkable=walk,
            wave=wave,
            player_xy=(5, 5),
            goal_xy=None,
            seen_mask=seen,
            param_count=422,
            mode="OVERWORLD_TRANSFORMER",
            quest_label="POKEMON BLUE",
            activations=acts,
        )
    )
    f_tx = viz.render_frame(
        VizFrameData(
            game_screen=gb,
            walkable=walk,
            wave=wave,
            player_xy=(5, 5),
            goal_xy=None,
            seen_mask=seen,
            param_count=712,
            mode="OVERWORLD_TRANSFORMER",
            activations=acts,
        )
    )
    assert f_conv.shape == (1080, 1920, 3)
    # Top-left title region must differ between <=450p ConvNet+GNN and >450p Transformer
    assert not np.array_equal(f_conv[20:90, 40:800], f_tx[20:90, 40:800])


def test_render_live_neuron_circuit_frame_all_3_modes() -> None:
    gb = np.full((144, 160, 3), 180, dtype=np.uint8)
    base_snap = {
        "stage_label": "OVERWORLD CONVNET",
        "caption": "Live test frame",
        "step_index": 123,
        "map_name": "VIRIDIAN FOREST",
        "active_modules": {"conv", "mux", "mode"},
        "conv_channels": (1.0, 0.0, 1.0, 12.0),
        "conv_sigma_r": 2.0,
        "conv_relus": (1.0, 0.0, 1.0),
        "conv_dir_logits": (12.0, 10.0, 9.0, 11.0),
        "mux_frontier_relus": (1.0, 0.0),
        "mux_tile_relus": (1.0, 0.0, 0.0),
        "mux_world_relu": 0.0,
        "mode_flags": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "mode_relus": (0.0, 0.0, 0.0, 0.0, 0.0),
        "mode_dir_gate": 12.0,
        "button_logits": (12.0, 10.0, 9.0, 11.0, 0.0, 0.0),
        "chosen_button": 0,
    }
    f_ow = render_live_neuron_circuit_frame(base_snap, gb_screen=gb, phase=0.2)
    battle_snap = dict(base_snap)
    battle_snap.update(
        {
            "stage_label": "BATTLE MLP",
            "active_modules": {"battle", "mode"},
            "battle_enemy_types": (4, 5),
            "battle_move_type": 8,
            "battle_move_relus": (14.91, 0.0, 0.0, 0.0),
            "battle_heal_relus": (0.0, 0.0),
            "battle_actions": (
                ("SCRATCH", 14.32),
                ("GROWL", 1.0),
                ("EMBER", 14.91),
                ("---", -1000.0),
                ("HEAL/SW", 0.0),
            ),
            "battle_chosen": 2,
            "mode_flags": (1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            "mode_relus": (0.0, 0.0, 1.0, 0.0, 0.0),
            "mode_dir_gate": 0.0,
            "button_logits": (0.0, 0.0, 0.0, 0.0, 50.0, 0.0),
            "chosen_button": 4,
        }
    )
    f_btl = render_live_neuron_circuit_frame(battle_snap, gb_screen=gb, phase=0.6)
    assert f_ow.shape == (1080, 1920, 3) and f_ow.dtype == np.uint8
    assert f_btl.shape == (1080, 1920, 3) and f_btl.dtype == np.uint8
    assert not np.array_equal(f_ow, f_btl)
