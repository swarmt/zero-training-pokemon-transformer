"""Unit tests for v2 motion graphic cards, DeepMind charts, 16-screen mosaic, and thumbnail composer."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from scripts.plot_deepmind_charts import (
    render_bytes_vs_winrate_frontier,
    render_knockout_17_chart,
    render_wave_weights_card,
)
from scripts.shoot_broll_v2 import RaceTileState, compose_16screen_race_mosaic
from video.graphics_v2 import (
    GRAPHIC_IDS_V2,
    burn_subtitle_overlay,
    render_graphic_clip,
)
from viz.visualizer import (
    _MONO_BOLD_CANDIDATES,
    _MONO_REG_CANDIDATES,
    _SANS_BOLD_CANDIDATES,
    _SANS_REG_CANDIDATES,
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
    "card_wave_disclosures",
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
        lines=["Seventeen hand-set weights.", "Zero training steps and zero map coordinates."],
        act_label="ACT 1",
        badge_text="17 WEIGHTS  •  34 BYTES FP16",
    )
    assert np.array_equal(frame, orig), "burn_subtitle_overlay mutated input frame"
    assert burned.shape == (1080, 1920, 3) and burned.dtype == np.uint8
    assert not np.array_equal(burned, orig)


def test_graphics_v2_glyph_coverage() -> None:
    """Every character literal rendered by video/graphics_v2.py must exist in all 4 HUD fonts."""
    src_path = REPO_ROOT / "video" / "graphics_v2.py"
    src = src_path.read_text(encoding="utf-8")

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


def test_cached_chart_image_fails_loudly_without_jsons(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_cached_chart_image must never fabricate fallback benchmark data."""
    import video.graphics_v2 as g2

    monkeypatch.setattr(g2, "BENCHMARKS_DIR", tmp_path / "missing_benchmarks")
    monkeypatch.setattr(g2, "OUTPUTS_DIR", tmp_path / "missing_outputs")
    g2._cached_chart_image.cache_clear()
    try:
        for kind in ("weights", "knockout", "frontier"):
            with pytest.raises(FileNotFoundError):
                g2._cached_chart_image(kind)
    finally:
        g2._cached_chart_image.cache_clear()


def test_make_thumbnail_v2_synthetic_720p_and_1080p() -> None:
    mod = _load_thumbnail_v2_module()
    gh, gw = 24, 18
    walkable = np.ones((gh, gw), dtype=np.float32)
    walkable[:, 0] = 0.0
    walkable[:, -1] = 0.0
    seen = np.zeros((gh, gw), dtype=bool)
    seen[6:22, 3:15] = True
    frontier = mod._compute_frontier_mask(walkable, seen)
    assert frontier.shape == (gh, gw) and np.any(frontier)

    wave_f = np.zeros((gh, gw), dtype=np.float32)
    wave_f[6:22, 3:15] = np.linspace(1.0, 20.0, 16 * 12, dtype=np.float32).reshape(16, 12)
    gb = np.full((144, 160, 3), 196, dtype=np.uint8)
    gb[20:120, 30:130] = (64, 96, 72)

    path = [(8, 18), (8, 14), (8, 10), (8, 6)]
    t720 = mod.compose_thumbnail_v2(
        gb_screen=gb,
        walkable=walkable,
        seen_mask=seen,
        frontier_mask=frontier,
        wave=wave_f,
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
        wave=wave_f,
        player_xy=(8, 18),
        optimal_path=path,
        warp_positions=[(8, 21)],
        width=1920,
        height=1080,
    )
    assert t1080.shape == (1080, 1920, 3) and t1080.dtype == np.uint8


def test_plot_deepmind_charts_renders_all_three() -> None:
    # 1. Weights card (works even without JSONs)
    card = render_wave_weights_card()
    assert card.shape == (1080, 1920, 3) and card.dtype == np.uint8
    assert float(card.std()) > 15.0

    # 2. Knockout chart on synthetic 17-row data
    ko_data = {
        "knockouts": [
            {
                "index": i,
                "param": f"w[{i}]",
                "name": f"weight_{i}",
                "default_value": 10.0,
                "knockout_value": 0.0,
                "summary": {
                    "wins": max(0, 20 - i),
                    "total": 20,
                    "win_rate": max(0, 20 - i) / 20.0,
                    "wilson_95_ci": [
                        max(0.0, (20 - i) / 20.0 - 0.1),
                        min(1.0, (20 - i) / 20.0 + 0.05),
                    ],
                    "win_steps_mean": 12000.0 if i < 20 else None,
                },
            }
            for i in range(17)
        ]
    }
    ko_img = render_knockout_17_chart(ko_data, baseline_rate=0.99)
    assert ko_img.shape == (1080, 1920, 3) and ko_img.dtype == np.uint8
    assert float(ko_img.std()) > 15.0

    # 3. Bytes vs Win-Rate frontier + 200-dungeon OOD chart
    frontier_data = {
        "variants": [
            {
                "id": "random_walk_2w_scorer",
                "label": "Random Walk + 2w",
                "weight_bytes_fp16": 4,
                "persistent_state_bytes": 0,
                "total_bytes": 4,
                "summary": {"wins": 0, "total": 20, "win_rate": 0.0, "wilson_95_ci": [0.0, 0.16]},
                "milestones_reached": {},
            },
            {
                "id": "wave_default_4_58kb",
                "label": "WaveBrain 4.58 KB",
                "weight_bytes_fp16": 34,
                "persistent_state_bytes": 4688,
                "total_bytes": 4722,
                "summary": {"wins": 20, "total": 20, "win_rate": 1.0, "wilson_95_ci": [0.84, 1.0]},
                "milestones_reached": {},
            },
        ]
    }
    d_mock = {
        k: {
            "full_clear_rate": r,
            "full_clear_wilson_95": [max(0.0, r - 0.05), min(1.0, r + 0.05)],
            "mean_steps": 450.0,
        }
        for k, r in (("random", 0.0), ("greedy", 0.44), ("bfs_graph", 1.0), ("wave", 1.0))
    }
    fr_img = render_bytes_vs_winrate_frontier(frontier_data, d_mock, d_mock)
    assert fr_img.shape == (1080, 1920, 3) and fr_img.dtype == np.uint8
    assert float(fr_img.std()) > 15.0


def test_compose_16screen_race_mosaic_1080p() -> None:
    gb = np.full((144, 160, 3), 180, dtype=np.uint8)
    gb[24:120, 32:128] = (48, 96, 72)
    tiles = [
        RaceTileState(
            label=f"{'BLUE' if i >= 8 else 'RED'} d={i * 11}",
            is_blue=i >= 8,
            gb_screen=gb,
            step=1000 + i * 500,
            map_name="Viridian Forest" if i % 2 == 0 else "Pewter Gym",
            milestone_stage=min(6, i % 7),
            won=(i in (0, 8)),
        )
        for i in range(16)
    ]
    mosaic = compose_16screen_race_mosaic(tiles)
    assert mosaic.shape == (1080, 1920, 3) and mosaic.dtype == np.uint8
    assert float(mosaic.std()) > 18.0
