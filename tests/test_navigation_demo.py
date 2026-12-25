"""End-to-end integration tests for Milestones 1 & 2 (Transformer + Env + Visualizer + Web Stream)."""

from __future__ import annotations

import ast
from pathlib import Path

from scripts.run_navigation_demo import (
    SyntheticOverworldEnv,
    run_navigation_demo,
    world_goal_to_local,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_synthetic_navigation_demo_reaches_goal_and_exports_media(tmp_path: Path) -> None:
    mp4_path = tmp_path / "demo.mp4"
    png_path = tmp_path / "frame.png"

    result = run_navigation_demo(
        synthetic=True,
        synthetic_size=12,
        synthetic_seed=7,
        max_steps=80,
        fps=30,
        animate_wave=True,
        wave_stride=4,
        hold_final_frames=2,
        record_path=mp4_path,
        screenshot_path=png_path,
        serve=False,
    )

    assert result["reached_goal"] is True
    assert result["steps"] > 0
    assert result["param_count"] == 2017
    assert result["frames_rendered"] > result["steps"]
    assert png_path.is_file() and png_path.stat().st_size > 10_000
    assert mp4_path.is_file() and mp4_path.stat().st_size > 10_000


def test_navigation_demo_with_live_stream_server() -> None:
    result = run_navigation_demo(
        synthetic=True,
        synthetic_size=10,
        synthetic_seed=3,
        max_steps=40,
        fps=60,
        animate_wave=False,
        serve=True,
        host="127.0.0.1",
        port=0,
    )
    assert result["reached_goal"] is True
    assert result["frames_rendered"] >= result["steps"]


def test_world_goal_to_local_clamping() -> None:
    import numpy as np

    assert world_goal_to_local((10, 10), (12, 9), (4, 4), (9, 10)) == (6, 3)
    assert world_goal_to_local((10, 10), (50, -20), (4, 4), (9, 10)) == (9, 0)
    assert world_goal_to_local((10, 10), (0, 50), (4, 4), (9, 10)) == (0, 8)

    # Off-screen goal snaps to nearest walkable interior tile instead of outer black void wall
    room = np.zeros((9, 10), dtype=bool)
    room[2:7, 2:8] = True
    assert world_goal_to_local((7, 1), (3, 7), (4, 4), (9, 10), walkable=room) == (2, 6)


def test_repo_has_zero_training_or_backward_calls() -> None:
    """Enforce project-wide constraint: zero optimizers and zero .backward() anywhere in source."""
    for folder in ("models", "env", "viz", "scripts"):
        for py_file in (REPO_ROOT / folder).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and "optim" in node.module:
                    raise AssertionError(f"Forbidden optimizer import in {py_file}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "optim" in alias.name:
                            raise AssertionError(f"Forbidden optimizer import in {py_file}")
                if isinstance(node, ast.Attribute) and node.attr == "backward":
                    raise AssertionError(f"Forbidden .backward() call in {py_file}")
