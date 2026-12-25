"""End-to-end integration tests for Navigation Demo, Checkpointing, MP4 Capture, and Web Stream."""

from __future__ import annotations

import ast
import json
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from env import BattleMode, GameState, PokemonRedEnv
from scripts.run_navigation_demo import (
    SyntheticOverworldEnv,
    _parse_args,
    run_navigation_demo,
    world_goal_to_local,
)
from viz import SplitScreenVisualizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _assert_valid_decodable_mp4(mp4_path: Path, min_frames: int = 1) -> int:
    assert mp4_path.is_file(), f"MP4 missing: {mp4_path}"
    assert mp4_path.stat().st_size > 10_000, f"MP4 suspiciously small: {mp4_path.stat().st_size}"
    cap = cv2.VideoCapture(str(mp4_path))
    try:
        assert cap.isOpened(), f"OpenCV failed to open MP4: {mp4_path}"
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (1080, 1920, 3)
            frames += 1
        assert frames >= min_frames, f"Expected >= {min_frames} decoded frames, got {frames}"
        return frames
    finally:
        cap.release()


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
        headless=True,
    )

    assert result["reached_goal"] is True
    assert result["steps"] > 0
    assert result["param_count"] == 2017
    assert result["frames_rendered"] > result["steps"]
    assert result["interrupted"] is False
    assert result["video_backend"] == "ffmpeg"
    assert png_path.is_file() and png_path.stat().st_size > 10_000
    _assert_valid_decodable_mp4(mp4_path, min_frames=5)


def test_navigation_demo_with_live_stream_server() -> None:
    result = run_navigation_demo(
        synthetic=True,
        synthetic_size=10,
        synthetic_seed=3,
        max_steps=40,
        fps=60,
        animate_wave=False,
        serve=True,
        headless=True,
        host="127.0.0.1",
        port=0,
    )
    assert result["reached_goal"] is True
    assert result["frames_rendered"] >= result["steps"]


def test_world_goal_to_local_clamping() -> None:
    assert world_goal_to_local((10, 10), (12, 9), (4, 4), (9, 10)) == (6, 3)
    assert world_goal_to_local((10, 10), (50, -20), (4, 4), (9, 10)) == (9, 0)
    assert world_goal_to_local((10, 10), (0, 50), (4, 4), (9, 10)) == (0, 8)

    room = np.zeros((9, 10), dtype=bool)
    room[2:7, 2:8] = True
    assert world_goal_to_local((7, 1), (3, 7), (4, 4), (9, 10), walkable=room) == (2, 6)


class _ScriptedCheckpointEnv:
    """Deterministic mock env triggering map change, battle 0->1/2, stuck, and manual checkpoints."""

    def __init__(self, states: list[GameState], *, interrupt_at_step: int | None = None) -> None:
        self._states = states
        self._idx = 0
        self._interrupt_at_step = interrupt_at_step
        self.loaded_paths: list[Path] = []
        self.saved_paths: list[Path] = []
        self.manual_paths: list[Path] = []

    def load_checkpoint(self, path: str | Path) -> GameState:
        p = Path(path)
        assert p.is_file()
        self.loaded_paths.append(p)
        return self.get_state()

    def save_checkpoint(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"state-idx-{self._idx}".encode("utf-8"))
        self.saved_paths.append(p)
        return p

    def save_manual_checkpoint(self, directory: str | Path = "states/manual") -> Path:
        st = self.get_state()
        p = Path(directory) / f"manual_test_map_{st.map_id:02X}_{len(self.manual_paths)}.state"
        self.save_checkpoint(p)
        self.manual_paths.append(p)
        return p

    def get_state(self) -> GameState:
        return self._states[min(self._idx, len(self._states) - 1)]

    def step_action(self, action: int) -> GameState:
        if self._interrupt_at_step is not None and self._idx >= self._interrupt_at_step:
            raise KeyboardInterrupt("Simulated Ctrl+C")
        self._idx += 1
        return self.get_state()

    def get_screen(self) -> np.ndarray:
        screen = np.zeros((144, 160, 3), dtype=np.uint8)
        screen[:, :, 1] = 180
        return screen

    def close(self) -> None:
        return None


def _mk_state(map_id: int, x: int, y: int, battle_mode: BattleMode = BattleMode.OVERWORLD) -> GameState:
    return GameState(
        map_id=map_id,
        map_name=f"Map 0x{map_id:02X}",
        player_x=x,
        player_y=y,
        battle_mode=battle_mode,
        badges_mask=0,
        badge_count=0,
        party_count=1,
        party=[],
        local_walkable=np.ones((9, 10), dtype=bool),
        local_player_xy=(4, 4),
    )


def test_auto_checkpoint_map_battle_stuck_and_state_load(tmp_path: Path) -> None:
    """Verify --state loading plus AutoCheckpointer firing on map change, battle 0->1/2, and stuck."""
    init_state_file = tmp_path / "initial.state"
    init_state_file.write_bytes(b"mock-initial-state")

    # Sequence:
    # 0: map 0 (5,5) overworld
    # 1: map 12 (10,35) overworld -> map_12_1.state
    # 2: map 12 (10,34) wild battle -> battle_1_map_12_2.state
    # 3: map 12 (10,34) overworld (battle exit)
    # 4: map 12 (10,33) trainer battle -> battle_2_map_12_4.state
    # 5..32: map 12 (10,33) overworld stuck for >= 25 steps -> stuck_map_12_*.state
    states = [
        _mk_state(0, 5, 5, BattleMode.OVERWORLD),
        _mk_state(12, 10, 35, BattleMode.OVERWORLD),
        _mk_state(12, 10, 34, BattleMode.WILD),
        _mk_state(12, 10, 34, BattleMode.OVERWORLD),
        _mk_state(12, 10, 33, BattleMode.TRAINER),
    ] + [_mk_state(12, 10, 33, BattleMode.OVERWORLD) for _ in range(28)]

    env = _ScriptedCheckpointEnv(states)
    auto_dir = tmp_path / "auto"
    manual_dir = tmp_path / "manual"

    # Also exercise manual S hotkey via visualizer.poll_key()
    viz = SplitScreenVisualizer(width=1920, height=1080, fps=30, show_window=False)
    poll_calls = {"n": 0}

    def _mock_poll_key() -> str | None:
        poll_calls["n"] += 1
        return "s" if poll_calls["n"] == 2 else None

    viz.poll_key = _mock_poll_key  # type: ignore[method-assign]

    result = run_navigation_demo(
        state_path=init_state_file,
        goal_xy=(19, 0),
        max_steps=32,
        animate_wave=False,
        headless=True,
        auto_checkpoint=True,
        auto_checkpoint_dir=auto_dir,
        manual_checkpoint_dir=manual_dir,
        stuck_threshold=25,
        env_override=env,
        visualizer_override=viz,
    )

    assert env.loaded_paths == [init_state_file]
    names = sorted(p.name for p in auto_dir.glob("*.state"))
    assert any(n.startswith("map_12_") for n in names), f"Missing map checkpoint in {names}"
    assert any(n.startswith("battle_1_map_12_") for n in names), f"Missing wild battle checkpoint in {names}"
    assert any(n.startswith("battle_2_map_12_") for n in names), f"Missing trainer battle checkpoint in {names}"
    assert any(n.startswith("stuck_map_12_") for n in names), f"Missing stuck checkpoint in {names}"
    assert len(result["manual_checkpoints"]) == 1
    assert Path(result["manual_checkpoints"][0]).is_file()


def test_keyboard_interrupt_still_finalizes_valid_mp4(tmp_path: Path) -> None:
    """Pressing Ctrl+C (KeyboardInterrupt) mid-recording must finalize a valid decodable MP4."""
    mp4_path = tmp_path / "interrupted.mp4"
    states = [_mk_state(0, 5 + i, 5) for i in range(20)]
    env = _ScriptedCheckpointEnv(states, interrupt_at_step=5)

    result = run_navigation_demo(
        goal_xy=(19, 5),
        max_steps=20,
        fps=30,
        animate_wave=False,
        record_path=mp4_path,
        headless=True,
        auto_checkpoint=False,
        env_override=env,
    )

    assert result["interrupted"] is True
    assert result["frames_rendered"] >= 5
    _assert_valid_decodable_mp4(mp4_path, min_frames=5)


@pytest.mark.skipif(
    not Path("roms/pokemon_red.gb").is_file() or not Path("states/pallet_town.state").is_file(),
    reason="Real Pokémon Red ROM or pallet_town.state not present",
)
def test_real_rom_checkpoint_roundtrip_and_headless_mp4_record(tmp_path: Path) -> None:
    """Verify real-ROM save_checkpoint/load_checkpoint roundtrip + --headless --record MP4."""
    ckpt_path = tmp_path / "roundtrip.state"
    with PokemonRedEnv("roms/pokemon_red.gb", window="null") as env:
        s0 = env.load_checkpoint("states/pallet_town.state")
        saved = env.save_checkpoint(ckpt_path)
        assert saved == ckpt_path and ckpt_path.is_file()
        s1 = env.step_action(3)  # RIGHT
        assert (s1.player_x, s1.player_y) != (s0.player_x, s0.player_y)
        s_restored = env.load_checkpoint(ckpt_path)
        assert (s_restored.map_id, s_restored.player_x, s_restored.player_y) == (
            s0.map_id,
            s0.player_x,
            s0.player_y,
        )

    mp4_path = tmp_path / "pallet_clip.mp4"
    auto_dir = tmp_path / "auto"
    result = run_navigation_demo(
        rom_path="roms/pokemon_red.gb",
        state_path=ckpt_path,
        goal_xy=(8, 6),
        max_steps=8,
        fps=30,
        animate_wave=False,
        record_path=mp4_path,
        headless=True,
        auto_checkpoint=True,
        auto_checkpoint_dir=auto_dir,
    )
    assert result["reached_goal"] is True
    assert result["interrupted"] is False
    assert result["video_backend"] == "ffmpeg"
    _assert_valid_decodable_mp4(mp4_path, min_frames=3)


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
