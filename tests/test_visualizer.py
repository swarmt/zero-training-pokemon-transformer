"""Tests for the 1080p split-screen visualizer and video recorder."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import cv2
import imageio
import numpy as np
import pytest
from PIL import Image

from viz import SplitScreenVisualizer, VizFrameData


def _make_sample_screen(h: int = 144, w: int = 160, channels: int = 3) -> np.ndarray:
    rng = np.random.default_rng(42)
    screen = rng.integers(0, 255, size=(h, w, channels), dtype=np.uint8)
    if channels == 4:
        screen[:, :, 3] = 255
    return screen


def _make_bfs_wave_history(
    walkable: np.ndarray,
    goal_xy: tuple[int, int],
    max_iters: int = 12,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Compute a genuine BFS wave history of shape (T, H, W) and an optimal path."""
    gh, gw = walkable.shape
    dist = np.full((gh, gw), -1, dtype=np.int32)
    gx, gy = goal_xy
    dist[gy, gx] = 0
    q: deque[tuple[int, int]] = deque([(gx, gy)])
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < gw and 0 <= ny < gh and walkable[ny, nx] and dist[ny, nx] == -1:
                dist[ny, nx] = dist[y, x] + 1
                q.append((nx, ny))

    history = np.zeros((max_iters, gh, gw), dtype=np.float32)
    for t in range(max_iters):
        mask = (dist >= 0) & (dist <= t)
        history[t, mask] = 0.9 ** dist[mask]

    # Pick a path from a reachable cell back to goal
    path: list[tuple[int, int]] = []
    reachable = np.argwhere(dist > 0)
    if len(reachable) > 0:
        sy, sx = reachable[-1]
        cx, cy = int(sx), int(sy)
        path.append((cx, cy))
        while (cx, cy) != (gx, gy):
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < gw and 0 <= ny < gh and dist[ny, nx] == dist[cy, cx] - 1:
                    cx, cy = nx, ny
                    path.append((cx, cy))
                    break
            else:
                break
    return history, path


def _make_frame_data(
    grid_shape: tuple[int, int] = (20, 20),
    mode: str = "OVERWORLD_TRANSFORMER",
    with_path: bool = True,
    with_logits: bool = True,
    channels: int = 3,
    float_walkable: bool = False,
) -> VizFrameData:
    gh, gw = grid_shape
    walk = np.ones((gh, gw), dtype=bool)
    walk[0, :] = False
    walk[-1, :] = False
    walk[:, 0] = False
    walk[:, -1] = False
    if gh >= 6 and gw >= 6:
        walk[1 : gh - 2, gw // 2] = False
        walk[gh // 2, gw // 2] = True

    player_xy = (1, gh - 2)
    goal_xy = (gw - 2, 1)
    walk[player_xy[1], player_xy[0]] = True
    walk[goal_xy[1], goal_xy[0]] = True

    history, path = _make_bfs_wave_history(walk, goal_xy, max_iters=max(gh, gw))
    wave = history[-1]
    walk_arr: np.ndarray = walk.astype(np.float32) if float_walkable else walk

    return VizFrameData(
        game_screen=_make_sample_screen(144, 160, channels=channels),
        walkable=walk_arr,
        wave=wave,
        player_xy=player_xy,
        goal_xy=goal_xy,
        logits=np.array([-1.2, 0.4, -0.5, 3.7], dtype=np.float32) if with_logits else None,
        chosen_action=3 if with_logits else None,
        optimal_path=path if with_path else None,
        mode=mode,
        param_count=2017,
        iteration=history.shape[0] // 2,
        total_iterations=history.shape[0],
        map_name="Viridian Forest",
        world_player_xy=(17, 42),
        world_goal_xy=(32, 27),
        badges=2,
        step_index=314,
    )


@pytest.fixture(scope="module")
def visualizer() -> SplitScreenVisualizer:
    viz = SplitScreenVisualizer(width=1920, height=1080, fps=30)
    yield viz
    viz.close()


@pytest.mark.parametrize("grid_shape", [(9, 10), (20, 20)])
@pytest.mark.parametrize("mode", ["OVERWORLD_TRANSFORMER", "BATTLE_MLP"])
@pytest.mark.parametrize("with_path", [True, False])
@pytest.mark.parametrize("with_logits", [True, False])
def test_render_frame_matrix(
    visualizer: SplitScreenVisualizer,
    grid_shape: tuple[int, int],
    mode: str,
    with_path: bool,
    with_logits: bool,
) -> None:
    data = _make_frame_data(
        grid_shape=grid_shape,
        mode=mode,
        with_path=with_path,
        with_logits=with_logits,
    )
    frame = visualizer.render_frame(data)
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (1080, 1920, 3)
    assert frame.dtype == np.uint8
    assert int(frame.max()) > 0
    assert int(frame.min()) < int(frame.max())


def test_render_frame_modes_visually_distinct(visualizer: SplitScreenVisualizer) -> None:
    overworld = visualizer.render_frame(_make_frame_data(mode="OVERWORLD_TRANSFORMER"))
    battle = visualizer.render_frame(_make_frame_data(mode="BATTLE_MLP"))
    assert not np.array_equal(overworld, battle)


def test_render_frame_rgba_and_float_walkable(visualizer: SplitScreenVisualizer) -> None:
    data = _make_frame_data(grid_shape=(9, 10), channels=4, float_walkable=True)
    frame = visualizer.render_frame(data)
    assert frame.shape == (1080, 1920, 3)
    assert frame.dtype == np.uint8


def test_render_wave_animation_distinct_frames(visualizer: SplitScreenVisualizer) -> None:
    base = _make_frame_data(grid_shape=(9, 10), with_path=True, with_logits=True)
    walk = base.walkable > 0.5
    history, path = _make_bfs_wave_history(walk, base.goal_xy, max_iters=10)
    base.optimal_path = path

    frames = visualizer.render_wave_animation(
        base_data=base,
        wave_history=history,
        stride=2,
        hold_final_frames=3,
        record=False,
    )
    # indices for range(0, 10, 2) = [0, 2, 4, 6, 8] + final 9 -> 6 frames + 3 holds = 9
    assert len(frames) == 9
    for f in frames:
        assert f.shape == (1080, 1920, 3)
        assert f.dtype == np.uint8

    # Expanding wave frames must be distinct from one another
    assert not np.array_equal(frames[0], frames[2])
    assert not np.array_equal(frames[2], frames[5])
    # Held final frames match the final converged frame
    assert np.array_equal(frames[-1], frames[-2])
    assert np.array_equal(frames[-2], frames[-3])


def test_save_screenshot(visualizer: SplitScreenVisualizer, tmp_path: Path) -> None:
    data = _make_frame_data(grid_shape=(20, 20))
    frame = visualizer.render_frame(data)
    out_png = tmp_path / "subdir" / "shot.png"
    visualizer.save_screenshot(frame, out_png)

    assert out_png.is_file()
    assert out_png.stat().st_size > 0
    with Image.open(out_png) as img:
        assert img.size == (1920, 1080)
        assert img.mode == "RGB"
        loaded = np.asarray(img)
        assert np.array_equal(loaded, frame)


def test_mp4_video_recording(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "test.mp4"
    base = _make_frame_data(grid_shape=(9, 10))
    walk = base.walkable > 0.5
    history, path = _make_bfs_wave_history(walk, base.goal_xy, max_iters=6)
    base.optimal_path = path

    with SplitScreenVisualizer(
        width=1920,
        height=1080,
        fps=30,
        output_video_path=out_mp4,
        show_window=False,
    ) as viz:
        assert viz.video_backend is None
        first = viz.render_and_record(base)
        assert first.shape == (1080, 1920, 3)
        assert viz.video_backend == "ffmpeg"
        frames = viz.render_wave_animation(
            base_data=base,
            wave_history=history,
            stride=2,
            hold_final_frames=2,
            record=True,
        )
        assert len(frames) > 0

    assert viz.video_backend == "ffmpeg"
    # Idempotent close() calls after context exit must not fail or corrupt MP4
    viz.close()
    viz.close()

    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 1024

    # Validate the MP4 is genuinely decodable and encoded with libx264/yuv420p
    reader = imageio.get_reader(str(out_mp4))
    try:
        meta = reader.get_meta_data()
        assert "h264" in str(meta.get("codec", "")).lower()
        assert meta.get("size") == (1920, 1080)
        assert abs(float(meta.get("fps", 0)) - 30.0) < 0.5
        decoded_first = reader.get_data(0)
        assert decoded_first.shape == (1080, 1920, 3)
        assert decoded_first.dtype == np.uint8
    finally:
        reader.close()

    # Also verify OpenCV VideoCapture can open it
    cap = cv2.VideoCapture(str(out_mp4))
    try:
        assert cap.isOpened()
        ok, bgr = cap.read()
        assert ok
        assert bgr.shape == (1080, 1920, 3)
    finally:
        cap.release()


def test_mp4_finalized_on_keyboard_interrupt(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "interrupted.mp4"
    data = _make_frame_data(grid_shape=(9, 10))

    with (
        pytest.raises(KeyboardInterrupt),
        SplitScreenVisualizer(
            width=1920,
            height=1080,
            fps=30,
            output_video_path=out_mp4,
            show_window=False,
        ) as viz,
    ):
        viz.render_and_record(data)
        viz.render_and_record(data)
        raise KeyboardInterrupt

    assert viz.video_backend == "ffmpeg"
    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 1024
    reader = imageio.get_reader(str(out_mp4))
    try:
        frame0 = reader.get_data(0)
        assert frame0.shape == (1080, 1920, 3)
    finally:
        reader.close()


def test_poll_key_headless_and_hotkeys(
    visualizer: SplitScreenVisualizer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Headless show_window=False cleanly returns None
    assert visualizer.poll_key() is None

    # show_window=True degrades gracefully in headless OpenCV (no crash)
    data = _make_frame_data(grid_shape=(9, 10))
    with SplitScreenVisualizer(width=1920, height=1080, show_window=True) as viz_win:
        frame = viz_win.render_frame(data)
        assert frame.shape == (1080, 1920, 3)
        assert viz_win.poll_key() is None

    # Mocked HighGUI window returns lowercase 's' and 'q' from poll_key()
    key_queue = [ord("S"), ord("q"), -1]
    monkeypatch.setattr(cv2, "imshow", lambda _name, _img: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda _name: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _delay: key_queue.pop(0) if key_queue else -1)

    with SplitScreenVisualizer(width=1920, height=1080, show_window=True) as viz_gui:
        viz_gui.render_frame(data)  # captures 'S' during render_frame
        assert viz_gui.poll_key() == "s"
        assert viz_gui.poll_key() == "q"
        assert viz_gui.poll_key() is None


def test_render_battle_mlp_5_bars_and_quest_label(visualizer: SplitScreenVisualizer) -> None:
    base = _make_frame_data(
        grid_shape=(9, 10), mode="BATTLE_MLP", with_path=False, with_logits=False
    )
    battle_labels = ("BUBBLE", "TACKLE", "TAIL WHIP", "---", "HEAL/SW")
    battle_logits = np.array([120.0, 40.0, 2.5, -1000.0, 0.0], dtype=np.float32)

    data_move = VizFrameData(
        game_screen=base.game_screen,
        walkable=base.walkable,
        wave=base.wave,
        player_xy=base.player_xy,
        goal_xy=base.goal_xy,
        logits=battle_logits,
        chosen_action=0,
        optimal_path=None,
        mode="BATTLE_MLP",
        param_count=2497,
        iteration=12,
        total_iterations=18,
        map_name="Pewter Gym",
        world_player_xy=(4, 2),
        world_goal_xy=(4, 1),
        badges=0,
        step_index=812,
        action_labels=battle_labels,
        quest_label="Pewter Gym — Defeat Brock",
    )
    frame_move = visualizer.render_frame(data_move)
    assert frame_move.shape == (1080, 1920, 3)
    assert frame_move.dtype == np.uint8

    # Also verify selecting HEAL/SW (5th action index = 4) and no-logits with 5 labels
    data_heal = VizFrameData(
        game_screen=base.game_screen,
        walkable=base.walkable,
        wave=base.wave,
        player_xy=base.player_xy,
        goal_xy=base.goal_xy,
        logits=np.array([120.0, 40.0, 2.5, -1000.0, 250.0], dtype=np.float32),
        chosen_action=4,
        mode="BATTLE_MLP",
        action_labels=battle_labels,
        quest_label="Pewter Gym — Defeat Brock",
    )
    frame_heal = visualizer.render_frame(data_heal)
    assert frame_heal.shape == (1080, 1920, 3)
    assert not np.array_equal(frame_move, frame_heal)

    # Verify quest_label visually updates the footer strip
    data_no_quest = VizFrameData(
        game_screen=base.game_screen,
        walkable=base.walkable,
        wave=base.wave,
        player_xy=base.player_xy,
        goal_xy=base.goal_xy,
        logits=battle_logits,
        chosen_action=0,
        mode="BATTLE_MLP",
        action_labels=battle_labels,
        quest_label="",
    )
    frame_no_quest = visualizer.render_frame(data_no_quest)
    assert not np.array_equal(frame_move, frame_no_quest)

    # Verify logits=None with 5 action_labels renders cleanly without crashing
    data_no_logits = VizFrameData(
        game_screen=base.game_screen,
        walkable=base.walkable,
        wave=base.wave,
        player_xy=base.player_xy,
        goal_xy=base.goal_xy,
        logits=None,
        chosen_action=None,
        mode="BATTLE_MLP",
        action_labels=battle_labels,
        quest_label="Oak's Lab — Rival Battle",
    )
    frame_no_logits = visualizer.render_frame(data_no_logits)
    assert frame_no_logits.shape == (1080, 1920, 3)


def test_render_full_maps_and_performance(visualizer: SplitScreenVisualizer) -> None:
    """Verify full Pokemon Red map dimensions (48x34 Viridian Forest, 72x20 Route 2, 36x40 City)."""
    for grid_shape in ((48, 34), (72, 20), (36, 40)):
        data = _make_frame_data(grid_shape=grid_shape, with_path=True, with_logits=True)
        # Put goal on top border and player on bottom border to verify no marker clipping
        gh, gw = grid_shape
        data.goal_xy = (1, 0)
        data.player_xy = (gw // 2, gh - 1)
        data.quest_label = f"Full Map {gh}x{gw} — Single Goal Navigation"

        frame = visualizer.render_frame(data)
        assert frame.shape == (1080, 1920, 3)
        assert frame.dtype == np.uint8

    # Benchmark 48x34 (1,632 tokens) specifically
    forest_data = _make_frame_data(grid_shape=(48, 34), with_path=True, with_logits=True)
    forest_data.quest_label = "Viridian Forest — Exit North (1, 0)"
    visualizer.render_frame(forest_data)  # warmup
    n = 15
    t0 = time.perf_counter()
    for _ in range(n):
        visualizer.render_frame(forest_data)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n
    assert avg_ms < 40.0, f"Expected fast 48x34 1080p rendering, got {avg_ms:.2f} ms/frame"


def test_render_overworld_and_battle_live_activations(visualizer: SplitScreenVisualizer) -> None:
    """Verify both 394-param overworld activation strip and 265-param battle neural canvas."""
    # 1. Overworld 48x34 full map + live 394-param activations
    ow_data = _make_frame_data(
        grid_shape=(48, 34), mode="OVERWORLD_TRANSFORMER", with_path=True, with_logits=True
    )
    ow_data.param_count = 659
    ow_data.quest_label = "Viridian Forest — Exit North (1, 0)"
    ow_plain = visualizer.render_frame(ow_data)

    ow_data.activations = {
        "player_residual": np.array(
            [0.0, 23.0, 529.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0, 0.0], dtype=np.float32
        ),
        "player_ffn_hidden": np.array([2.0, 1.0, 1.0, 2.0], dtype=np.float32),
        "player_head_oob_weights": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    ow_act = visualizer.render_frame(ow_data)
    assert ow_act.shape == (1080, 1920, 3)
    assert ow_act.dtype == np.uint8
    assert not np.array_equal(ow_plain, ow_act)

    # 2. Battle 265-param neural activation view (15x15 type chart + 4x4 move ReLU + 2 heal ReLU)
    tc = np.zeros((15, 15), dtype=np.float32)
    tc[9, 5] = 1.0  # WAT vs RCK = 2x
    tc[9, 4] = 1.0  # WAT vs GND = 2x
    tc[0, 5] = -1.0  # NOR vs RCK = 0.5x
    tc[0, 7] = -50.0  # NOR vs GHO = 0x

    enemy_vec = np.zeros(15, dtype=np.float32)
    enemy_vec[4] = 1.0  # GND
    enemy_vec[5] = 1.0  # RCK

    move_oh = np.zeros((4, 15), dtype=np.float32)
    move_oh[0, 9] = 1.0  # BUBBLE (WAT)
    move_oh[1, 0] = 1.0  # TACKLE (NOR)
    move_oh[2, 0] = 1.0  # TAIL WHIP (NOR)

    battle_data = _make_frame_data(
        grid_shape=(14, 10), mode="BATTLE_MLP", with_path=False, with_logits=False
    )
    battle_data.param_count = 659
    battle_data.logits = np.array([16.9, 14.1, 1.0, -1000.0, 0.0], dtype=np.float32)
    battle_data.chosen_action = 0
    battle_data.action_labels = ("BUBBLE", "TACKLE", "TAIL WHIP", "---", "HEAL/SW")
    battle_data.quest_label = "Pewter Gym — Defeat Brock"

    battle_plain = visualizer.render_frame(battle_data)
    battle_data.activations = {
        "type_chart_weights": tc,
        "enemy_type_vec": enemy_vec,
        "move_type_onehot": move_oh,
        "enemy_type_eff": tc @ enemy_vec,
        "move_hidden": np.array(
            [
                [16.91, 0.0, 0.0, 0.0],
                [14.13, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        "heal_hidden": np.array([0.0, 0.0], dtype=np.float32),
        "hp_ratio": 0.86,
        "has_potion": True,
        "heal_threshold": 0.35,
    }
    battle_act = visualizer.render_frame(battle_data)
    assert battle_act.shape == (1080, 1920, 3)
    assert battle_act.dtype == np.uint8
    assert not np.array_equal(battle_plain, battle_act)

    # Also test triggered heal gate (<35% HP + potion)
    battle_data.activations = dict(
        battle_data.activations,
        heal_hidden=np.array([150.0, 149.0], dtype=np.float32),
        hp_ratio=0.20,
        has_potion=True,
    )
    battle_data.logits = np.array([16.9, 14.1, 1.0, -1000.0, 30.0], dtype=np.float32)
    battle_data.chosen_action = 4
    battle_heal = visualizer.render_frame(battle_data)
    assert not np.array_equal(battle_act, battle_heal)

    # Verify fast rendering (<15ms target, generous 40ms CI guard)
    for sample in (ow_data, battle_data):
        visualizer.render_frame(sample)
        n = 15
        t0 = time.perf_counter()
        for _ in range(n):
            visualizer.render_frame(sample)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n
        assert avg_ms < 40.0, f"Activation render too slow: {avg_ms:.2f} ms/frame"


def test_render_frame_performance(visualizer: SplitScreenVisualizer) -> None:
    data = _make_frame_data(grid_shape=(20, 20))
    data.quest_label = "Viridian Forest — Head North"
    # Warmup
    visualizer.render_frame(data)
    n = 15
    t0 = time.perf_counter()
    for _ in range(n):
        visualizer.render_frame(data)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n
    # Generous CI guard while still verifying fast rendering
    assert avg_ms < 40.0, f"Expected fast 1080p rendering, got {avg_ms:.2f} ms/frame"
