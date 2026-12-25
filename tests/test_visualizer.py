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
        first = viz.render_and_record(base)
        assert first.shape == (1080, 1920, 3)
        frames = viz.render_wave_animation(
            base_data=base,
            wave_history=history,
            stride=2,
            hold_final_frames=2,
            record=True,
        )
        assert len(frames) > 0

    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 1024

    # Validate the MP4 is genuinely decodable
    reader = imageio.get_reader(str(out_mp4))
    try:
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


def test_render_frame_performance(visualizer: SplitScreenVisualizer) -> None:
    data = _make_frame_data(grid_shape=(20, 20))
    # Warmup
    visualizer.render_frame(data)
    n = 15
    t0 = time.perf_counter()
    for _ in range(n):
        visualizer.render_frame(data)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n
    # Generous CI guard while still verifying fast rendering
    assert avg_ms < 40.0, f"Expected fast 1080p rendering, got {avg_ms:.2f} ms/frame"
