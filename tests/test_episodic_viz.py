"""Tests for Fog-of-War Episodic Map, cross-map warp graph, and 6-button HUD rendering."""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import pytest

from viz import SplitScreenVisualizer, VizFrameData

SIX_BUTTON_LABELS = ("UP", "DOWN", "LEFT", "RIGHT", "A", "B")


def _make_episodic_fixture(
    gh: int = 24,
    gw: int = 24,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[int, int],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Create a realistic mid-exploration episodic map grid with Fog-of-War, visited trail, warps, and frontiers."""
    walk = np.ones((gh, gw), dtype=bool)
    walk[0, :] = walk[-1, :] = walk[:, 0] = walk[:, -1] = False
    walk[4:16, 10] = False
    walk[10, 10] = True
    walk[12:22, 16] = False
    walk[18, 16] = True

    seen = np.zeros((gh, gw), dtype=bool)
    # Simulate Red walking from bottom-left (4, 20) up and right, revealing 9x10 viewports
    visited = np.zeros((gh, gw), dtype=bool)
    walked = [
        (4, 20),
        (4, 19),
        (4, 18),
        (5, 18),
        (6, 18),
        (7, 18),
        (8, 18),
        (8, 17),
        (8, 16),
        (8, 15),
        (8, 14),
        (8, 13),
        (8, 12),
        (8, 11),
        (8, 10),
        (9, 10),
        (10, 10),
        (11, 10),
    ]
    for wx, wy in walked:
        visited[wy, wx] = True
        y0, y1 = max(0, wy - 4), min(gh, wy + 5)
        x0, x1 = max(0, wx - 4), min(gw, wx + 6)
        seen[y0:y1, x0:x1] = True

    player_xy = walked[-1]
    # Frontier = revealed walkable cells touching unseen fog
    frontier = np.zeros((gh, gw), dtype=bool)
    for y in range(gh):
        for x in range(gw):
            if seen[y, x] and walk[y, x]:
                for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < gw and 0 <= ny < gh and not seen[ny, nx]:
                        frontier[y, x] = True
                        break

    # Multi-source BFS wave from all frontier cells
    dist = np.full((gh, gw), -1, dtype=np.int32)
    q: deque[tuple[int, int]] = deque()
    for y, x in np.argwhere(frontier):
        dist[y, x] = 0
        q.append((int(x), int(y)))
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < gw
                and 0 <= ny < gh
                and seen[ny, nx]
                and walk[ny, nx]
                and dist[ny, nx] == -1
            ):
                dist[ny, nx] = dist[y, x] + 1
                q.append((nx, ny))

    max_d = max(1, int(dist.max()))
    wave = np.where(dist >= 0, (max_d + 1 - dist).astype(np.float32), 0.0)

    # Trace shortest path from player_xy to nearest frontier
    path = [player_xy]
    cx, cy = player_xy
    while dist[cy, cx] > 0:
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < gw and 0 <= ny < gh and dist[ny, nx] == dist[cy, cx] - 1:
                path.append((nx, ny))
                cx, cy = nx, ny
                break
        else:
            break

    warps = [(4, 21), (12, 7), (20, 2)]  # first two revealed, third hidden in fog
    return walk, wave, seen, visited, frontier, player_xy, warps, path


def _make_world_graph(n_nodes: int = 7) -> dict:
    labels = [
        "Red's 2F",
        "Red's 1F",
        "Pallet Town",
        "Oak's Lab",
        "Route 1",
        "Viridian",
        "V. Mart",
        "Route 2",
        "Forest S",
        "V. Forest",
        "Forest N",
        "Pewter",
        "Pokécenter",
        "Pewter Gym",
        "Route 3",
    ][:n_nodes]
    nodes = [
        (
            i,
            lbl,
            i >= n_nodes - 2,  # has_frontier
            i == max(0, n_nodes - 3),  # is_current
            float(max(0, 6 - abs(i - (n_nodes - 1)))),
        )
        for i, lbl in enumerate(labels)
    ]
    edges = [(i, i + 1) for i in range(n_nodes - 1)]
    if n_nodes >= 5:
        edges.append((2, 4))
    return {"nodes": nodes, "edges": edges}


@pytest.fixture(scope="module")
def episodic_viz() -> SplitScreenVisualizer:
    viz = SplitScreenVisualizer(width=1920, height=1080, fps=30)
    yield viz
    viz.close()


def test_episodic_fog_of_war_frontier_warps_and_null_goal(
    episodic_viz: SplitScreenVisualizer,
) -> None:
    walk, wave, seen, visited, frontier, pxy, warps, path = _make_episodic_fixture()
    screen = np.full((144, 160, 3), 180, dtype=np.uint8)

    base = VizFrameData(
        game_screen=screen,
        walkable=walk,
        wave=wave,
        player_xy=pxy,
        goal_xy=None,
        logits=np.array([2.0, 1.0, 1.0, 4.0, 0.0, 0.0], dtype=np.float32),
        chosen_action=3,
        optimal_path=path,
        action_labels=SIX_BUTTON_LABELS,
        param_count=719,
        iteration=12,
        total_iterations=12,
        map_name="Viridian Forest",
        quest_label="Episodic Map — Exploring Frontier",
    )
    plain = episodic_viz.render_frame(base)
    assert plain.shape == (1080, 1920, 3)
    assert plain.dtype == np.uint8

    with_episodic = VizFrameData(
        game_screen=screen,
        walkable=walk,
        wave=wave,
        player_xy=pxy,
        goal_xy=None,
        logits=np.array([2.0, 1.0, 1.0, 4.0, 0.0, 0.0], dtype=np.float32),
        chosen_action=3,
        optimal_path=path,
        action_labels=SIX_BUTTON_LABELS,
        param_count=719,
        iteration=12,
        total_iterations=12,
        map_name="Viridian Forest",
        quest_label="Episodic Map — Exploring Frontier",
        seen_mask=seen,
        visited_mask=visited,
        warp_positions=warps,
        frontier_mask=frontier,
    )
    rendered = episodic_viz.render_frame(with_episodic)
    assert rendered.shape == (1080, 1920, 3)
    assert rendered.dtype == np.uint8
    assert not np.array_equal(plain, rendered)


@pytest.mark.parametrize("n_nodes", [1, 7, 15])
@pytest.mark.parametrize("with_activations", [False, True])
def test_world_graph_inset_and_six_button_readout(
    episodic_viz: SplitScreenVisualizer,
    n_nodes: int,
    with_activations: bool,
) -> None:
    walk, wave, seen, visited, frontier, pxy, warps, path = _make_episodic_fixture()
    screen = np.full((144, 160, 3), 160, dtype=np.uint8)
    acts = (
        {
            "player_residual": np.array(
                [1.5, -2.0, 6.25, 1.0, 0.0, 1.0, 0.0, 1.0, 5.0, 0.0], dtype=np.float32
            ),
            "player_ffn_hidden": np.array([2.0, 1.0, 1.0, 1.0], dtype=np.float32),
            "player_head_oob_weights": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        }
        if with_activations
        else None
    )

    for chosen_btn in (0, 4, 5):  # UP, A, B
        logits = np.array([1.0, 0.5, 0.5, 1.2, 0.0, 0.0], dtype=np.float32)
        logits[chosen_btn] = 8.0
        data = VizFrameData(
            game_screen=screen,
            walkable=walk,
            wave=wave,
            player_xy=pxy,
            goal_xy=None,
            logits=logits,
            chosen_action=chosen_btn,
            optimal_path=path,
            action_labels=SIX_BUTTON_LABELS,
            param_count=719,
            iteration=10,
            total_iterations=10,
            map_name="Pallet Town",
            quest_label="Zero-Coordinate Episodic Map",
            activations=acts,
            seen_mask=seen,
            visited_mask=visited,
            warp_positions=warps,
            frontier_mask=frontier,
            world_graph=_make_world_graph(n_nodes),
        )
        frame = episodic_viz.render_frame(data)
        assert frame.shape == (1080, 1920, 3)
        assert frame.dtype == np.uint8


def test_episodic_viz_performance(episodic_viz: SplitScreenVisualizer) -> None:
    walk, wave, seen, visited, frontier, pxy, warps, path = _make_episodic_fixture(48, 34)
    data = VizFrameData(
        game_screen=np.full((144, 160, 3), 140, dtype=np.uint8),
        walkable=walk,
        wave=wave,
        player_xy=pxy,
        goal_xy=None,
        logits=np.array([3.0, 1.0, 1.0, 2.0, 0.0, 0.0], dtype=np.float32),
        chosen_action=0,
        optimal_path=path,
        action_labels=SIX_BUTTON_LABELS,
        param_count=719,
        iteration=24,
        total_iterations=24,
        map_name="Viridian Forest",
        quest_label="Episodic Map — Exploring 48x34 Forest",
        activations={
            "player_residual": np.array(
                [0.5, 10.5, 110.5, 1.0, 0.0, 1.0, 0.0, 1.0, 6.0, 0.0], dtype=np.float32
            ),
            "player_ffn_hidden": np.array([3.0, 2.0, 1.0, 2.0], dtype=np.float32),
            "player_head_oob_weights": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        },
        seen_mask=seen,
        visited_mask=visited,
        warp_positions=warps,
        frontier_mask=frontier,
        world_graph=_make_world_graph(9),
    )
    episodic_viz.render_frame(data)  # warmup
    n = 15
    t0 = time.perf_counter()
    for _ in range(n):
        episodic_viz.render_frame(data)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n
    assert avg_ms < 40.0, f"Episodic Map 1080p render too slow: {avg_ms:.2f} ms/frame"
