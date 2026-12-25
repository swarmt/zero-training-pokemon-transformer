"""Comprehensive test suite for the zero-training Looped BFS Transformer.

Reference BFS is implemented strictly inside this test module as ground truth
to verify exact shortest-path optimality of the hand-written PyTorch weights.
"""

from __future__ import annotations

import ast
import random
from collections import deque
from pathlib import Path

import pytest
import torch

from models import (
    ACTION_DELTAS,
    ACTION_NAMES,
    Action,
    BFSForwardOutput,
    LoopedBFSTransformer,
    LoopedBFSTransformerBlock,
)


def reference_bfs_distances(
    walkable: torch.Tensor,
    goal_xy: tuple[int, int],
) -> list[list[int]]:
    """Ground-truth 4-connected shortest-path distances from goal_xy.

    Matches the model's exact semantics: ``goal_xy`` starts at distance 0 even
    if ``walkable[gy, gx]`` is False (e.g., an NPC or closed door), and waves
    propagate only through walkable cells. Unreachable cells have distance -1.
    """
    height, width = int(walkable.shape[0]), int(walkable.shape[1])
    gx, gy = goal_xy
    dist = [[-1] * width for _ in range(height)]
    dist[gy][gx] = 0
    queue: deque[tuple[int, int]] = deque([(gx, gy)])

    while queue:
        x, y = queue.popleft()
        next_d = dist[y][x] + 1
        for dx, dy in ACTION_DELTAS:
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < width
                and 0 <= ny < height
                and bool(walkable[ny, nx].item())
                and dist[ny][nx] == -1
            ):
                dist[ny][nx] = next_d
                queue.append((nx, ny))
    return dist


def generate_random_maze(
    rng: random.Random,
    height: int = 20,
    width: int = 20,
    wall_prob: float = 0.32,
    min_dist: int = 10,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int], list[list[int]]]:
    """Generate a random obstacle grid with a guaranteed reachable player/goal pair."""
    while True:
        grid = torch.ones((height, width), dtype=torch.bool)
        for y in range(height):
            for x in range(width):
                if rng.random() < wall_prob:
                    grid[y, x] = False
        walkables = [
            (x, y)
            for y in range(height)
            for x in range(width)
            if bool(grid[y, x].item())
        ]
        if len(walkables) < 20:
            continue
        player_xy = rng.choice(walkables)
        goal_xy = rng.choice(walkables)
        if player_xy == goal_xy:
            continue
        dist = reference_bfs_distances(grid, goal_xy)
        if dist[player_xy[1]][player_xy[0]] >= min_dist:
            return grid, player_xy, goal_xy, dist


def build_winding_snake_maze(
    height: int = 20,
    width: int = 20,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    """Construct a serpentine 20x20 maze whose shortest path vastly exceeds H + W."""
    grid = torch.zeros((height, width), dtype=torch.bool)
    # Horizontal corridors on even rows, connected alternately on right/left ends.
    for row in range(0, height, 2):
        grid[row, :] = True
        if row + 1 < height:
            connector_col = width - 1 if (row // 2) % 2 == 0 else 0
            grid[row + 1, connector_col] = True
    start_xy = (0, 0)
    last_even_row = height - 2 if height % 2 == 0 else height - 1
    goal_xy = (width - 1 if (last_even_row // 2) % 2 == 0 else 0, last_even_row)
    return grid, start_xy, goal_xy


@pytest.fixture(scope="module")
def model() -> LoopedBFSTransformer:
    return LoopedBFSTransformer()


def test_constants_and_api_contract(model: LoopedBFSTransformer) -> None:
    assert int(Action.UP) == 0
    assert int(Action.DOWN) == 1
    assert int(Action.LEFT) == 2
    assert int(Action.RIGHT) == 3
    assert ACTION_NAMES == ("UP", "DOWN", "LEFT", "RIGHT")
    assert ACTION_DELTAS == ((0, -1), (0, 1), (-1, 0), (1, 0))
    assert isinstance(model.block, LoopedBFSTransformerBlock)
    assert model.parameter_count() == sum(p.numel() for p in model.parameters())
    assert model.parameter_count() == 394


def test_50_random_20x20_mazes_100_percent_shortest_path(
    model: LoopedBFSTransformer,
) -> None:
    """Verify 50/50 exact shortest-path optimality on first action AND full rollout."""
    rng = random.Random(2025)
    num_mazes = 50

    for maze_idx in range(num_mazes):
        walkable, player_xy, goal_xy, dist = generate_random_maze(rng, 20, 20)
        opt_len = dist[player_xy[1]][player_xy[0]]

        # 1. Verify full-grid default forward pass first action & all_logits consistency
        out_full = model(walkable, player_xy, goal_xy)
        assert isinstance(out_full, BFSForwardOutput)
        assert out_full.is_reachable is True
        assert out_full.logits.shape == (4,)
        assert out_full.all_logits.shape == (20, 20, 4)
        assert torch.allclose(
            out_full.logits,
            out_full.all_logits[player_xy[1], player_xy[0]],
        )

        dx, dy = ACTION_DELTAS[out_full.action]
        nx, ny = player_xy[0] + dx, player_xy[1] + dy
        assert 0 <= nx < 20 and 0 <= ny < 20, f"maze {maze_idx}: OOB first action"
        assert bool(walkable[ny, nx].item()), f"maze {maze_idx}: stepped into wall"
        assert dist[ny][nx] == opt_len - 1, (
            f"maze {maze_idx}: first step did not reduce distance "
            f"({dist[ny][nx]} != {opt_len - 1})"
        )

        # 2. Verify step-by-step transformer rollout reaches goal in exact opt_len steps
        cur = player_xy
        steps = 0
        while cur != goal_xy and steps < opt_len + 5:
            step_out = model(walkable, cur, goal_xy, stop_when_reached=True)
            assert step_out.is_reachable is True
            sdx, sdy = ACTION_DELTAS[step_out.action]
            next_x, next_y = cur[0] + sdx, cur[1] + sdy
            assert 0 <= next_x < 20 and 0 <= next_y < 20
            assert bool(walkable[next_y, next_x].item())
            assert dist[next_y][next_x] == dist[cur[1]][cur[0]] - 1
            cur = (next_x, next_y)
            steps += 1

        assert cur == goal_xy, f"maze {maze_idx}: failed to reach goal"
        assert steps == opt_len, f"maze {maze_idx}: {steps} != optimal {opt_len}"


def test_boundary_cells_oob_never_positive(model: LoopedBFSTransformer) -> None:
    """Player on every boundary edge and corner must never get positive OOB logits."""
    height, width = 10, 12
    walkable = torch.ones((height, width), dtype=torch.bool)
    goal_xy = (5, 5)

    boundary_cases = [
        # (player_xy, expected OOB actions)
        ((0, 0), [Action.UP, Action.LEFT]),
        ((width - 1, 0), [Action.UP, Action.RIGHT]),
        ((0, height - 1), [Action.DOWN, Action.LEFT]),
        ((width - 1, height - 1), [Action.DOWN, Action.RIGHT]),
        ((5, 0), [Action.UP]),
        ((5, height - 1), [Action.DOWN]),
        ((0, 5), [Action.LEFT]),
        ((width - 1, 5), [Action.RIGHT]),
    ]

    for player_xy, oob_actions in boundary_cases:
        out = model(walkable, player_xy, goal_xy)
        assert out.is_reachable is True
        for oob_act in oob_actions:
            assert float(out.logits[int(oob_act)].item()) <= 0.0, (
                f"player={player_xy}, oob={ACTION_NAMES[oob_act]} got positive logit "
                f"{out.logits[int(oob_act)].item()}"
            )
            assert out.action != int(oob_act)

        dx, dy = ACTION_DELTAS[out.action]
        nx, ny = player_xy[0] + dx, player_xy[1] + dy
        assert 0 <= nx < width and 0 <= ny < height


def test_winding_snake_maze_longer_than_h_plus_w(model: LoopedBFSTransformer) -> None:
    """Verify 100% optimality when shortest path far exceeds H + W (= 40)."""
    walkable, start_xy, goal_xy = build_winding_snake_maze(20, 20)
    dist = reference_bfs_distances(walkable, goal_xy)
    opt_len = dist[start_xy[1]][start_xy[0]]
    assert opt_len > 20 + 20  # 10 rows * 19 + 9 connectors = 199 >> 40

    out = model(walkable, start_xy, goal_xy)
    assert out.is_reachable is True
    assert out.num_iterations >= opt_len

    # Every reachable non-goal cell in all_logits must point strictly downhill
    for y in range(20):
        for x in range(20):
            d = dist[y][x]
            if d > 0:
                act = int(torch.argmax(out.all_logits[y, x]).item())
                dx, dy = ACTION_DELTAS[act]
                assert dist[y + dy][x + dx] == d - 1

    # Roll out from start to goal using single forward pass per step (with early stop)
    cur = start_xy
    steps = 0
    while cur != goal_xy and steps <= opt_len + 2:
        step_out = model(walkable, cur, goal_xy, stop_when_reached=True)
        assert step_out.is_reachable is True
        dx, dy = ACTION_DELTAS[step_out.action]
        cur = (cur[0] + dx, cur[1] + dy)
        steps += 1
    assert cur == goal_xy
    assert steps == opt_len


def test_goal_on_non_walkable_tile_npc_or_door(model: LoopedBFSTransformer) -> None:
    """Goal on a non-walkable tile (NPC/door) must still emit the BFS wave."""
    walkable = torch.ones((9, 10), dtype=torch.bool)
    goal_xy = (8, 2)
    walkable[goal_xy[1], goal_xy[0]] = False  # NPC / closed door tile
    # Add an obstacle wall between player and NPC
    walkable[0:6, 5] = False

    player_xy = (2, 2)
    dist = reference_bfs_distances(walkable, goal_xy)
    opt_len = dist[player_xy[1]][player_xy[0]]
    assert opt_len > 0

    cur = player_xy
    steps = 0
    while cur != goal_xy and steps <= opt_len + 2:
        out = model(walkable, cur, goal_xy, stop_when_reached=True)
        assert out.is_reachable is True
        dx, dy = ACTION_DELTAS[out.action]
        nxt = (cur[0] + dx, cur[1] + dy)
        assert dist[nxt[1]][nxt[0]] == dist[cur[1]][cur[0]] - 1
        cur = nxt
        steps += 1

    assert cur == goal_xy
    assert steps == opt_len

    # Non-walkable goal completely surrounded by walls is unreachable
    walled_walkable = torch.ones((7, 7), dtype=torch.bool)
    walled_walkable[2:5, 2:5] = False
    out_blocked = model(walled_walkable, (0, 0), (3, 3))
    assert out_blocked.is_reachable is False
    assert torch.all(out_blocked.logits == 0.0)


def test_unreachable_goal(model: LoopedBFSTransformer) -> None:
    """Walled-off goal reports is_reachable=False and zero wave/logits at player."""
    walkable = torch.ones((12, 12), dtype=torch.bool)
    walkable[:, 6] = False  # Full vertical barrier splitting the map
    player_xy = (2, 5)
    goal_xy = (10, 5)

    for stop_early in (False, True):
        out = model(walkable, player_xy, goal_xy, stop_when_reached=stop_early)
        assert out.is_reachable is False
        assert torch.all(out.logits == 0.0)
        assert float(out.wave_history[-1, player_xy[1], player_xy[0]].item()) == 0.0
        assert float(out.reached_history[-1, player_xy[1], player_xy[0]].item()) == 0.0
        # Goal side did propagate
        assert float(out.wave_history[-1, goal_xy[1], goal_xy[0]].item()) > 0.0


@pytest.mark.parametrize(
    ("height", "width", "player_xy", "goal_xy"),
    [
        (9, 10, (4, 4), (9, 0)),   # PyBoy 9x10 metatile grid
        (9, 10, (4, 4), (0, 8)),   # PyBoy 9x10 opposite corner
        (5, 13, (1, 2), (12, 4)),  # Wide rectangle
        (13, 5, (4, 1), (0, 12)),  # Tall rectangle
        (1, 10, (0, 0), (9, 0)),   # 1D horizontal corridor
        (10, 1, (0, 9), (0, 0)),   # 1D vertical corridor
        (1, 1, (0, 0), (0, 0)),    # Degenerate 1x1 grid
    ],
)
def test_non_square_and_pyboy_grids(
    model: LoopedBFSTransformer,
    height: int,
    width: int,
    player_xy: tuple[int, int],
    goal_xy: tuple[int, int],
) -> None:
    walkable = torch.ones((height, width), dtype=torch.bool)
    if height >= 5 and width >= 5:
        walkable[1 : height - 1, width // 2] = False
        walkable[player_xy[1], player_xy[0]] = True
        walkable[goal_xy[1], goal_xy[0]] = True

    dist = reference_bfs_distances(walkable, goal_xy)
    out = model(walkable, player_xy, goal_xy)
    assert out.is_reachable is True
    assert out.all_logits.shape == (height, width, 4)
    assert out.wave_history.shape == (out.num_iterations, height, width)
    assert out.reached_history.shape == (out.num_iterations, height, width)

    if player_xy != goal_xy:
        dx, dy = ACTION_DELTAS[out.action]
        nx, ny = player_xy[0] + dx, player_xy[1] + dy
        assert dist[ny][nx] == dist[player_xy[1]][player_xy[0]] - 1


def test_wave_history_exact_values_and_monotonicity(
    model: LoopedBFSTransformer,
) -> None:
    """Verify wave_history shape, monotonicity, binary reachability, and exact integers."""
    walkable = torch.ones((9, 10), dtype=torch.bool)
    walkable[1:7, 4] = False
    walkable[3:9, 7] = False
    player_xy = (1, 1)
    goal_xy = (9, 8)
    dist = reference_bfs_distances(walkable, goal_xy)

    fixed_t = 30
    out = model(walkable, player_xy, goal_xy, num_steps=fixed_t, stop_when_reached=False)
    assert out.num_iterations == fixed_t
    assert out.wave_history.shape == (fixed_t, 9, 10)
    assert out.reached_history.shape == (fixed_t, 9, 10)

    # Monotonicity across every iteration and every grid cell
    assert torch.all(out.wave_history[1:] >= out.wave_history[:-1])
    assert torch.all(out.reached_history[1:] >= out.reached_history[:-1])

    # Exact binary reachability {0.0, 1.0}
    is_binary = (out.reached_history == 0.0) | (out.reached_history == 1.0)
    assert bool(torch.all(is_binary).item())

    # Exact integer wave formula: v_t(cell) = max(0, t + 1 - dist(cell, goal))
    for t_idx in range(fixed_t):
        t = t_idx + 1
        for y in range(9):
            for x in range(10):
                d = dist[y][x]
                expected_v = float(max(0, t + 1 - d)) if d >= 0 else 0.0
                expected_r = 1.0 if (d >= 0 and d <= t) else 0.0
                assert float(out.wave_history[t_idx, y, x].item()) == expected_v
                assert float(out.reached_history[t_idx, y, x].item()) == expected_r


def test_lower_beta_80_deadzone_stability() -> None:
    """Confirm FFN deadzone keeps r exact {0, 1} even at beta=80 over 100 iterations."""
    low_beta_model = LoopedBFSTransformer(beta=80.0)
    rng = random.Random(7)
    walkable, player_xy, goal_xy, dist = generate_random_maze(rng, 20, 20)
    out = low_beta_model(walkable, player_xy, goal_xy, num_steps=100, stop_when_reached=False)

    assert out.is_reachable is True
    is_binary = (out.reached_history == 0.0) | (out.reached_history == 1.0)
    assert bool(torch.all(is_binary).item())

    dx, dy = ACTION_DELTAS[out.action]
    assert dist[player_xy[1] + dy][player_xy[0] + dx] == dist[player_xy[1]][player_xy[0]] - 1


def test_static_attention_reuse_bitwise_identical_to_standalone_block(
    model: LoopedBFSTransformer,
) -> None:
    """Reusing static attention weights inside forward() is bitwise identical to block(h)."""
    rng = random.Random(123)
    walkable, player_xy, goal_xy, _ = generate_random_maze(rng, 20, 20)
    fixed_t = 35

    h_standalone = model.encode_grid(walkable, player_xy, goal_xy)
    h_reused = h_standalone.clone()
    attn_weights = model.block.compute_attention_weights(h_reused)

    for _ in range(fixed_t):
        h_standalone = model.block(h_standalone)
        h_reused = model.block(h_reused, attn_weights=attn_weights)

    assert torch.equal(h_standalone, h_reused)

    out = model(walkable, player_xy, goal_xy, num_steps=fixed_t, stop_when_reached=False)
    v_standalone = model.readout_v(h_standalone)
    expected_all_logits = (
        torch.matmul(attn_weights, v_standalone.unsqueeze(0))
        .squeeze(-1)
        .transpose(0, 1)[:400]
        .reshape(20, 20, 4)
    )
    assert torch.equal(out.all_logits, expected_all_logits)
    assert torch.equal(out.logits, expected_all_logits[player_xy[1], player_xy[0]])


def test_large_map_72x40_float32_attention_precision(
    model: LoopedBFSTransformer,
) -> None:
    """Verify exact float32 attention on 72x40 (2,881 tokens, r2 <= 1,700) at all cells."""
    height, width = 72, 40
    num_cells = height * width
    walkable = torch.ones((height, width), dtype=torch.bool)
    h = model.encode_grid(walkable, (0, 0), (width - 1, height - 1))
    attn = model.block.compute_attention_weights(h)
    assert attn.shape == (4, num_cells + 1, num_cells + 1)

    ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    row_idx = torch.arange(num_cells)
    for head_idx, (dx, dy) in enumerate(ACTION_DELTAS):
        nx = xs + dx
        ny = ys + dy
        valid = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
        targets = torch.where(valid, ny * width + nx, torch.full_like(nx, num_cells)).reshape(-1)
        assert torch.all(attn[head_idx, row_idx, targets] == 1.0)
        oob_rows = row_idx[~valid.reshape(-1)]
        assert float(attn[head_idx, oob_rows, :num_cells].sum().item()) == 0.0
        assert float(attn[head_idx, num_cells, num_cells].item()) == 1.0


def build_serpentine_forest_maze(
    height: int,
    width: int,
    corridor_stride: int = 8,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    """Build a multi-bend obstacle maze with shortest path > 100 steps."""
    grid = torch.ones((height, width), dtype=torch.bool)
    # Place horizontal barrier walls with alternating 2-tile openings on right/left
    wall_rows = list(range(corridor_stride - 1, height - 2, corridor_stride))
    for idx, wall_y in enumerate(wall_rows):
        grid[wall_y, :] = False
        if idx % 2 == 0:
            grid[wall_y, width - 3 : width - 1] = True
        else:
            grid[wall_y, 1:3] = True
    start_xy = (1, height - 1)
    goal_xy = (1, 0)
    grid[start_xy[1], start_xy[0]] = True
    grid[goal_xy[1], goal_xy[0]] = True
    return grid, start_xy, goal_xy


@pytest.mark.parametrize(
    ("height", "width", "stride"),
    [
        (48, 34, 8),  # Viridian Forest full-map size (1,632 tokens)
        (72, 20, 9),  # Route 2 full-map size (1,440 tokens)
    ],
)
def test_full_map_viridian_forest_and_route2_shortest_path(
    model: LoopedBFSTransformer,
    height: int,
    width: int,
    stride: int,
) -> None:
    """Verify 100% exact shortest-path optimality on 48x34 and 72x20 maps (>100 steps)."""
    walkable, start_xy, goal_xy = build_serpentine_forest_maze(height, width, stride)
    dist = reference_bfs_distances(walkable, goal_xy)
    opt_len = dist[start_xy[1]][start_xy[0]]
    assert opt_len > 100, f"Expected path > 100 steps, got {opt_len}"

    # Full-grid forward pass solves every reachable cell on the entire map in 1 pass
    out_full = model(walkable, start_xy, goal_xy, stop_when_reached=False)
    assert out_full.is_reachable is True
    assert out_full.all_logits.shape == (height, width, 4)

    # Check every reachable non-goal cell in all_logits points strictly downhill
    for y in range(height):
        for x in range(width):
            d = dist[y][x]
            if d > 0:
                act = int(torch.argmax(out_full.all_logits[y, x]).item())
                dx, dy = ACTION_DELTAS[act]
                assert dist[y + dy][x + dx] == d - 1

    # Roll out from start to goal following all_logits (exact optimal length)
    cur = start_xy
    steps = 0
    while cur != goal_xy and steps <= opt_len + 2:
        act = int(torch.argmax(out_full.all_logits[cur[1], cur[0]]).item())
        dx, dy = ACTION_DELTAS[act]
        cur = (cur[0] + dx, cur[1] + dy)
        steps += 1
    assert cur == goal_xy
    assert steps == opt_len

    # Verify stop_when_reached=True matches optimal first action at multiple points along path
    out_early = model(walkable, start_xy, goal_xy, stop_when_reached=True)
    assert out_early.is_reachable is True
    dx, dy = ACTION_DELTAS[out_early.action]
    assert dist[start_xy[1] + dy][start_xy[0] + dx] == opt_len - 1


def test_live_player_activation_tensors(model: LoopedBFSTransformer) -> None:
    """Verify exact shapes and values of live player activation fields (394 params intact)."""
    assert model.parameter_count() == 394
    walkable = torch.ones((6, 7), dtype=torch.bool)
    # Corner player (0, 0) has UP and LEFT routed to OOB sink, DOWN and RIGHT to grid neighbors
    out_corner = model(walkable, (0, 0), (4, 3), num_steps=10, stop_when_reached=False)

    assert out_corner.player_residual is not None
    assert out_corner.player_residual.shape == (10,)
    assert float(out_corner.player_residual[3].item()) == 1.0  # is_grid
    assert float(out_corner.player_residual[4].item()) == 0.0  # is_oob
    assert float(out_corner.player_residual[5].item()) == 1.0  # is_walkable
    assert float(out_corner.player_residual[6].item()) == 0.0  # is_goal
    assert float(out_corner.player_residual[7].item()) == 1.0  # r == 1
    assert float(out_corner.player_residual[8].item()) == float(10 + 1 - 7)  # v == T+1-dist
    assert float(out_corner.player_residual[9].item()) == 0.0  # scratch_r_sum cleared

    assert out_corner.player_head_oob_weights is not None
    assert out_corner.player_head_oob_weights.shape == (4,)
    assert torch.equal(
        out_corner.player_head_oob_weights,
        torch.tensor([1.0, 0.0, 1.0, 0.0]),  # UP=OOB, DOWN=grid, LEFT=OOB, RIGHT=grid
    )

    assert out_corner.player_ffn_hidden is not None
    assert out_corner.player_ffn_hidden.shape == (4,)
    # At corner (0, 0), 2 interior neighbors (DOWN, RIGHT) + self r=1 => z=3 => 4z-2=10, 4z-3=9
    assert torch.allclose(
        out_corner.player_ffn_hidden,
        torch.tensor([10.0, 9.0, 1.0, 2.0]),
    )

    # Interior player (3, 3) has all 4 heads routed to grid neighbors (0.0 OOB weight)
    out_interior = model(walkable, (3, 3), (4, 3), stop_when_reached=True)
    assert out_interior.player_head_oob_weights is not None
    assert torch.equal(out_interior.player_head_oob_weights, torch.zeros(4))
    assert not out_interior.player_residual.requires_grad
    assert not out_interior.player_ffn_hidden.requires_grad


def test_zero_training_static_and_introspection(model: LoopedBFSTransformer) -> None:
    """Verify requires_grad=False everywhere and zero training/search code in models/."""
    params = list(model.parameters())
    assert len(params) > 0
    assert all(not p.requires_grad for p in params)

    walkable = torch.ones((5, 5), dtype=torch.bool)
    out = model(walkable, (0, 0), (4, 4))
    assert not out.logits.requires_grad
    assert out.logits.grad_fn is None
    assert not out.all_logits.requires_grad
    assert not out.wave_history.requires_grad

    models_dir = Path(__file__).resolve().parent.parent / "models"
    py_files = sorted(models_dir.glob("*.py"))
    assert len(py_files) >= 2

    forbidden_modules = {"heapq", "queue"}
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        assert ".backward" not in src, f"Found .backward in {path}"
        assert "torch.optim" not in src, f"Found torch.optim in {path}"

        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch.optim")
                    assert alias.name.split(".")[0] not in forbidden_modules
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("torch.optim")
                assert mod.split(".")[0] not in forbidden_modules
                if mod == "collections":
                    imported = {alias.name for alias in node.names}
                    assert "deque" not in imported, f"Found collections.deque in {path}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "backward"
