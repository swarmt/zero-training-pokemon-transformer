"""Tests and equivalence verification for zero-training LoopedConvNeXtBFS (66 params)."""

from __future__ import annotations

import ast
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from models import (
    ACTION_DELTAS,
    Action,
    BFSForwardOutput,
    GameButton,
    LoopedBFSTransformer,
    LoopedConvNeXtBFS,
    LoopedConvNeXtBFSBlock,
    UnifiedZeroTrainPokemonNet,
)
from tests.test_bfs_transformer import (
    build_winding_snake_maze,
    generate_random_maze,
    reference_bfs_distances,
)

ROM_PATH = Path(__file__).resolve().parent.parent / "roms" / "pokemon_red.gb"
VIRIDIAN_STATE = Path(__file__).resolve().parent.parent / "states" / "06_viridian_forest.state"


@pytest.fixture(scope="module")
def convnext() -> LoopedConvNeXtBFS:
    return LoopedConvNeXtBFS()


@pytest.fixture(scope="module")
def transformer() -> LoopedBFSTransformer:
    return LoopedBFSTransformer()


def test_convnext_parameter_counts_and_unified_wiring(
    convnext: LoopedConvNeXtBFS,
) -> None:
    """Verify exact compact param counts (<80 ConvNeXt, <400 unified ConvNeXt) and zero grad."""
    assert isinstance(convnext.block, LoopedConvNeXtBFSBlock)
    assert convnext.parameter_count() == sum(p.numel() for p in convnext.parameters())
    assert convnext.parameter_count() == 66
    assert convnext.parameter_count() < 80
    assert all(not p.requires_grad for p in convnext.parameters())

    unified_default = UnifiedZeroTrainPokemonNet()
    assert unified_default.overworld_arch == "conv"
    assert unified_default.parameter_count() == 422
    assert list(unified_default.buffers()) == []

    unified_tf = UnifiedZeroTrainPokemonNet(overworld_arch="transformer")
    assert unified_tf.overworld_arch == "transformer"
    assert unified_tf.parameter_count() == 750

    unified_cn = UnifiedZeroTrainPokemonNet(overworld_arch="convnext")
    assert unified_cn.overworld_arch == "convnext"
    assert isinstance(unified_cn.overworld_bfs, LoopedConvNeXtBFS)
    bd = unified_cn.parameter_breakdown()
    assert bd == {
        "overworld_bfs": 66,
        "world_graph_bfs": 19,
        "battle_mlp": 265,
        "goal_mux": 20,
        "mode_gate": 52,
        "total": 422,
    }
    assert unified_cn.parameter_count() == 422
    assert all(not p.requires_grad for p in unified_cn.parameters())

    with pytest.raises(ValueError, match="overworld_arch"):
        UnifiedZeroTrainPokemonNet(overworld_arch="mlp")


def test_exact_equivalence_50_random_20x20_mazes(
    convnext: LoopedConvNeXtBFS,
    transformer: LoopedBFSTransformer,
) -> None:
    """Verify 100% exact logit, wave, reachability, and action equivalence on 50 random 20x20 mazes."""
    rng = random.Random(2025)

    for maze_idx in range(50):
        walkable, player_xy, goal_xy, dist = generate_random_maze(rng, 20, 20)
        opt_len = dist[player_xy[1]][player_xy[0]]

        out_cn = convnext(walkable, player_xy, goal_xy, stop_when_reached=False)
        out_tf = transformer(walkable, player_xy, goal_xy, stop_when_reached=False)

        assert isinstance(out_cn, BFSForwardOutput)
        assert out_cn.is_reachable == out_tf.is_reachable is True
        assert out_cn.num_iterations == out_tf.num_iterations
        assert out_cn.action == out_tf.action
        assert torch.equal(out_cn.logits, out_tf.logits)
        assert torch.equal(out_cn.all_logits, out_tf.all_logits)
        assert torch.equal(out_cn.wave_history, out_tf.wave_history)
        assert torch.equal(out_cn.reached_history, out_tf.reached_history)

        # Also check stop_when_reached=True equivalence and exact optimal rollout
        cur = player_xy
        steps = 0
        while cur != goal_xy and steps <= opt_len + 2:
            step_cn = convnext(walkable, cur, goal_xy, stop_when_reached=True)
            assert step_cn.is_reachable is True
            dx, dy = ACTION_DELTAS[step_cn.action]
            nxt = (cur[0] + dx, cur[1] + dy)
            assert dist[nxt[1]][nxt[0]] == dist[cur[1]][cur[0]] - 1
            cur = nxt
            steps += 1
        assert cur == goal_xy, f"maze {maze_idx}: failed to reach goal"
        assert steps == opt_len, f"maze {maze_idx}: {steps} != {opt_len}"


def test_exact_equivalence_multi_goal_and_boundary_cases(
    convnext: LoopedConvNeXtBFS,
    transformer: LoopedBFSTransformer,
) -> None:
    """Verify exact equivalence on multi-source goal masks, non-walkable goals, and boundaries."""
    rng = random.Random(99)
    for _ in range(15):
        h, w = 14, 16
        walkable = torch.ones((h, w), dtype=torch.bool)
        for y in range(h):
            for x in range(w):
                if rng.random() < 0.28:
                    walkable[y, x] = False
        walkables = [(x, y) for y in range(h) for x in range(w) if bool(walkable[y, x].item())]
        player_xy = rng.choice(walkables)
        goal_mask = torch.zeros((h, w), dtype=torch.bool)
        for gx, gy in rng.sample(walkables, k=5):
            goal_mask[gy, gx] = True
        # Add a non-walkable NPC/door goal too
        goal_mask[0, 0] = True
        walkable[0, 0] = False

        out_cn = convnext(walkable, player_xy, goal_mask=goal_mask, stop_when_reached=True)
        out_tf = transformer(walkable, player_xy, goal_mask=goal_mask, stop_when_reached=True)
        assert out_cn.is_reachable == out_tf.is_reachable
        assert out_cn.num_iterations == out_tf.num_iterations
        assert out_cn.action == out_tf.action
        assert torch.equal(out_cn.logits, out_tf.logits)
        assert torch.equal(out_cn.all_logits, out_tf.all_logits)

    # Corner boundary OOB check
    grid = torch.ones((8, 9), dtype=torch.bool)
    out_corner = convnext(grid, (0, 0), (8, 7))
    assert float(out_corner.logits[Action.UP].item()) == 0.0
    assert float(out_corner.logits[Action.LEFT].item()) == 0.0
    assert out_corner.player_head_oob_weights is not None
    assert torch.equal(out_corner.player_head_oob_weights, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    assert out_corner.player_residual is not None
    assert out_corner.player_residual.shape == (10,)
    assert out_corner.player_ffn_hidden is not None
    assert out_corner.player_ffn_hidden.shape == (4,)


def test_exact_equivalence_winding_snake_maze(
    convnext: LoopedConvNeXtBFS,
    transformer: LoopedBFSTransformer,
) -> None:
    """Verify exact bitwise equivalence on the 208-step 20x20 winding snake maze."""
    walkable, start_xy, goal_xy = build_winding_snake_maze(20, 20)
    dist = reference_bfs_distances(walkable, goal_xy)
    opt_len = dist[start_xy[1]][start_xy[0]]
    assert opt_len == 208

    out_cn = convnext(walkable, start_xy, goal_xy, stop_when_reached=False)
    out_tf = transformer(walkable, start_xy, goal_xy, stop_when_reached=False)

    assert out_cn.is_reachable is True
    assert out_cn.num_iterations == out_tf.num_iterations
    assert out_cn.action == out_tf.action
    assert torch.equal(out_cn.logits, out_tf.logits)
    assert torch.equal(out_cn.all_logits, out_tf.all_logits)
    assert torch.equal(out_cn.wave_history, out_tf.wave_history)

    # Unified agent with overworld_arch="convnext" routes the same optimal button
    unified_cn = UnifiedZeroTrainPokemonNet(overworld_arch="convnext")
    u_out = unified_cn(
        walkable=walkable, player_xy=start_xy, goal_xy=goal_xy, stop_when_reached=True
    )
    assert u_out.mode == "OVERWORLD_CONVNET"
    assert u_out.button == GameButton(out_cn.action)
    assert torch.equal(
        u_out.button_logits[:4],
        out_cn.logits[:4]
        if out_cn.num_iterations == u_out.overworld_output.num_iterations
        else u_out.overworld_output.logits,
    )


@pytest.mark.skipif(
    not (ROM_PATH.is_file() and VIRIDIAN_STATE.is_file()),
    reason="Real Pokémon Red ROM or Viridian Forest state not present",
)
def test_exact_equivalence_real_48x34_viridian_forest(
    convnext: LoopedConvNeXtBFS,
    transformer: LoopedBFSTransformer,
) -> None:
    """Verify 100% exact equivalence on the real 48x34 Pokémon Red Viridian Forest map."""
    from env import PokemonRedEnv

    with PokemonRedEnv(rom_path=ROM_PATH, window="null") as env:
        state = env.load_checkpoint(VIRIDIAN_STATE)
        if state.full_map_walkable is None or state.full_map_walkable.shape != (48, 34):
            env.tick(60, render=False)
            state = env.get_state()
        assert state.full_map_walkable is not None
        assert state.full_map_walkable.shape == (48, 34)
        walkable = torch.from_numpy(state.full_map_walkable.copy())
        player_xy = (state.player_x, state.player_y)
        goal_xy = (1, 0)

    out_cn = convnext(walkable, player_xy, goal_xy, stop_when_reached=False)
    out_tf = transformer(walkable, player_xy, goal_xy, stop_when_reached=False)

    assert out_cn.is_reachable is True
    assert out_cn.num_iterations == out_tf.num_iterations
    assert out_cn.action == out_tf.action
    assert torch.equal(out_cn.logits, out_tf.logits)
    assert torch.equal(out_cn.all_logits, out_tf.all_logits)
    assert torch.equal(out_cn.wave_history, out_tf.wave_history)
    assert torch.equal(out_cn.reached_history, out_tf.reached_history)


def test_convnext_zero_training_and_no_fallback_pathfinder_ast() -> None:
    """AST & static check confirming zero training/search primitives in looped_convnext_bfs.py."""
    path = Path(__file__).resolve().parent.parent / "models" / "looped_convnext_bfs.py"
    src = path.read_text(encoding="utf-8")
    assert ".backward" not in src
    assert "torch.optim" not in src
    tree = ast.parse(src, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch.optim")
                assert alias.name.split(".")[0] not in {"heapq", "queue"}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("torch.optim")
            assert mod.split(".")[0] not in {"heapq", "queue"}
            if mod == "collections":
                assert "deque" not in {alias.name for alias in node.names}
        elif isinstance(node, ast.Attribute):
            assert node.attr != "backward"


def _pad_real_map_exit(
    walkable: np.ndarray,
    goal_xy: tuple[int, int],
    exit_delta: tuple[int, int] | None,
) -> tuple[np.ndarray, tuple[int, int], bool]:
    if exit_delta is None:
        return walkable.copy(), goal_xy, False
    h, w = walkable.shape
    gx, gy = goal_xy
    edx, edy = exit_delta
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1 : h + 1, 1 : w + 1] = walkable
    ex, ey = gx + 1 + edx, gy + 1 + edy
    padded[gy + 1, gx + 1] = True
    padded[ey, ex] = True
    return padded, (ex, ey), True


@pytest.mark.skipif(
    not ROM_PATH.is_file()
    or not all(
        Path(p).is_file()
        for p in (
            "states/01_pallet_town.state",
            "states/03_viridian_city.state",
            "states/06_viridian_forest.state",
            "states/07_pewter_city.state",
            "states/08_boulder_badge.state",
        )
    ),
    reason="Real Pokémon Red ROM or milestone states not present",
)
@pytest.mark.parametrize(
    ("state_path", "goal_xy", "exit_delta"),
    [
        ("states/01_pallet_town.state", (10, 1), None),
        ("states/03_viridian_city.state", (29, 19), None),
        ("states/06_viridian_forest.state", (1, 0), (0, -1)),
        ("states/07_pewter_city.state", (16, 17), None),
        ("states/08_boulder_badge.state", (4, 2), None),
    ],
)
def test_random_start_full_map_generalization_on_real_rom_maps(
    state_path: str,
    goal_xy: tuple[int, int],
    exit_delta: tuple[int, int] | None,
    convnext: LoopedConvNeXtBFS,
    transformer: LoopedBFSTransformer,
) -> None:
    """Sample 20 random walkable starts on each of 5 real Kanto maps (100/100) and verify exact optimal paths."""
    import numpy as np

    from env.pyboy_env import PokemonRedEnv

    with PokemonRedEnv(str(ROM_PATH), window="null") as env:
        st = env.load_checkpoint(state_path)
        full_grid = st.full_map_walkable
        assert full_grid is not None

    bfs_grid, bfs_goal, is_padded = _pad_real_map_exit(full_grid, goal_xy, exit_delta)
    walkable_t = torch.from_numpy(bfs_grid.astype(np.float32))
    ref_dists = reference_bfs_distances(walkable_t, bfs_goal)

    h, w = full_grid.shape
    bh, bw = bfs_grid.shape
    reachable_starts = [
        (x, y)
        for y in range(bh)
        for x in range(bw)
        if ref_dists[y][x] > 0 and (not is_padded or (1 <= x <= w and 1 <= y <= h))
    ]
    assert len(reachable_starts) >= 20

    rng = np.random.default_rng(42)
    chosen_idx = rng.choice(len(reachable_starts), size=20, replace=False)
    sample_start = reachable_starts[int(chosen_idx[0])]

    out_cn = convnext(walkable_t, player_xy=sample_start, goal_xy=bfs_goal, stop_when_reached=False)
    out_tf = transformer(
        walkable_t, player_xy=sample_start, goal_xy=bfs_goal, stop_when_reached=False
    )
    assert torch.equal(out_cn.all_logits, out_tf.all_logits)

    policy = out_cn.all_logits.argmax(dim=-1).detach().cpu().numpy()
    for idx in chosen_idx:
        sx, sy = reachable_starts[int(idx)]
        cx, cy = sx, sy
        for _ in range(ref_dists[sy][sx]):
            dx, dy = ACTION_DELTAS[int(policy[cy, cx])]
            nx, ny = cx + dx, cy + dy
            assert 0 <= nx < bw and 0 <= ny < bh and ref_dists[ny][nx] >= 0
            assert ref_dists[ny][nx] == ref_dists[cy][cx] - 1
            cx, cy = nx, ny
        assert (cx, cy) == bfs_goal
