"""Unit tests for multi-source LoopedBFSTransformer, WorldGraphBFSTransformer,
and UnifiedZeroTrainPokemonNet.

Reference graph/grid BFS is implemented strictly inside this test module as
ground truth.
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
    BUTTON_NAMES,
    BattleAction,
    GameButton,
    Gen1Type,
    GoalMuxNet,
    LoopedBFSTransformer,
    LoopedConvBFS,
    UnifiedForwardOutput,
    UnifiedZeroTrainPokemonNet,
    WorldGraphBFSOutput,
    WorldGraphBFSTransformer,
)


def reference_multi_source_grid_bfs(
    walkable: torch.Tensor,
    goal_mask: torch.Tensor,
) -> list[list[int]]:
    """Ground-truth 4-connected shortest distance to the nearest goal cell."""
    height, width = int(walkable.shape[0]), int(walkable.shape[1])
    dist = [[-1] * width for _ in range(height)]
    q: deque[tuple[int, int]] = deque()
    for y in range(height):
        for x in range(width):
            if float(goal_mask[y, x].item()) > 0.5:
                dist[y][x] = 0
                q.append((x, y))

    while q:
        x, y = q.popleft()
        nd = dist[y][x] + 1
        for dx, dy in ACTION_DELTAS:
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < width
                and 0 <= ny < height
                and bool(walkable[ny, nx].item())
                and dist[ny][nx] == -1
            ):
                dist[ny][nx] = nd
                q.append((nx, ny))
    return dist


def reference_graph_bfs(
    adj: torch.Tensor,
    goal_mask: torch.Tensor,
) -> list[int]:
    """Ground-truth shortest hop distance from each node to any goal node (following u -> v)."""
    m = int(adj.shape[0])
    dist = [-1] * m
    q: deque[int] = deque()
    for idx in range(m):
        if float(goal_mask[idx].item()) > 0.5:
            dist[idx] = 0
            q.append(idx)

    # Reverse edges so BFS expands backward from goals along directed edges u -> v
    rev: list[list[int]] = [[] for _ in range(m)]
    for u in range(m):
        for v in range(m):
            if u != v and float(adj[u, v].item()) > 0.0:
                rev[v].append(u)

    while q:
        v = q.popleft()
        nd = dist[v] + 1
        for u in rev[v]:
            if dist[u] == -1:
                dist[u] = nd
                q.append(u)
    return dist


@pytest.fixture(scope="module")
def unified() -> UnifiedZeroTrainPokemonNet:
    return UnifiedZeroTrainPokemonNet()


def test_unified_parameter_counts_and_zero_grad(
    unified: UnifiedZeroTrainPokemonNet,
) -> None:
    """Verify default conv (422p, 0 buffers), transformer (750p, 0 buffers), and requires_grad=False."""
    # Default overworld_arch is "conv" (422 dense / 190 non-zero / 0 hidden buffers)
    assert unified.overworld_arch == "conv"
    assert isinstance(unified.overworld_bfs, LoopedConvBFS)
    assert list(unified.buffers()) == []
    assert unified.parameter_breakdown() == {
        "overworld_bfs": 66,
        "world_graph_bfs": 19,
        "battle_mlp": 265,
        "goal_mux": 20,
        "mode_gate": 52,
        "total": 422,
    }
    assert unified.parameter_count() == 422
    assert sum(int((p != 0).sum().item()) for p in unified.parameters()) == 190
    assert unified.parameter_count() == sum(p.numel() for p in unified.parameters())

    unified_tf = UnifiedZeroTrainPokemonNet(overworld_arch="transformer")
    assert unified_tf.overworld_arch == "transformer"
    assert list(unified_tf.buffers()) == []
    assert unified_tf.parameter_breakdown() == {
        "overworld_bfs": 394,
        "world_graph_bfs": 19,
        "battle_mlp": 265,
        "goal_mux": 20,
        "mode_gate": 52,
        "total": 750,
    }
    assert unified_tf.parameter_count() == 750
    assert unified_tf.parameter_count() < 760
    assert sum(int((p != 0).sum().item()) for p in unified_tf.parameters()) == 235
    assert all(not p.requires_grad for p in unified_tf.parameters())

    params = list(unified.parameters())
    assert len(params) > 0
    assert all(not p.requires_grad for p in params)
    assert BUTTON_NAMES == ("UP", "DOWN", "LEFT", "RIGHT", "A", "B")


def test_goal_mux_frontier_tile_and_world_priority() -> None:
    """Verify GoalMuxNet frontier detection (reusing dw_conv), 4-tier tile mux, and 2-tier world mux."""
    net = UnifiedZeroTrainPokemonNet(overworld_arch="conv")
    mux = net.goal_mux
    assert isinstance(mux, GoalMuxNet)
    assert mux.parameter_count() == 20
    assert sum(int((p != 0).sum().item()) for p in mux.parameters()) == 17
    assert all(not p.requires_grad for p in mux.parameters())

    # 1. Frontier detection reusing LoopedConvBFS.block.dw_conv (0 extra params)
    seen = torch.zeros((6, 6), dtype=torch.bool)
    seen[1:4, 1:4] = True
    walkable = torch.ones((6, 6), dtype=torch.bool)
    walkable[1, 2] = False  # wall tile on edge of seen must NOT be frontier
    frontier = net.detect_frontier(seen, walkable)
    assert frontier.shape == (6, 6)
    # Center (2, 2) has all 4 neighbors seen -> NOT frontier
    assert float(frontier[2, 2].item()) == 0.0
    # Wall (1, 2) -> NOT frontier
    assert float(frontier[1, 2].item()) == 0.0
    # Unseen (0, 2) -> NOT frontier
    assert float(frontier[0, 2].item()) == 0.0
    # Seen walkable edge cells bordering unseen (e.g. (1, 1), (3, 2)) -> EXACT 1.0
    assert float(frontier[1, 1].item()) == 1.0
    assert float(frontier[3, 2].item()) == 1.0
    assert float(frontier[2, 3].item()) == 1.0
    # Also identical when called via fallback kernel (transformer arch)
    net_tf = UnifiedZeroTrainPokemonNet(overworld_arch="transformer")
    assert torch.equal(frontier, net_tf.detect_frontier(seen, walkable))

    # 2. 4-tier tile priority suppression (strictly selects highest non-empty tier)
    t0 = torch.zeros((5, 5))
    t1 = torch.zeros((5, 5))
    t2 = torch.zeros((5, 5))
    t3 = torch.zeros((5, 5))
    t0[0, 1] = 1.0
    t1[2, 2] = 1.0
    t2[4, 0] = 1.0
    t3[4, 4] = 1.0

    sel0, idx0 = mux.select_tile_goals(torch.stack([t0, t1, t2, t3], dim=0))
    assert idx0 == 0 and torch.equal(sel0, t0)

    sel1, idx1 = mux.select_tile_goals(torch.stack([torch.zeros_like(t0), t1, t2, t3], dim=0))
    assert idx1 == 1 and torch.equal(sel1, t1)

    sel2, idx2 = mux.select_tile_goals(
        torch.stack([torch.zeros_like(t0), torch.zeros_like(t1), t2, t3], dim=0)
    )
    assert idx2 == 2 and torch.equal(sel2, t2)

    sel3, idx3 = mux.select_tile_goals(
        torch.stack([torch.zeros_like(t0), torch.zeros_like(t1), torch.zeros_like(t2), t3], dim=0)
    )
    assert idx3 == 3 and torch.equal(sel3, t3)

    sel_none, idx_none = mux.select_tile_goals(torch.zeros((4, 5, 5)))
    assert idx_none == -1 and float(sel_none.sum().item()) == 0.0

    # 3. 2-tier world-graph priority mux
    w1 = torch.tensor([0.0, 1.0, 0.0, 1.0])
    w2 = torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert torch.equal(mux.select_world_goals(w1, w2), w1)
    assert torch.equal(mux.select_world_goals(torch.zeros(4), w2), w2)
    assert torch.equal(mux.select_world_goals(torch.zeros(4), torch.zeros(4)), torch.zeros(4))


def test_mode_gate_64_state_truth_table_and_fp16_safety() -> None:
    """Exhaustively verify all 64 binary combinations of ModeGateMLP + fp16 ConvBFS unified pass."""
    net = UnifiedZeroTrainPokemonNet(overworld_arch="conv")
    ov_logits = torch.tensor([12.0, 8.0, 5.0, 3.0])

    for mask in range(64):
        in_battle = (mask >> 0) & 1
        dlg = (mask >> 1) & 1
        indoor = (mask >> 2) & 1
        party_empty = (mask >> 3) & 1
        hp_low_fresh = (mask >> 4) & 1
        interact = (mask >> 5) & 1

        flags = torch.tensor(
            [
                float(in_battle),
                float(dlg),
                float(indoor),
                float(party_empty),
                float(hp_low_fresh),
                float(interact),
            ]
        )
        out = net.mode_gate(flags, ov_logits)
        assert out.shape == (6,)
        btn = GameButton(int(torch.argmax(out).item()))

        if dlg:
            expected_yes = bool(indoor and (party_empty or hp_low_fresh))
            if expected_yes:
                assert btn == GameButton.A
                assert float(out[GameButton.A].item()) == pytest.approx(50.0)
                assert float(out[GameButton.B].item()) == 0.0
            else:
                assert btn == GameButton.B
                assert float(out[GameButton.B].item()) == pytest.approx(50.0)
                assert float(out[GameButton.A].item()) == 0.0
            assert torch.equal(out[:4], torch.zeros(4))
        elif in_battle or interact:
            assert btn == GameButton.A
            assert float(out[GameButton.A].item()) == pytest.approx(50.0)
            assert float(out[GameButton.B].item()) == 0.0
            assert torch.equal(out[:4], torch.zeros(4))
        else:
            assert btn == GameButton.UP
            assert torch.equal(out[:4], ov_logits)
            assert float(out[GameButton.A].item()) == 0.0
            assert float(out[GameButton.B].item()) == 0.0

    # Verify fp16 (844 bytes) execution works cleanly with zero NaN/Inf
    net_fp16 = UnifiedZeroTrainPokemonNet(overworld_arch="conv").half()
    walkable = torch.ones((9, 10), dtype=torch.bool)
    out_fp16 = net_fp16(walkable=walkable, player_xy=(4, 4), goal_xy=(4, 0), stop_when_reached=True)
    assert out_fp16.button == GameButton.UP
    assert torch.isfinite(out_fp16.button_logits).all()
    assert out_fp16.button_logits.dtype == torch.float16


def test_multi_source_bfs_20_random_mazes_optimal_nearest_goal() -> None:
    """Multi-source LoopedBFSTransformer (exact 394 params) picks nearest goal across 20 mazes."""
    model = LoopedBFSTransformer()
    assert model.parameter_count() == 394
    rng = random.Random(2026)

    for maze_idx in range(20):
        height, width = 16, 18
        while True:
            walkable = torch.ones((height, width), dtype=torch.bool)
            for y in range(height):
                for x in range(width):
                    if rng.random() < 0.30:
                        walkable[y, x] = False
            walkables = [
                (x, y) for y in range(height) for x in range(width) if bool(walkable[y, x].item())
            ]
            if len(walkables) < 25:
                continue
            player_xy = rng.choice(walkables)
            num_goals = rng.randint(3, 8)
            candidates = [pt for pt in walkables if pt != player_xy]
            goals = rng.sample(candidates, k=num_goals)
            goal_mask = torch.zeros((height, width), dtype=torch.bool)
            for gx, gy in goals:
                goal_mask[gy, gx] = True
            # Also allow one non-walkable frontier/door goal in half the mazes
            if maze_idx % 2 == 1:
                walls = [
                    (x, y)
                    for y in range(height)
                    for x in range(width)
                    if not bool(walkable[y, x].item())
                ]
                if walls:
                    wx, wy = rng.choice(walls)
                    goal_mask[wy, wx] = True

            dist = reference_multi_source_grid_bfs(walkable, goal_mask)
            opt_len = dist[player_xy[1]][player_xy[0]]
            if opt_len >= 4:
                break

        out = model(walkable, player_xy, goal_mask=goal_mask, stop_when_reached=True)
        assert out.is_reachable is True
        dx, dy = ACTION_DELTAS[out.action]
        nx, ny = player_xy[0] + dx, player_xy[1] + dy
        assert dist[ny][nx] == opt_len - 1

        # Full step-by-step rollout hits one of the nearest goals in exact opt_len steps
        cur = player_xy
        steps = 0
        while not bool(goal_mask[cur[1], cur[0]].item()) and steps <= opt_len + 2:
            step_out = model(walkable, cur, goal_mask=goal_mask, stop_when_reached=True)
            assert step_out.is_reachable is True
            sdx, sdy = ACTION_DELTAS[step_out.action]
            nxt = (cur[0] + sdx, cur[1] + sdy)
            assert dist[nxt[1]][nxt[0]] == dist[cur[1]][cur[0]] - 1
            cur = nxt
            steps += 1
        assert bool(goal_mask[cur[1], cur[0]].item())
        assert steps == opt_len

    # Empty goal_mask cleanly reports unreachable
    empty_mask = torch.zeros((6, 6), dtype=torch.bool)
    out_empty = model(torch.ones((6, 6), dtype=torch.bool), (2, 2), goal_mask=empty_mask)
    assert out_empty.is_reachable is False
    assert torch.all(out_empty.logits == 0.0)


def test_world_graph_bfs_random_15_node_warp_graphs() -> None:
    """WorldGraphBFSTransformer finds exact shortest map-hop paths across 25 random 15-node graphs."""
    graph_bfs = WorldGraphBFSTransformer()
    assert graph_bfs.parameter_count() == 19
    assert all(not p.requires_grad for p in graph_bfs.parameters())
    rng = random.Random(151)

    for trial in range(25):
        m = 15
        adj = torch.zeros((m, m), dtype=torch.float32)
        # Ensure base random spanning tree + extra cross edges (and some directed warps)
        nodes = list(range(m))
        rng.shuffle(nodes)
        for idx in range(1, m):
            u = nodes[idx]
            v = nodes[rng.randrange(idx)]
            adj[u, v] = 1.0
            adj[v, u] = 1.0
        for _ in range(10):
            u, v = rng.randrange(m), rng.randrange(m)
            if u != v:
                adj[u, v] = 1.0
                if trial % 2 == 0:
                    adj[v, u] = 1.0

        goal_nodes = rng.sample(range(m), k=rng.randint(1, 3))
        goal_mask = torch.zeros((m,), dtype=torch.float32)
        for g in goal_nodes:
            goal_mask[g] = 1.0

        dist = reference_graph_bfs(adj, goal_mask)

        for cur in range(m):
            out = graph_bfs(adj, goal_mask, current_map_idx=cur)
            assert isinstance(out, WorldGraphBFSOutput)
            # Verify 4-tuple unpacking contract
            neighbor_scores, wave_values, num_iters, is_reachable = out
            assert neighbor_scores.shape == (m,)
            assert wave_values.shape == (m,)
            assert num_iters >= 1

            if dist[cur] == -1:
                assert is_reachable is False
                assert out.best_neighbor is None
                continue

            assert is_reachable is True
            # Verify exact wave monotonicity vs hop distance for all reachable nodes
            for u in range(m):
                if dist[u] >= 0:
                    assert float(wave_values[u].item()) == float(num_iters + 1 - dist[u])
                else:
                    assert float(wave_values[u].item()) == 0.0

            if dist[cur] > 0:
                best_nbr = out.best_neighbor
                assert best_nbr is not None
                assert float(adj[cur, best_nbr].item()) > 0.0
                assert dist[best_nbr] == dist[cur] - 1

    # Disconnected node reports unreachable
    adj_disc = torch.zeros((4, 4), dtype=torch.float32)
    adj_disc[0, 1] = adj_disc[1, 0] = 1.0
    adj_disc[2, 3] = adj_disc[3, 2] = 1.0
    out_disc = graph_bfs(adj_disc, torch.tensor([0.0, 0.0, 0.0, 1.0]), current_map_idx=0)
    assert out_disc.is_reachable is False
    assert out_disc.best_neighbor is None
    assert torch.all(out_disc.neighbor_scores == 0.0)


def test_unified_agent_all_modes_6_button_routing(
    unified: UnifiedZeroTrainPokemonNet,
) -> None:
    """Verify exact 6-button outputs across overworld, interact, dialogue-A/B, and battle."""
    walkable = torch.ones((7, 7), dtype=torch.bool)
    walkable[1:6, 3] = False  # barrier with openings at y=0 and y=6
    player_xy = (1, 3)
    goal_mask = torch.zeros((7, 7), dtype=torch.bool)
    goal_mask[0, 5] = True  # nearest route goes UP around y=0

    # 1. Overworld movement -> exact BFS UP action, A & B are 0
    out_ow = unified(
        walkable=walkable,
        player_xy=player_xy,
        goal_mask=goal_mask,
        stop_when_reached=True,
    )
    assert isinstance(out_ow, UnifiedForwardOutput)
    assert out_ow.mode == "OVERWORLD_CONVNET"
    assert out_ow.button_logits.shape == (6,)
    assert out_ow.button == GameButton.UP
    assert out_ow.button_name == "UP"
    assert float(out_ow.button_logits[GameButton.A].item()) == 0.0
    assert float(out_ow.button_logits[GameButton.B].item()) == 0.0
    assert out_ow.overworld_output is not None
    assert not out_ow.button_logits.requires_grad

    # Transformer arch reports OVERWORLD_TRANSFORMER mode
    out_ow_tf = UnifiedZeroTrainPokemonNet(overworld_arch="transformer")(
        walkable=walkable,
        player_xy=player_xy,
        goal_mask=goal_mask,
        stop_when_reached=True,
    )
    assert out_ow_tf.mode == "OVERWORLD_TRANSFORMER"
    assert out_ow_tf.button == GameButton.UP

    # 2. Overworld interact -> suppresses D-pad to 0, picks A
    out_int = unified(
        should_interact=True,
        walkable=walkable,
        player_xy=player_xy,
        goal_mask=goal_mask,
    )
    assert out_int.mode == "INTERACT"
    assert out_int.button == GameButton.A
    assert out_int.button_name == "A"
    assert torch.equal(out_int.button_logits[:4], torch.zeros(4))
    assert float(out_int.button_logits[GameButton.A].item()) == pytest.approx(50.0)
    assert float(out_int.button_logits[GameButton.B].item()) == 0.0

    # 3. Dialogue default advance -> picks B
    out_dlg_b = unified(
        dialogue_active=True,
        need_yes_prompt=False,
        should_interact=True,
        walkable=walkable,
        player_xy=player_xy,
        goal_mask=goal_mask,
    )
    assert out_dlg_b.mode == "DIALOGUE"
    assert out_dlg_b.button == GameButton.B
    assert out_dlg_b.button_name == "B"
    assert torch.equal(out_dlg_b.button_logits[:4], torch.zeros(4))
    assert float(out_dlg_b.button_logits[GameButton.A].item()) == 0.0
    assert float(out_dlg_b.button_logits[GameButton.B].item()) == pytest.approx(50.0)

    # 4. Dialogue YES/confirm prompt -> picks A
    out_dlg_a = unified(
        dialogue_active=True,
        need_yes_prompt=True,
    )
    assert out_dlg_a.mode == "DIALOGUE"
    assert out_dlg_a.button == GameButton.A
    assert out_dlg_a.button_name == "A"
    assert float(out_dlg_a.button_logits[GameButton.A].item()) == pytest.approx(50.0)
    assert float(out_dlg_a.button_logits[GameButton.B].item()) == 0.0

    # 5. Battle mode -> BattleMLP picks Bubble (4x + STAB) vs Brock's Onix & A button
    out_bat = unified(
        in_battle=True,
        player_types=(Gen1Type.WATER, Gen1Type.WATER),
        enemy_types=(Gen1Type.ROCK, Gen1Type.GROUND),
        move_types=(Gen1Type.NORMAL, Gen1Type.NORMAL, Gen1Type.WATER, Gen1Type.NORMAL),
        move_powers=(35, 0, 20, 0),
        move_pps=(35, 30, 30, 0),
        move_names=("TACKLE", "TAIL WHIP", "BUBBLE", "---"),
        hp_ratio=0.95,
        has_potion=True,
    )
    assert out_bat.mode == "BATTLE_MLP"
    assert out_bat.button == GameButton.A
    assert out_bat.battle_output is not None
    assert out_bat.battle_output.action == BattleAction.MOVE_3
    assert out_bat.battle_output.logits.shape == (5,)
    assert torch.equal(out_bat.button_logits[:4], torch.zeros(4))

    # 6. Battle text box (in_battle=True, dialogue_active=True) -> picks B, skips BattleMLP
    out_bat_txt = unified(
        in_battle=True,
        dialogue_active=True,
        need_yes_prompt=False,
    )
    assert out_bat_txt.mode == "DIALOGUE"
    assert out_bat_txt.button == GameButton.B
    assert out_bat_txt.battle_output is None

    # 7. World graph planning through unified net
    adj = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
    )
    wg_out = unified.plan_world_graph(adj, torch.tensor([0.0, 0.0, 1.0]), current_map_idx=0)
    assert wg_out.is_reachable is True
    assert wg_out.best_neighbor == 1


def test_new_model_files_zero_training_and_no_fallback_pathfinders() -> None:
    """AST & static check confirming zero training/search primitives in new model files."""
    models_dir = Path(__file__).resolve().parent.parent / "models"
    for filename in ("looped_bfs_transformer.py", "world_graph_bfs.py", "unified_agent.py"):
        path = models_dir / filename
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
