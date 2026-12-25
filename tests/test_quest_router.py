"""Unit, random-start full-map generalization, and real-ROM tests for QuestRouter and Full Progression Runner."""

from __future__ import annotations

import ast
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

from env import PokemonRedEnv
from env.ram_map import (
    BADGES_ADDR,
    BAG_ITEMS_ADDR,
    EVENT_FLAGS_ADDR,
    ITEM_OAKS_PARCEL,
    MAP_NAMES,
    NUM_BAG_ITEMS_ADDR,
    BattleMode,
    GameState,
    PartyPokemon,
)
from models import ACTION_DELTAS, LoopedBFSTransformer
from models.quest_router import (
    EVENT_BIT_GOT_OAKS_PARCEL,
    EVENT_BIT_GOT_POKEDEX,
    MAP_OAKS_LAB,
    MAP_PALLET_TOWN,
    MAP_PEWTER_CITY,
    MAP_PEWTER_GYM,
    MAP_REDS_HOUSE_1F,
    MAP_REDS_HOUSE_2F,
    MAP_ROUTE_1,
    MAP_ROUTE_2,
    MAP_VIRIDIAN_CITY,
    MAP_VIRIDIAN_FOREST,
    MAP_VIRIDIAN_MART,
    MAP_VIRIDIAN_POKECENTER,
    QuestFlags,
    QuestPhase,
    QuestRouter,
    build_padded_full_map_inputs,
)
from scripts.run_full_run import run_full_progression, solve_full_map_with_bfs_transformer


def _make_state(
    map_id: int,
    x: int,
    y: int,
    *,
    party: list[PartyPokemon] | None = None,
    badges_mask: int = 0,
    battle_mode: BattleMode = BattleMode.OVERWORLD,
    full_map_walkable: np.ndarray | None = None,
) -> GameState:
    mons = party if party is not None else []
    return GameState(
        map_id=map_id,
        map_name=MAP_NAMES.get(map_id, f"Map 0x{map_id:02X}"),
        player_x=x,
        player_y=y,
        battle_mode=battle_mode,
        badges_mask=badges_mask,
        badge_count=badges_mask.bit_count(),
        party_count=len(mons),
        party=mons,
        local_walkable=np.ones((9, 10), dtype=bool),
        local_player_xy=(4, 4),
        full_map_walkable=full_map_walkable,
    )


def _squirtle(hp: int = 20, max_hp: int = 20, level: int = 5) -> PartyPokemon:
    return PartyPokemon(species_id=0xB1, level=level, hp=hp, max_hp=max_hp, move_ids=(33, 39, 0, 0))


def _reference_bfs_distances(walkable: np.ndarray, goal_xy: tuple[int, int]) -> dict[tuple[int, int], int]:
    """Test-only reference shortest-path BFS from goal_xy across a 2D boolean walkable grid."""
    h, w = walkable.shape
    gx, gy = goal_xy
    dist: dict[tuple[int, int], int] = {(gx, gy): 0}
    q: deque[tuple[int, int]] = deque([(gx, gy)])
    while q:
        cx, cy = q.popleft()
        d = dist[(cx, cy)]
        for dx, dy in ACTION_DELTAS:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and bool(walkable[ny, nx]) and (nx, ny) not in dist:
                dist[(nx, ny)] = d + 1
                q.append((nx, ny))
    return dist


# ---------------------------------------------------------------------------
# Phase & State Flag Tests
# ---------------------------------------------------------------------------


def test_quest_phase_progression_order() -> None:
    assert QuestFlags().phase == QuestPhase.GET_STARTER
    assert QuestFlags(has_starter=True).phase == QuestPhase.GET_OAKS_PARCEL
    assert QuestFlags(has_starter=True, has_oaks_parcel=True).phase == QuestPhase.DELIVER_OAKS_PARCEL
    assert QuestFlags(has_starter=True, delivered_parcel=True).phase == QuestPhase.GO_TO_BROCK
    assert (
        QuestFlags(has_starter=True, delivered_parcel=True, has_boulder_badge=True).phase
        == QuestPhase.VICTORY
    )


def test_quest_flags_from_memory_parses_parcel_pokedex_and_badge() -> None:
    mem = bytearray(0x10000)
    st = _make_state(MAP_VIRIDIAN_MART, 2, 5, party=[_squirtle(15, 20)])

    mem[NUM_BAG_ITEMS_ADDR] = 1
    mem[BAG_ITEMS_ADDR] = ITEM_OAKS_PARCEL
    mem[BAG_ITEMS_ADDR + 1] = 1
    mem[EVENT_FLAGS_ADDR + (EVENT_BIT_GOT_OAKS_PARCEL // 8)] |= 1 << (EVENT_BIT_GOT_OAKS_PARCEL % 8)

    flags = QuestFlags.from_memory(mem, st)
    assert flags.has_starter is True
    assert flags.has_oaks_parcel is True
    assert flags.delivered_parcel is False
    assert flags.phase == QuestPhase.DELIVER_OAKS_PARCEL
    assert flags.party_hp_ratio == pytest.approx(0.75)

    mem[NUM_BAG_ITEMS_ADDR] = 0
    mem[BAG_ITEMS_ADDR] = 0xFF
    mem[EVENT_FLAGS_ADDR + (EVENT_BIT_GOT_POKEDEX // 8)] |= 1 << (EVENT_BIT_GOT_POKEDEX % 8)

    flags2 = QuestFlags.from_memory(mem, st, ever_held_parcel=True)
    assert flags2.has_oaks_parcel is False
    assert flags2.delivered_parcel is True
    assert flags2.phase == QuestPhase.GO_TO_BROCK

    mem[BADGES_ADDR] = 0x01
    flags3 = QuestFlags.from_memory(mem, st, ever_held_parcel=True)
    assert flags3.has_boulder_badge is True
    assert flags3.phase == QuestPhase.VICTORY


# ---------------------------------------------------------------------------
# Zero-Breadcrumb Single-Goal Routing & Checkpoint Tests
# ---------------------------------------------------------------------------


def test_zero_breadcrumb_single_goal_per_map() -> None:
    """Every map returns ONE direct destination goal regardless of player position (zero breadcrumbs)."""
    router = QuestRouter(starter_choice="squirtle")
    f_start = QuestFlags(has_starter=False, oak_lab_script=6)
    f_parcel = QuestFlags(has_starter=True)
    f_return = QuestFlags(has_starter=True, has_oaks_parcel=True)
    f_brock = QuestFlags(has_starter=True, delivered_parcel=True)
    f_low_hp = QuestFlags(has_starter=True, delivered_parcel=True, party_hp_ratio=0.35)

    # Pallet Town -> Oak trigger directly from any tile
    assert router.get_directive(_make_state(MAP_PALLET_TOWN, 5, 6), flags=f_start).world_goal_xy == (10, 1)
    assert router.get_directive(_make_state(MAP_PALLET_TOWN, 15, 14), flags=f_start).world_goal_xy == (10, 1)

    # Oak's Lab -> directly to Squirtle table, then interact with ball at (7, 3)
    d_lab = router.get_directive(_make_state(MAP_OAKS_LAB, 5, 3), flags=f_start)
    assert d_lab.world_goal_xy == (7, 4) and d_lab.should_interact is False
    d_pick = router.get_directive(_make_state(MAP_OAKS_LAB, 7, 4), flags=f_start)
    assert d_pick.should_interact is True and d_pick.interact_xy == (7, 3)

    # Bulbasaur alternative
    bulba_router = QuestRouter(starter_choice="bulbasaur")
    d_bulba = bulba_router.get_directive(_make_state(MAP_OAKS_LAB, 8, 4), flags=f_start)
    assert d_bulba.should_interact is True and d_bulba.interact_xy == (8, 3)
    with pytest.raises(ValueError):
        QuestRouter(starter_choice="pikachu")

    # Route 1 -> single north or south exit goal from anywhere on the route
    d_r1_n = router.get_directive(_make_state(MAP_ROUTE_1, 10, 35), flags=f_parcel)
    assert d_r1_n.world_goal_xy == (10, 0) and d_r1_n.exit_delta == (0, -1)
    d_r1_s = router.get_directive(_make_state(MAP_ROUTE_1, 10, 0), flags=f_return)
    assert d_r1_s.world_goal_xy == (10, 35) and d_r1_s.exit_delta == (0, 1)

    # Viridian City -> Mart / Route 1 / Pokécenter / Route 2
    assert router.get_directive(_make_state(MAP_VIRIDIAN_CITY, 20, 35), flags=f_parcel).world_goal_xy == (29, 19)
    assert router.get_directive(_make_state(MAP_VIRIDIAN_CITY, 29, 20), flags=f_return).world_goal_xy == (20, 35)
    assert router.get_directive(_make_state(MAP_VIRIDIAN_CITY, 20, 35), flags=f_low_hp).world_goal_xy == (23, 25)
    d_v2 = router.get_directive(_make_state(MAP_VIRIDIAN_CITY, 20, 35), flags=f_brock)
    assert d_v2.world_goal_xy == (18, 0) and d_v2.exit_delta == (0, -1)

    # Viridian Forest -> ONE single exit goal (1, 0) from anywhere in the 48x34 maze
    d_vf = router.get_directive(_make_state(MAP_VIRIDIAN_FOREST, 17, 47), flags=f_brock)
    assert d_vf.world_goal_xy == (1, 0) and d_vf.exit_delta == (0, -1)
    d_vf2 = router.get_directive(_make_state(MAP_VIRIDIAN_FOREST, 31, 12), flags=f_brock)
    assert d_vf2.world_goal_xy == (1, 0) and d_vf2.exit_delta == (0, -1)

    # Route 2 South vs North
    assert router.get_directive(_make_state(MAP_ROUTE_2, 8, 70), flags=f_brock).world_goal_xy == (3, 43)
    d_r2_n = router.get_directive(_make_state(MAP_ROUTE_2, 3, 11), flags=f_brock)
    assert d_r2_n.world_goal_xy == (8, 0) and d_r2_n.exit_delta == (0, -1)

    # Pewter City -> Pokécenter when low HP, Gym directly when healthy
    assert router.get_directive(_make_state(MAP_PEWTER_CITY, 18, 35), flags=f_low_hp).world_goal_xy == (13, 25)
    assert router.get_directive(_make_state(MAP_PEWTER_CITY, 18, 35), flags=f_brock).world_goal_xy == (16, 17)

    # Pewter Gym -> straight to Brock at (4, 2) with interact (4, 1), zero bypass breadcrumbs
    d_gym = router.get_directive(_make_state(MAP_PEWTER_GYM, 4, 13), flags=f_brock)
    assert d_gym.world_goal_xy == (4, 2) and d_gym.should_interact is False
    d_brock = router.get_directive(_make_state(MAP_PEWTER_GYM, 4, 2), flags=f_brock)
    assert d_brock.should_interact is True and d_brock.interact_xy == (4, 1)

    # Victory once Boulder Badge is obtained
    f_win = QuestFlags(has_starter=True, delivered_parcel=True, has_boulder_badge=True)
    assert router.get_directive(_make_state(MAP_PEWTER_GYM, 4, 2, badges_mask=0x01), flags=f_win).is_victory is True


def test_checkpoint_settlement_and_starter_stats_guard(tmp_path: Path) -> None:
    """Audit Fix #3: 02_got_starter waits for level>0 & max_hp>0; map checkpoints wait for settled shape."""
    router = QuestRouter(checkpoint_dir=tmp_path)

    # Unpopulated starter struct (level=0, max_hp=0) must NOT fire 02_got_starter yet
    uninit_mon = PartyPokemon(species_id=0xB1, level=0, hp=0, max_hp=0, move_ids=(0, 0, 0, 0))
    st_uninit = _make_state(MAP_OAKS_LAB, 7, 4, party=[uninit_mon])
    assert router.pending_checkpoint(st_uninit, QuestFlags(has_starter=True)) is None

    # Once level>0 and max_hp>0, 02_got_starter fires cleanly
    st_ready = _make_state(MAP_OAKS_LAB, 7, 4, party=[_squirtle()])
    assert router.pending_checkpoint(st_ready, QuestFlags(has_starter=True)) == tmp_path / "02_got_starter.state"

    # Mid-warp Viridian Forest with wrong (8, 10) gate shape must NOT fire 06_viridian_forest
    st_mid_warp = _make_state(
        MAP_VIRIDIAN_FOREST, 5, 0, party=[_squirtle()], full_map_walkable=np.ones((8, 10), dtype=bool)
    )
    assert router.pending_checkpoint(st_mid_warp, QuestFlags(has_starter=True)) is None

    # Settled (48, 34) Viridian Forest at (17, 47) fires 06_viridian_forest cleanly
    st_settled = _make_state(
        MAP_VIRIDIAN_FOREST, 17, 47, party=[_squirtle()], full_map_walkable=np.ones((48, 34), dtype=bool)
    )
    assert router.pending_checkpoint(st_settled, QuestFlags(has_starter=True)) == tmp_path / "06_viridian_forest.state"


def test_padded_exit_warp_produces_exact_exit_action_via_transformer() -> None:
    """Even stepping off a map border (y=0 -> y=-1) comes strictly from LoopedBFSTransformer."""
    model = LoopedBFSTransformer()
    grid = np.ones((10, 10), dtype=bool)
    out, viz_wave, opt_path, vp, vg = solve_full_map_with_bfs_transformer(
        model, grid, player_xy=(5, 0), goal_xy=(5, 0), exit_delta=(0, -1)
    )
    assert out.is_reachable is True
    assert out.action == 0  # UP off north border
    assert viz_wave.shape == (10, 10)
    assert vp == (5, 0) and vg == (5, 0)
    assert opt_path[0] == (5, 0)


def test_static_zero_training_and_no_fallback_pathfinder() -> None:
    """Verify quest_router.py and run_full_run.py contain zero optimizers, backward, or pathfinders."""
    banned_imports = {"heapq", "queue"}
    banned_attrs = {"backward", "optim"}
    for path in (Path("models/quest_router.py"), Path("scripts/run_full_run.py")):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned_imports, f"Banned import in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                assert mod not in banned_imports, f"Banned import-from in {path}"
                if mod == "collections":
                    for alias in node.names:
                        assert alias.name != "deque", f"deque banned in {path}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in banned_attrs, f"Banned attr .{node.attr} in {path}"


# ---------------------------------------------------------------------------
# Random-Start Full-Map Generalization Tests on Real ROM Maps
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path("roms/pokemon_red.gb").is_file()
    or not all(
        Path(p).is_file()
        for p in (
            "states/01_pallet_town.state",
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
        ("states/06_viridian_forest.state", (1, 0), (0, -1)),
        ("states/07_pewter_city.state", (16, 17), None),
        ("states/08_boulder_badge.state", (4, 2), None),
    ],
)
def test_random_start_full_map_generalization_on_real_rom_maps(
    state_path: str,
    goal_xy: tuple[int, int],
    exit_delta: tuple[int, int] | None,
) -> None:
    """Sample 20 random walkable starting tiles on each real ROM full map and verify 100% optimal paths."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LoopedBFSTransformer().to(device)

    with PokemonRedEnv("roms/pokemon_red.gb", window="null") as env:
        st = env.load_checkpoint(state_path)
        full_grid = st.full_map_walkable
        assert full_grid is not None

    bfs_grid, _, bfs_goal, is_padded = build_padded_full_map_inputs(
        full_grid, (st.player_x, st.player_y), goal_xy, exit_delta=exit_delta
    )
    ref_dists = _reference_bfs_distances(bfs_grid, bfs_goal)

    # Restrict random starts to interior tiles (non-padding) reachable from the goal
    h, w = full_grid.shape
    reachable_starts = [
        (x, y)
        for (x, y), d in ref_dists.items()
        if d > 0 and (not is_padded or (1 <= x <= w and 1 <= y <= h))
    ]
    assert len(reachable_starts) >= 20

    rng = np.random.default_rng(42)
    chosen_idx = rng.choice(len(reachable_starts), size=20, replace=False)

    # Single full-grid forward pass populates all_logits for every reachable cell on the map
    walkable_t = torch.from_numpy(bfs_grid.astype(np.float32)).to(device=device)
    # Use the farthest sampled start so stop_when_reached=False covers the entire component
    out = model(
        walkable_t,
        player_xy=reachable_starts[int(chosen_idx[0])],
        goal_xy=bfs_goal,
        stop_when_reached=False,
    )
    policy = out.all_logits.argmax(dim=-1).detach().cpu().numpy()

    for idx in chosen_idx:
        sx, sy = reachable_starts[int(idx)]
        opt_dist = ref_dists[(sx, sy)]
        cx, cy = sx, sy
        for step in range(opt_dist):
            act = int(policy[cy, cx])
            dx, dy = ACTION_DELTAS[act]
            nx, ny = cx + dx, cy + dy
            assert (nx, ny) in ref_dists, f"Stepped onto non-walkable ({nx},{ny}) from ({cx},{cy})"
            assert ref_dists[(nx, ny)] == ref_dists[(cx, cy)] - 1, (
                f"Suboptimal step from ({cx},{cy}) dist={ref_dists[(cx,cy)]} to ({nx},{ny}) dist={ref_dists[(nx,ny)]}"
            )
            cx, cy = nx, ny
        assert (cx, cy) == bfs_goal


# ---------------------------------------------------------------------------
# Bounded Real-ROM Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path("roms/pokemon_red.gb").is_file() or not Path("states/pallet_town.state").is_file(),
    reason="Real Pokémon Red ROM or pallet_town.state not present",
)
def test_real_rom_pallet_town_to_starter_progression(tmp_path: Path) -> None:
    """Verify live zero-breadcrumb progression from Pallet Town into Oak's Lab & picking Squirtle."""
    auto_dir = tmp_path / "auto"
    result = run_full_progression(
        rom_path="roms/pokemon_red.gb",
        state_path="states/pallet_town.state",
        starter="squirtle",
        max_steps=260,
        checkpoint_dir=tmp_path,
        save_checkpoints=True,
        auto_checkpoint=True,
        auto_checkpoint_dir=auto_dir,
        serve=False,
        headless=True,
        render_frames=False,
        quiet=True,
    )

    assert result["param_count"] == 25_506
    assert MAP_PALLET_TOWN in result["maps_visited"]
    assert MAP_OAKS_LAB in result["maps_visited"]
    assert result["has_starter"] is True
    assert result["party_count"] == 1
    assert result["party"][0].species_id == 0xB1  # Squirtle
    assert result["party"][0].level == 5
    assert result["party"][0].max_hp > 0
    assert (tmp_path / "01_pallet_town.state").is_file()
    assert (tmp_path / "02_got_starter.state").is_file()
    assert any(p.name.startswith("map_40_") for p in auto_dir.glob("*.state"))


@pytest.mark.skipif(
    not Path("roms/pokemon_red.gb").is_file() or not Path("states/pallet_town.state").is_file(),
    reason="Real Pokémon Red ROM or pallet_town.state not present",
)
def test_real_rom_live_1080p_stream_record_and_screenshot(tmp_path: Path) -> None:
    """Verify bounded headless 1080p MP4 recording, screenshot capture, and LAN stream server startup."""
    import cv2

    shot = tmp_path / "full_run_preview.png"
    mp4_path = tmp_path / "full_run_clip.mp4"
    result = run_full_progression(
        rom_path="roms/pokemon_red.gb",
        state_path="states/pallet_town.state",
        max_steps=12,
        fps=30,
        record_path=mp4_path,
        screenshot_path=shot,
        save_checkpoints=False,
        auto_checkpoint=False,
        serve=True,
        headless=True,
        host="127.0.0.1",
        port=0,
        render_frames=True,
        quiet=True,
    )
    assert result["param_count"] == 25_506
    assert result["frames_rendered"] >= 10
    assert result["stream_port"] is not None and result["stream_port"] > 0
    assert result["video_backend"] == "ffmpeg"
    assert shot.is_file() and shot.stat().st_size > 10_000
    assert mp4_path.is_file() and mp4_path.stat().st_size > 10_000

    cap = cv2.VideoCapture(str(mp4_path))
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame.shape == (1080, 1920, 3)
    finally:
        cap.release()
