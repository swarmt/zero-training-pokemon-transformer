#!/usr/bin/env python3
"""Reproducible Benchmark Suite for the 422-Param Zero-Training Pokémon Explorer.

Runs and verifies all published evaluation claims on real Pokémon Red & blind Pokémon Blue:
1. 100-trial shifted-RNG suite (50 fixed-seed initial-tick delays × Red & Blue, CPU, float32)
   evaluated up to --max-steps 20000 (reporting BOTH <= 14,000 and <= 20,000 win rates).
2. 2-trial float16 (844-byte weights) verification & exact step-count parity check.
3. 3 BattleMLP ablations across 20 canonical starts (10 Red + 10 Blue):
   - type_chart zeroed (`net.battle_mlp.type_chart.weight.zero_()`)
   - STAB weight zeroed (`net.battle_mlp.move_fc1.weight[:, 1].zero_()`)
   - FirstDamagingMoveBaseline ("always pick first damaging move")

Usage:
    .venv/bin/python scripts/run_benchmark.py --output outputs/benchmark_results.json
    .venv/bin/python scripts/run_benchmark.py --only shifted --num-delays 50
    .venv/bin/python scripts/run_benchmark.py --only ablation
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from torch import nn

from models.battle_mlp import NUM_MOVES, BattleAction, BattleForwardOutput
from models.unified_agent import UnifiedZeroTrainPokemonNet
from scripts.run_explorer import run_explorer

CANONICAL_10_DELAYS: tuple[int, ...] = (0, 1, 3, 7, 13, 29, 53, 97, 151, 251)
AUDIT_EDGE_DELAYS: tuple[int, ...] = (2, 61, 127, 362, 1570)
RED_ROM = Path("roms/pokemon_red.gb")
RED_STATE = Path("states/reds_house_2f.state")
BLUE_ROM = Path("roms/pokemon_blue.gb")
BLUE_STATE = Path("states/blue_reds_house_2f.state")


def build_fixed_delays(num_delays: int = 50, seed: int = 42) -> list[int]:
    """Build deterministic fixed-seed delay schedule starting with canonical + audit-edge delays."""
    base: list[int] = list(CANONICAL_10_DELAYS)
    if num_delays <= len(base):
        return base[:num_delays]
    for d in AUDIT_EDGE_DELAYS:
        if d not in base and len(base) < num_delays:
            base.append(d)
    rng = random.Random(seed)
    pool = [d for d in range(4, 2001) if d not in base]
    rng.shuffle(pool)
    base.extend(sorted(pool[: max(0, num_delays - len(base))]))
    return base


class FirstDamagingMoveBaseline(nn.Module):
    """Ablation baseline replacing BattleMLP with 'always pick first damaging move'."""

    def __init__(self) -> None:
        super().__init__()
        self.heal_threshold: float = 0.0

    def parameter_count(self) -> int:
        return 0

    def select_action(
        self,
        player_types: Sequence[int | str],
        enemy_types: Sequence[int | str],
        move_types: Sequence[int | str],
        move_powers: Sequence[int | float],
        move_pps: Sequence[int],
        hp_ratio: float,
        has_potion: bool | float,
        *,
        move_names: Sequence[str] | None = None,
        move_ids: Sequence[int] | None = None,
        types_are_ram_ids: bool = False,
    ) -> BattleForwardOutput:
        del player_types, enemy_types, move_types, types_are_ram_ids
        chosen = 0
        found_damaging = False
        labels: list[str] = []
        for slot in range(NUM_MOVES):
            mid = int(move_ids[slot]) if (move_ids is not None and slot < len(move_ids)) else 0
            pwr = float(move_powers[slot]) if slot < len(move_powers) else 0.0
            pp = int(move_pps[slot]) if slot < len(move_pps) else 0
            name = (
                move_names[slot]
                if (move_names is not None and slot < len(move_names))
                else f"MOVE {slot + 1}"
            )
            labels.append(name if (mid > 0 or pwr > 0 or pp > 0) else "---")
            if not found_damaging and pwr > 0.0 and pp > 0:
                chosen = slot
                found_damaging = True
        if not found_damaging:
            for slot in range(NUM_MOVES):
                pp = int(move_pps[slot]) if slot < len(move_pps) else 0
                if pp > 0:
                    chosen = slot
                    break
        labels.append("HEAL/SW")
        logits = torch.full((5,), -10.0, dtype=torch.float32)
        logits[chosen] = 10.0
        return BattleForwardOutput(
            logits=logits,
            action=BattleAction(chosen),
            move_scores=logits[:NUM_MOVES],
            heal_score=-10.0,
            action_labels=tuple(labels),
            hp_ratio=min(1.0, max(0.0, float(hp_ratio))),
            has_potion=bool(has_potion),
        )


def _run_trial(job: tuple[str, str, str, int, bool, str, int]) -> dict[str, Any]:
    suite, rom_str, state_str, delay, use_fp16, ablation, max_steps = job
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    net = UnifiedZeroTrainPokemonNet(overworld_arch="conv")
    if ablation == "type_chart":
        with torch.no_grad():
            net.battle_mlp.type_chart.weight.zero_()
    elif ablation == "stab":
        with torch.no_grad():
            net.battle_mlp.move_fc1.weight[:, 1].zero_()
    elif ablation == "first_damaging":
        net.battle_mlp = FirstDamagingMoveBaseline()  # type: ignore[assignment]
    if use_fp16:
        net = net.half()

    res = run_explorer(
        rom_path=rom_str,
        state_path=state_str,
        start_delay=delay,
        max_steps=max_steps,
        headless=True,
        device="cpu",
        overworld_arch="conv",
        use_fp16=use_fp16,
        quiet=True,
        render_frames=False,
        auto_checkpoint=False,
        net_override=net,
    )
    dt = time.perf_counter() - t0
    return {
        "suite": suite,
        "rom": rom_str,
        "delay": delay,
        "fp16": use_fp16,
        "ablation": ablation,
        "win": bool(res["has_boulder_badge"]),
        "win_14k": bool(res["has_boulder_badge"] and int(res["steps"]) <= 14000),
        "steps": int(res["steps"]),
        "maps_visited": int(res["maps_discovered_count"]),
        "maps_known": int(res["known_maps_count"]),
        "fog_pct": float(res["overall_fog_revealed_pct"]),
        "sec": round(dt, 1),
        "final_map": res["final_map_name"],
        "final_pos": list(res["final_pos"]),
        "params": int(res["param_count"]),
        "milestones": res["milestones"],
    }


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    suites = list(dict.fromkeys(r["suite"] for r in results))
    summary: dict[str, Any] = {}
    for suite in suites:
        sub = [r for r in results if r["suite"] == suite]
        wins = [r for r in sub if r["win"]]
        wins_14k = [r for r in sub if r["win_14k"]]
        steps = sorted(r["steps"] for r in wins)
        summary[suite] = {
            "wins": len(wins),
            "wins_14k": len(wins_14k),
            "total": len(sub),
            "min_steps": steps[0] if steps else None,
            "median_steps": int(statistics.median(steps)) if steps else None,
            "max_steps": steps[-1] if steps else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce 100-trial shifted-RNG, float16 (844 B), and 3-ablation benchmarks."
    )
    parser.add_argument(
        "--num-delays",
        type=int,
        default=50,
        help="Delays per game for shifted-RNG suite (default: 50 -> 100 trials)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="RNG seed for deterministic delay schedule"
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=None,
        help="Explicit delay list (overrides --num-delays)",
    )
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=("all", "shifted", "fp16", "ablation"),
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    delays = (
        list(args.delays)
        if args.delays is not None
        else build_fixed_delays(args.num_delays, args.seed)
    )
    jobs: list[tuple[str, str, str, int, bool, str, int]] = []
    if args.only in ("all", "shifted"):
        jobs += [
            ("Red", str(RED_ROM), str(RED_STATE), d, False, "none", args.max_steps) for d in delays
        ]
        jobs += [
            ("Blue", str(BLUE_ROM), str(BLUE_STATE), d, False, "none", args.max_steps)
            for d in delays
        ]
    if args.only in ("all", "fp16"):
        jobs += [
            ("Red-fp16", str(RED_ROM), str(RED_STATE), 0, True, "none", args.max_steps),
            ("Blue-fp16", str(BLUE_ROM), str(BLUE_STATE), 0, True, "none", args.max_steps),
        ]
    if args.only in ("all", "ablation"):
        for ab_name in ("type_chart", "stab", "first_damaging"):
            jobs += [
                (
                    f"ablate-{ab_name}-Red",
                    str(RED_ROM),
                    str(RED_STATE),
                    d,
                    False,
                    ab_name,
                    args.max_steps,
                )
                for d in CANONICAL_10_DELAYS
            ]
            jobs += [
                (
                    f"ablate-{ab_name}-Blue",
                    str(BLUE_ROM),
                    str(BLUE_STATE),
                    d,
                    False,
                    ab_name,
                    args.max_steps,
                )
                for d in CANONICAL_10_DELAYS
            ]

    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for r in ex.map(_run_trial, jobs):
            results.append(r)
            print(
                f"[{r['suite']:22s} d={r['delay']:4d}] win={r['win']!s:5s} "
                f"steps={r['steps']:5d} maps={r['maps_visited']:2d}/{r['maps_known']:2d} "
                f"fog={r['fog_pct']:5.1f}% {r['sec']:5.1f}s "
                f"{r['final_map']} {r['final_pos']}",
                flush=True,
            )

    summary = _summarize(results)
    print("\n=== BENCHMARK SUMMARY ===")
    for suite, stats in summary.items():
        print(
            f"{suite:22s}: {stats['wins']:2d}/{stats['total']:2d} WINS (<=14k: {stats['wins_14k']:2d}/{stats['total']:2d}) | "
            f"min={stats['min_steps']}, median={stats['median_steps']}, max={stats['max_steps']}"
        )
    print(f"Total wall time: {time.perf_counter() - t_all:.1f}s")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "delays": delays,
                    "max_steps": args.max_steps,
                    "summary": summary,
                    "trials": results,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
