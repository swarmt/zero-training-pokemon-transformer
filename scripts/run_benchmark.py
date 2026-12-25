#!/usr/bin/env python3
"""Frozen Held-Out Evaluation Suite for WaveBrain (17 params / 34 B fp16, 4.58 KB RAM).

Suites:
  A — Frozen 100-Seed Held-Out Benchmark (50 Red + 50 Blind Blue, seed=20261225, fp16,
      hide_warp_dest=True, cap 25,000 raw steps) -> ``outputs/heldout_pokemon_100.json``
  B — Bit-Exact fp32 vs fp16 Full-Episode Parity on Red d=0 & Blue d=0 (step count +
      full raw button stream SHA-256)
  C — 17-Parameter Leave-One-Weight-Out Knockout Table on the first 20 held-out trials
      (10 Red + 10 Blue, delays[:10]) -> ``outputs/knockout_17.json``
  D — Bytes-vs-Win-Rate Frontier on the exact same 20 held-out trials (delays[:10]):
        1. Random Walk + 3-weight Battle Wave (6 B fp16 weights, 0 B state)
        2. WaveBrain without room-graph memory (34 B fp16 weights, 3,792 B state)
        3. WaveBrain without cross-map coarse mask (34 B fp16 weights, 4,440 B state)
        4. WaveBrain default (34 B fp16 weights, 4,688 B state < 8 KB 1989 GB WRAM)
        5. WaveBrain bump-only walls (hide_walkable=True, cap 35,000, 4,688 B state)
      -> ``outputs/bytes_frontier.json``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

RED_ROM = "roms/pokemon_red.gb"
RED_STATE = "states/reds_house_2f.state"
BLUE_ROM = "roms/pokemon_blue.gb"
BLUE_STATE = "states/blue_reds_house_2f.state"

HELDOUT_SEED = 20261225
HELDOUT_COUNT_PER_ROM = 50

# All 17 named weights in exact order: (param_attr, index, human_name, knockout_value)
KNOCKOUT_SPECS: list[tuple[str, int, str, float]] = [
    ("smell_w", 0, "w_base (talk+explore)", 0.0),
    ("smell_w", 1, "w_rematch (lost map)", 0.0),
    ("wave_w", 0, "step_cost", 0.0),
    ("wave_w", 1, "hop_cost", 0.0),
    ("wave_w", 2, "pass_thresh", 0.0),
    ("mem_w", 0, "visit_boredom", 0.0),
    ("mem_w", 1, "surprise_boredom", 0.0),
    ("mem_w", 2, "pushback_boredom", 0.0),
    ("mem_w", 3, "npc_boredom", 0.0),
    ("mem_w", 4, "edge_boredom", 0.0),
    ("mem_w", 5, "tile_decay_period", 30000.0),
    ("mem_w", 6, "edge_decay_period", 30000.0),
    ("mem_w", 7, "npc_decay_period", 30000.0),
    ("move_w", 0, "w_log2_power", 0.0),
    ("move_w", 1, "w_stab", 0.0),
    ("policy_w", 0, "hp_heal_thresh", 0.0),
    ("policy_w", 1, "dlg_streak_max", 0.0),
]


def heldout_delays() -> list[int]:
    """Return the frozen 50 held-out RNG frame-delay seeds (seed=20261225)."""
    return sorted(random.Random(HELDOUT_SEED).sample(range(10, 2000), HELDOUT_COUNT_PER_ROM))


def wilson_ci(wins: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval (returned in [0, 1])."""
    if total <= 0:
        return (0.0, 0.0)
    p = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_episode(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute one single-threaded real-ROM episode (worker target)."""
    import torch

    torch.set_num_threads(1)

    from env import PokemonRedEnv, read_event_flag
    from models.wave_brain import EMPTY_SLOT, WaveBrain, encode_wave_obs

    rom_key: str = cfg["rom_key"]
    rom_path: str = RED_ROM if rom_key == "red" else BLUE_ROM
    state_path: str = RED_STATE if rom_key == "red" else BLUE_STATE
    delay: int = int(cfg["delay"])
    max_steps: int = int(cfg["max_steps"])
    fp16: bool = bool(cfg.get("fp16", True))
    hide_walkable: bool = bool(cfg.get("hide_walkable", False))
    no_crossmap_coarse: bool = bool(cfg.get("no_crossmap_coarse", False))
    no_room_graph: bool = bool(cfg.get("no_room_graph", False))
    random_walk: bool = bool(cfg.get("random_walk", False))
    record_hash: bool = bool(cfg.get("record_hash", False))
    knockout: tuple[str, int, float] | None = cfg.get("knockout")

    brain = WaveBrain()
    if knockout is not None:
        attr, idx, val = knockout
        param = getattr(brain, attr)
        with torch.no_grad():
            param[idx] = val
    if fp16:
        brain.half()

    mem = brain.init_memory()
    rng = random.Random(delay * 1009 + (17 if rom_key == "blue" else 3))
    btn_hasher = hashlib.sha256() if record_hash else None

    t0 = time.perf_counter()
    milestones: dict[str, int] = {}
    blackouts = 0
    prev_map: int | None = None
    prev_btl = False
    prev_faint = False
    last_maps: list[str] = []
    maps_visited: set[int] = set()
    won = False
    final_step = max_steps
    final_map = ""
    final_pos = (0, 0)
    final_hp = (0, 0)
    error_msg: str | None = None

    try:
        with PokemonRedEnv(
            rom_path, window="null", hide_warp_dest=True, hide_walkable=hide_walkable
        ) as env:
            env.load_checkpoint(state_path)
            for _ in range(delay):
                env.pyboy.tick(1, False)

            for step in range(max_steps):
                obs = env.read_observation()
                maps_visited.add(int(obs.map_id))
                map_changed = prev_map is not None and obs.map_id != prev_map
                if map_changed:
                    if prev_btl or prev_faint:
                        blackouts += 1
                    last_maps.append(f"{step}:0x{obs.map_id:02X}:{obs.map_name}")
                    if len(last_maps) > 12:
                        last_maps.pop(0)
                prev_map, prev_btl, prev_faint = obs.map_id, obs.in_battle, obs.party_fainted

                for m_key, cond in (
                    ("starter", obs.party_count > 0),
                    ("parcel", any(i == 0x46 and q > 0 for i, q in obs.bag_items)),
                    ("dex", bool(read_event_flag(env.pyboy.memory, 37))),
                    ("forest", obs.map_id == 0x33),
                    ("pewter", obs.map_id == 0x02),
                    ("gym", obs.map_id == 0x36),
                    ("badge", bool(obs.badges_mask & 1)),
                ):
                    if cond and m_key not in milestones:
                        milestones[m_key] = step

                final_map = obs.map_name
                final_pos = (int(obs.player_x), int(obs.player_y))
                if obs.battle_state is not None:
                    final_hp = (
                        int(obs.battle_state.player_hp),
                        int(obs.battle_state.player_max_hp),
                    )

                if obs.badges_mask & 1:
                    won = True
                    final_step = step
                    break

                if random_walk:
                    if obs.in_battle:
                        dtype = brain.move_w.dtype
                        dev = brain.move_w.device
                        ow = encode_wave_obs(obs, dtype=dtype, device=dev)
                        btl_logits = brain.battle_wave(ow.move_feats, ow.battle_flags, ow.menu_pos)
                        btn = int(torch.argmax(btl_logits).item())
                    else:
                        btn = rng.randrange(6)
                else:
                    if no_crossmap_coarse and map_changed:
                        mem.coarse_seen.zero_()
                    if no_room_graph:
                        mem.edges.fill_(EMPTY_SLOT)
                        mem.known_doors.fill_(EMPTY_SLOT)
                    out, mem = brain(obs, mem)
                    btn = int(out.button)

                if btn_hasher is not None:
                    btn_hasher.update(bytes((btn,)))
                env.press_raw_button(btn)
    except Exception as exc:  # pragma: no cover - captured for failure reporting
        error_msg = f"{type(exc).__name__}: {exc}"

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "rom": rom_key,
        "delay": delay,
        "fp16": fp16,
        "won": won,
        "steps": final_step,
        "wall_s": elapsed,
        "blackouts": blackouts,
        "maps_visited": len(maps_visited),
        "milestones": milestones,
        "end_map": final_map,
        "end_pos": list(final_pos),
        "end_hp": list(final_hp),
        "tail_maps": last_maps,
        "button_sha256": btn_hasher.hexdigest() if btn_hasher is not None else None,
        "error": error_msg,
    }


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    wins = sum(1 for r in results if r["won"])
    lo, hi = wilson_ci(wins, n)
    win_steps = [r["steps"] for r in results if r["won"]]
    return {
        "wins": wins,
        "total": n,
        "win_rate": round(wins / n, 4) if n else 0.0,
        "wilson_95_ci": [round(lo, 4), round(hi, 4)],
        "win_steps_mean": round(statistics.mean(win_steps), 1) if win_steps else None,
        "win_steps_median": round(statistics.median(win_steps), 1) if win_steps else None,
        "win_steps_min": min(win_steps) if win_steps else None,
        "win_steps_max": max(win_steps) if win_steps else None,
        "mean_blackouts": round(statistics.mean(r["blackouts"] for r in results), 2) if n else 0.0,
    }


def run_suite_a(workers: int, max_steps: int, out_path: Path) -> dict[str, Any]:
    """Suite A: Frozen 100-seed held-out benchmark (50 Red + 50 Blind Blue, fp16)."""
    from models.wave_brain import WaveBrain

    delays = heldout_delays()
    b = WaveBrain().half()
    m0 = b.init_memory()
    jobs = [
        {"rom_key": rk, "delay": d, "max_steps": max_steps, "fp16": True}
        for rk in ("red", "blue")
        for d in delays
    ]
    print(
        f"[Suite A] Frozen 100-seed held-out (seed={HELDOUT_SEED}, fp16, {b.parameter_count()}p/"
        f"{b.weight_nbytes()} B, RAM={m0.nbytes()} B, workers={workers}, cap={max_steps})",
        flush=True,
    )
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_episode, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            tag = "WIN " if r["won"] else "FAIL"
            if (not r["won"]) or (idx % 10 == 0) or (idx == len(jobs)):
                w_so_far = sum(1 for x in results if x["won"])
                print(
                    f"  [{idx:3d}/{len(jobs)}] {r['rom']:4s} d={r['delay']:4d} -> {tag} "
                    f"steps={r['steps']:5d} ({r['wall_s']:5.1f}s) bo={r['blackouts']} "
                    f"end={r['end_map']}{tuple(r['end_pos'])} (running {w_so_far}/{idx})",
                    flush=True,
                )

    results.sort(key=lambda r: (r["rom"], r["delay"]))
    red_res = [r for r in results if r["rom"] == "red"]
    blue_res = [r for r in results if r["rom"] == "blue"]
    payload = {
        "suite": "heldout_pokemon_100",
        "seed": HELDOUT_SEED,
        "delays": delays,
        "max_steps": max_steps,
        "dtype": "fp16",
        "hide_warp_dest": True,
        "hide_walkable": False,
        "model": {
            "params": b.parameter_count(),
            "nonzero_params": b.nonzero_parameter_count(),
            "weight_bytes_fp16": b.weight_nbytes(),
            "persistent_state_bytes": m0.nbytes(),
            "scratch_bytes_max_fp16": b.scratch_nbytes(),
        },
        "rom_sha256": {"red": file_sha256(RED_ROM), "blue": file_sha256(BLUE_ROM)},
        "state_sha256": {"red": file_sha256(RED_STATE), "blue": file_sha256(BLUE_STATE)},
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "summary": {
            "combined": _summarize(results),
            "red": _summarize(red_res),
            "blue": _summarize(blue_res),
        },
        "failures": [r for r in results if not r["won"]],
        "trials": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[Suite A] Saved {out_path} ({payload['wall_seconds']}s)", flush=True)
    for k in ("red", "blue", "combined"):
        s = payload["summary"][k]
        ci = s["wilson_95_ci"]
        print(
            f"  {k:8s}: {s['wins']}/{s['total']} ({s['win_rate'] * 100:.1f}%, "
            f"95% CI [{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]) "
            f"mean={s['win_steps_mean']} med={s['win_steps_median']} "
            f"range=[{s['win_steps_min']}, {s['win_steps_max']}]",
            flush=True,
        )
    return payload


def run_suite_b(max_steps: int, out_path: Path) -> dict[str, Any]:
    """Suite B: Bit-exact fp32 vs fp16 full-episode verification on Red d=0 & Blue d=0."""
    print("[Suite B] Bit-exact fp32 vs fp16 parity (Red d=0 & Blue d=0)...", flush=True)
    jobs = [
        {"rom_key": rk, "delay": 0, "max_steps": max_steps, "fp16": fp16, "record_hash": True}
        for rk in ("red", "blue")
        for fp16 in (False, True)
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_run_episode, jobs))
    by_key = {(r["rom"], "fp16" if r["fp16"] else "fp32"): r for r in res}
    parity = {}
    for rk in ("red", "blue"):
        r32, r16 = by_key[(rk, "fp32")], by_key[(rk, "fp16")]
        exact = (
            r32["won"]
            and r16["won"]
            and r32["steps"] == r16["steps"]
            and r32["button_sha256"] == r16["button_sha256"]
        )
        parity[rk] = {
            "bit_exact": exact,
            "fp32_steps": r32["steps"],
            "fp16_steps": r16["steps"],
            "button_sha256_fp32": r32["button_sha256"],
            "button_sha256_fp16": r16["button_sha256"],
            "fp32_wall_s": r32["wall_s"],
            "fp16_wall_s": r16["wall_s"],
        }
        print(
            f"  {rk:4s}: bit_exact={exact} fp32={r32['steps']} fp16={r16['steps']} "
            f"sha256={r16['button_sha256'][:16]}",
            flush=True,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "suite": "fp32_fp16_parity",
                "rom_sha256": {"red": file_sha256(RED_ROM), "blue": file_sha256(BLUE_ROM)},
                "state_sha256": {"red": file_sha256(RED_STATE), "blue": file_sha256(BLUE_STATE)},
                "parity": parity,
            },
            indent=2,
        )
    )
    return parity


def run_suite_c(workers: int, max_steps: int, out_path: Path) -> dict[str, Any]:
    """Suite C: 17-parameter leave-one-weight-out knockout table on 20 held-out trials."""
    delays = heldout_delays()[:10]
    jobs = []
    for k_idx, (attr, p_idx, name, ko_val) in enumerate(KNOCKOUT_SPECS):
        for rk in ("red", "blue"):
            for d in delays:
                jobs.append(
                    {
                        "ko_idx": k_idx,
                        "ko_name": name,
                        "rom_key": rk,
                        "delay": d,
                        "max_steps": max_steps,
                        "fp16": True,
                        "knockout": (attr, p_idx, ko_val),
                    }
                )

    print(
        f"[Suite C] 17-weight leave-one-out knockouts ({len(jobs)} runs on 20 held-out trials, "
        f"workers={workers})",
        flush=True,
    )
    t0 = time.perf_counter()
    grouped: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(KNOCKOUT_SPECS))}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut_map = {ex.submit(_run_episode, j): j["ko_idx"] for j in jobs}
        done = 0
        for fut in as_completed(fut_map):
            k_idx = fut_map[fut]
            grouped[k_idx].append(fut.result())
            done += 1
            if done % 40 == 0 or done == len(jobs):
                print(
                    f"  [Suite C] {done}/{len(jobs)} complete ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    from models.wave_brain import WaveBrain

    base = WaveBrain()
    rows = []
    for k_idx, (attr, p_idx, name, ko_val) in enumerate(KNOCKOUT_SPECS):
        default_val = round(float(getattr(base, attr)[p_idx].item()), 4)
        res = sorted(grouped[k_idx], key=lambda r: (r["rom"], r["delay"]))
        s = _summarize(res)
        ci = s["wilson_95_ci"]
        rows.append(
            {
                "index": k_idx,
                "param": f"{attr}[{p_idx}]",
                "name": name,
                "default_value": default_val,
                "knockout_value": ko_val,
                "summary": s,
                "trials": res,
            }
        )
        print(
            f"  #{k_idx + 1:2d} {attr}[{p_idx}] ({name:22s}) {default_val:6g}->{ko_val:7g}: "
            f"{s['wins']:2d}/{s['total']} ({s['win_rate'] * 100:5.1f}%, "
            f"95% CI [{ci[0] * 100:4.1f}%, {ci[1] * 100:5.1f}%]) mean={s['win_steps_mean']}",
            flush=True,
        )

    payload = {
        "suite": "knockout_17",
        "seed": HELDOUT_SEED,
        "delays": delays,
        "max_steps": max_steps,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "knockouts": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[Suite C] Saved {out_path} ({payload['wall_seconds']}s)", flush=True)
    return payload


def run_suite_d(workers: int, max_steps: int, out_path: Path) -> dict[str, Any]:
    """Suite D: Bytes-vs-Win-Rate frontier on the same 20 held-out trials (delays[:10])."""
    delays = heldout_delays()[:10]
    variants: list[dict[str, Any]] = [
        {
            "id": "random_walk_3w_scorer",
            "label": "Random Walk + 3-weight Battle Wave",
            "weight_bytes_fp16": 6,
            "persistent_state_bytes": 0,
            "params": 3,
            "cfg": {"random_walk": True, "max_steps": max_steps, "hide_walkable": False},
        },
        {
            "id": "wave_no_room_graph",
            "label": "WaveBrain (no room-graph memory)",
            "weight_bytes_fp16": 34,
            "persistent_state_bytes": 3792,
            "params": 17,
            "cfg": {"no_room_graph": True, "max_steps": max_steps, "hide_walkable": False},
        },
        {
            "id": "wave_no_crossmap_coarse",
            "label": "WaveBrain (no cross-map coarse mask)",
            "weight_bytes_fp16": 34,
            "persistent_state_bytes": 4440,
            "params": 17,
            "cfg": {"no_crossmap_coarse": True, "max_steps": max_steps, "hide_walkable": False},
        },
        {
            "id": "wave_default_4_58kb",
            "label": "WaveBrain (default, 4.58 KB < 8 KB 1989 GB WRAM)",
            "weight_bytes_fp16": 34,
            "persistent_state_bytes": 4688,
            "params": 17,
            "cfg": {"max_steps": max_steps, "hide_walkable": False},
        },
        {
            "id": "wave_bump_only_walls",
            "label": "WaveBrain (bump-only walls, hide_walkable=True, 35k cap)",
            "weight_bytes_fp16": 34,
            "persistent_state_bytes": 4688,
            "params": 17,
            "cfg": {"max_steps": 35000, "hide_walkable": True},
        },
    ]

    jobs = []
    for v_idx, v in enumerate(variants):
        for rk in ("red", "blue"):
            for d in delays:
                j = {"v_idx": v_idx, "rom_key": rk, "delay": d, "fp16": True}
                j.update(v["cfg"])
                jobs.append(j)

    print(
        f"[Suite D] Bytes-vs-Win-Rate frontier ({len(jobs)} runs on 20 held-out trials, "
        f"workers={workers})",
        flush=True,
    )
    t0 = time.perf_counter()
    grouped: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(variants))}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut_map = {ex.submit(_run_episode, j): j["v_idx"] for j in jobs}
        done = 0
        for fut in as_completed(fut_map):
            grouped[fut_map[fut]].append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(
                    f"  [Suite D] {done}/{len(jobs)} complete ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    rows = []
    for v_idx, v in enumerate(variants):
        res = sorted(grouped[v_idx], key=lambda r: (r["rom"], r["delay"]))
        s = _summarize(res)
        ci = s["wilson_95_ci"]
        # Also record milestone progress rates for partial-credit transparency (e.g. bump-only)
        ms_counts = {
            k: sum(1 for r in res if k in r["milestones"])
            for k in ("starter", "parcel", "dex", "forest", "pewter", "gym", "badge")
        }
        rows.append(
            {
                "id": v["id"],
                "label": v["label"],
                "params": v["params"],
                "weight_bytes_fp16": v["weight_bytes_fp16"],
                "persistent_state_bytes": v["persistent_state_bytes"],
                "total_bytes": v["weight_bytes_fp16"] + v["persistent_state_bytes"],
                "summary": s,
                "milestones_reached": ms_counts,
                "trials": res,
            }
        )
        print(
            f"  {v['label']:55s} ({v['weight_bytes_fp16'] + v['persistent_state_bytes']:5d} B): "
            f"{s['wins']:2d}/{s['total']} ({s['win_rate'] * 100:5.1f}%, "
            f"95% CI [{ci[0] * 100:4.1f}%, {ci[1] * 100:5.1f}%]) ms={ms_counts}",
            flush=True,
        )

    payload = {
        "suite": "bytes_frontier",
        "seed": HELDOUT_SEED,
        "delays": delays,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "variants": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[Suite D] Saved {out_path} ({payload['wall_seconds']}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="WaveBrain Frozen Held-Out Benchmark Runner")
    parser.add_argument(
        "--suites",
        default="a,b,c,d",
        help="Comma-separated suites to run from {a,b,c,d} (default: a,b,c,d)",
    )
    parser.add_argument("--workers", type=int, default=28, help="Parallel worker processes")
    parser.add_argument("--max-steps", type=int, default=25000, help="Raw step cap per trial")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory")
    args = parser.parse_args()

    selected = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    if "a" in selected:
        run_suite_a(args.workers, args.max_steps, args.out_dir / "heldout_pokemon_100.json")
    if "b" in selected:
        run_suite_b(args.max_steps, args.out_dir / "fp32_fp16_parity.json")
    if "c" in selected:
        run_suite_c(args.workers, args.max_steps, args.out_dir / "knockout_17.json")
    if "d" in selected:
        run_suite_d(args.workers, args.max_steps, args.out_dir / "bytes_frontier.json")


if __name__ == "__main__":
    main()
