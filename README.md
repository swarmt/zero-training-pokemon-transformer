# 17 Hand-Tuned Weights (34 Bytes) Playing Pokémon Red & Blue (Zero Training)

![WaveBrain v3 Live Fog-of-War Demo](docs/demo_wave_brain.gif)

A zero-training, hand-written PyTorch **Tropical (Max-Plus) Value Iteration Network** ([`models/wave_brain.py`](models/wave_brain.py), `1,079` lines) using **17 hand-tuned `float16` scalars (`34 bytes`)** and **`4,688 bytes` (`4.58 KB < 8 KB` 1989 Game Boy Work RAM)** of persistent `uint8` state (plus an estimated `~225 KB` of transient forward scratch on `72×40` maps, discarded each step). Exploring from Player's Bedroom 2F with zero hardcoded coordinates and zero warp-destination peeking (`hide_warp_dest=True`), it beats Brock on **99 / 100** held-out RNG-shifted trials (**50/50** Pokémon Red, **49/50** unmodified Pokémon Blue) and clears **100 / 100** unseen generated multi-room dungeons in `fp16` (`34 B`) in both normal and bump-only modes.

*(Repository history: the repository slug retains `-transformer` from an earlier 659-parameter looped transformer prototype and the archived [`v0.1-422param`](../../tags) release; `main` evolved to `WaveBrain`, a tropical max-plus value-iteration ConvNet.)*

---

## All 17 Hand-Tuned Weights (34 Bytes in `fp16`)

![All 17 Weights & 4-Domain Tropical Architecture](docs/wave_weights_card.png)

No gradient training happens here: `0` gradient steps, `0` optimizers, `0` `.backward()` calls, `0` registered buffers (`list(brain.buffers()) == []`), `requires_grad=False` on every parameter. All 17 scalars were hand-tuned on this game:

| # | Parameter | Name | Value (`fp16`) | Role | Leave-One-Out (`n=20`) |
|---:|---|---|---:|---|---:|
| 0 | `smell_w[0]` | `w_base` | `200.0` | Base emission for unbored indoor NPCs, fog frontiers, and uncrossed doors | **`0/20` (`p < 1e-10`)** |
| 1 | `smell_w[1]` | `w_rematch` | `250.0` | Rematch emission on a map after a battle blackout | `16/20` (`80%`, `p = 0.11`) |
| 2 | `wave_w[0]` | `step_cost` | `0.25` | Tropical max-plus per-tile step cost across `H×W`, `2×2`, and `4×1` grids (also scales menu tie-breakers) | **`0/20` (`p < 1e-10`)** |
| 3 | `wave_w[1]` | `hop_cost` | `12.0` | Room-graph `scatter_reduce_` hop cost between discovered rooms | `18/20` (`90%`, `p = 0.49`) |
| 4 | `wave_w[2]` | `pass_thresh` | `24.0` | Tile boredom threshold below which a tile stays passable to waves | `18/20` (`90%`, `p = 0.49`) |
| 5 | `mem_w[0]` | `visit_boredom` | `2.0` | `uint8` tile boredom added on each tile visit | `18/20` (`90%`, `p = 0.49`) |
| 6 | `mem_w[1]` | `surprise_boredom` | `48.0` | `uint8` boredom added on unexpected movement prediction error (bumps) | **`0/20` (`p < 1e-10`)** |
| 7 | `mem_w[2]` | `pushback_boredom` | `120.0` | `uint8` boredom added on scripted NPC pushbacks (also caps edge escalation & reachability floor) | **`0/20` (`p < 1e-10`)** |
| 8 | `mem_w[3]` | `npc_boredom` | `254.0` | `uint8` boredom applied to an NPC after interaction | **`0/20` (`p < 1e-10`)** |
| 9 | `mem_w[4]` | `edge_boredom` | `18.0` | `uint8` boredom added to a crossed room-graph edge | **`0/20` (`p < 1e-10`)** |
| 10 | `mem_w[5]` | `tile_decay_period` | `12.0` | Integer-tick period for `-1` tile boredom decay | `20/20` (`100%`) |
| 11 | `mem_w[6]` | `edge_decay_period` | `48.0` | Integer-tick period for `-1` room-edge boredom decay | `17/20` (`85%`, `p = 0.23`) |
| 12 | `mem_w[7]` | `npc_decay_period` | `96.0` | Integer-tick period for `-1` NPC boredom decay (identical steps to default on these 20 seeds) | `20/20` (`100%`) |
| 13 | `move_w[0]` | `w_log2_power` | `2.0` | Weight on `log2(move_power)` in the `4×1` battle move wave | `20/20` (`100%`) |
| 14 | `move_w[1]` | `w_stab` | `1.25` | Same-type attack bonus (`2^(1.25/2) ≈ 1.54×` `fp16` approximation of Gen 1's `1.5×` STAB) | **`11/20` (`p = 0.0012`)** |
| 15 | `policy_w[0]` | `hp_heal_thresh` | `0.55` | Party HP ratio threshold for confirming indoor Pokécenter heal prompts (coupled with `dlg_streak_max`) | `20/20` (`100%`) |
| 16 | `policy_w[1]` | `dlg_streak_max` | `25.0` | Max consecutive dialogue `A` taps before switching to `B` (coupled with `hp_heal_thresh`) | `20/20` (`100%`) |

**One tropical operator across four domains:**
- `nbr_max(x) = max(max_pool2d(x, (3, 1)), max_pool2d(x, (1, 3)))` (`0` weights) defines `wave(src, open_mask, cost, iters)`: `s = max(src, open_mask * relu(nbr_max(s) - cost))`, a bounded max-plus Bellman-Ford value iteration (Tamar et al. 2016; Zhang et al. 2018).
- The same `wave()` operator runs over: (1) the `H×W` overworld grid, (2) the `2×2` battle main menu (`FIGHT` at `(0, 0)`), and (3) the `4×1` battle move menu (seeded with `move_w` scores). A matching max-plus `scatter_reduce_` wave propagates the 3 smells across the discovered room graph.
- All outputs are raw Game Boy buttons (`UP, DOWN, LEFT, RIGHT, A, B`) emitted directly to PyBoy with zero battle-menu macros.

---

## Footprint, Inputs & Boundaries (Full Disclosure)

### Memory Breakdown (Reported Separately)

| Component | Size | Notes |
|---|---:|---|
| **Model weights** (`17` hand-tuned `nn.Parameter` scalars) | **`34 B`** (`fp16`) / `68 B` (`fp32`) | `0` registered buffers, `requires_grad=False`, bit-exact `fp32 == fp16` button parity on `d=0` |
| **Persistent recurrent state** (`WaveMemory.nbytes()`) | **`4,688 B`** (**`4.58 KB < 8 KB` 1989 GB WRAM**) | `cur_grid (74×42 uint8 = 3,108 B)`, `known_doors (128×4 uint8 = 512 B)`, `edges (128×3 uint8 = 384 B)`, `known_npcs (64×5 uint8 = 320 B)`, `coarse_seen (32×8 uint8 = 256 B)`, `map_flags (32 B)`, `slot_map_id (32 B)`, `scalars (22 int16 = 44 B)` |
| **Total persistent footprint (`fp16`)** | **`4,722 B`** (`4.61 KB`) | Integer-tick `uint8` decay ensures `fp16` sub-ULP rounding never freezes decay |
| **Transient forward scratch** (`WaveBrain.scratch_nbytes()`) | **`229,992 B`** (`~225 KB` grid formula) | Formula `37 * (h+2) * (w+2) * elem_bytes` on `72×40` (`~10.4 KB` on `10×10`); live PyTorch CPU peak is **`299,552 B` (`~293 KB`, `~12.5 KB` on `10×10`)** including `max_pool2d` `int64` index buffers; discarded immediately after `forward()` |

### Complete RAM/ROM Inputs, Structural Heuristics & Scope

- **Not reinforcement learning from raw pixels:** Unlike Peter Whidden's 2023 RL project (which learns a policy from raw screen pixels using RAM-derived rewards and status signals over ~50,000 simulated hours), this project hand-compiles value-iteration and exploration rules into 17 scalars inside a `1,079`-line Python/PyTorch agent reading structured Game Boy memory.
- **Complete read-only WRAM + ROM input list via `EnvObservation` (zero WRAM writes, zero hardcoded coordinates or map IDs):**
  - Overworld & map metadata: `map_id`, `map_dims`, `connections` keys (`is_indoor = len(connections) == 0`), `player_x`, `player_y`, `facing_onehot`, local `9×10` tile walkability (`local_walkable`), `visible_warp_coords` (**structural destination-blindness:** `obs.warps` is never read and `hide_warp_dest=True` is enforced across all benchmarks; doorway edges are learned only by crossing them), and `visible_npcs` (including NPC slot IDs and hidden-object flags).
  - Battle, menu & progress state: `dialogue_active`, `in_battle`, `battle_main_menu`, `battle_move_menu`, `battle_menu_row`, `battle_menu_col`, `battle_move_cursor`, `party_count`, `party_hp_ratio`, `party_fainted`, `badges_mask`, `bag_items`, `player_types`, `move_ids`, WRAM move PP (`0xD02D`), and ROM move power and type (`0x38000`; zero hardcoded Python move dictionary).
- **Structural heuristics & uncounted constants inside `models/wave_brain.py` (`1,079` lines):**
  - Reverse-edge and landing-door inference on map transitions; outdoor doorway step-off guess from local wall layout; locked-door cooldown countdown (`LOCKED_DST = 253 -> LOCKED_MIN = 221`); pre-stamp story-NPC spawn boredom reset; collinear 2-tile counter talk; 2-step warp-fade wait (`R_FADE_LEFT = 2`); global boredom resets on `party/bag/badges` signature changes; indoor starter `YES` confirmation when `party_count == 0`; fixed-capacity table drops (`128` doors, `128` edges, `64` NPCs) and map-dimension clamp (`72×40`); uncounted structural constants (`0.5 * step_cost`, `4.0 * step_cost`, `5×5` coarse stamp window, `8×8` coarse sector grid, `grid_iters = 128`, `world_iters = 12`).
- **Branchless vs Python boundary:**
  - Exactly 5 helper functions are AST-verified zero-`If` / zero-`torch.where`: `nbr_max`, `wave` (fixed `for` loop), `battle_wave`, `spatial_wave`, and `policy_forward`.
  - Perception marshaling (`encode_wave_obs`), compact `uint8` table bookkeeping (`_update_memory`), and state/goal assembly in `forward` use standard Python control flow.
- **Horizon & transfer nuance:**
  - Sized for the **Pallet Town → Pewter Gym (Brock)** horizon (`MAX_SLOTS = 32`, `74×42` padded canvas, post-intro Bedroom 2F savestates; visiting a 33rd distinct map raises `RuntimeError`).
  - Frontier exploration walks to the nearest Pokéball on Oak's Lab table (**Charmander**). There is no Gen 1 type chart: `move_w = [2.0, 1.25]` yields `2^(1.25/2) ≈ 1.54×` effective STAB (exact `fp16` binary scalar approximating Gen 1's `1.50×`), scoring `EMBER` above `SCRATCH` without enemy or stat inputs.
  - Pokémon Blue shares Red's maps and RAM layout, making unmodified Blue a drop-in compatibility check on a second ROM (with zero Blue-specific code), while the **100 unseen generated multi-room dungeons** test topology generalization on random graphs with cycles.
  - Built with AI-assisted coding agents and adversarial code audits.

---

## Held-Out Benchmark Results

All tracked evidence JSONs live in [`benchmarks/`](benchmarks/). Every real-ROM run uses frozen `WaveBrain` with `hide_warp_dest=True`, `fp16` (`34 B` weights + `4,688 B` persistent state), `25,000` raw button cap, and fixed RNG seed `20261225` via [`scripts/run_benchmark.py`](scripts/run_benchmark.py).

**Evaluation breakdown (no overlapping counts):**
- **Suite A:** `100` held-out RNG-shifted Brock trials (`50` Red + `50` unmodified Blue from `50` idle-frame delays).
- **Suite B:** `4` `d=0` `fp32`/`fp16` button-stream parity checks (`2` ROMs × `2` dtypes; unit-test logit parity `atol=5e-2`).
- **Suite C:** `340` leave-one-weight-out knockout runs (`17` weights × `20` trials on the `10` smallest held-out delays per ROM).
- **Suite D:** `80` additional frontier runs (`20` default trials shared with Suite A + `80` ablated/baseline trials across 4 variants on the same `10` smallest held-out delays per ROM).
- **Procedural Dungeons:** `100` unseen generated multi-room dungeons (`seed_base=5000..5099`, `≥95%` tile clear + `100%` room/NPC clear) evaluated in **`fp16` (`34 B`)** in both normal and bump-only modes.

### 1. Suite A: 100 Held-Out RNG-Shifted Brock Trials ([`benchmarks/heldout_pokemon_100.json`](benchmarks/heldout_pokemon_100.json))

| Suite (`hide_warp_dest=True`, `fp16`) | Boulder Badge (95% Wilson CI) | Mean Steps (Wins Only) | Median (Wins) | Min / Max (Wins) | Mean Blackouts |
|---|---|---:|---:|---:|---:|
| **Pokémon Red** (`50` held-out delays) | **`50 / 50` (`100.0%`, `[92.9%, 100.0%]`)** | `12,116.5` | `11,616.5` | `9,502 / 17,831` | `1.6` |
| **Unmodified Pokémon Blue** (`50` held-out delays, 0 Blue code) | **`49 / 50` (`98.0%`, `[89.5%, 99.6%]`)** | `13,338.7` | `12,479.0` | `9,537 / 20,659` | `2.0` |
| **Combined** (`100` held-out trials) | **`99 / 100` (`99.0%`, `[94.6%, 99.8%]`)** | **`12,721.5`** | **`11,918.0`** | `9,502 / 20,659` | `1.8` |

- **Single failure (`1/100`):** `Blue d=1579` cleared Starter (`336`), Oak's Parcel (`1,079`), Pokédex (`3,161`), and Viridian Forest (`4,353`), then timed out at the `25,000` raw-step cap at `Viridian City (30, 3)`. The final 12 logged map transitions (`tail_maps`) show a `Rival's House <-> Pallet Town` revisit cycle at steps `24,138-24,174` before walking back north to Viridian City (earlier intermediate map transitions before step `24,138` are not retained in `tail_maps`).
- **Suite B (`fp32` vs `fp16` full-episode button-stream parity on `d=0`, [`benchmarks/fp32_fp16_parity.json`](benchmarks/fp32_fp16_parity.json)):**
  - **Red `d=0`:** `bit_exact = True`, `13,839` raw buttons (`sha256: 1e8ed4835fb07557...`).
  - **Blue `d=0`:** `bit_exact = True`, `11,480` raw buttons (`sha256: c005ad1697799005...`).
  - Single-step `fp32` vs `fp16` button-logit unit test uses `atol=5e-2` (`tests/test_wave_brain.py`).

### 2. Suite C: 17-Weight Leave-One-Weight-Out Ablation ([`benchmarks/knockout_17.json`](benchmarks/knockout_17.json), 340 Runs)

![17-Weight Leave-One-Weight-Out Ablation Chart](docs/knockout_17_chart.png)

Evaluated on the `10` smallest held-out delays per ROM (`n=20`, where default `WaveBrain` wins **`20/20 = 100.0%`**, mean `12,077.0` steps):
- **7 statistically significant drops (two-sided Fisher's exact `p < 0.002`):**
  - **6 fatal (`0/20 = 0.0%`, `p = 1.45e-11`):** `w_base`, `step_cost`, `surprise_boredom`, `pushback_boredom`, `npc_boredom`, `edge_boredom`. *(Note: `step_cost` and `pushback_boredom` also participate in coupled structural terms: menu tie-breakers for `step_cost`, and edge-escalation cap / reachability floor `ec < pb` for `pushback_boredom`.)*
  - **1 major battle drop (`11/20 = 55.0%`, `p = 0.0012`):** `w_stab`.
- **5 smaller dips (not statistically significant at `n=20`, `p >= 0.106`):** `w_rematch` (`16/20`), `edge_decay_period` (`17/20`), `hop_cost` (`18/20`), `pass_thresh` (`18/20`), `visit_boredom` (`18/20`).
- **5 weights staying at `20/20` (`100%`) on these 20 seeds:** `tile_decay_period` (mean `11,951.5`), `npc_decay_period` (identical steps `12,077.0` on all 20 seeds), `w_log2_power` (mean `12,101.0`), plus `hp_heal_thresh` and `dlg_streak_max` (which act as one coupled indoor-heal dialogue gate `hp_low_f * fresh_f`; zeroing either yields identical mean `12,826.0`).

### 3. Suite D: Bytes-vs-Win-Rate Frontier ([`benchmarks/bytes_frontier.json`](benchmarks/bytes_frontier.json), 80 Additional Runs + 20 Shared Default)

![Bytes-vs-Win-Rate Frontier](docs/bytes_vs_winrate_frontier.png)

| Variant | Footprint (`fp16` Weights + State) | Boulder Badge (95% Wilson CI) | Mean Steps (Wins) | Milestones Reached (`/20`) |
|---|---:|---|---:|---|
| Random Walk + 3-weight Battle Wave | `6 B` (`6 B + 0 B`) | `0/20` (`0.0%`, `[0.0%, 16.1%]`) | `-` | `starter=19, parcel=0` |
| WaveBrain (no `896 B` room graph: `edges` + `known_doors`) | `3,826 B` (`34 B + 3,792 B`) | `0/20` (`0.0%`, `[0.0%, 16.1%]`) | `-` | `starter=0` (room-graph cliff) |
| WaveBrain (no cross-map `248 B` `coarse_seen`, cleared on map change) | `4,474 B` (`34 B + 4,440 B`) | `19/20` (`95.0%`, `[76.4%, 99.1%]`) | `14,062.4` (`+16.4%`) | `pewter=19, gym=19, badge=19` |
| **WaveBrain (default, `< 8 KB` 1989 GB WRAM)** | **`4,722 B` (`34 B + 4,688 B`)** | **`20/20` (`100.0%`, `[83.9%, 100.0%]`)** | **`12,077.0`** | **`20/20` every milestone through Badge** |
| WaveBrain (bump-only walls, `35k` cap) | `4,722 B` (`34 B + 4,688 B`) | `0/20` (`0.0%`, `[0.0%, 16.1%]`) | `-` | `starter=20, parcel=20, dex=14, forest=13, pewter=13, gym=12, badge=0` |

Removing the `896 B` room-graph memory (`edges` + `known_doors`, dropping state to `3,792 B`) collapses wins from `20/20` to `0/20`. Removing only cross-map `coarse_seen` persistence (`4,440 B` state, keeping the active map's 8-byte row and dropping the other `31 × 8 = 248 B` on map change rather than clearing every step) still wins `19/20` (`95.0%`), but costs `+1,985.4` extra steps (`+16.4%`) and loses 1 seed.

### 4. 100 Unseen Generated Multi-Room Dungeons in `fp16` (`seed_base=5000..5099`)

Evaluated in `fp16` (`34 B` weights) on 100 unseen randomly generated multi-room dungeons with graph cycles, NPCs, and doorways ([`benchmarks/heldout_dungeons_normal.json`](benchmarks/heldout_dungeons_normal.json) & [`benchmarks/heldout_dungeons_bump_only.json`](benchmarks/heldout_dungeons_bump_only.json), `max_steps=2500`, clear criterion `≥95%` walkable tiles + `100%` rooms & NPCs):

| Agent | Normal Clear (95% CI) | Normal Mean Steps | Bump-Only Clear (95% CI) | Bump-Only Mean Steps |
|---|---|---:|---|---:|
| `random` | `0/100` (`0.0%`, `[0.0%, 3.7%]`) | `2,500.0` | `0/100` (`0.0%`, `[0.0%, 3.7%]`) | `2,500.0` |
| `greedy` | `44/100` (`44.0%`, `[34.7%, 53.8%]`) | `1,951.0` | `50/100` (`50.0%`, `[40.4%, 59.6%]`) | `1,831.4` |
| `bfs_graph` (full-memory BFS) | `100/100` (`100.0%`, `[96.3%, 100.0%]`) | `326.0` | `100/100` (`100.0%`, `[96.3%, 100.0%]`) | `403.4` |
| **`wave` (`WaveBrain`, `fp16` `34 B` + `4.58 KB`)** | **`100/100` (`100.0%`, `[96.3%, 100.0%]`)** | **`424.4` (`+30.2%` vs BFS)** | **`100/100` (`100.0%`, `[96.3%, 100.0%]`)** | **`544.4` (`+35.0%` vs BFS)** |

---

## Quick Start & Reproducibility

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

### 1. Run Tests & Procedural Dungeon Benchmark (No ROM Required)

```bash
# Unit tests (AST zero-branch checks, Swap-The-Weights, fp16 parity; ROM tests skip cleanly)
.venv/bin/pytest -q

# Evaluate WaveBrain (fp16 / 34 B) vs baselines on 100 unseen generated multi-room dungeons
.venv/bin/python scripts/eval_procedural_dungeons.py --num-dungeons 100 --seed-base 5000 --fp16 --out benchmarks/heldout_dungeons_normal.json
.venv/bin/python scripts/eval_procedural_dungeons.py --num-dungeons 100 --seed-base 5000 --fp16 --hide-walkable --out benchmarks/heldout_dungeons_bump_only.json
```

### 2. Run on Local Game Boy Copies (Red & Blue)

Supply your own legally obtained Pokémon Red (US) and Pokémon Blue (US) ROMs at `roms/pokemon_red.gb` and `roms/pokemon_blue.gb` (no ROMs or savestates are included in this repo). Create post-intro Bedroom 2F savestates for **both** ROMs (`states/reds_house_2f.state` and `states/blue_reds_house_2f.state`):

```python
from pathlib import Path
from pyboy import PyBoy

Path("states").mkdir(exist_ok=True)
for rom, state in [
    ("roms/pokemon_red.gb", "states/reds_house_2f.state"),
    ("roms/pokemon_blue.gb", "states/blue_reds_house_2f.state"),
]:
    pb = PyBoy(rom, window="SDL2")
    # Play through title screen + Prof. Oak intro until standing in Bedroom 2F, then close:
    while pb.tick():
        pass
    with open(state, "wb") as f:
        pb.save_state(f)
    pb.stop(save=False)
```

Exact input hashes recorded in [`benchmarks/heldout_pokemon_100.json`](benchmarks/heldout_pokemon_100.json) and [`benchmarks/fp32_fp16_parity.json`](benchmarks/fp32_fp16_parity.json):
- `roms/pokemon_red.gb`: `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`
- `roms/pokemon_blue.gb`: `2a951313c2640e8c2cb21f25d1db019ae6245d9c7121f754fa61afd7bee6452d`
- `states/reds_house_2f.state`: `c05789eff86b7ee4801fc97a4a420c52a35c2731408056914b084dce58df873f`
- `states/blue_reds_house_2f.state`: `0ef077eab4b28921acab9aa144f5001a7a7cddd55f913bd8051dec65b3a6c3d3`

Then run `WaveBrain` live or reproduce Suites A–D into `benchmarks/`:

```bash
# Single fp16 (34-byte weights) run from Bedroom 2F -> Brock
.venv/bin/python scripts/run_explorer.py --rom roms/pokemon_red.gb --state states/reds_house_2f.state --fp16

# Replay the 1/100 failure seed (Blue d=1579)
.venv/bin/python scripts/run_explorer.py --rom roms/pokemon_blue.gb --state states/blue_reds_house_2f.state --fp16 --delay 1579

# Live 1080p web dashboard (http://127.0.0.1:8080)
.venv/bin/python scripts/run_explorer.py --rom roms/pokemon_red.gb --state states/reds_house_2f.state --fp16 --web

# Reproduce Suites A, B, C, D into benchmarks/
.venv/bin/python scripts/run_benchmark.py --suites a,b,c,d --workers 16 --out-dir benchmarks
```

---

## Citations, Credits & Inspiration

1. **Aviv Tamar, Yi Wu, Garrett Thomas, Sergey Levine & Pieter Abbeel (NeurIPS 2016):** *Value Iteration Networks*.
2. **Liwen Zhang, Gregory Naitzat & Lek-Heng Lim (ICML 2018):** *Tropical Geometry of Deep Neural Networks*.
3. **Peter Whidden (2023):** *Training AI to Play Pokemon with Reinforcement Learning*: [YouTube (`DcYLT37ImBY`)](https://www.youtube.com/watch?v=DcYLT37ImBY) · [`PWhiddy/PokemonRedExperiments`](https://github.com/PWhiddy/PokemonRedExperiments).
4. **Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan & Claude Opus 5.5 (MBZUAI):** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* (research blog: [mbzuai-oryx.github.io/LoopedWSP](https://mbzuai-oryx.github.io/LoopedWSP/) · [`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)).
5. **Jens Lehmann (2026):** *Compiling Known Rules into Compact Neural Agents: Weight-Space Programming on Unseen Games*: [`arXiv:2611.16981`](https://arxiv.org/abs/2611.16981).
6. **Chaohao Yang, Jin Hong Moon & Anand Bhattad (Johns Hopkins, Dec 2026):** *ConvNets Beat Transformers in Parameter-Matched Looped Vision Models* (Looped ConvNeXt): [`arXiv:2612.37755`](https://arxiv.org/abs/2612.37755) · [`LouisCroix/looped-convnext`](https://github.com/LouisCroix/looped-convnext).
7. **`pret/pokered`:** WRAM and ROM address definitions follow the community [`pret/pokered`](https://github.com/pret/pokered) disassembly.

---

## Legal Disclaimer & License

This project is an independent educational research demonstration and is **not** affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokémon Company.

**No ROM files, BIOS files, savestates, or copyrighted game assets are included, hosted, or distributed in this repository.** To run the emulator scripts against Pokémon Red or Blue, supply your own legally obtained local copies.

Released under the **MIT License**.
