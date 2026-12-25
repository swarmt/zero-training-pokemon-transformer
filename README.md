# Zero-Training Pokémon Red & Blue Looped Neural Net (422 Parameters / 844 Bytes)

An engineering experiment in **Looped Weight-Space Programming**: a single, zero-training, analytically constructed **422-parameter PyTorch neural network** (**190 non-zero weights**, **1.65 KB** in `float32`, **844 bytes** in `float16`, **24 ReLU neurons**, **0 hidden buffers**) that explores 1996 *Pokémon Red* and blind drop-in *Pokémon Blue* from Bedroom 2F through Brock with **zero hardcoded per-map `(x, y)` coordinates** and **Episodic Map Memory (Fog-of-War Mapping)**.

![422-Parameter Looped ConvNet + GNN Fog-of-War Demo](docs/demo_422param_fog_of_war.gif)

> **What this is, and what it is *not***
>
> **No machine learning happens here.** Every weight is constructed analytically with `requires_grad=False`, **zero** gradient descent, **zero** optimizers, and **zero** calls to `.backward()`. *(Echoing the LoopedWSP research blog, this codebase and its analytically constructed weight circuits were developed with AI coding agents and verified via independent adversarial code audits.)*
>
> This is **not** Reinforcement Learning from raw pixels like [Peter Whidden's RL project](https://github.com/PWhiddy/PokemonRedExperiments) (which tackles the much harder problem of learning perception and strategy from scratch). Instead, this project compiles known algorithms (exact Breadth-First Search over tiles and warp graphs, frontier detection & tier selection, dialogue/mode gating, and Gen 1 type-effectiveness & STAB scoring) directly into tiny, standard PyTorch ConvNet, GNN, and MLP layers.
>
> **Scope & boundaries (weights vs. harness):**
> - **What the 422 frozen PyTorch weights compute (unmodified from `argmax`):** Binary exploration frontier detection (`GoalMuxNet.detect_frontier`, reusing `LoopedConvBFS`'s `3×3` cross kernel), 4-tier tile priority selection and 2-tier world-graph selection (`GoalMuxNet`), exact tile shortest-path steps (`LoopedConvBFS`), multi-map warp-graph shortest paths (`WorldGraphGNN`), Gen 1 battle move scoring (`BattleMLP`), and overworld/dialogue/interaction/`YES` button gating (`ModeGateMLP`). There are **zero** fallback pathfinders (no A\*, Dijkstra, or Python BFS) outside `tests/`.
> - **What the Python harness supplies:** An `880`-line PEP-8 Episodic Map Memory harness ([`models/episodic_map.py`](models/episodic_map.py)) plus the PyBoy/WRAM wrapper ([`env/`](env/)) and runner ([`scripts/run_explorer.py`](scripts/run_explorer.py)). Python stores the episodic map tensors, reads strictly **read-only** Game Boy memory (never writes to RAM; current `9×10` viewport for terrain and NPCs, plus map bounds, live player `(x, y)`, `wMapConnections`, `wWarpEntries`, battle state, and all 165 move `(type, power, name)` structs directly from the loaded cartridge ROM at `0x38000`/`0xB0000` — zero hardcoded move tables in Python and zero raw-pixel vision), builds the candidate tier masks and retries unreachable tiers, refreshes exploration on inventory/party/badge changes, handles indoor NPC interaction (including across 1-tile counters), tracks blackout rematches and scripted pushbacks, caps the `hp_low_and_fresh` injured-dialogue flag at 24 consecutive dialogue taps, and drives the in-battle `FIGHT`/`ITEM` cursor menus.
> - **Why Pokémon Blue works as a blind drop-in:** *Pokémon Blue (US)* shares the same Kanto map layouts and WRAM memory map as *Pokémon Red (US)* with different version exclusives and encounter tables. The code contains zero Blue-specific branches, overrides, or coordinates.

---

## Full 422-Parameter Circuit (5 Submodules, 24 ReLU Neurons)

Every parameter lives inside a single unified PyTorch module [`UnifiedZeroTrainPokemonNet`](models/unified_agent.py) (`overworld_arch="conv"` default; exact parameter-matched `LoopedBFSTransformer` comparison also included via `overworld_arch="transformer"`):

![Full 422-Parameter 24-ReLU Circuit Diagram](docs/circuit_422param.png)

| Submodule | File | Architecture | Dense Params | Non-Zero | ReLUs | Size (`fp32` / `fp16`) |
|---|---|---|---:|---:|---:|---:|
| **`LoopedConvBFS`** | [`models/looped_convnext_bfs.py`](models/looped_convnext_bfs.py) | Textbook **Looped ConvNet** (`3×3` depthwise cross conv `9p` + `1×1` 3-ReLU flood `21p` + 4 shifted `3×3` readouts `36p`). Inspired by Looped ConvNeXt (Yang, Moon & Bhattad, Dec 2026) | **66** | **24** | **3** | `264 B` / `132 B` |
| **`WorldGraphGNN`** | [`models/world_graph_bfs.py`](models/world_graph_bfs.py) | **Looped GNN** (`adj @ W_msg` + 3-ReLU wave propagation) finding shortest multi-map warp routes over Episodic Map Memory | **19** | **14** | **3** | `76 B` / `38 B` |
| **`BattleMLP`** | [`models/battle_mlp.py`](models/battle_mlp.py) | `15×15` Gen 1 `log₂` type chart (`225p`) + shared per-move ReLU scorer (`32p`, `1.5×` STAB, `log₂(power)`, `0-PP` mask; moves read from ROM `0x38000`) + `<35%` HP Potion ReLU gate (`8p`, unit-tested) | **265** | **105** | **6** | `1,060 B` / `530 B` |
| **`GoalMuxNet`** | [`models/unified_agent.py`](models/unified_agent.py) | Binary frontier detector reusing `dw_conv` (`10p`) + 4-tier tile priority suppression (`9p`) + 2-tier world-graph mux (`1p`) | **20** | **17** | **6** | `80 B` / `40 B` |
| **`ModeGateMLP`** | [`models/unified_agent.py`](models/unified_agent.py) | 6-flag neural arbiter handling overworld movement, interaction, dialogue advancement, and starter/Pokécenter `YES` confirmation (`64/64` exhaustive truth table verified) | **52** | **30** | **6** | `208 B` / `104 B` |
| **Unified Total** | [`models/unified_agent.py`](models/unified_agent.py) | **0 gradient steps · 0 optimizers · 0 `.backward()` · 0 hidden buffers** | **422** | **190** | **24** | **`1.65 KB` / `844 B`** |

*(For direct comparison, the `394`-parameter Multi-Query Attention `LoopedBFSTransformer` remains selectable via `--overworld-arch transformer`, totaling `750` params unified. `LoopedConvBFS` produces bitwise-identical shortest paths in `O(HW)` per loop instead of `O((HW)²)`, running `~12×` faster on CPU at 16 threads, `~52×` at 4 threads, `~180×` at 1 thread, and `1.3×` on GPU.)*

### How the Pieces Work Together

1. **Episodic Map Memory (Fog-of-War) + `GoalMuxNet` (20 params, 6 ReLUs):**
   - Starts blind on every map. Walking reveals tiles strictly inside the current `9×10` Game Boy viewport.
   - `GoalMuxNet` reuses `LoopedConvBFS`'s `3×3` cross convolution to flag every walkable tile bordering unseen Fog of War (frontiers) and selects the winning tier across four candidate masks supplied by the harness: **Tier 0** indoor NPCs → **Tier 1** Fog-of-War frontiers & unvisited warps/exits → **Tier 2** `WorldGraphGNN` cross-map exit → **Tier 3** unwalked tile sweep / fallback exit.
2. **Tile Navigation — `LoopedConvBFS` (66 params, 3 ReLUs):**
   - Floods wave-age `v` outward from the active `goal_mask` in `O(HW)` per iteration using a `3×3` cardinal cross kernel and 3 pointwise ReLUs (`z+`, `z-`, `r`).
   - Matches the `394`-param `LoopedBFSTransformer` bitwise (`max |Δ| = 0.000000`) across `400+` random grids and real maps.
3. **Cross-Map Routing — `WorldGraphGNN` (19 params, 3 ReLUs):**
   - Whenever the current map has no local NPC or frontier goals left, `WorldGraphGNN` loops message passing (`adj @ W_msg(x)`) across the discovered `M×M` warp graph to route cleanly back across Kanto (e.g., Viridian Mart → Viridian City → Route 1 → Pallet Town → Oak's Lab with Oak's Parcel, or Pewter Pokécenter → Pewter Gym).
4. **Gen 1 Combat — `BattleMLP` (265 params, 6 ReLUs):**
   - Reads each move's `(type_id, base_power, name)` directly from the loaded cartridge ROM (`0x38000`/`0xB0000` — zero hardcoded Python move table).
   - Encodes the authentic `15×15` Gen 1 type chart in `log₂` space (`2× → +1`, `1× → 0`, `0.5× → -1`, `0× → -50 → -40` ReLU immunity penalty), `1.5×` STAB, `log₂(power)`, a `-1000` mask on `0-PP` moves, and a `<35%` HP Potion heal gate (unit-tested; stays on standby in these Bedroom→Brock runs because the explorer never buys Potions).

---

## Verified Benchmarks

Every real-game run starts from a post-intro Bedroom 2F save (`states/reds_house_2f.state` / `states/blue_reds_house_2f.state`) with an empty party and bag, zero hardcoded per-map coordinates, and the **exact same frozen 422 weights**. Reproduce the entire **162-trial** suite with [`scripts/run_benchmark.py`](scripts/run_benchmark.py):

| Benchmark | Result | Details |
|---|---|---|
| **100-Trial Shifted-RNG Suite** *(50 Red + 50 Blind Blue, fixed seed `42`, `max_steps=20,000`)* | **94 / 100 (94%) Boulder Badge** *(`93/100` within `14k` steps)* | **Pokémon Red:** `47/50 (94%)` (`4,947–14,063` steps, median `5,901`) · **Blind Pokémon Blue:** `47/50 (94%)` (`5,269–12,472` steps, median `5,815`). Exact 6 failures: `4` Viridian↔Route 2 border stalls, `1` Viridian City stall, `1` Oak's Lab stall |
| **Pokémon Red (`d=0`, `fp32` & `fp16`)** | **Boulder Badge (`5,701` steps)** | `~30 s` headless CPU, `24/27` maps visited, `82.6%` of visited map tiles revealed. Picks Charmander (nearest Pokéball on Oak's table); blacks out across early Pewter Gym entries before walking back in at full HP via `WorldGraphGNN` and clearing Brock via STAB `EMBER` (`+14.91` vs `SCRATCH +14.32`) |
| **Blind Pokémon Blue (`d=0`, `fp32` & `fp16`)** | **Boulder Badge (`5,598` steps)** | `~29 s` headless CPU, `24/27` maps visited, `82.6%` of visited map tiles revealed. Zero Blue-specific code |
| **`float16` Quantization (`844 bytes` total)** | **2 / 2 (100%) — Bitwise Identical** | Exact same step counts (`Red 5,701`, `Blue 5,598`) in `torch.float16` |
| **`BattleMLP` 3-Way Ablation** *(20 canonical starts, `10` Red + `10` Blue, `max_steps=20,000`)* | **STAB is load-bearing on Brock** | **`type_chart` zeroed:** `20/20 (100%)` *(Normal `SCRATCH` and Fire `EMBER` are both `0.5×` resisted by Rock/Ground, so the type chart penalizes them equally on Charmander vs. Brock while generalizing across all 15×15 matchups in tests)* · **`STAB` zeroed:** **`2/20 (10%)`** (`0/20` within `14k`) · **`FirstDamagingMoveBaseline`:** **`3/20 (15%)`** (`0/20` within `14k`) |
| **`LoopedConvBFS` vs `LoopedBFSTransformer`** | **Bitwise Identical · `~12×–180×` Faster CPU** | `max |Δ| = 0.0` across `400+` random grids & real maps; on Viridian Forest (`48×34`): `~12×` faster at 16 CPU threads, `~52×` at 4 threads, `~180×` at 1 thread, `1.3×` on GPU |
| **Real-Map Random Starts (`5` Kanto maps)** | **100 / 100 (100%) Optimal** | Pallet Town, Viridian City, Viridian Forest, Pewter City & Pewter Gym verified against independent BFS on both `LoopedConvBFS` and `LoopedBFSTransformer` |
| **Automated Test Suite (`pytest`)** | **160 / 160 Passing** | Passes cleanly on a fresh clone (ROM/B-roll tests auto-skip or fall back to graphic smoke tests) |

---

## Quick Start

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

### 1. Run Tests & Synthetic Showcase (No ROM Required)

The full test suite passes cleanly out of the box on a fresh clone (ROM-dependent tests automatically skip when no local ROM is present):

```bash
.venv/bin/pytest -v
```

Run the ROM-less synthetic maze visualizer (1080p MP4 recording or live LAN MJPEG viewer):

```bash
# Record a 1080p synthetic BFS wave demo to MP4
.venv/bin/python scripts/run_navigation_demo.py --synthetic --synthetic-size 20 --record outputs/synthetic_demo.mp4

# Or stream live 1080p activations in your browser on http://localhost:8080
.venv/bin/python scripts/run_navigation_demo.py --synthetic --synthetic-size 20 --serve --loop
```

### 2. Run on Local Game Boy Copies (Pokémon Red or Blue)

Place your own legally obtained US ROM(s) at `roms/pokemon_red.gb` and/or `roms/pokemon_blue.gb` (strictly gitignored — no ROMs or save states are included in this repository).

**Creating your Bedroom 2F save state (`states/reds_house_2f.state` / `states/blue_reds_house_2f.state`):**
Start a new game in PyBoy, advance past Professor Oak's intro until Red stands in Bedroom 2F (empty party, empty bag), and save the PyBoy state file:

```python
from pathlib import Path
from pyboy import PyBoy

Path("states").mkdir(exist_ok=True)
with PyBoy("roms/pokemon_red.gb", window="SDL2") as pyboy:
    while pyboy.tick():  # play past intro to Bedroom 2F, then close window
        pass
    with open("states/reds_house_2f.state", "wb") as f:
        pyboy.save_state(f)
```

Then run the 422-parameter explorer (`--max-steps` defaults to `14000`):

```bash
# Pokémon Red — 422-param Looped ConvNet + GNN (fp32, default)
.venv/bin/python scripts/run_explorer.py --rom roms/pokemon_red.gb --state states/reds_house_2f.state --headless

# Pokémon Red — exact 844-byte float16 mode
.venv/bin/python scripts/run_explorer.py --rom roms/pokemon_red.gb --state states/reds_house_2f.state --headless --fp16

# Blind drop-in Pokémon Blue (same frozen 422 weights, zero Blue code)
.venv/bin/python scripts/run_explorer.py --rom roms/pokemon_blue.gb --state states/blue_reds_house_2f.state --headless

# Reproduce the full 162-trial benchmark (100 shifted-RNG + 2 fp16 + 60 battle ablations)
.venv/bin/python scripts/run_benchmark.py --num-delays 50 --max-steps 20000 --workers 8 --output outputs/benchmark_results.json

# Live 1080p obsidian-black HUD web viewer (http://localhost:8080)
.venv/bin/python scripts/run_explorer.py --rom roms/pokemon_red.gb --state states/reds_house_2f.state --serve --port 8080

# Compare against the 394-param attention overworld block (750 params unified)
.venv/bin/python scripts/run_explorer.py --rom roms/pokemon_red.gb --state states/reds_house_2f.state --overworld-arch transformer --headless
```

---

## Repository Layout

```text
models/
  looped_convnext_bfs.py     # 66-param Looped ConvNet BFS (3x3 cross conv + 1x1 3-ReLU flood + 4 readouts)
  world_graph_bfs.py         # 19-param Looped GNN for multi-map warp-graph shortest paths
  battle_mlp.py              # 265-param Gen 1 log2 Battle MLP (15x15 type chart + STAB + heal gate; moves from ROM)
  unified_agent.py           # UnifiedZeroTrainPokemonNet (422 params default) + GoalMuxNet (20p) + ModeGateMLP (52p)
  episodic_map.py            # 880-line PEP-8 Episodic Map Memory & read-only WRAM harness
  looped_bfs_transformer.py  # 394-param MQA Looped BFS Transformer (exact attention baseline)
env/
  ram_map.py                 # Strictly read-only Gen 1 US WRAM + ROM move reader (0x38000 / 0xB0000)
  pyboy_env.py               # PyBoy emulator wrapper + ROM-less SyntheticOverworldEnv
viz/
  visualizer.py              # 1920x1080 Antigravity obsidian-black Fog-of-War, Warp Graph & Battle HUD
  web_stream.py              # Lightweight LAN MJPEG live streaming server
scripts/
  run_explorer.py            # Primary 422-param Red & Blind Blue runner (--fp16, --start-delay, --serve, --record)
  run_benchmark.py           # Reproducible 162-trial shifted-RNG (100), fp16 (2), and BattleMLP ablation (60) suite
  run_navigation_demo.py     # Synthetic & real-map BFS wave showcase
tests/                       # 160 unit, optimality, truth-table, fp16, zero-training, ROM-move & viz tests
```

---

## Citations & Inspiration

- **Peter Whidden (2023):** *Training AI to Play Pokemon with Reinforcement Learning* — [YouTube (`DcYLT37ImBY`)](https://www.youtube.com/watch?v=DcYLT37ImBY) · [`PWhiddy/PokemonRedExperiments`](https://github.com/PWhiddy/PokemonRedExperiments)
- **Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan & Claude Opus 5.5 (MBZUAI):** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* (Research Blog) — [Project Page](https://mbzuai-oryx.github.io/LoopedWSP/) · [`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)
- **Chaohao Yang, Jin Hong Moon & Anand Bhattad (Johns Hopkins, Dec 2026):** *ConvNets Beat Transformers in Parameter-Matched Looped Vision Models* (Looped ConvNeXt: ImageNet classification, DINO self-supervision & image generation) — [`arXiv:2612.37755`](https://arxiv.org/abs/2612.37755) · [`LouisCroix/looped-convnext`](https://github.com/LouisCroix/looped-convnext)
- **Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee & Dimitris Papailiopoulos (ICML 2023):** *Looped Transformers as Programmable Computers*
- **David Lindner, János Kramár, Sebastian Farquhar, Matthew Rahtz, Tom McGrath & Vladimir Mikulik (NeurIPS 2023, DeepMind):** *Tracr: Compiled Transformers as a Laboratory for Interpretability*
- **Gail Weiss, Yoav Goldberg & Eran Yahav (ICML 2021):** *Thinking Like Transformers* (RASP)

---

## Legal Disclaimer & License

This project is an independent educational research demonstration and is **not** affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokémon Company.

**No ROM files, BIOS files, save states, or copyrighted game assets are included, hosted, or distributed in this repository.** To run the emulator scripts against *Pokémon Red* or *Pokémon Blue*, you must supply your own legally obtained local copies.

Released under the **MIT License**.
