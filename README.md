# Zero-Training Pokemon Red Transformer (659 Parameters)

A neat, self-contained application of **Looped Weight-Space Programming** running on a local Game Boy emulator (`PyBoy`) playing 1996 *Pokémon Red* from Pallet Town through Brock — with **659 dense parameters (`174` non-zero weights, `2.57 KB` in `float32`)** and **zero training**.

> **What this is — and what it is *not***
>
> **No machine learning happens here.** Every single weight is constructed analytically by hand (`requires_grad=False`) with zero gradient descent, zero optimizers, and zero calls to `.backward()`.
>
> This is **not** Reinforcement Learning and does **not** learn Pokémon from raw pixels like [Peter Whidden's RL project](https://github.com/PWhiddy/PokemonRedExperiments) (which tackles the much harder problem of learning perception and strategy from scratch). Instead, this project demonstrates how known algorithms (exact Breadth-First Search and Gen 1 type-effectiveness scoring) can be compiled directly into tiny, standard PyTorch attention and ReLU layers.
>
> **Honest boundaries:**
> - **What the 659 neural weights generalize cleanly:** Shortest-path navigation across arbitrary grids, full decoded game maps, moving NPCs, and random starting squares (`80/80` real-map tests, `50/50` synthetic mazes), plus battle move/heal selection across any Gen 1 Pokémon, moveset, and dual-type matchup (all 3 starters clear Brock on the exact same frozen weights).
> - **What the Python harness supplies:** Strictly read-only Game Boy WRAM inspection (never writes to RAM), a 15-map high-level quest table giving **one macro destination coordinate per map** (so Red knows which door/exit to head for), and basic dialogue/menu button advancement. There are **zero** fallback pathfinders (no A\*, Dijkstra, or Python BFS) outside `tests/`.

---

## Architecture & Parameter Count

All weights live in two compact PyTorch `nn.Module`s with `requires_grad=False`:

| Module | File | Architecture | Dense Params | Non-Zero Weights | Size (`float32`) |
|---|---|---|---:|---:|---:|
| **`LoopedBFSTransformer`** | [`models/looped_bfs_transformer.py`](models/looped_bfs_transformer.py) | 1 looped Multi-Query Attention block (`d_model=10`, 4 directional heads `UP/DOWN/LEFT/RIGHT`, `d_k=5`, `d_v=1`, `d_ff=4` ReLU FFN) + OOB sink token + linear `v` readout | **394** | **69** | **1.54 KB** |
| **`BattleMLP`** | [`models/battle_mlp.py`](models/battle_mlp.py) | `15×15` Gen 1 `log₂` type-effectiveness linear layer (`225`) + shared per-move 2-layer ReLU scorer (`32`) + 2-neuron ReLU Potion heal gate at `<35%` HP (`8`) | **265** | **105** | **1.04 KB** |
| **Total** | | **Zero training, zero optimizers, zero `.backward()`** | **659** | **174** | **2.57 KB** |

### How Each Brain Works

1. **Overworld Navigation (`LoopedBFSTransformer`, 394 params):**
   - Each tile on the full decoded WRAM map (`wOverworldMap` at `0xC6E8`) becomes one `10`-channel token (`[x_c, y_c, r², is_grid, is_oob, is_walkable, is_goal, r, v, scratch_r_sum]`), plus 1 out-of-bounds sink token.
   - Four directional MQA heads construct `Q` and `K` so `(Q · K) / √d_k = β · (-0.5 ||p' - (p + d)||²)` with `β = 420.0`, snapping softmax strictly (`1.00`) onto each cardinal neighbor and routing map borders cleanly to the OOB sink with zero `float32` tail leakage.
   - A 4-neuron ReLU FFN acts as a binary wave gate (`r_new = ReLU(4z - 2) - ReLU(4z - 3)`) and integer wave-age accumulator (`v ← v + r_new`). Looping the same block floods distance outward from the goal; `argmax` over the player tile's four neighbor `v` values always steps along an exact shortest path.
   - Solves the full `48×34` Viridian Forest (`1,632` tokens, 133-step optimal path, 1 exit goal, 0 breadcrumbs) in **~23 ms** on CUDA.

2. **Gen 1 Combat (`BattleMLP`, 265 params):**
   - Encodes the authentic `15×15` Gen 1 type chart in `log₂` space (`2× → +1`, `1× → 0`, `0.5× → -1`, `0× → -50`). Because logarithms turn multiplication into addition, a single linear multiply against a multi-hot dual-type defender (e.g., Rock/Ground Geodude) automatically stacks to `+2` (`4×`), `-2` (`0.25×`), or `<= -49` (`0×` immunity).
   - Shared weights across all 4 move slots add `1.5×` STAB, `log₂(power)`, a `-1000` mask on `0-PP` moves, and a `-40` penalty on `0×` immunities, alongside a 2-neuron ReLU Potion heal gate firing below `35%` HP.

---

## Verified Benchmarks

Every real-game run below uses the **exact same frozen 659 parameters** with zero edits between starters:

| Benchmark | Result | Details |
|---|---|---|
| **Squirtle (Pallet Town → Brock)** | **Boulder Badge** (`2,900` steps) | `~15 s` headless; `9/9` Pewter Gym turns strictly `BUBBLE` (`4×` Water vs Rock/Ground + STAB) |
| **Bulbasaur (`--starter bulbasaur`)** | **Boulder Badge** (`3,213` steps) | Learns `VINE WHIP` at Lv. 13 mid-Pewter Gym, immediately drops `TACKLE`, one-shots Geodude & Onix |
| **Charmander (`--starter charmander`)** | **Boulder Badge** (`4,096` steps) | Resisted STAB `EMBER` (`0.5× × 1.5×`) outscores `SCRATCH`; wins at Lv. 15 (`22/40 HP` left) |
| **Full Viridian Forest (`48×34`)** | **133-step optimal path** (`~23 ms` CUDA) | `1,632` tokens, 1 single exit goal, 0 breadcrumbs; live wall injection reroutes across 33 new tiles |
| **Real-Map Random Starts** | **80 / 80 (100%)** | Random walkable starts across Pallet Town, Viridian City, Viridian Forest, Pewter City & Pewter Gym |
| **Synthetic `20×20` Mazes** | **50 / 50 (100%)** | Exact optimal paths including 199-step winding snake mazes, zero fallback pathfinders |

---

## Quick Start

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

### 1. Run Tests & Synthetic Showcase (No ROM Required)

The full test suite (including zero-training / zero-`.backward()` verification, exact BFS optimality on random mazes, and Gen 1 type-chart tests) runs cleanly without a ROM:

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

### 2. Run on a Local Game Boy Copy

Place your own legally obtained Pokémon Red (US) ROM at `roms/pokemon_red.gb` (ignored by git — no ROMs are included in this repo):

```bash
# Full headless run from Pallet Town -> Brock (Squirtle, Bulbasaur, or Charmander)
.venv/bin/python scripts/run_full_run.py --starter squirtle --headless --headless-fast
.venv/bin/python scripts/run_full_run.py --starter bulbasaur --headless --headless-fast
.venv/bin/python scripts/run_full_run.py --starter charmander --headless --headless-fast

# Live 1080p LAN web viewer (http://localhost:8080) with live neural activations + auto-checkpoints
.venv/bin/python scripts/run_full_run.py --starter squirtle --serve --port 8080 --auto-checkpoint

# Record a 1080p 30fps MP4 of a full run
.venv/bin/python scripts/run_full_run.py --starter squirtle --headless --record outputs/squirtle_brock.mp4
```

Key flags on `scripts/run_full_run.py`:
- `--starter {squirtle,bulbasaur,charmander}`: Choose starter on the exact same frozen 659 weights.
- `--serve` / `--host 0.0.0.0` / `--port 8080`: Start the 1080p MJPEG LAN viewer with live BFS wavefront, `15×15` battle matrix, and manual save/load checkpoint controls.
- `--record <path.mp4>`: Record 1920×1080 H.264 video directly to disk.
- `--auto-checkpoint` / `--no-auto-checkpoint`: Save deterministic PyBoy `.state` snapshots into `states/auto/` on map changes and battles.

---

## Repository Layout

```text
models/
  looped_bfs_transformer.py  # 394-param hand-written MQA Looped BFS Transformer
  battle_mlp.py              # 265-param hand-written Gen 1 log2 Battle MLP
  quest_router.py            # 15-map macro goal table (1 destination coord per map)
env/
  ram_map.py                 # Strictly read-only Pokémon Red (US) WRAM addresses & full map decoder
  pyboy_env.py               # PyBoy emulator wrapper + ROM-less SyntheticOverworldEnv
viz/
  visualizer.py              # 1920×1080 live BFS wave + neural activation + 15×15 battle HUD renderer
  web_stream.py              # Lightweight LAN MJPEG live streaming server
scripts/
  run_full_run.py            # End-to-end Pallet Town -> Brock runner (Squirtle/Bulbasaur/Charmander)
  run_navigation_demo.py     # Overworld & synthetic maze BFS showcase runner
tests/                       # Unit, optimality, zero-training, and emulator tests
```

---

## Citations & Inspiration

- **Peter Whidden (2023):** *Training AI to Play Pokemon with Reinforcement Learning* — [YouTube (`DcYLT37ImBY`)](https://www.youtube.com/watch?v=DcYLT37ImBY) · [`PWhiddy/PokemonRedExperiments`](https://github.com/PWhiddy/PokemonRedExperiments)
- **Mohamed Elsayed, Ahmed Heakl, Abdelrahman Shaker, Salman Khan & Fahad Shahbaz Khan:** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* — [`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)
- **Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee & Dimitris Papailiopoulos (ICML 2023):** *Looped Transformers as Programmable Computers*
- **David Lindner, János Kramár, Sebastian Farquhar, Matthew Rahtz, Tom McGrath & Vladimir Mikulik (NeurIPS 2023, DeepMind):** *Tracr: Compiled Transformers as a Laboratory for Interpretability*
- **Gail Weiss, Yoav Goldberg & Eran Yahav (ICML 2021):** *Thinking Like Transformers* (RASP)

---

## Legal Disclaimer & License

This project is an independent educational research demonstration and is **not** affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokémon Company.

**No ROM files, BIOS files, or copyrighted game assets are included, hosted, or distributed in this repository.** To run the emulator scripts against Pokémon Red, you must supply your own legally obtained local copy.

Released under the **MIT License**.
