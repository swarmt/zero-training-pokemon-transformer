# LinkedIn Post Draft (422-Parameter Unified Model)

I've been interested in looped models and Weight-Space Programming since I read MBZUAI's **LoopedWSP** research blog and Yang, Moon & Bhattad's **Looped ConvNeXt** paper. My friend Neon and I came up with this: a **422-parameter PyTorch model** (`190` non-zero weights, **`844 bytes` in float16**, **`24` ReLU neurons**, `0` hidden buffers) with **zero training** that beats Brock in *Pokémon Red* and *Pokémon Blue* **94 times out of 100** across shifted RNG starts, with zero hardcoded map coordinates.

To be clear up front: **no machine learning happens here.** Zero gradient descent, zero optimizers, zero `.backward()` calls. It is not RL from raw pixels like Peter Whidden's viral RL video (which solves the much harder problem of learning perception and strategy from scratch). This is a narrower exercise in compiling known algorithms directly into tiny PyTorch layers (built with AI coding agents and adversarial audits by Claude Opus 5.5, echoing LoopedWSP's LLM-written weights).

**How the 422 parameters split across 5 submodules (with zero hardcoded move table):**
- `LoopedConvBFS` (**66 params**, 3 ReLUs): textbook Looped ConvNet (`3×3` cross conv + `1×1` ReLU flood + 4 shifted `3×3` readouts). Runs in `O(HW)` per loop, matches a `394`-param attention BFS block bitwise, and runs `~12×` faster at 16 CPU threads (`~52×` at 4 threads, `~180×` single-threaded, `1.3×` on GPU).
- `WorldGraphGNN` (**19 params**, 3 ReLUs): Looped GNN computing multi-map shortest paths over warp edges stored in episodic map memory.
- `BattleMLP` (**265 params**, 6 ReLUs): zero hardcoded move dictionary (all `165` Gen 1 move types, powers, and names are read directly from the loaded cartridge ROM at `0x38000`/`0xB0000`) + `15×15` type chart in `log₂` space (`+1` / `-1` / `-50` → `-40` ReLU immunity) + `1.5×` STAB + `0-PP` mask + `<35%` HP Potion gate (unit-tested; unfired here since Charmander held 0 Potions).
- `GoalMuxNet` (**20 params**, 6 ReLUs): binary frontier detection reusing `dw_conv` + 4-tier tile priority suppression + 2-tier world-graph mux.
- `ModeGateMLP` (**52 params**, 6 ReLUs): 6-flag neural gate (including any missing HP in the first 24 dialogue taps) handling overworld movement, interaction, dialogue, and starter/Pokécenter `YES` confirmation.

**What the Python harness supplies (weights vs. harness):**
- An **880-line PEP-8 Python episodic map harness** (`models/episodic_map.py`) plus PyBoy/WRAM wrapper and runner (`scripts/run_explorer.py`) builds the candidate goal-tier masks and retries unreachable tiers, manages episodic map memory, refreshes exploration on bag/party/badge changes, resets gym state on blackouts, reads strictly read-only WRAM + ROM move tables (current `9×10` viewport for terrain/NPCs, plus map bounds, connections, warp destinations, and battle state, with no raw pixels), and runs in-battle `FIGHT`/`ITEM` cursor macros.
- Runs start from post-intro Bedroom 2F saves. On Red `d=0`, Charmander (nearest Pokéball on Oak's table) clears the Jr. Trainer, levels up, and blacks out three times to Brock's Onix across entries #1–#3 (`4,263→4,519`, `5,005→5,159`, `5,200→5,344`), then walks back in 41 steps later at full HP on entry #4 to win via STAB-boosted Ember (`step 5,701`).

**Reproducible 162-trial benchmarks (`scripts/run_benchmark.py`, zero hardcoded coordinates):**
- **100 shifted-RNG trials** (`50` Red + `50` drop-in Blue, seed `42`, `max_steps=20,000`): **`94/100` (`94%`)** Boulder Badge wins (`93/100` within `14k`): `47/50` (`94%`) on Pokémon Red (`4,947–14,063` steps, median `5,901`) and `47/50` (`94%`) on drop-in Pokémon Blue (`5,269–12,472` steps, median `5,815`; Blue shares Red's maps and RAM layout, zero Blue-specific code). Transparently, the `6/100` stalls were `4` Viridian↔Route 2 border stalls, `1` Viridian City stall, and `1` Oak's Lab stall.
- **`float16` (`844 bytes`):** `2/2` wins (`Red 5,701` in `~30 s` CPU compute; `Blue 5,598` in `~29 s` CPU compute), bitwise-identical to `float32`, `82.6%` of the 24 visited maps revealed. All gameplay footage runs literally on the `844-byte` `float16` weights.
- **3-way `BattleMLP` ablations (`20` starts):** zeroing `type_chart` still wins `20/20` (Rock resists both Normal Scratch and Fire Ember equally on Charmander vs Brock, while `type_chart` generalizes across all `15×15` matchups in tests); **zeroing `STAB` collapses wins to `2/20` (`10%`, `0/20` within `14k`)**, showing STAB is the load-bearing weight picking Ember over Scratch; `FirstDamagingMoveBaseline` wins `3/20` (`15%`, `0/20` within `14k`).
- **Test suite:** `160/160` passing tests (`pytest -q`, passes on a fresh clone without ROMs or `outputs/`).

Code, 162-trial reproducible benchmark & live visualizer (MIT License, no ROMs included): https://github.com/swarmt/zero-training-pokemon-transformer

Inspiration, research blogs & papers worth reading:
- LoopedWSP research blog (Elsayed et al., MBZUAI): https://mbzuai-oryx.github.io/LoopedWSP/
- Looped ConvNeXt paper (Yang, Moon & Bhattad, Johns Hopkins): https://arxiv.org/abs/2612.37755
- Peter Whidden's Pokémon Red RL video: https://www.youtube.com/watch?v=DcYLT37ImBY

*(Independent educational research demo; not affiliated with Nintendo, Game Freak, or The Pokémon Company. No ROMs or game assets distributed.)*
