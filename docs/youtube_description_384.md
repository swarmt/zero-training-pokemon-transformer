# YouTube Title Options & Description (422-Parameter Unified Model)

---

## Title Options (Pick One)

1. **Beating Brock on Pokemon Red & Blue With 422 Hand-Written Weights (Zero Training)**
2. **An 844-Byte Zero-Training Neural Net Exploring Pokemon Red & Blue (Zero Hardcoded Coordinates)**
3. **422 Parameters, 24 ReLUs, Zero Training: Looped Weight-Space Programming on Pokemon Red & Blue**

*(Option 1 is the cleanest Peter Whidden-style match and pairs cleanly with the `0% TRAINING / 422 PARAMS / 844 BYTES • RED & BLUE` obsidian thumbnail.)*

---

## Ready-to-Paste YouTube Description

```text
What happens if you take zero-training looped neural networks and drop them into a local Game Boy emulator running 1996 Pokemon Red and Pokemon Blue with zero hardcoded coordinates?

Code, weights, 162-trial reproducible benchmark & live Fog-of-War visualizer (MIT License):
https://github.com/swarmt/zero-training-pokemon-transformer

Up front: this is NOT machine learning. Zero training happens here: zero gradient steps, zero optimizers, zero calls to .backward(). Every weight in this unified 422-parameter PyTorch network (190 non-zero weights, 0 hidden constant buffers, 1.65 KB in float32, 844 bytes in float16, 24 ReLU neurons total) is constructed analytically (built with AI coding agents and adversarial audits, echoing LoopedWSP's LLM-written weights).

To be clear on the boundaries: this is not RL from raw pixels like Peter Whidden's viral RL video (which tackles the much harder problem of learning perception and strategy from scratch). Our 422 frozen PyTorch weights compute every frontier mask, priority-tier selection, tile shortest path, cross-map warp-graph shortest path, battle move score, and overworld/dialogue button gate unmodified from argmax. Alongside the weights sits an 880-line PEP-8 Python episodic map harness (models/episodic_map.py) plus the PyBoy/WRAM wrapper and runner (scripts/run_explorer.py): it builds candidate goal masks and retries unreachable tiers, manages episodic map memory, reads strictly read-only Game Boy WRAM and ROM move stats (current 9x10 viewport for terrain/NPCs, plus map bounds, map connections, warp destinations, 165 ROM move entries at 0x38000/0xB0000, and battle state, with zero raw-pixel vision), triggers memory refreshes on inventory/party/badge changes, resets gym state on blackouts, and runs in-battle FIGHT/ITEM cursor macros.

Reproducible 162-trial benchmarks (scripts/run_benchmark.py --num-delays 50 --max-steps 20000, seed 42, exact same frozen 422 weights, starting from post-intro Bedroom 2F saves):
- 100-trial shifted-RNG benchmark (50 Red + 50 drop-in Blue): 94/100 (94%) Boulder Badge wins within 20,000 steps (93/100 within 14,000): 47/50 (94%) on Pokemon Red (4,947 to 14,063 steps, median 5,901) and 47/50 (94%) on drop-in Pokemon Blue (5,269 to 12,472 steps, median 5,815; Blue shares Red's maps and RAM layout, zero Blue-specific code). Transparently, the 6/100 stalls were 4 Viridian <-> Route 2 border stalls, 1 Viridian City stall, and 1 Oak's Lab stall.
- float16 (844 bytes): 2/2 wins (Red 5,701 steps in ~30s headless CPU compute; Blue 5,598 steps in ~29s headless CPU compute), bitwise-identical to float32, 82.6% of the 24 visited maps revealed. All gameplay footage clips in this video are literally driven by the 844-byte float16 model.
- Pewter Gym trace (Red d=0): Charmander (nearest Pokeball on Oak's table) clears the Jr. Trainer, levels up, and blacks out three times to Brock's Onix across entries #1-#3 (4,263->4,519, 5,005->5,159, 5,200->5,344), then wakes up healed in Pewter City and walks back in 41 steps later at full HP on entry #4 (5,385->5,701) to win the Boulder Badge at step 5,701.
- 3-way BattleMLP ablations (20 canonical starts, max_steps=20,000):
  * type_chart zeroed -> 20/20 (100%): both Normal Scratch and Fire Ember are 0.5x resisted by Rock/Ground, so the type chart penalizes both equally on Charmander vs Brock (while generalizing across all 15x15 matchups in unit tests).
  * STAB weight zeroed -> 2/20 (10%) (0/20 within 14,000): STAB is the load-bearing weight breaking the Scratch vs Ember tie!
  * FirstDamagingMoveBaseline -> 3/20 (15%) (0/20 within 14,000).
- Test suite: 160/160 passing tests (pytest -q, clean on a fresh clone without ROMs or outputs/).

Unified 422-Parameter Circuit (5 submodules, 24 ReLU neurons, 0 extra buffers, 0 hardcoded move table):
- LoopedConvBFS (66 params, 24 non-zero, 3 ReLUs, 264 B fp32): Textbook Looped ConvNet (3x3 cross conv + 1x1 3-ReLU flood + 4 shifted 3x3 readouts), inspired by Looped ConvNeXt. O(HW) per loop, bitwise-identical to a 394-param attention BFS block: ~12x faster @ 16 CPU threads, ~52x @ 4 threads, ~180x @ 1 thread, and 1.3x faster on GPU.
- WorldGraphGNN (19 params, 14 non-zero, 3 ReLUs, 76 B fp32): Looped Graph Neural Network (adj @ W_msg + 3 ReLUs) running multi-map shortest paths over warp edges stored in episodic map memory.
- BattleMLP (265 params, 105 non-zero, 6 ReLUs, 1.04 KB fp32): Zero hardcoded move dict (all 165 Gen 1 move types, powers, and names read directly from loaded cartridge ROM 0x38000/0xB0000), full 15x15 Gen 1 type chart in log2 space (2x -> +1, 0.5x -> -1, 0x -> -50 -> -40 ReLU penalty), 1.5x STAB, 0-PP mask, and a 35% HP Potion heal gate (unit-tested; unfired here since Charmander held 0 Potions).
- GoalMuxNet (20 params, 17 non-zero, 6 ReLUs): Binary frontier detector reusing dw_conv + 4-tier tile priority suppression + 2-tier world-graph mux.
- ModeGateMLP (52 params, 30 non-zero, 6 ReLUs): 6 context flags (including any missing HP in the first 24 dialogue taps) handling overworld movement, interaction, dialogue, and starter/Pokecenter YES confirmation.

Chapters:
00:00 Cold Open: Fog of War & 422 Weights
00:56 Research Lineage: RASP, Tracr, LoopedWSP & Looped ConvNeXt
01:48 66-Param Looped ConvNet BFS (12x-180x Faster on CPU)
03:02 19-Param Looped GNN & Episodic Map Memory
04:35 All 24 ReLU Neurons Firing Live in Slow Motion & BattleMLP
06:32 Pewter Gym Rematches & 94/100 Red/Blue Benchmark
08:37 Scope, Limits & What's Next

Inspiration, Research Blogs & Papers:
- Peter Whidden (2023), "Training AI to Play Pokemon with Reinforcement Learning":
  https://www.youtube.com/watch?v=DcYLT37ImBY
  https://github.com/PWhiddy/PokemonRedExperiments
- Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan & Claude Opus 5.5 (MBZUAI), "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning" (research blog):
  https://mbzuai-oryx.github.io/LoopedWSP/
  https://github.com/mbzuai-oryx/LoopedWSP
- Chaohao Yang, Jin Hong Moon & Anand Bhattad (Johns Hopkins, Dec 2026), "Looped ConvNeXt" (ImageNet classification, DINO self-supervision & image generation):
  https://arxiv.org/abs/2612.37755
  https://github.com/LouisCroix/looped-convnext
- Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee & Dimitris Papailiopoulos (ICML 2023), "Looped Transformers as Programmable Computers"
- David Lindner, Janos Kramar, Sebastian Farquhar, Matthew Rahtz, Tom McGrath & Vladimir Mikulik (NeurIPS 2023, DeepMind), "Tracr: Compiled Transformers as a Laboratory for Interpretability"
- Gail Weiss, Yoav Goldberg & Eran Yahav (ICML 2021), "Thinking Like Transformers" (RASP)

Disclaimer:
This video is an independent educational research demonstration and is not affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokemon Company. No ROM files, BIOS files, or copyrighted game assets are distributed or shared anywhere in this repository or video; all footage was captured locally using legally owned copies on a local Game Boy emulator.
```
