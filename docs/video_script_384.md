# Beating Brock on Pokemon Red & Blue With 422 Hand-Written Parameters (Zero Training, Zero Hardcoded Coordinates)

**Canonical Technical YouTube Script & Production Storyboard (422-Parameter Unified Model)**

- **Exact Assembled Runtime (with 0.25s cross-dissolves):** `8:55.3` (`535.27 s`, `16,058` frames @ `30 fps`, `30` beats, `101` SRT cues; raw beat sum `543.0 s`)
- **Spoken Word Count:** `1,489` words (`~166.9 WPM` including breathing pauses)
- **Tone & Pacing:** Peter Whidden (`DcYLT37ImBY`) × humble Australian engineer: curious, grounded, dryly funny, intuition-first storytelling (zero bibliography read-outs, zero clickbait hype).
- **Format:** `1920×1080`, `30 fps`, Antigravity obsidian-black (`#09090B`) Fog-of-War Mapping visualizer (all gameplay clips driven by `844-byte` `float16` weights) + motion graphics + slow-motion live 24-ReLU neuron firing
- **Visual Variety:** `23` distinct visual sources (`14` unique zero-flicker B-roll clips in `outputs/broll_v2/` + `9` unique motion graphic cards in `video/graphics_v2.py`; every graphic card used strictly once, full-screen back-to-back climax saved strictly for Act 6, zero overlapping B-roll windows)
- **Canonical Wording Lock:** Spoken lines in this document, `beat["text"]`, timed `beat["subtitles"]`, and `.srt` match **100% word-for-word** (zero em-dashes, zero drift, zero unsupported glyphs).
- **Machine-Readable Master:** [`video/script_384.json`](../video/script_384.json)

---

## Verified 422-Parameter Technical Fact Sheet

| Metric | Verified Value |
|---|---|
| Unified model (`UnifiedZeroTrainPokemonNet()`, default `overworld_arch="conv"`) | **422** dense params (**190** non-zero weights, **0** constant buffers, **`1.65 KB`** `fp32` / **`844 bytes`** `fp16`), **24 ReLU neurons**, **5 submodules**, **two `3×3` convs**, **`15×15` type matrix** |
| Training / learning | **0** hours, **0** gradient steps, **0** optimizers, **0** `.backward()` calls (no machine learning happens; built with AI-assisted coding agents & adversarial audits) |
| `LoopedConvBFS` (Looped ConvNet, inspired by Looped ConvNeXt) | **66** dense params (`24` non-zero, `3` ReLUs, `264 B` fp32): `3×3` cross conv (`9`) + `1×1` 3-ReLU flood (`21`) + 4 shifted `3×3` readouts (`36`). `O(HW)` per loop, bitwise-identical to `394`-param attention: **~12× faster @ 16 CPU threads**, **~52× @ 4 threads**, **~180× @ 1 thread**, **1.3× on GPU** |
| `WorldGraphGNN` (Looped Graph Neural Network) | **19** dense params (`14` non-zero, `3` ReLUs, `76 B` fp32): `adj @ W_msg` + 3 Graph ReLUs + `readout_v`. Dynamic `M×M` warp graph lives in episodic map memory; weights store only the shortest-path algorithm |
| `BattleMLP` | **265** dense params (`105` non-zero, `6` ReLUs, `1.04 KB` fp32): **zero hardcoded move dict** (all **165 Gen 1 moves** read directly from loaded ROM `0x38000` / `0xB0000`), `15×15` `log2` type chart (`2× → +1`, `0.5× → -1`, `0× → -50` → `-40` ReLU penalty), `1.5×` STAB, `0-PP` mask, `<35%` HP Potion gate (unit-tested; unfired since Charmander held 0 Potions) |
| `GoalMuxNet` | **20** dense params (`17` non-zero, `6` ReLUs, `0` extra buffers): binary frontier detector reusing `dw_conv` (`10p`) + 4-tier tile priority suppression (`9p`) + 2-tier world-graph mux (`1p`). Python builds candidate tier masks & retries unreachable tiers; `GoalMuxNet` selects the winning tier via ReLU |
| `ModeGateMLP` | **52** dense params (`30` non-zero, `6` ReLUs): 6 context flags (including any missing HP in the first 24 dialogue taps) handling overworld movement, interaction, dialogue & starter/Pokécenter `YES` confirmation (`mode_fc1/2` + `dir_gate`) |
| Python Exploration Harness + Wrapper | **880** PEP-8 lines (`models/episodic_map.py`) plus PyBoy/WRAM wrapper & runner (`scripts/run_explorer.py`): manages episodic map memory, quest-epoch triggers on bag/party/badge changes, blackout resets, strictly read-only WRAM + ROM move reads (`0x38000`/`0xB0000`, current `9×10` viewport for terrain/NPCs, plus map bounds `H×W`, `wMapConnections`, `wWarpEntries` destinations & battle state, zero raw-pixel vision), and battle-menu `FIGHT`/`ITEM` cursor macros |
| 100-Trial Shifted-RNG Benchmark (`scripts/run_benchmark.py --num-delays 50 --max-steps 20000`, seed `42`) | **`94/100` (`94%`) wins** (`93/100` within `14k`): **Red `47/50 (94%)`** (`min 4,947`, `med 5,901`, `max 14,063`), **Drop-in Blue `47/50 (94%)`** (`min 5,269`, `med 5,815`, `max 12,472`). Exact 6 stalls: `4` Viridian↔Route 2, `1` Viridian City, `1` Oak's Lab |
| 3-Way `BattleMLP` Ablations (`20` canonical starts, `max_steps=20,000`) | `type_chart` zeroed → **`20/20 (100%)`** (Rock resists Normal Scratch & Fire Ember equally; `type_chart` verified across all 15×15 matchups in tests); **`STAB` zeroed → `2/20 (10%)`** (`0/20` within `14k`, load-bearing weight!); `FirstDamagingMoveBaseline` → **`3/20 (15%)`** (`0/20` within `14k`) |
| Default-Seed (`d=0`) Red Run (`fp32` & `844 B fp16`, `2/2` bitwise parity) | **Boulder Badge** at step **`5,701`** (~`30 s` headless CPU, `24/27` maps, `82.6%` of 24 visited maps): starter 332 → Parcel 868 → Pokédex 2,115 → Pewter Gym 4 entries / 3 blackouts (`4,263→4,519`, `5,005→5,159`, `5,200→5,344`) → Entry #4 full-HP win (`5,385→5,701`) |
| Default-Seed (`d=0`) Drop-In Blue Run (same maps/RAM layout, 0 Blue code) | **Boulder Badge** at step **`5,598`** (~`29 s` headless CPU, `24/27` maps, `82.6%` of 24 visited maps): starter 524 → Parcel 1,046 → Pokédex 2,236 → win **5,598** |
| Test Suite | **`160` passing tests** (`pytest -q`, 0 failures, clean on fresh clone without ROMs or `outputs/`) |

---

## Full Production Script & Storyboard

### ACT 1 • COLD OPEN

#### beat_001 (`0:00.0 - 0:13.5`, `13.5s`)
- **Visual:** `[broll]` `01_viridian_fog_flood` (`0.00s → 11.88s` @ `0.88×`) | Badge: `9×10 FOG OF WAR • 0 HARDCODED COORDS`
- **Voice Note:** Warm, curious Peter Whidden opening. Let the glowing fog peel-back hook the viewer naturally.
- **Narration:**
  > Watch this glowing wave peel back the Fog of War across Viridian Forest on a local Game Boy emulator. A tiny neural network is exploring from a 9 by 10 window around Red, with zero hardcoded coordinates and zero training.

#### beat_002 (`0:13.2 - 0:32.7`, `19.5s`)
- **Visual:** `[graphic]` `card_384_overview` (1× unique) | Badge: `422 PARAMS • 844 BYTES FP16 • 0 TRAINING`
- **Voice Note:** Candid, friendly Aussie honesty right up front. Clear beat on '844 bytes in half precision'.
- **Narration:**
  > Up front: this isn't machine learning. No training run, no gradient descent at all. One 422-parameter PyTorch model, 190 non-zero weights, 844 bytes in half precision, handles pathfinding, priority gating, and move scoring, paired with an 880-line Python harness to beat Brock on Pokemon Red and drop-in Blue.

#### beat_003 (`0:32.5 - 0:51.5`, `19.0s`)
- **Visual:** `[graphic]` `card_384_contrast` (1× unique) | Badge: `TWO DIFFERENT PARADIGMS • RL & WSP`
- **Voice Note:** Warm, respectful nod to Peter Whidden's RL work.
- **Narration:**
  > You've probably seen Peter Whidden's classic 2023 video training an AI to play Pokemon with reinforcement learning. His agent spent around 50,000 hours learning from raw pixels with no rules given, which is genuinely hard. This is a narrower trick: writing known algorithms into weights while reading Game Boy memory.

---

### ACT 2 • THE RESEARCH LINEAGE

#### beat_004 (`0:51.2 - 1:07.2`, `16.0s`)
- **Visual:** `[graphic]` `card_384_papers` (1× unique) | Badge: `RESEARCH LINEAGE • 2021-2026`
- **Voice Note:** Conversational, zero bibliography stiffness. Full author names sit cleanly on card_384_papers.
- **Narration:**
  > This grew out of a really cool line of research. RASP and DeepMind's Tracr showed you can compile small programs straight into transformer weights. Then Giannou and colleagues showed looping one shallow block turns a network into a general computer.

#### beat_005 (`1:06.9 - 1:24.9`, `18.0s`)
- **Visual:** `[broll]` `13_conv_vs_transformer_maze` (`0.00s → 6.48s` @ `0.36×`) | Badge: `LOOPEDWSP BLOG & LOOPED CONVNEXT`
- **Voice Note:** Natural, appreciative pacing, lets the graphic card carry the full bibliography.
- **Narration:**
  > More recently, MBZUAI's LoopedWSP research blog used an LLM to write looped weights for long algorithmic tasks with no training, and a December 2026 Johns Hopkins paper by Yang and colleagues explored looped ConvNets for ImageNet, DINO, and image generation. Full links and citations are on screen and below.

#### beat_006 (`1:24.7 - 1:42.2`, `17.5s`)
- **Visual:** `[broll]` `02_reds_house_zero_coord` (`0.00s → 6.65s` @ `0.38×`) | Badge: `BEDROOM 2F • 9×10 LOCAL VIEWPORT`
- **Voice Note:** Curious, relatable 'I got curious' Peter Whidden storytelling voice.
- **Narration:**
  > Reading those, I got curious: what happens if you drop zero-training looped networks into a local copy of 1996 Pokemon Red without feeding them any map coordinates? Starting from a post-intro save in Red's bedroom, everything outside his 9 by 10 view is pitch-black Fog of War.

---

### ACT 3 • 66-PARAM LOOPED CONVNET BFS

#### beat_007 (`1:41.9 - 2:02.9`, `21.0s`)
- **Visual:** `[graphic]` `card_conv_bfs_math` (1× unique) | Badge: `LOOPED CONVNET BFS • 66 PARAMS (24 NZ)`
- **Voice Note:** Intuition-first 3Blue1Brown / Whidden clarity on how 66 weights flood water across a grid.
- **Narration:**
  > Inspired by looped ConvNets, we built a 66-parameter Looped ConvNet called LoopedConvBFS, just 24 non-zero weights. A 3 by 3 cross kernel checks up, down, left, and right, with zero-padding giving us the border for free. Three ReLUs flood water from unexplored frontier tiles, and four shifted 3 by 3 kernels pick the step.

#### beat_008 (`2:02.6 - 2:25.1`, `22.5s`)
- **Visual:** `[broll]` `13_conv_vs_transformer_maze` (`7.00s → 13.75s` @ `0.30×`) | Badge: `O(HW) PER LOOP • 12×-180× FASTER CPU`
- **Voice Note:** Vivid, non-jargon contrast; dry satisfaction on '7 milliseconds versus 69'.
- **Narration:**
  > Instead of every tile attending to every other tile like quadratic attention, a tiny 3 by 3 grid just slides over the map once per loop. You get bitwise-identical paths to a 394-parameter attention block with six times fewer weights: about 12 times faster on 16 CPU threads, 52 times faster on four threads, 180 times faster single-threaded, and 1.3 times faster on GPU.

#### beat_009 (`2:24.9 - 2:37.9`, `13.0s`)
- **Visual:** `[broll]` `02_reds_house_zero_coord` (`7.00s → 13.50s` @ `0.50×`) | Badge: `2F STAIRS → 1F → PALLET TOWN`
- **Voice Note:** Easygoing narration letting the live bedroom escape shine.
- **Narration:**
  > Back in Red's bedroom, that frontier wave pulls him around the furniture, finds the staircase, wanders through the living room downstairs, and steps straight out into Pallet Town, without a single hardcoded coordinate.

#### beat_010 (`2:37.6 - 2:53.6`, `16.0s`)
- **Visual:** `[broll]` `03_oaks_lab_starter_rival` (`0.00s → 6.88s` @ `0.43×`) | Badge: `OAK'S LAB • NEAREST BALL: CHARMANDER`
- **Voice Note:** Dryly funny beat on 'Which turns out to be Charmander, literally the hardest starter in the game for Brock.'
- **Narration:**
  > Inside Oak's Lab, Red simply walks to the nearest unseen Pokeball on the table. Which turns out to be Charmander, literally the hardest starter in the game for Brock. Our Mode Gate's YES neuron confirms the prompt, and Red walks straight into the Rival battle.

---

### ACT 4 • 19-PARAM LOOPED GNN & EPISODIC MAP

#### beat_011 (`2:53.3 - 3:16.3`, `23.0s`)
- **Visual:** `[graphic]` `card_world_graph_gnn` (1× unique) | Badge: `WORLD GRAPH GNN • 19 PARAMS (14 NZ)`
- **Voice Note:** Clear, conversational transition + crystal-clear honesty about WRAM vs the 19 weights.
- **Narration:**
  > Okay, Red can clear one room. How does he get between towns without a hardcoded map table? A 19-parameter Looped Graph Neural Network called WorldGraphGNN. Terrain and NPCs come strictly from Red's current 9 by 10 view, while read-only memory also gives our episodic map buffer the map bounds, connections, and warp destinations. Those 19 weights hold only the shortest-path algorithm.

#### beat_012 (`3:16.1 - 3:33.6`, `17.5s`)
- **Visual:** `[broll]` `04_route1_viridian_parcel` (`0.00s → 7.17s` @ `0.41×`) | Badge: `ROUTE 1 • GOALMUXNET FRONTIER & TIER MUX`
- **Voice Note:** Natural, accurate split between Python tier prep and GoalMuxNet ReLU selection.
- **Narration:**
  > Heading north up Route 1, every 9 by 10 view gets stitched into Red's live Fog-of-War grid. The Python harness builds the candidate goal masks and retries unreachable ones, while a 20-parameter GoalMuxNet spots the frontier and picks the winning priority tier in pure ReLU weights.

#### beat_013 (`3:33.3 - 3:42.8`, `9.5s`)
- **Visual:** `[broll]` `04_route1_viridian_parcel` (`7.40s → 14.43s` @ `0.74×`) | Badge: `VIRIDIAN MART • OAK'S PARCEL`
- **Voice Note:** Light, brisk travel beat.
- **Narration:**
  > Once he hits Viridian City, Red wanders into Viridian Mart, chats with the clerk behind the counter, and picks up Oak's Parcel.

#### beat_014 (`3:42.5 - 4:00.5`, `18.0s`)
- **Visual:** `[broll]` `05_world_graph_return_pokedex` (`0.00s → 7.56s` @ `0.42×`) | Badge: `HARNESS REFRESH + 19-PARAM GNN BACKTRACK`
- **Voice Note:** Engaging guide to the right-hand warp graph, honestly crediting both harness refresh and GNN.
- **Narration:**
  > Now watch the Kanto Warp Graph on the right. The second Oak's Parcel lands in Red's bag, the Python harness refreshes its quest epoch and marks indoor rooms worth revisiting. Then our 19-parameter GNN floods shortest paths across the graph, pulling Red south down Route 1 into Pallet Town.

#### beat_015 (`4:00.3 - 4:11.8`, `11.5s`)
- **Visual:** `[broll]` `05_world_graph_return_pokedex` (`8.00s → 15.48s` @ `0.65×`) | Badge: `OAK'S LAB RETURN • POKEDEX UNLOCKED`
- **Voice Note:** Clean, understated wrap on the backtrack.
- **Narration:**
  > It threads him straight back through Oak's Lab door to drop off the Parcel and grab the Pokedex, hopping town to town via the GNN over warp edges read from memory.

#### beat_016 (`4:11.5 - 4:29.5`, `18.0s`)
- **Visual:** `[broll]` `11_zoom_warp_graph_6buttons` (`0.00s → 13.14s` @ `0.73×`) | Badge: `MODE GATE MLP (52P) + BATTLE MENU MACRO`
- **Voice Note:** Clear, matter-of-fact walkthrough of ModeGateMLP vs the Python battle-menu macro.
- **Narration:**
  > Zooming into the HUD, you see the Fog-of-War map, the live warp graph, and our 52-parameter Mode Gate MLP handling overworld movement, interaction, and dialogue from six flags, including any missing HP in the first 24 taps. Inside battle, a plain Python cursor macro handles the fight and item menus.

---

### ACT 5 • ALL 24 NEURONS IN 422 PARAMS

#### beat_017 (`4:29.2 - 4:46.7`, `17.5s`)
- **Visual:** `[graphic]` `card_384_neuron_circuit` (1× unique) | Badge: `COMPLETE CIRCUIT • 24 RELUS • 422 PARAMS`
- **Voice Note:** Warm wonder at seeing the whole network on one screen.
- **Narration:**
  > Because the whole unified model is only 422 weights, 190 non-zero, you can fit every single neuron onto one screen. Five tiny pieces and 24 ReLU neurons total: three in the ConvNet, three in the GNN, six in BattleMLP, six in GoalMuxNet, and six in the Mode Gate.

#### beat_018 (`4:46.5 - 5:04.5`, `18.0s`)
- **Visual:** `[broll]` `14_live_24_neurons_slowmo` (`0.00s → 15.84s` @ `0.88×`) | Badge: `SLOW MOTION • ALL 24 RELUS FIRING LIVE`
- **Voice Note:** Let the slow-motion live oscilloscope shine.
- **Narration:**
  > And here are all 24 of those ReLU neurons firing in slow motion on real Pokemon Red. First an overworld step lights up the ConvNet and GoalMuxNet, then Oak's Parcel fires the GNN cross-map wave, and finally Brock's battle lights up the 15 by 15 type chart and move neurons.

#### beat_019 (`5:04.2 - 5:27.7`, `23.5s`)
- **Visual:** `[graphic]` `card_384_battle_mlp` (1× unique) | Badge: `BATTLE MLP • 265P • 165 MOVES FROM ROM`
- **Voice Note:** Intuition-first explanation of why log2 makes dual-type stacking effortless.
- **Narration:**
  > Most weights sit inside our 265-parameter BattleMLP, with zero hardcoded move table: all 165 authentic Gen 1 move types, powers, and names are read directly from the loaded Game Boy ROM. 225 weights form one 15 by 15 layer in log-base-2 space: 2x is plus one, half damage is minus one, and 0x immunity is minus fifty, passing through a ReLU for minus forty. Dual types simply add.

#### beat_020 (`5:27.4 - 5:46.4`, `19.0s`)
- **Visual:** `[broll]` `03_oaks_lab_starter_rival` (`7.20s → 14.61s` @ `0.39×`) | Badge: `CYAN OVERWORLD → AMBER BATTLE HANDOFF`
- **Voice Note:** Candid, dryly honest note on the unfired Potion gate.
- **Narration:**
  > The last 40 battle weights run four shared move neurons for 1.5x STAB, move power, and zero-PP masking, plus two neurons for a 35 percent HP Potion gate. That Potion gate is unit-tested, though it never fires here since Charmander never grabs a Potion. Watch the HUD flip cyan to amber as battle starts.

#### beat_021 (`5:46.2 - 6:04.7`, `18.5s`)
- **Visual:** `[broll]` `12_zoom_battle_mlp_matrix` (`0.00s → 14.43s` @ `0.78×`) | Badge: `LIVE 15×15 MATRIX • STAB EMBER (+14.91)`
- **Voice Note:** Friendly, insightful Gen 1 quirk explanation without claiming stat inputs.
- **Narration:**
  > Zooming into Brock's live matrix, Rock and Ground light up gold. BattleMLP doesn't see Pokemon stats, only type, power, and STAB. Both Fire and Normal are resisted by Rock, so that 1.5x STAB nudge puts Ember slightly above Scratch, which in Gen 1 happens to chew right through Brock's tiny Special.

#### beat_022 (`6:04.4 - 6:19.4`, `15.0s`)
- **Visual:** `[broll]` `06_viridian_forest_fog_walk` (`0.00s → 14.40s` @ `0.96×`) | Badge: `VIRIDIAN FOREST • FOG PEEL-BACK & EXIT`
- **Voice Note:** Crisp, visual forest narrative.
- **Narration:**
  > Back in the overworld, here's Viridian Forest under strict 9 by 10 Fog of War. Red wanders into a dead-end tree pocket, uncovers the blockage, and the 66-parameter ConvNet smoothly loops him around the bend and north toward Pewter City.

---

### ACT 6 • PEWTER GYM & 100-TRIAL BENCHMARK

#### beat_023 (`6:19.1 - 6:30.6`, `11.5s`)
- **Visual:** `[broll]` `07_pewter_pokecenter_gym` (`0.00s → 13.57s` @ `1.18×`) | Badge: `PEWTER CITY • POKECENTER → PEWTER GYM`
- **Voice Note:** Honest, natural Pewter City transition.
- **Narration:**
  > In Pewter City, Red explores the unvisited doors around town, steps into the Pokecenter where ModeGateMLP confirms Nurse Joy's heal prompt, and then finds Pewter Gym.

#### beat_024 (`6:30.4 - 6:50.9`, `20.5s`)
- **Visual:** `[broll]` `08_red_vs_brock_victory` (`0.00s → 9.22s` @ `0.45×`) | Badge: `PEWTER GYM • 3 BLACKOUTS → ENTRY #4 WIN`
- **Voice Note:** Dry Peter Whidden delivery on 3 gym blackouts -> full-HP entry #4 rematch (synced 0.00-9.22s before rematch_start=9.40s).
- **Narration:**
  > Charmander doesn't stroll in and beat Brock on try one. Across the first three gym entries it clears the Junior Trainer, levels up, and gets wiped out three times by Brock's Onix. After the third blackout, he wakes up healed in Pewter City and 41 steps later walks straight back in at full HP for entry four.

#### beat_025 (`6:50.6 - 7:16.1`, `25.5s`)
- **Visual:** `[broll]` `08_red_vs_brock_victory` (`9.40s → 18.84s` @ `0.37×`) | Badge: `RED: STEP 5,701 • STAB ABLATION: 2/20`
- **Voice Note:** Starts on exact Entry #4 rematch frame (9.40s -> 18.84s <= 19.00s) through Geodude/Onix KO -> Boulder Badge at step 5,701 + honest 3-way ablation.
- **Narration:**
  > Arriving fresh on entry four, STAB-boosted Ember clears both Geodude and Onix for the Boulder Badge at step 5,701, around 30 seconds of headless CPU compute, uncovering 82.6 percent of the 24 visited maps. Here's the cool ablation across 20 runs: zero out the type chart and it still wins 20 of 20 because Rock resists both Scratch and Ember equally, but zero out STAB and wins collapse to 2 of 20, versus 3 of 20 for always picking the first damaging move.

#### beat_026 (`7:15.8 - 7:34.8`, `19.0s`)
- **Visual:** `[broll]` `09_blue_blind_dropin_journey` (`0.00s → 17.67s` @ `0.93×`) | Badge: `BLIND DROP-IN • POKEMON BLUE (STEP 5,598)`
- **Voice Note:** Modest, honest framing of Blue as a drop-in check.
- **Narration:**
  > Next, a drop-in sanity check on Pokemon Blue, which shares Red's maps and memory layout, with zero Blue-specific code and the exact same 422 frozen weights. From Bedroom 2F, Blue grabs Charmander at 524, picks up Oak's Parcel at 1,046, gets the Pokedex at 2,236, and beats Brock at step 5,598.

#### beat_027 (`7:34.6 - 7:52.6`, `18.0s`)
- **Visual:** `[broll]` `06_viridian_forest_fog_walk` (`15.00s → 17.88s` @ `0.16×`) | Badge: `100-TRIAL BENCHMARK • 94/100 (94%) + 2/2 FP16`
- **Voice Note:** Grounded confidence on 20/20 + 2/2 844-byte fp16.
- **Narration:**
  > To see how reliable this really is beyond one seed, we ran 100 shifted-RNG trials, 50 on Red and 50 on Blue: 47 of 50 wins on Red, 47 of 50 on Blue, 94 out of 100 overall within 20,000 steps, plus 2 of 2 wins in 844-byte float16, bitwise-identical to float32.

#### beat_028 (`7:52.3 - 8:08.8`, `16.5s`)
- **Visual:** `[broll]` `10_red_vs_blue_brock_splitscreen` (`0.00s → 15.84s` @ `0.96×`) | Badge: `CLIMAX • RED (5,701) & BLUE (5,598) • 844 B FP16`
- **Voice Note:** Understated Aussie payoff. Full-screen back-to-back Red -> Blue climax.
- **Narration:**
  > Back to back for the finish: first Pokemon Red clearing Brock in 5,701 steps, then drop-in Pokemon Blue clearing Brock in 5,598 steps, both runs literally driven by the exact same 844 bytes of frozen half-precision weights and both walking out with the Boulder Badge.

---

### ACT 7 • SCOPE, LIMITS & WHAT'S NEXT

#### beat_029 (`8:08.5 - 8:37.0`, `28.5s`)
- **Visual:** `[graphic]` `card_384_honest_verdict` (1× unique) | Badge: `SCOPE & LIMITS • WEIGHTS VS HARNESS`
- **Voice Note:** Clear, matter-of-fact breakdown of weights vs harness, zero spin.
- **Narration:**
  > Before we wrap up, here's the exact split. The 422 weights generalize across arbitrary grids, warp graphs, Gen 1 matchups, and 94 out of 100 shifted-RNG runs on Red and drop-in Blue. What we supplied: read-only memory for the 9 by 10 view, map bounds, connections, warp destinations, ROM move stats, and battle state with no pixels, an 880-line Python harness plus emulator wrapper for episodic map memory, epoch refreshes, tier retries, and battle menus, post-intro saves, and AI-assisted coding.

#### beat_030 (`8:36.8 - 8:55.3`, `18.5s`)
- **Visual:** `[graphic]` `card_384_next` (1× unique) | Badge: `NEXT EXPERIMENT • UNDER 1,000 WEIGHTS?`
- **Voice Note:** Friendly, curious Peter Whidden sign-off.
- **Narration:**
  > All 422 weights, 160 tests, the 162-trial benchmark script, and the live visualizer are open on GitHub if you want to poke around. Next experiment: a tiny Pokeball catching gate, six-Pokemon party switching, and seeing how much deeper into Kanto, past Mt. Moon and Misty toward all eight gyms, fits under 1,000 weights.

---

## References & Citations (For YouTube Description)

1. **Peter Whidden (2023):** *Training AI to Play Pokemon with Reinforcement Learning* (YouTube `https://www.youtube.com/watch?v=DcYLT37ImBY`, [`PWhiddy/PokemonRedExperiments`](https://github.com/PWhiddy/PokemonRedExperiments)).
2. **Gail Weiss, Yoav Goldberg & Eran Yahav (ICML 2021):** *Thinking Like Transformers* (RASP).
3. **David Lindner, János Kramár, Sebastian Farquhar, Matthew Rahtz, Tom McGrath & Vladimir Mikulik (NeurIPS 2023, DeepMind):** *Tracr: Compiled Transformers as a Laboratory for Interpretability*.
4. **Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee & Dimitris Papailiopoulos (ICML 2023):** *Looped Transformers as Programmable Computers*.
5. **Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan & Claude Opus 5.5 (MBZUAI):** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* (research blog: `https://mbzuai-oryx.github.io/LoopedWSP/`, [`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)).
6. **Chaohao Yang, Jin Hong Moon & Anand Bhattad (Johns Hopkins, Dec 2026):** *Looped ConvNeXt*: ImageNet classification, DINO self-supervision & image generation (`https://arxiv.org/abs/2612.37755`, [`LouisCroix/looped-convnext`](https://github.com/LouisCroix/looped-convnext)).

---

## Disclaimer (For YouTube Description)

This video is an independent educational research demonstration and is not affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokémon Company.
No ROM files, BIOS files, or copyrighted game assets are distributed or shared anywhere in this repository or video; all footage was captured locally using legally owned copies on a local Game Boy emulator.
