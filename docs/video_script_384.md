# Beating Brock in Pokemon Red & Blue With 17 Weights (34 Bytes, Zero Training)

**Canonical Technical YouTube Script & Production Storyboard (WaveBrain v3: 17 Hand-Tuned Weights / 34 Bytes `fp16`)**

- **Exact Assembled Runtime (with 0.25s cross-dissolves):** `3:49.5` (`229.53 s`, `6,886` frames @ `30 fps`, `14` beats, `45` SRT cues; raw beat sum `233.0 s`)
- **Spoken Word Count:** `641` words (`~167.6 WPM` including breathing pauses)
- **Tone & Pacing:** Punchy Peter Whidden (`DcYLT37ImBY`) × humble Australian engineer storytelling (~3.8 min, zero bibliography stiffness, zero clickbait).
- **Visual Variety:** `14` distinct visual sources across `14` beats (`9/9` `video/graphics_v2.py` cards `1×` each + `5/5` fresh `WaveBrain v3` `fp16` B-roll clips in `outputs/broll_v2/` `1×` each, zero visual repeats anywhere).
- **Canonical Wording Lock:** Spoken lines in this document, `beat["text"]`, timed `beat["subtitles"]`, and `.srt` match **100% word-for-word** (zero em-dashes, zero drift, zero unsupported glyphs).
- **Machine-Readable Master:** [`video/script_384.json`](../video/script_384.json)

---

## Verified WaveBrain v3 Technical Fact Sheet

| Metric | Verified Value |
|---|---|
| Weights (`models/wave_brain.py`, `1,079` lines) | **17** hand-tuned `nn.Parameter` scalars (**`34 B`** `fp16`, `68 B` `fp32`, `0` buffers, `requires_grad=False`, `0` gradient training, `0` `.backward()`) |
| Persistent recurrent state (`WaveMemory.nbytes()`) | **`4,688 B`** (**`4.58 KB < 8 KB` 1989 GB WRAM**; `4,722 B` total with `fp16` weights) |
| Transient forward scratch (`WaveBrain.scratch_nbytes()`) | **`229,992 B`** (`~225 KB` grid formula on `72×40`; **`299,552 B` / `~293 KB`** live PyTorch CPU peak incl. `max_pool2d` `int64` indices; `~10.4 KB`/`~12.5 KB` on `10×10`; discarded after `forward()`) |
| Suite A: 100 held-out RNG-shifted Brock trials (`hide_warp_dest=True`, `fp16`) | **`99/100`** (`99.0%`, 95% Wilson CI `[94.6%, 99.8%]`): **Red `50/50`** (`100.0%`, `[92.9%, 100.0%]`, mean wins `12,116.5`), **Unmodified Blue `49/50`** (`98.0%`, `[89.5%, 99.6%]`, mean wins `13,338.7`, `1` timeout `Blue d=1579` hitting 25k cap at Viridian City) |
| Suite B: `fp32` vs `fp16` button-stream parity on `d=0` (`4` checks) | Bit-exact SHA-256: Red `d=0` **`13,839`** buttons (`1e8ed4835fb07557...`), Blue `d=0` **`11,480`** buttons (`c005ad1697799005...`); unit-test logit parity `atol=5e-2` |
| Suite C: 17-weight leave-one-weight-out ablation (`340` runs, `n=20`) | **7 statistically significant (`p < 0.002`):** 6 fatal (`0/20`) + `w_stab` (`11/20`); **5 smaller dips (`16-18/20`, `p >= 0.11`)**; **5 at `20/20`** |
| Suite D: 5-point bytes-vs-win-rate frontier (`80` additional + `20` shared default) | Random+3w (`6 B`) `0/20`; No `896 B` room graph (`3,826 B`) `0/20`; No cross-map `248 B` coarse (`4,474 B`) **`19/20` (`95.0%`, `+16.4%` steps)**; Default (`4,722 B`) **`20/20`**; Bump-only (`4,722 B`, `35k` cap) `0/20` badges (`12/20` Pewter Gym) |
| 100 unseen generated multi-room dungeons (`seed_base=5000..5099`, `fp16` `34 B`, `>=95%` tile + `100%` room/NPC clear) | **`100/100` normal** (`424.4` steps = `+30.2%` vs full-memory BFS `326.0`) & **`100/100` bump-only** (`544.4` steps = `+35.0%` vs BFS `403.4`), vs `random 0/100`, `greedy 44/100` & `50/100` |

---

## Full Production Script & Storyboard

### ACT 1 • COLD OPEN

#### beat_001 (`0:00.0 - 0:12.5`, `12.5s`)
- **Visual:** `[broll]` `01_wave_race16_parallel` (`0.00s → 12.50s` @ `1.00×`) | Badge: `16 PARALLEL EMULATORS • 0 TRAINING • 0 HARDCODED COORDS`
- **Voice Note:** Warm, curious Peter Whidden hook over the 4x4 16-screen parallel race mosaic.
- **Narration:**
  > Sixteen local Game Boy emulators racing at once: eight Pokemon Red, eight unmodified Pokemon Blue, all exploring from Bedroom 2F with zero hardcoded coordinates, zero warp-destination peeking, and zero training.

#### beat_002 (`0:12.2 - 0:30.2`, `18.0s`)
- **Visual:** `[graphic]` `card_384_overview` (1× unique) | Badge: `17 HAND-TUNED WEIGHTS (34 B) • 4.58 KB STATE • 99/100`
- **Voice Note:** Understated Aussie matter-of-factness on '34 bytes' and '99 times out of 100'.
- **Narration:**
  > Up front: this isn't machine learning. There are just 17 hand-tuned float16 weights, 34 bytes, inside a 1,079-line PyTorch agent with 4.58 kilobytes of persistent uint8 state, smaller than a 1989 Game Boy's 8-kilobyte Work RAM. On 100 held-out runs, it beats Brock 99 times out of 100.

#### beat_003 (`0:30.0 - 0:46.5`, `16.5s`)
- **Visual:** `[graphic]` `card_384_contrast` (1× unique) | Badge: `RAW-PIXEL RL VS 17-WEIGHT TROPICAL VIN`
- **Voice Note:** Warm, genuine respect for Peter Whidden's RL work.
- **Narration:**
  > Peter Whidden's classic 2023 video trained an RL agent on Pokemon Red from raw pixels with RAM-derived rewards for around 50,000 hours, which is genuinely hard. This is a completely different trick: hand-compiling a tiny Tropical Value Iteration Network while reading structured Game Boy memory.

---

### ACT 2 • ONE MAX-PLUS WAVE FOR EVERYTHING

#### beat_004 (`0:46.2 - 1:02.2`, `16.0s`)
- **Visual:** `[graphic]` `card_384_papers` (1× unique) | Badge: `LINEAGE • VIN 2016 → TROPICAL → LOOPEDWSP`
- **Voice Note:** Conversational, zero bibliography stiffness; graphic card displays full citations.
- **Narration:**
  > The math builds on Value Iteration Networks from Tamar et al. in 2016 and tropical geometry from Zhang et al. in 2018, alongside MBZUAI's LoopedWSP research blog, Jens Lehmann, and Yang et al.'s Looped ConvNeXt paper. Full citations are on screen and below.

#### beat_005 (`1:01.9 - 1:17.9`, `16.0s`)
- **Visual:** `[graphic]` `card_conv_bfs_math` (1× unique) | Badge: `MAX-PLUS WAVE() • 0 CONV PARAMS • 1 STEP COST`
- **Voice Note:** Clear, visual 3Blue1Brown / Whidden intuition.
- **Narration:**
  > The fun idea: treat every map and battle menu as a small grid, and run the same max-plus wave over it. Two 1D max-pools check the four neighbors, subtracting one step-cost weight each loop, flooding three smells so Red climbs uphill.

#### beat_006 (`1:17.7 - 1:33.2`, `15.5s`)
- **Visual:** `[broll]` `02_wave_overworld_pallet_forest` (`0.00s → 15.19s` @ `0.98×`) | Badge: `TROPICAL SCENT WAVE + UINT8 INTEGER DECAY`
- **Voice Note:** Easygoing narration letting the live scent wave and boredom map shine.
- **Narration:**
  > Watch the wave live through Pallet Town and Viridian Forest. Every tile stores one uint8 byte of boredom decaying on integer periods so float16 sub-ULP rounding never freezes decay. Unexpected bumps and NPC pushbacks spike prediction-error boredom, nudging Red smoothly around obstacles.

#### beat_007 (`1:32.9 - 1:47.4`, `14.5s`)
- **Visual:** `[graphic]` `card_world_graph_gnn` (1× unique) | Badge: `ZERO WARP-DEST PEEKING • PALLET → PEWTER GYM`
- **Voice Note:** Crisp emphasis on structural destination-blindness.
- **Narration:**
  > Between rooms, we never peek at warp destination IDs in RAM. Visible doors smell unexplored until Red crosses them, logging edges into our 4.58-kilobyte state where a matching max-plus scatter-reduce wave routes from Pallet Town to Pewter Gym.

---

### ACT 3 • EVERY MENU IS A SMALL MAP

#### beat_008 (`1:47.1 - 2:04.6`, `17.5s`)
- **Visual:** `[graphic]` `card_384_battle_mlp` (1× unique) | Badge: `2×2 MAIN MENU + 4×1 MOVE WAVE • NO MACROS`
- **Voice Note:** Playful Peter Whidden enthusiasm on 'My favorite trick'.
- **Narration:**
  > My favorite trick: battle menus run the exact same wave, with zero cursor macros and zero Gen 1 type chart. Main menu is a 2 by 2 grid with a source on Fight. Move menu is a 4 by 1 grid seeded by two weights: log2 power and 1.25 for STAB.

#### beat_009 (`2:04.4 - 2:17.9`, `13.5s`)
- **Visual:** `[broll]` `03_wave_battle_4x1_menu` (`0.00s → 13.23s` @ `0.98×`) | Badge: `LIVE 4×1 MOVE WAVE • ~1.54× STAB → EMBER`
- **Voice Note:** Dryly amused note on picking Charmander and 1.54x fp16 STAB.
- **Narration:**
  > All 165 move powers and types come straight from the loaded ROM at 0x38000, zero hardcoded move dict. Red picks the nearest Pokeball on Oak's table, Charmander, and 1.25 gives roughly 1.54x effective STAB in float16, pulling the cursor straight to Ember.

#### beat_010 (`2:17.6 - 2:33.1`, `15.5s`)
- **Visual:** `[broll]` `04_wave_blackout_smell3_comeback` (`0.00s → 15.19s` @ `0.98×`) | Badge: `BLACKOUT → PALLET TOWN → SMELL 3 REMATCH (W=250)`
- **Voice Note:** Classic Whidden deadpan comeback beat.
- **Narration:**
  > Charmander doesn't sweep Brock on entry one. After blacking out in Pewter Gym, he wakes up healed back in Pallet Town, and our rematch smell lights up the lost gym at weight 250, pulling Red all the way back north for the Boulder Badge.

---

### ACT 4 • HELD-OUT TRIALS & ABLATIONS

#### beat_011 (`2:32.8 - 2:50.3`, `17.5s`)
- **Visual:** `[graphic]` `card_384_neuron_circuit` (1× unique) | Badge: `LEAVE-ONE-OUT ABLATION (n=20) • 7 SIGNIFICANT (p<0.002)`
- **Voice Note:** Clean, authoritative walk through the 340-run leave-one-out ablation.
- **Narration:**
  > Every weight is tested with leave-one-out ablations across 20 held-out trials, with bit-exact float32 to float16 button parity on seed zero. Six drop wins to zero, removing STAB drops it to 11 of 20, five more dip to 16 to 18, and five stay at 20.

#### beat_012 (`2:50.1 - 3:05.6`, `15.5s`)
- **Visual:** `[broll]` `05_wave_red_then_blue_fullscreen` (`0.00s → 15.19s` @ `0.98×`) | Badge: `99/100 HELD-OUT • RED 50/50 • UNMODIFIED BLUE 49/50`
- **Voice Note:** Understated Aussie payoff on 99/100 held-out wins.
- **Narration:**
  > Back to back in full screen: Red clearing Brock in 13,839 raw buttons, then unmodified Blue in 11,480 buttons on the same 34 bytes. Across 100 held-out trials: Red 50 of 50, Blue 49 of 50, 99 of 100 overall, with one 25k-step timeout on Blue seed 1579.

---

### ACT 5 • FRONTIER, DUNGEONS & BOUNDARIES

#### beat_013 (`3:05.3 - 3:29.3`, `24.0s`)
- **Visual:** `[graphic]` `card_wave_disclosures` (1× unique) | Badge: `BYTES FRONTIER + 100 UNSEEN DUNGEONS (FP16 34 B)`
- **Voice Note:** Sharp, candid walkthrough of the 5-point frontier and 100 unseen dungeons in fp16.
- **Narration:**
  > On the bytes frontier, removing the 896-byte room graph drops wins to zero, while clearing cross-map fog still wins 19 of 20 at 16 percent more steps. Bump-only walls win zero of 20 Pokemon badges at a 35k cap, reaching Pewter Gym 12 times. On 100 unseen generated dungeons in float16, both normal and bump-only clear 100 of 100, taking 30 to 35 percent more steps than full-memory BFS.

#### beat_014 (`3:29.0 - 3:49.5`, `20.5s`)
- **Visual:** `[graphic]` `card_384_next` (1× unique) | Badge: `FULL DISCLOSURE • 1,079 LINES • BENCHMARKS ON GITHUB`
- **Voice Note:** Grounded, DeepMind-grade closing sign-off.
- **Narration:**
  > Clear boundaries: the full wave brain file is 1,079 lines including Python perception marshaling, uint8 bookkeeping, and structural heuristics, estimated forward scratch is 225 kilobytes on 72 by 40 maps, and read-only WRAM supplies local 9 by 10 walkability, dims, connections, and progress resets. All 17 weights, charts, and tracked benchmarks are on GitHub.

---

## References, Credits & Citations (For YouTube Description)

1. **Aviv Tamar, Yi Wu, Garrett Thomas, Sergey Levine & Pieter Abbeel (NeurIPS 2016):** *Value Iteration Networks*.
2. **Liwen Zhang, Gregory Naitzat & Lek-Heng Lim (ICML 2018):** *Tropical Geometry of Deep Neural Networks*.
3. **Peter Whidden (2023):** *Training AI to Play Pokemon with Reinforcement Learning* (YouTube `https://www.youtube.com/watch?v=DcYLT37ImBY`, [`PWhiddy/PokemonRedExperiments`](https://github.com/PWhiddy/PokemonRedExperiments)).
4. **Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan & Claude Opus 5.5 (MBZUAI):** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* (research blog: `https://mbzuai-oryx.github.io/LoopedWSP/`, [`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)).
5. **Jens Lehmann (2026):** *Compiling Known Rules into Compact Neural Agents: Weight-Space Programming on Unseen Games* (`https://arxiv.org/abs/2611.16981`).
6. **Chaohao Yang, Jin Hong Moon & Anand Bhattad (Johns Hopkins, Dec 2026):** *ConvNets Beat Transformers in Parameter-Matched Looped Vision Models* (Looped ConvNeXt: `https://arxiv.org/abs/2612.37755`, [`LouisCroix/looped-convnext`](https://github.com/LouisCroix/looped-convnext)).
7. **`pret/pokered`:** Gen 1 WRAM and ROM address definitions (`https://github.com/pret/pokered`).

---

## Disclaimer (For YouTube Description)

This video is an independent educational research demonstration and is not affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokémon Company.
No ROM files, BIOS files, savestates, or copyrighted game assets are distributed or shared anywhere in this repository or video; all footage was captured locally using legally owned copies on a local Game Boy emulator.
