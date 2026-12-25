# Running Looped Weight-Space Programming on Pokemon Red (659 Parameters, Zero Training)

**Technical YouTube Script & Production Storyboard**

- **Exact Assembled Runtime (with 0.25s cross-dissolves):** `7:44.8` (`464.77 s`, `13,943` frames @ `30 fps`, `36` beats, `93` SRT cues; raw beat sum `474.1 s`)
- **Spoken Word Count:** `1,199` words (`~154.8 WPM` including breathing pauses)
- **Format:** `1920×1080`, `30 fps`, clean dark-mode `#0D1117` visualizer + motion graphics
- **Visual Variety:** `30` distinct visual sources (`20` unique B-roll clips + `10` unique motion graphic cards; every graphic card used once, zero overlapping B-roll timestamp windows)
- **Canonical Wording Lock:** Spoken lines in this document, `beat["text"]`, timed `beat["subtitles"]`, and `outputs/draft_video.srt` match **100% word-for-word** (zero em-dashes, zero drift).
- **Tone & Framing:** Calm, understated, curious engineering tone (no hype, no flexing). Explicitly states up front that no machine learning happens: this is a neat application of Looped Weight-Space Programming using standard PyTorch attention and ReLU layers with hand-written weights, read-only WRAM access, one destination coordinate per map, and basic dialogue/menu taps.
- **Machine-Readable Master:** [`video/script.json`](../video/script.json)

---

## Verified Technical Fact Sheet

| Metric | Verified Value |
|---|---|
| Total dense parameters | **659** (`174` non-zero weights, **`2.57 KB`** in `float32`) |
| Training / learning | **0** hours, **0** gradient steps, **0** optimizers, **0** `.backward()` calls (no learning happens) |
| Overworld brain (`LoopedBFSTransformer`) | **394** dense params (`69` non-zero, `1.54 KB`), MQA (`d_model=10`, 4 directional heads `UP/DOWN/LEFT/RIGHT`, `d_ff=4`), OOB sink token |
| Synthetic maze generalization | **50/50** random `20×20` obstacle mazes + `199`-step winding snake maze at **100% optimality**, zero fallback pathfinders |
| Real-map random starts | **80/80** random walkable starts across real decoded maps (`Pallet Town`, `Viridian City`, `Viridian Forest`, `Pewter City`, `Pewter Gym`) |
| Full Viridian Forest solve | **`48×34`** map (`1,632` tokens, **133-step optimal path**, 1 single exit goal, **0 breadcrumbs**) in **`23 ms`** on CUDA; live wall injection reroutes across **33 new tiles** |
| Battle brain (`BattleMLP`) | **265** dense params (`105` non-zero, `1.04 KB`), `15×15 = 225` Gen 1 type chart in `log2` space (`2x → +1`, `0.5x → -1`, `0x → -50`), `1.5×` STAB, move power, `0-PP` mask, 2-neuron ReLU Potion heal gate (`<35%` HP) |
| Self-audit compression | **38.7×** smaller (`25,506` dense / `1,122` non-zero → `659` dense / `174` non-zero) |
| Emulator interface | Local Game Boy emulator, strictly read-only WRAM (`wOverworldMap` at `0xC6E8`), 1 macro destination coordinate per map, basic dialogue/menu button advancement |
| Squirtle run (frozen 659 weights) | Pallet Town → Oak's Lab → Rival → Oak's Parcel → Viridian Forest → Pewter Gym (Jr. Trainer + Brock) in **`2,900` steps** (`~15 s` headless), **`9/9`** Pewter Gym turns strictly `BUBBLE` (`4×` Water vs Rock/Ground + STAB) |
| Bulbasaur run (same frozen 659 weights) | `--starter bulbasaur`: learns `VINE WHIP` at Lv. 13 mid-Pewter Gym, immediately drops `TACKLE`, one-shots Geodude & Onix (**`3,213` steps**) |
| Charmander run (same frozen 659 weights) | `--starter charmander`: STAB selects resisted `EMBER` (`0.5× × 1.5×`) over `SCRATCH`, beats Geodude (5 Embers) & Onix (5 Embers) at Lv. 15 with `22/40 HP` left (**`4,096` steps**) |

---

## Full Production Script & Storyboard

### ACT 1 • COLD OPEN

#### beat_001 (`0:00.0 - 0:11.5`, `11.5s`)
- **Visual:** `[broll]` `01_viridian_slowmo_wave` (`0.00s → 10.35s` @ `0.90×`) | Badge: `48×34 VIRIDIAN FOREST • 394 PARAMS`
- **Voice Note:** Calm, understated Australian-engineer tone. Let the slow-mo wave carry the visual.
- **Narration:**
  > Watch this wave creep through Viridian Forest on a local Game Boy emulator. A small PyTorch neural network is finding a 133-step shortest path out, with zero training, zero gradients, and no optimizer.

#### beat_002 (`0:11.2 - 0:25.7`, `14.5s`)
- **Visual:** `[broll]` `19_three_starters_triptych` (`0.00s → 5.80s` @ `0.40×`) | Badge: `NOT MACHINE LEARNING • 659 HAND-WRITTEN PARAMS`
- **Voice Note:** Candid, matter-of-fact honesty right up front.
- **Narration:**
  > To be clear up front: this isn't machine learning. No learning happens at all. We wrote algorithms into 659 neural weights, 174 non-zero, 2.57 kilobytes, gave it one goal coordinate per map, and it gets past Brock with all three starters.

#### beat_003 (`0:25.5 - 0:40.5`, `15.0s`)
- **Visual:** `[graphic]` `card_contrast` (1× unique) | Badge: `TWO DIFFERENT PARADIGMS • RL & WSP`
- **Voice Note:** Warm respect for Peter Whidden's RL project.
- **Narration:**
  > Peter Whidden's 2023 video, Training AI to Play Pokemon with Reinforcement Learning, spent tens of thousands of hours learning from raw pixels, which is genuinely hard. This is a narrower trick: compiling known rules into attention and ReLU.

---

### ACT 2 • LOOPED WEIGHT-SPACE PROGRAMMING

#### beat_004 (`0:40.2 - 0:53.2`, `13.0s`)
- **Visual:** `[broll]` `02_synthetic_maze_montage` (`0.00s → 7.80s` @ `0.60×`) | Badge: `WEIGHT-SPACE PROGRAMMING`
- **Voice Note:** Curious, friendly 3Blue1Brown tone.
- **Narration:**
  > We usually treat neural nets as black boxes shaped by gradient descent. Under the hood, though, a transformer is just matrix multiplies and ReLUs, so you can write small programs straight into its weights.

#### beat_005 (`0:52.9 - 1:08.9`, `16.0s`)
- **Visual:** `[graphic]` `card_papers` (1× unique) | Badge: `RESEARCH LINEAGE • 2021-2025`
- **Voice Note:** Credit the researchers clearly and warmly.
- **Narration:**
  > The clever ideas come from real papers. Weiss, Goldberg, and Yahav introduced RASP in 2021. DeepMind's Lindner and colleagues built Tracr in 2023 to compile RASP into weights. Giannou and colleagues showed looping one block makes a programmable computer.

#### beat_006 (`1:08.7 - 1:23.9`, `15.2s`)
- **Visual:** `[broll]` `02_synthetic_maze_montage` (`8.20s → 16.10s` @ `0.52×`) | Badge: `LOOPEDWSP • EXACT NEURAL BFS`
- **Voice Note:** Clear, appreciative tone explaining LoopedWSP.
- **Narration:**
  > Then Elsayed, Heakl, Shaker, Khan, and Khan published Looped Weight-Space Programming, or LoopedWSP: one hand-written looped transformer block running breadth-first search on 30 by 30, 60 by 60, and 100 by 100 Maze-Hard grids at 100 percent accuracy.

#### beat_007 (`1:23.6 - 1:36.4`, `12.8s`)
- **Visual:** `[broll]` `10_reds_house_escape` (`0.00s → 10.88s` @ `0.85×`) | Badge: `RED'S HOUSE 2F → 1F → PALLET TOWN`
- **Voice Note:** Curious, low-key conversational energy.
- **Narration:**
  > I wondered what happens if you drop that maze-solving idea into a local copy of 1996 Pokemon Red. It's a neat little application, starting in Red's bedroom, downstairs, and out the front door.

---

### ACT 3 • HOW ATTENTION BECOMES BFS

#### beat_008 (`1:36.1 - 1:50.6`, `14.5s`)
- **Visual:** `[graphic]` `card_token_anatomy` (1× unique) | Badge: `TOKEN ANATOMY • D_MODEL = 10`
- **Voice Note:** Clear, calm explainer pacing.
- **Narration:**
  > Each map tile becomes one token in our LoopedBFSTransformer, holding ten numbers: coordinates, walkability, a goal flag, and two wave channels. Viridian Forest at 48 by 34 becomes 1,632 tokens plus one out-of-bounds sink.

#### beat_009 (`1:50.4 - 2:06.9`, `16.5s`)
- **Visual:** `[graphic]` `card_attention_math` (1× unique) | Badge: `4-HEAD MQA • Q·K = -0.5 ||p' - (p+d)||^2`
- **Voice Note:** Gentle 3Blue1Brown clarity.
- **Narration:**
  > Four Multi-Query Attention heads look strictly Up, Down, Left, and Right. Each sets its query-key dot product to negative half the squared distance to a shifted neighbor. Scaled by 420, softmax snaps onto one tile, and map borders catch cleanly on the sink.

#### beat_010 (`2:06.6 - 2:22.6`, `16.0s`)
- **Visual:** `[broll]` `20_synthetic_snake_maze` (`0.00s → 15.04s` @ `0.94×`) | Badge: `199-STEP SNAKE MAZE • 50/50 OPTIMAL`
- **Voice Note:** Unhurried explanation while the snake maze fills.
- **Narration:**
  > A four-neuron ReLU layer then floods water from the goal, ticking up each wet tile's age every loop. Even on a winding 199-step snake maze, stepping to the oldest neighbor is optimal: 50 out of 50 random 20 by 20 mazes, zero fallback pathfinders.

#### beat_011 (`2:22.3 - 2:34.3`, `12.0s`)
- **Visual:** `[broll]` `16_zoom_activations_overworld` (`0.00s → 12.00s` @ `1.00×`) | Badge: `LIVE ACTIVATIONS • 394-PARAM CLOSE-UP`
- **Voice Note:** Relaxed, pointing out the live internals.
- **Narration:**
  > Zooming into the 394-parameter activations on Viridian Forest, you can watch the residual vector, the four ReLU neurons, and all four directional heads updating live at every step.

#### beat_012 (`2:34.1 - 2:48.1`, `14.0s`)
- **Visual:** `[broll]` `18_random_start_generalization` (`0.00s → 14.00s` @ `1.00×`) | Badge: `80/80 RANDOM STARTS • REAL MAPS`
- **Voice Note:** Matter-of-fact tone matching the 10-shot montage.
- **Narration:**
  > Because the weights actually run BFS, nothing is memorized. Across 80 random walkable starts on Pallet Town, Viridian City, Viridian Forest, Pewter City, and Pewter Gym, it routes 80 out of 80 from wherever Red lands.

---

### ACT 4 • REAL RAM & THE SELF-AUDIT

#### beat_013 (`2:47.8 - 3:01.3`, `13.5s`)
- **Visual:** `[graphic]` `card_wram_memory_map` (1× unique) | Badge: `READ-ONLY WRAM • wOverworldMap (0xC6E8)`
- **Voice Note:** Transparent engineering tone. On-screen WRAM card carries the exact hex addresses.
- **Narration:**
  > To connect our local Game Boy emulator, we read a small slice of memory: map ID, player position, live NPCs, battle flag, and the full overworld map straight from RAM. Strictly read-only, with zero writes.

#### beat_014 (`3:01.0 - 3:11.5`, `10.5s`)
- **Visual:** `[broll]` `03_pallet_npc_avoidance` (`0.00s → 10.50s` @ `1.00×`) | Badge: `LIVE PALLET TOWN • DYNAMIC NPC AVOIDANCE`
- **Voice Note:** Easygoing narration letting the visual breathe.
- **Narration:**
  > In Pallet Town, when this NPC girl wanders across the path, her sprite turns that tile into a wall, and the attention wave just steps smoothly around her.

#### beat_015 (`3:11.3 - 3:22.1`, `10.8s`)
- **Visual:** `[broll]` `04_oaks_lab_and_rival` (`0.00s → 7.78s` @ `0.72×`) | Badge: `OAK'S LAB → RIVAL BATTLE HANDOFF`
- **Voice Note:** Conversational transition.
- **Narration:**
  > Red walks into Oak's Lab, picks Squirtle, and hits the Rival battle. That switches over to a second small network for combat, which we'll look at next.

#### beat_016 (`3:21.8 - 3:37.0`, `15.2s`)
- **Visual:** `[graphic]` `card_audit_before_after` (1× unique) | Badge: `SELF-AUDIT • V1 SHORTCUTS CLEANED UP`
- **Voice Note:** Dry, self-deprecating honesty.
- **Narration:**
  > First, a confession. Version one beat Brock, and then we audited our own code and winced. It had 25,506 parameters, a 9 by 10 crop, 33 Viridian Forest breadcrumbs, and a Turn-0 stale RAM bug where Squirtle used Tackle on Geodude.

#### beat_017 (`3:36.7 - 3:51.2`, `14.5s`)
- **Visual:** `[broll]` `11_route1_north_run` (`0.00s → 11.89s` @ `0.82×`) | Badge: `ROUTE 1 (36×20) • ONE-WAY LEDGES`
- **Voice Note:** Clean, practical engineering tone.
- **Narration:**
  > Thirty-three breadcrumbs is basically a rail. So we ripped them all out, fixed Turn-0 battle gating and Potion fallback, and moved to full decoded memory maps, starting north up 36 by 20 Route 1 around the one-way ledges.

#### beat_018 (`3:51.0 - 4:00.8`, `9.8s`)
- **Visual:** `[broll]` `12_viridian_city_and_mart` (`0.00s → 9.80s` @ `1.00×`) | Badge: `VIRIDIAN CITY (36×40) • OAK'S PARCEL`
- **Voice Note:** Crisp montage pacing.
- **Narration:**
  > Into full 36 by 40 Viridian City, walking straight to Viridian Mart for Oak's Parcel with just one destination coordinate for the town.

#### beat_019 (`4:00.5 - 4:08.7`, `8.2s`)
- **Visual:** `[broll]` `13_route1_return_pokedex` (`0.00s → 8.20s` @ `1.00×`) | Badge: `ROUTE 1 SOUTH → OAK'S LAB POKEDEX`
- **Voice Note:** Brisk travel beat.
- **Narration:**
  > Then back south down Route 1 and into Oak's Lab to deliver the Parcel and pick up the Pokedex.

#### beat_020 (`4:08.4 - 4:17.6`, `9.2s`)
- **Visual:** `[broll]` `14_route2_and_forest_gate` (`0.00s → 9.20s` @ `1.00×`) | Badge: `ROUTE 2 (72×20) • 1,440 TOKENS`
- **Voice Note:** Clean momentum leading into Viridian Forest.
- **Narration:**
  > North again up tall 72 by 20 Route 2, with 1,440 tiles fed into attention at once, straight into Viridian Forest South Gate.

#### beat_021 (`4:17.4 - 4:30.2`, `12.8s`)
- **Visual:** `[broll]` `05_viridian_forest_walkthrough` (`0.00s → 9.22s` @ `0.72×`) | Badge: `VIRIDIAN FOREST • 1 GOAL • 0 BREADCRUMBS`
- **Voice Note:** Calm, understated factuality.
- **Narration:**
  > Now the entire 48 by 34 Viridian Forest goes in at once: 1,632 tokens, one exit goal, zero breadcrumbs. On CUDA, it solves the 133-step optimal path in about 23 milliseconds.

#### beat_022 (`4:29.9 - 4:42.4`, `12.5s`)
- **Visual:** `[broll]` `09_viridian_obstacle_reroute` (`0.00s → 10.25s` @ `0.82×`) | Badge: `LIVE OBSTACLE TEST • 33-TILE REROUTE`
- **Voice Note:** Quiet, satisfied sanity-check tone.
- **Narration:**
  > To double-check nothing was memorized, we dropped synthetic walls straight across the corridor. Next pass, the wave jumps 33 tiles onto the outer path. No hidden A-star or Dijkstra.

---

### ACT 5 • TIDYING THE ZEROS & THE BATTLE BRAIN

#### beat_023 (`4:42.1 - 4:56.9`, `14.8s`)
- **Visual:** `[graphic]` `card_compression` (1× unique) | Badge: `TIDYING THE ZEROS • 25,506 → 659 PARAMS`
- **Voice Note:** Dry, modest understatement on 'over 95 percent were zeros'.
- **Narration:**
  > In version one's 25,506 weights, over 95 percent were zeros, and only 1,122 did anything. Multi-Query Attention and shared move weights tidied it down 38.7 times: 659 dense parameters, 174 non-zero, 2.57 kilobytes.

#### beat_024 (`4:56.7 - 5:10.9`, `14.2s`)
- **Visual:** `[broll]` `04_oaks_lab_and_rival` (`8.00s → 16.24s` @ `0.58×`) | Badge: `394 OVERWORLD + 265 BATTLE MLP`
- **Voice Note:** Clean breakdown; steady pace.
- **Narration:**
  > That's 394 dense parameters, 69 non-zero and 1.54 kilobytes, for the overworld, and 265 dense parameters, 105 non-zero and 1.04 kilobytes, for BattleMLP. You can watch the HUD flip from cyan to amber when combat starts.

#### beat_025 (`5:10.6 - 5:26.6`, `16.0s`)
- **Visual:** `[graphic]` `card_battle_mlp_diagram` (1× unique) | Badge: `BATTLE MLP • 265 PARAMS • LOG2 TYPE CHART`
- **Voice Note:** Warm 3Blue1Brown clarity.
- **Narration:**
  > 225 of BattleMLP's weights are one 15 by 15 linear layer storing the Gen 1 type chart in log-base-2 space: 2x is plus one, 0.5x is minus one, and immunity is minus fifty. Dual Rock-Ground naturally adds to plus two for 4x damage.

#### beat_026 (`5:26.3 - 5:39.8`, `13.5s`)
- **Visual:** `[broll]` `17_zoom_battle_matrix` (`0.00s → 13.50s` @ `1.00×`) | Badge: `BATTLE MLP CLOSE-UP • 15×15 & RELU GATE`
- **Voice Note:** Let the zoomed pan do the visual work.
- **Narration:**
  > Zooming into the live battle panel, that chart feeds the last 40 weights: 1.5x STAB, move power, a zero-PP mask, and a two-neuron ReLU Potion gate tripping below 35 percent HP.

#### beat_027 (`5:39.6 - 5:49.4`, `9.8s`)
- **Visual:** `[broll]` `15_pewter_city_and_pokecenter` (`0.00s → 9.80s` @ `1.00×`) | Badge: `PEWTER CITY • POKECENTER → PEWTER GYM`
- **Voice Note:** Relaxed bridge into Act 6.
- **Narration:**
  > Out of Viridian Forest and into Pewter City, with a quick stop at the Pokecenter to heal up, and then straight into Pewter Gym.

---

### ACT 6 • PEWTER GYM: ALL THREE STARTERS

#### beat_028 (`5:49.1 - 5:59.6`, `10.5s`)
- **Visual:** `[broll]` `06_squirtle_vs_brock` (`0.00s → 10.50s` @ `1.00×`) | Badge: `SQUIRTLE RUN • 2,900 STEPS (~15s HEADLESS)`
- **Voice Note:** Steady walk-up pacing; ends right before amber BattleMLP flips on at 10.80s.
- **Narration:**
  > First run with Squirtle. Walking from Pallet Town through Viridian Forest and right up to Brock takes 2,900 steps, about 15 seconds headless.

#### beat_029 (`5:59.3 - 6:13.3`, `14.0s`)
- **Visual:** `[broll]` `06_squirtle_vs_brock` (`10.80s → 20.18s` @ `0.67×`) | Badge: `9/9 BUBBLE TURNS • BOULDER BADGE`
- **Voice Note:** Amber 15×15 gold matrix is on screen from frame 0 of this beat (t=10.80s), rolling through Geodude, Onix, and Boulder Badge.
- **Narration:**
  > As soon as Brock starts, Rock and Ground glow gold, and Water jumps to plus two plus STAB. Across all 9 Pewter Gym turns, the model picks Bubble every time. Geodude drops, Onix drops, and that's the Boulder Badge.

#### beat_030 (`6:13.1 - 6:24.3`, `11.2s`)
- **Visual:** `[broll]` `07_bulbasaur_oneshot_brock` (`0.00s → 7.28s` @ `0.65×`) | Badge: `SANITY CHECK • --starter bulbasaur`
- **Voice Note:** Curious, understated test framing; ends at 7.28s right before Bulbasaur's battle starts at 7.47s.
- **Narration:**
  > To check we hadn't tuned anything for Squirtle, we ran starter bulbasaur on the exact same frozen 659 weights. Bulbasaur uses Tackle until Level 13, when it learns Vine Whip.

#### beat_031 (`6:24.0 - 6:34.8`, `10.8s`)
- **Visual:** `[broll]` `07_bulbasaur_oneshot_brock` (`7.50s → 16.36s` @ `0.82×`) | Badge: `VINE WHIP ONE-SHOT • 3,213 STEPS`
- **Voice Note:** Starts right on Bulbasaur's live amber BattleMLP frame (7.50s) through Geodude/Onix one-shots.
- **Narration:**
  > Next fight, Grass jumps to plus two, so it drops Tackle straight away and one-shots both Geodude and Onix: Boulder Badge in 3,213 steps.

#### beat_032 (`6:34.5 - 6:50.7`, `16.2s`)
- **Visual:** `[broll]` `08_charmander_hardmode_brock` (`0.00s → 16.20s` @ `1.00×`) | Badge: `CHARMANDER RUN • LV. 15 • 4,096 STEPS`
- **Voice Note:** Dry, amused Aussie understatement on 'Weirdly enough' and 'It wasn't pretty'.
- **Narration:**
  > Weirdly enough, even Charmander got past Brock on the same weights. It wasn't pretty. Fire and Normal are both resisted, so STAB picked Ember. Five Embers beat Geodude and five beat Onix at Level 15, 22 HP left, in 4,096 steps.

#### beat_033 (`6:50.5 - 7:01.0`, `10.5s`)
- **Visual:** `[broll]` `19_three_starters_triptych` (`6.00s → 15.66s` @ `0.92×`) | Badge: `3/3 STARTERS • SAME FROZEN 659 PARAMS`
- **Voice Note:** Classic modest understatement.
- **Narration:**
  > Side by side: Squirtle, Bulbasaur, and Charmander all clearing Brock on the exact same frozen 2.57 kilobytes. Not bad for a handful of hand-written matrices.

---

### ACT 7 • HONEST LIMITS & WHAT'S NEXT

#### beat_034 (`7:00.7 - 7:16.7`, `16.0s`)
- **Visual:** `[graphic]` `card_honest_verdict` (1× unique) | Badge: `HONEST BOUNDARIES • GENERALIZED VS SUPPLIED`
- **Voice Note:** Candid, balanced, zero spin.
- **Narration:**
  > To be fair, let's be clear about the limits. Pathfinding on any grid, moving NPCs, random starts, and Gen 1 battle picks generalized cleanly. What we supplied: read-only RAM, one goal coordinate per map, basic dialogue and menu taps, and compiled rules.

#### beat_035 (`7:16.4 - 7:31.2`, `14.8s`)
- **Visual:** `[broll]` `05_viridian_forest_walkthrough` (`9.50s → 18.68s` @ `0.62×`) | Badge: `LOOPED WSP IN PRACTICE • ZERO TRAINING`
- **Voice Note:** Warm, grounded reflection.
- **Narration:**
  > Again, this isn't machine learning. Peter Whidden's RL agent learned what a tree is from raw pixels, which is a much harder problem. Ours simply shows Looped Weight-Space Programming running real game logic in PyTorch without training.

#### beat_036 (`7:31.0 - 7:44.8`, `13.8s`)
- **Visual:** `[graphic]` `card_part2_teaser` (1× unique) | Badge: `NEXT EXPERIMENT • UNDER 1,000 PARAMS?`
- **Voice Note:** Friendly, understated sign-off. Gentle pause before 'Next experiment:'.
- **Narration:**
  > 659 dense parameters, 174 non-zero, 2.57 kilobytes, zero training. The code is open if you want to poke around. Next experiment: a tiny Pokeball gate, party switching, and seeing how many gyms fit under 1,000 weights.

---

## References & Citations (For YouTube Description)

1. **Peter Whidden (2023):** *Training AI to Play Pokemon with Reinforcement Learning* (YouTube `DcYLT37ImBY`, [`PWhiddy/PokemonRedExperiments`](https://github.com/PWhiddy/PokemonRedExperiments)).
2. **Gail Weiss, Yoav Goldberg & Eran Yahav (ICML 2021):** *Thinking Like Transformers* (RASP).
3. **David Lindner, János Kramár, Sebastian Farquhar, Matthew Rahtz, Tom McGrath & Vladimir Mikulik (NeurIPS 2023, Google DeepMind):** *Tracr: Compiled Transformers as a Laboratory for Interpretability*.
4. **Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee & Dimitris Papailiopoulos (ICML 2023):** *Looped Transformers as Programmable Computers*.
5. **Mohamed Elsayed, Ahmed Heakl, Abdelrahman Shaker, Salman Khan & Fahad Shahbaz Khan:** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* ([`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)).

---

## Disclaimer (For YouTube Description)

This video is an independent educational research demonstration and is not affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokémon Company.
No ROM files, BIOS files, or copyrighted game assets are distributed or shared anywhere in this repository or video; all footage was captured locally using a legally owned copy on a local Game Boy emulator.
