# Beating Brock in Pokémon Red With 659 Hand-Written Parameters (Zero Training)

**Technical YouTube Script & Production Storyboard**

- **Target Runtime:** `7:52` (`471.7 s` across `36` beats)
- **Spoken Word Count:** `1,150` words (`~146.3 WPM` including breathing pauses)
- **Format:** `1920×1080`, `30 fps`, clean dark-mode `#0D1117` visualizer + motion graphics
- **Voice & Pacing Reference:** Peter Whidden (*Training AI to Play Pokemon with Reinforcement Learning*) × 3Blue1Brown, with dry deadpan restraint. Short spoken sentences (8–16 words), honest admissions of shortcuts, letting the live activations and wavefront animations carry the wonder.
- **Machine-Readable Master:** [`video/script.json`](../video/script.json)

---

## Verified Technical Fact Sheet

| Metric | Verified Value |
|---|---|
| Total dense parameters | **659** (`174` non-zero weights, **`2.57 KB`** in `float32`) |
| Training budget | **0** hours, **0** gradient steps, **0** optimizers, **0** `.backward()` calls |
| Overworld brain (`LoopedBFSTransformer`) | **394** dense params (`69` non-zero, `1.54 KB`), MQA (`d_model=10`, 4 directional heads `UP/DOWN/LEFT/RIGHT`, `d_ff=4`), OOB sink token |
| Synthetic maze generalization | **50/50** random `20×20` obstacle mazes at **100% optimality**, zero fallback pathfinders |
| Full Viridian Forest solve | **`48×34`** map (`1,632` tokens, **133-step optimal path**, 1 single exit goal, **0 breadcrumbs**) in **`23 ms`** on CUDA |
| Battle brain (`BattleMLP`) | **265** dense params (`105` non-zero, `1.04 KB`), `15×15 = 225` Gen 1 type chart in `log2` space (`2x → +1`, `0.5x → -1`, `0x → -50`), `1.5×` STAB, move power, `0-PP` mask, 2-neuron ReLU Potion heal gate (`<35%` HP) |
| Self-audit compression | **38.7×** smaller (`25,506` dense / `1,122` non-zero → `659` dense / `174` non-zero) |
| Map access | Read-only Game Boy WRAM (`wOverworldMap` at `0xC6E8`) |
| Real-ROM Squirtle run | Pallet Town → Oak's Lab → Rival → Oak's Parcel → Viridian Forest → Pewter Gym (Jr. Trainer + Brock) in **`2,900` steps** (`~15 s` headless), **`9/9`** Pewter Gym turns strictly `BUBBLE` (`4×` Water vs Rock/Ground + STAB) |
| Real-ROM Bulbasaur run | Exact same frozen `659` weights (`--starter bulbasaur`): learns `VINE WHIP` at Lv. 13 mid-Pewter Gym, immediately drops `TACKLE`, one-shots Geodude & Onix (**`3,213` steps**) |
| Real-ROM Charmander run (Hard Mode) | Exact same frozen `659` weights (`--starter charmander`): STAB picks resisted `EMBER` (`0.5× × 1.5×`) over `SCRATCH`, hits Brock's low Special (5 Embers on Geodude, 5 on Onix), wins at Lv. 15 with `22/40 HP` left in **`4,096` steps** (`22.8 s` on CUDA) — **all 3 Gen 1 starters beat Brock!** |
| Live obstacle reroute | Injecting walls across real `48×34` Viridian Forest causes the `394`-param BFS wave to reroute across **33 new tiles** onto the outer-east corridor (`133 → 143` steps) in **`23 ms`** |

---

## Visual Asset Manifest

### B-Roll Clips (`outputs/broll/*.mp4`)
1. `01_viridian_slowmo_wave` — Slow-motion 135-iteration BFS wave flooding the full `48×34` Viridian Forest.
2. `02_synthetic_maze_montage` — Random `20×20` obstacle mazes flooding & solving at 100% optimality.
3. `03_pallet_npc_avoidance` — Live Pallet Town routing around the moving NPC girl with live 394-param activations.
4. `04_oaks_lab_and_rival` — Oak's Lab starter selection + Rival battle handoff from cyan overworld attention to amber `BattleMLP`.
5. `05_viridian_forest_walkthrough` — Real full-map Viridian Forest traversal (1 goal, 0 breadcrumbs).
6. `06_squirtle_vs_brock` — Pewter Gym & Brock battle with live `15×15` type chart, `9/9` `BUBBLE` sweep, and Boulder Badge.
7. `07_bulbasaur_oneshot_brock` — Exact same frozen 659 weights with `--starter bulbasaur` learning `VINE WHIP` & one-shotting Geodude and Onix.
8. `08_charmander_hardmode_brock` — Exact same frozen 659 weights with `--starter charmander` beating Brock (Lv. 15, `22/40 HP`, `4,096` steps, STAB `EMBER` over `SCRATCH`).
9. `09_viridian_obstacle_reroute` — Real `48×34` Viridian Forest live obstacle injection showing the 394-param BFS wave jumping across 33 new tiles onto the outer corridor in `23 ms`.

### Motion Graphics (`video/graphics.py`)
1. `card_contrast` — Side-by-side comparison: Peter Whidden RL (`50,000+` hrs, raw pixels) vs This Experiment (`0` hrs, `659` params, `2.57 KB`).
2. `card_papers` — Research lineage: RASP (ICML 2021) → Tracr (NeurIPS 2023) → Looped Transformers (ICML 2023) → LoopedWSP → 659-param Pokémon Red.
3. `card_attention_math` — Animated 4-head `Q·K = -½‖p' - (p+d)‖²` neighbor routing, OOB sink token, and 4-neuron ReLU water flood.
4. `card_audit_before_after` — Self-audit before/after: v1 (`25,506` params, `9×10` crop, 33 breadcrumbs, Turn-0 Tackle bug) → v2 (`659` params, WRAM `0xC6E8`, 1 goal/map).
5. `card_compression` — `38.7×` compression waterfall (`25,506` → `1,122` non-zero → `659` dense / `174` non-zero / `2.57 KB`).
6. `card_honest_verdict` — Radical honesty split: What Generalized 100% vs What Was Supplied.

---

## Full Production Script & Storyboard

### ACT 1 • COLD OPEN (`0:00 – 0:41`)

#### Beat 001 (`0:00 – 0:12`, `12.0s`)
- **Visual:** `[broll]` `01_viridian_slowmo_wave` (`start=0.0s`, `speed=0.85×`) — Badge: `48×34 VIRIDIAN FOREST • 394 PARAMS`
- **Voice Note:** Calm, steady opening. Let the visual breathe for `0.6s` after "out."
- **Narration:**
  > Watch this glowing wave flood the entire Viridian Forest. This is a real 1996 Pokemon Red ROM. A neural network is finding the exact 133-step shortest path out.

#### Beat 002 (`0:12 – 0:22`, `10.0s`)
- **Visual:** `[broll]` `01_viridian_slowmo_wave` (`start=5.0s`, `speed=0.75×`) — Badge: `0 GRADIENT STEPS • 0 OPTIMIZERS`
- **Voice Note:** Pause `0.4s` after "train it?". Crisp, dry cadence on each zero.
- **Narration:**
  > Here is the catch. How long did we train it? Zero hours. Zero gradient steps. No optimizer, and not one call to backward.

#### Beat 003 (`0:22 – 0:41`, `19.0s`)
- **Visual:** `[graphic]` `card_contrast` — Badge: `659 PARAMS • 2.57 KB • 0 TRAINING`
- **Voice Note:** Respectful tone on Peter Whidden. Pause `0.4s` before "659 dense parameters" and `0.4s` before "And it beats Brock."
- **Narration:**
  > You might know Peter Whidden's 2023 video, Training AI to Play Pokemon with Reinforcement Learning — tens of thousands of hours of simulated RL from raw pixels. We tried the opposite. We wrote every weight by hand: 659 dense parameters, 174 non-zero weights, 2.57 kilobytes. And it beats Brock.

---

### ACT 2 • WEIGHT-SPACE PROGRAMMING (`0:41 – 1:36`)

#### Beat 004 (`0:41 – 0:53`, `12.2s`)
- **Visual:** `[broll]` `02_synthetic_maze_montage` (`start=0.0s`, `speed=1.0×`) — Badge: `TRANSFORMERS AS COMPUTERS`
- **Voice Note:** Warm 3Blue1Brown curiosity. Light dry beat on "A weird little computer."
- **Narration:**
  > Most people treat neural nets like black boxes trained on huge datasets. Strip away training, though, and a transformer is just matrix multiplies and ReLUs. A weird little computer.

#### Beat 005 (`0:53 – 1:11`, `17.5s`)
- **Visual:** `[graphic]` `card_papers` — Badge: `RESEARCH LINEAGE • 2021–2025`
- **Voice Note:** Clear pronunciation of Weiss, Goldberg, Yahav, Lindner, Tracr, Giannou.
- **Narration:**
  > This comes from real papers. Weiss, Goldberg, and Yahav introduced RASP in 2021. DeepMind's Lindner and colleagues built Tracr in 2023 to compile RASP into transformer weights. That same year, Giannou and colleagues showed looping one shallow block makes a programmable computer.

#### Beat 006 (`1:11 – 1:26`, `15.8s`)
- **Visual:** `[broll]` `02_synthetic_maze_montage` (`start=3.5s`, `speed=1.0×`) — Badge: `LOOPEDWSP • EXACT NEURAL BFS`
- **Voice Note:** Measured pacing on author names and grid sizes.
- **Narration:**
  > Then Elsayed, Heakl, Shaker, Khan, and Khan published Looped Weight-Space Programming — LoopedWSP. One hand-written looped transformer block ran breadth-first search on 30 by 30, 60 by 60, and 100 by 100 Maze-Hard grids at 100 percent accuracy.

#### Beat 007 (`1:26 – 1:36`, `10.2s`)
- **Visual:** `[broll]` `03_pallet_npc_avoidance` (`start=0.0s`, `speed=1.0×`) — Badge: `REAL 1996 ROM • PYBOY EMULATOR`
- **Voice Note:** Curious lift on the question.
- **Narration:**
  > So we asked a stubborn question. Can a hand-written transformer leave clean synthetic grids behind and actually beat Brock on a real Game Boy emulator?

---

### ACT 3 • ATTENTION AS BREADTH-FIRST SEARCH (`1:36 – 2:45`)

#### Beat 008 (`1:36 – 1:51`, `14.8s`)
- **Visual:** `[broll]` `02_synthetic_maze_montage` (`start=7.0s`, `speed=0.9×`) — Badge: `LOOPED BFS TRANSFORMER • D_MODEL = 10`
- **Voice Note:** Unhurried 3Blue1Brown pacing.
- **Narration:**
  > Start with navigation. Every tile on the map becomes one token in our LoopedBFSTransformer — 400 tokens on a 20 by 20 grid. Each token holds ten numbers: coordinates, walkability, goal flag, and two wave channels.

#### Beat 009 (`1:51 – 2:06`, `14.5s`)
- **Visual:** `[graphic]` `card_attention_math` — Badge: `4-HEAD MQA • Q·K = -½‖p'-(p+d)‖²`
- **Voice Note:** Pause `0.35s` before "Geometry." Keep the math warm and effortless.
- **Narration:**
  > How does self-attention read strictly its four neighbors — Up, Down, Left, and Right? Geometry. Four Multi-Query Attention heads set their query-key dot product to negative half the squared distance to a shifted neighbor.

#### Beat 010 (`2:06 – 2:21`, `15.0s`)
- **Visual:** `[broll]` `02_synthetic_maze_montage` (`start=10.5s`, `speed=0.85×`) — Badge: `OOB SINK TOKEN • EXACT GRID ROUTING`
- **Voice Note:** Crisp, clear delivery.
- **Narration:**
  > The exact neighbor scores zero; every other tile is negative. Scale by 420 and run softmax, and each head snaps 100 percent onto one tile. At map borders, one out-of-bounds sink token catches the beam cleanly.

#### Beat 011 (`2:21 – 2:36`, `15.0s`)
- **Visual:** `[broll]` `01_viridian_slowmo_wave` (`start=1.5s`, `speed=0.9×`) — Badge: `D_FF = 4 RELU FLOOD • SHORTEST PATH`
- **Voice Note:** Smooth, unhurried cadence on the water metaphor.
- **Narration:**
  > Next is a four-neuron ReLU feed-forward layer. Picture pouring water onto the goal. Every loop, walkable tiles touching water get wet, and their age ticks up by one. Stepping toward the oldest neighbor is always shortest.

#### Beat 012 (`2:36 – 2:45`, `9.8s`)
- **Visual:** `[broll]` `02_synthetic_maze_montage` (`start=1.5s`, `speed=1.1×`) — Badge: `50/50 RANDOM 20×20 MAZES • 100% OPTIMAL`
- **Voice Note:** Dry, confident wrap on synthetic mazes.
- **Narration:**
  > Across 50 random 20 by 20 mazes, these 394 frozen parameters hit 50 out of 50 optimal paths. Zero training. Zero fallback pathfinders.

---

### ACT 4 • REAL HARDWARE & THE SELF-AUDIT (`2:45 – 4:13`)

#### Beat 013 (`2:45 – 2:59`, `13.5s`)
- **Visual:** `[broll]` `03_pallet_npc_avoidance` (`start=2.5s`, `speed=1.0×`) — Badge: `LIVE PALLET TOWN • DYNAMIC NPC AVOIDANCE`
- **Voice Note:** Relaxed pacing so viewers can track the live reroute.
- **Narration:**
  > Drop those exact 394 weights into real Pokemon Red. Look at Pallet Town. When this NPC girl steps into Red's way, her tile becomes a wall, and the attention wave reroutes live around her.

#### Beat 014 (`2:59 – 3:09`, `10.2s`)
- **Visual:** `[broll]` `04_oaks_lab_and_rival` (`start=0.0s`, `speed=1.0×`) — Badge: `OAK'S LAB → RIVAL BATTLE HANDOFF`
- **Voice Note:** Natural conversational handoff.
- **Narration:**
  > Red walks into Oak's Lab, picks Squirtle, and hits the Rival battle. Control flips to a second tiny network. We will open that up next.

#### Beat 015 (`3:09 – 3:24`, `14.8s`)
- **Visual:** `[graphic]` `card_audit_before_after` — Badge: `SELF-AUDIT • V1 SHORTCUTS EXPOSED`
- **Voice Note:** Dry, candid self-audit tone.
- **Narration:**
  > First, a confession. Version one beat Brock right away — then we audited our own code and hated it. Version one had 25,506 parameters, a 9 by 10 screen crop, and 33 breadcrumbs through Viridian Forest.

#### Beat 016 (`3:24 – 3:36`, `12.2s`)
- **Visual:** `[broll]` `05_viridian_forest_walkthrough` (`start=0.0s`, `speed=1.0×`) — Badge: `TURN-0 STALE RAM BUG • FIXED`
- **Voice Note:** Deadpan `0.4s` pause before "A water starter punching a rock."
- **Narration:**
  > Thirty-three breadcrumbs is a train track, not navigation. Worse: on Turn 0 against Geodude, stale RAM made Squirtle accidentally use Tackle. A water starter punching a rock.

#### Beat 017 (`3:36 – 3:51`, `14.5s`)
- **Visual:** `[broll]` `05_viridian_forest_walkthrough` (`start=5.0s`, `speed=1.0×`) — Badge: `FULL WRAM MAP • wOverworldMap (0xC6E8)`
- **Voice Note:** Crisp engineering turnaround.
- **Narration:**
  > So we deleted every breadcrumb, fixed Turn-0 battle gating, and cleaned up Potion fallback. Instead of a 9 by 10 crop, we decoded full maps from read-only Game Boy WRAM at wOverworldMap, address 0xC6E8.

#### Beat 018 (`3:51 – 4:04`, `13.8s`)
- **Visual:** `[broll]` `01_viridian_slowmo_wave` (`start=3.0s`, `speed=1.0×`) — Badge: `1,632 TOKENS • 133 STEPS • 23 MS CUDA`
- **Voice Note:** Firm beat on "one single exit goal, zero breadcrumbs."
- **Narration:**
  > Now the entire 48 by 34 Viridian Forest enters the transformer at once — 1,632 tokens, one single exit goal, zero breadcrumbs. It solves the 133-step optimal path in 23 milliseconds on CUDA.

#### Beat 019 (`4:04 – 4:16`, `11.2s`)
- **Visual:** `[broll]` `09_viridian_obstacle_reroute` (`start=0.0s`, `speed=0.94×`) — Badge: `LIVE OBSTACLE INJECTION • 33-TILE REROUTE`
- **Voice Note:** Crisp, triumphant proof beat to close Act 4.
- **Narration:**
  > Still skeptical? Drop walls right across the forest path. In 23 milliseconds, the 394-parameter wave jumps 33 tiles onto the outer corridor. No hidden A-star. No Dijkstra fallback.

---

### ACT 5 • 38.7× COMPRESSION & THE BATTLE BRAIN (`4:13 – 5:28`)

#### Beat 020 (`4:13 – 4:30`, `16.5s`)
- **Visual:** `[graphic]` `card_compression` — Badge: `38.7× COMPRESSION • 25,506 → 659 PARAMS`
- **Voice Note:** Crisp, satisfying cadence on the compression numbers.
- **Narration:**
  > Next, we checked our parameter count. Over 95 percent of those 25,506 weights were zeros — only 1,122 were non-zero. Multi-Query Attention and shared battle weights shrank the model 38.7 times: down to 659 dense parameters, 174 non-zero, 2.57 kilobytes.

#### Beat 021 (`4:30 – 4:40`, `10.5s`)
- **Visual:** `[broll]` `03_pallet_npc_avoidance` (`start=6.0s`, `speed=1.0×`) — Badge: `OVERWORLD BRAIN • 394 PARAMS • 1.54 KB`
- **Voice Note:** Clean, steady pacing.
- **Narration:**
  > That splits neatly in two. The overworld LoopedBFSTransformer is 394 dense parameters — 69 non-zero weights, 1.54 kilobytes — handling every map and moving NPC.

#### Beat 022 (`4:40 – 4:52`, `11.5s`)
- **Visual:** `[broll]` `04_oaks_lab_and_rival` (`start=6.5s`, `speed=1.0×`) — Badge: `BATTLE MLP • 265 PARAMS • 1.04 KB`
- **Voice Note:** Guide the viewer's eyes smoothly to the color shift.
- **Narration:**
  > The remaining 265 dense parameters — 105 non-zero, 1.04 kilobytes — form BattleMLP. Watch the HUD flip from cyan overworld attention to amber battle neurons as combat starts.

#### Beat 023 (`4:52 – 5:03`, `11.2s`)
- **Visual:** `[broll]` `06_squirtle_vs_brock` (`start=0.0s`, `speed=0.9×`) — Badge: `15×15 GEN 1 TYPE CHART • LOG2 SPACE`
- **Voice Note:** 3Blue1Brown clarity — make the `log2` insight click effortlessly.
- **Narration:**
  > How do you fit Pokemon combat into 265 numbers? One 15 by 15 linear layer — 225 weights — stores the entire Gen 1 type chart in log-base-2 space.

#### Beat 024 (`5:03 – 5:18`, `14.8s`)
- **Visual:** `[broll]` `06_squirtle_vs_brock` (`start=5.5s`, `speed=0.85×`) — Badge: `DUAL-TYPE STACKING • +1 + +1 = 4×`
- **Voice Note:** Crisp beats on "+1", "-1", "-50", and "exact 4x damage."
- **Narration:**
  > Super effective is plus one. Half damage is minus one. Immunity is minus fifty. Because logs turn multiplication into addition, a dual Rock-Ground Geodude sums plus one and plus one into plus two — exact 4x damage.

#### Beat 025 (`5:18 – 5:28`, `10.5s`)
- **Visual:** `[broll]` `06_squirtle_vs_brock` (`start=10.0s`, `speed=0.9×`) — Badge: `STAB 1.5× • 0-PP MASK • 35% HP POTION GATE`
- **Voice Note:** Clean finish to Act 5.
- **Narration:**
  > The last 40 weights add 1.5x STAB, move power, a strict zero-PP mask, and a two-neuron ReLU Potion heal gate firing below 35 percent HP.

---

### ACT 6 • PEWTER GYM & ALL THREE STARTERS (`5:31 – 6:59`)

#### Beat 026 (`5:28 – 5:42`, `13.8s`)
- **Visual:** `[broll]` `06_squirtle_vs_brock` (`start=13.5s`, `speed=1.0×`) — Badge: `SQUIRTLE RUN • 2,900 STEPS (~15s HEADLESS)`
- **Voice Note:** Steady momentum as the full run comes together.
- **Narration:**
  > Put both brains together on the real ROM. Pallet Town, Oak's Lab, Rival, Oak's Parcel, Viridian Forest, Pewter Gym — Squirtle clears the Junior Trainer and Brock in 2,900 steps, about 15 seconds headless.

#### Beat 027 (`5:42 – 5:57`, `14.8s`)
- **Visual:** `[broll]` `06_squirtle_vs_brock` (`start=17.5s`, `speed=0.9×`) — Badge: `9/9 BUBBLE TURNS • BOULDER BADGE`
- **Voice Note:** Quiet satisfaction on the final three short sentences.
- **Narration:**
  > Watch the live 15 by 15 chart against Brock. Rock and Ground glow gold; Water spikes to plus two plus STAB. Nine out of nine Pewter Gym turns: strictly Bubble. Geodude drops. Onix drops. Boulder Badge.

#### Beat 028 (`5:57 – 6:07`, `10.2s`)
- **Visual:** `[broll]` `07_bulbasaur_oneshot_brock` (`start=0.0s`, `speed=1.0×`) — Badge: `GENERALIZATION TEST • --starter bulbasaur`
- **Voice Note:** Slight playful challenge.
- **Narration:**
  > Fair skepticism: did we secretly tune these weights for Squirtle? Let's check. Exact same 659 frozen weights. Zero edits. Just one flag: starter bulbasaur.

#### Beat 029 (`6:07 – 6:16`, `8.8s`)
- **Visual:** `[broll]` `07_bulbasaur_oneshot_brock` (`start=5.5s`, `speed=1.0×`) — Badge: `LV. 13 MID-GYM • LEARNS VINE WHIP`
- **Voice Note:** Short, clean setup.
- **Narration:**
  > Bulbasaur grinds into Pewter Gym with Tackle. Then, mid-gym, it hits Level 13 and learns Vine Whip right before Brock.

#### Beat 030 (`6:19 – 6:33`, `13.8s`)
- **Visual:** `[broll]` `07_bulbasaur_oneshot_brock` (`start=8.0s`, `speed=0.85×`) — Badge: `VINE WHIP ONE-SHOT • 3,213 STEPS`
- **Voice Note:** Understated delight on "one-shots both Geodude and Onix."
- **Narration:**
  > Next turn, Grass spikes to plus two. The model drops Tackle on the spot, fires Vine Whip, and one-shots both Geodude and Onix. Boulder Badge in 3,213 steps — same frozen 2.57 kilobytes.

#### Beat 031 (`6:33 – 6:45`, `12.2s`)
- **Visual:** `[broll]` `08_charmander_hardmode_brock` (`start=0.0s`, `speed=0.9×`) — Badge: `CHARMANDER HARD MODE • --starter charmander`
- **Voice Note:** Playful, dry setup on "hard mode?".
- **Narration:**
  > Okay, Water and Grass are 4x against Rock. What about Charmander — hard mode? Same 659 frozen weights. Both Fire and Normal are resisted, so STAB tips the scale to Ember over Scratch.

#### Beat 032 (`6:45 – 6:59`, `13.8s`)
- **Visual:** `[broll]` `08_charmander_hardmode_brock` (`start=6.5s`, `speed=0.85×`) — Badge: `ALL 3 STARTERS CLEAR BROCK • 4,096 STEPS`
- **Voice Note:** Quiet, earned payoff on "All three starters beat Brock on the exact same 659 weights."
- **Narration:**
  > In Gen 1, Ember hits Brock's tiny Special stat. Five Embers melt Geodude, five melt Onix, and Charmander wins with 22 HP left in 4,096 steps. All three starters beat Brock on the exact same 659 weights.

---

### ACT 7 • THE HONEST VERDICT (`6:59 – 7:52`)

#### Beat 033 (`6:59 – 7:09`, `10.5s`)
- **Visual:** `[graphic]` `card_honest_verdict` — Badge: `RADICAL HONESTY • AUDIT SCORECARD`
- **Voice Note:** Grounded, candid engineer voice.
- **Narration:**
  > Before anyone calls this AI solving Pokemon, let's put our cards on the table. There is a clear line between what generalized and what we supplied.

#### Beat 034 (`7:09 – 7:21`, `11.5s`)
- **Visual:** `[broll]` `02_synthetic_maze_montage` (`start=5.0s`, `speed=1.0×`) — Badge: `WHAT GENERALIZED • 100% NAV + BATTLE`
- **Voice Note:** Balanced, factual summary.
- **Narration:**
  > What generalized 100 percent: navigation on any map, any maze, moving NPCs, and every random start — plus battle decisions across every Gen 1 matchup, moveset, and Pokemon.

#### Beat 035 (`7:21 – 7:37`, `16.8s`)
- **Visual:** `[graphic]` `card_contrast` — Badge: `WHAT WAS GIVEN • READ-ONLY RAM + 1 GOAL/MAP`
- **Voice Note:** Thoughtful, respectful bookend back to Peter Whidden.
- **Narration:**
  > What we gave it: clean read-only RAM access and one macro destination coordinate per map. Peter Whidden's RL agent had to learn what a tree is from raw pixels. We bypassed perception, then proved real game logic fits inside 659 hand-written weights.

#### Beat 036 (`7:37 – 7:52`, `14.5s`)
- **Visual:** `[broll]` `01_viridian_slowmo_wave` (`start=4.0s`, `speed=0.7×`) — Badge: `659 PARAMS • 174 NON-ZERO • 0 TRAINING`
- **Voice Note:** Slow, resonant closing beat. Pause `0.5s` before "Next question:".
- **Narration:**
  > 659 dense parameters. 174 non-zero weights. 2.57 kilobytes. Zero training. The whole repo is open, audited, and runs on a laptop in seconds. Next question: how far can hand-written weights go before we actually need a gradient?

---

## References & Citations (For YouTube Description)

1. **Peter Whidden (2023):** *Training AI to Play Pokemon with Reinforcement Learning* — YouTube (`DcYLT37ImBY`) & [`PWhiddy/PokemonRedExperiments`](https://github.com/PWhiddy/PokemonRedExperiments).
2. **Gail Weiss, Yoav Goldberg & Eran Yahav (ICML 2021):** *Thinking Like Transformers* (RASP).
3. **David Lindner, János Kramár, Sebastian Farquhar, Matthew Rahtz, Tom McGrath & Vladimir Mikulik (NeurIPS 2023, Google DeepMind):** *Tracr: Compiled Transformers as a Laboratory for Interpretability*.
4. **Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee & Dimitris Papailiopoulos (ICML 2023):** *Looped Transformers as Programmable Computers*.
5. **Mohamed Elsayed, Ahmed Heakl, Abdelrahman Shaker, Salman Khan & Fahad Shahbaz Khan:** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* ([`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)).
