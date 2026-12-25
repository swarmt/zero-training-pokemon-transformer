# YouTube Title Options & Description (WaveBrain v3: 17 Hand-Tuned Weights / 34 Bytes)

---

## Title Options (Pick One)

1. **Beating Brock in Pokemon Red & Blue With 17 Weights (34 Bytes, Zero Training)**
2. **34 Bytes of Neural Weights and 4.58 KB of RAM Playing Pokemon Red & Blue (Zero Training)**
3. **Treating Every Menu as a Map: A 17-Weight Tropical Value Iteration Network on Pokemon Red & Blue**

*(Option 1 is the cleanest Peter Whidden-style match and pairs cleanly with the `0% TRAINING / 17 WEIGHTS / 34 BYTES • 4.58 KB RAM` thumbnail.)*

---

## Ready-to-Paste YouTube Description

```text
What happens if you treat overworld maps, room graphs, and battle menus as one unified max-plus wave operator, and run it on a local Game Boy emulator with 17 hand-tuned float16 weights (34 bytes) and zero training?

Code, all 17 weights, tracked benchmarks/*.json & live visualizer (MIT License):
https://github.com/swarmt/zero-training-pokemon-transformer
(Repo history: the slug keeps -transformer from our earlier looped-transformer prototype and archived v0.1-422param tag; main evolved to WaveBrain.)

Up front: this is NOT machine learning. Zero gradient training happens here: 0 gradient steps, 0 optimizers, 0 calls to .backward(). It is a hand-written 1,079-line PyTorch Tropical (max-plus) Value Iteration Network (Tamar et al. 2016; Zhang et al. 2018) with 17 hand-tuned nn.Parameter scalars (34 bytes in fp16, 68 bytes in fp32, 0 buffers) and 4,688 bytes (4.58 KB, smaller than the 1989 Game Boy's 8 KB Work RAM) of persistent uint8 recurrent state. Estimated transient scratch during forward() is ~225 KB by grid formula (229,992 B on 72x40; ~293 KB live PyTorch CPU peak including max_pool2d int64 indices; ~10.4 KB / ~12.5 KB on 10x10) and is discarded immediately after each step.

Full disclosure of boundaries (this is NOT raw-pixel RL like Peter Whidden's 2023 video, which learns from raw pixels with RAM-derived rewards over ~50,000 simulated hours and tackles a much harder problem):
- Strictly read-only WRAM + ROM inputs, zero WRAM writes, zero hardcoded coordinates or map IDs, zero battle-menu macros, and zero warp-destination peeking (hide_warp_dest=True; doorways are learned only by crossing them).
- Complete inputs read: map_id, map_dims, connections keys (is_indoor = len(connections) == 0), player_x/y, facing, local 9x10 walkability, visible warps and NPCs (slot IDs + hidden-object flags), dialogue_active, battle/menu flags and cursors, party_count, party_hp_ratio, party_fainted, badges_mask, bag_items, player_types, move_ids, WRAM move PP (0xD02D), and ROM move power/type (0x38000).
- models/wave_brain.py is 1,079 lines: 5 AST-verified zero-If/zero-torch.where helpers (nbr_max, wave, battle_wave, spatial_wave, policy_forward) plus Python perception marshaling, compact uint8 table bookkeeping, state/goal assembly in forward, and structural heuristics (reverse-edge/landing-door inference, outdoor door step-off guess, locked-door cooldown 253->221, pre-stamp story-NPC reset, collinear 2-tile counter talk, 2-step fade wait, party/bag/badges boredom resets, indoor starter YES when party_count==0, fixed table capacities 128/64 and 72x40 clamp, and uncounted constants 0.5*step_cost, 4*step_cost, 5x5/8x8 coarse grid, grid_iters=128, world_iters=12).
- Scope is Pallet Town -> Pewter Gym from post-intro Bedroom 2F saves (MAX_SLOTS=32). Frontier exploration walks to the nearest Pokeball on Oak's table (Charmander), and move_w = [2.0, 1.25] yields 2^(1.25/2) ~ 1.54x effective STAB in fp16 (approximating Gen 1's 1.5x STAB) with no Gen 1 type chart. Built with AI-assisted coding agents and adversarial code audits.

All 17 Hand-Tuned Weights (34 bytes in fp16):
- smell_w: w_base=200.0, w_rematch=250.0
- wave_w: step_cost=0.25, hop_cost=12.0, pass_thresh=24.0
- mem_w: visit_boredom=2.0, surprise_boredom=48.0, pushback_boredom=120.0, npc_boredom=254.0, edge_boredom=18.0, tile_decay_period=12.0, edge_decay_period=48.0, npc_decay_period=96.0
- move_w: w_log2_power=2.0, w_stab=1.25
- policy_w: hp_heal_thresh=0.55, dlg_streak_max=25.0

Held-Out Benchmarks (all JSONs tracked in benchmarks/):
- Suite A (100 held-out RNG-shifted Brock trials, seed=20261225, fp16, hide_warp_dest=True, 25k raw button cap): 99/100 (99.0%, 95% Wilson CI [94.6%, 99.8%]) Boulder Badge wins: Red 50/50 (100.0%, [92.9%, 100.0%], mean wins 12,116.5), Unmodified Blue 49/50 (98.0%, [89.5%, 99.6%], mean wins 13,338.7; 1 timeout on Blue d=1579 hitting 25k cap at Viridian City). Combined mean wins: 12,721.5.
- Suite B (4 d=0 fp32/fp16 button-stream parity checks): bit-exact SHA-256 on Red d=0 (13,839 buttons) and Blue d=0 (11,480 buttons); single-step logit unit test atol=5e-2.
- Suite C (340 leave-one-weight-out ablation runs on the 10 smallest held-out delays per ROM, n=20): 7 statistically significant drops (Fisher's exact p < 0.002: 6 fatal 0/20 + w_stab 11/20), 5 smaller dips (16-18/20, p >= 0.11), 5 staying at 20/20 (npc_decay identical steps; hp_heal_thresh and dlg_streak_max form one coupled gate).
- Suite D (5-point bytes-vs-win-rate frontier: 80 additional runs + 20 shared default): Random+3w (6 B) -> 0/20; No 896 B room graph (3,826 B) -> 0/20; No cross-map 248 B coarse mask (4,474 B, cleared on map change) -> 19/20 (95.0%, +16.4% more steps); Default WaveBrain (4,722 B) -> 20/20 (100%); Bump-Only Walls (4,722 B, 35k cap) -> 0/20 badges (20/20 Starter/Parcel, 14/20 Pokedex, 13/20 Forest/Pewter, 12/20 Gym).
- 100 unseen generated multi-room dungeons (seed_base=5000..5099, fp16 34 B, >=95% tile + 100% room/NPC clear): 100/100 normal (424.4 steps = +30.2% more steps than full-memory BFS 326.0) and 100/100 bump-only (544.4 steps = +35.0% more steps than BFS 403.4), vs random 0/100 and greedy 44/100 & 50/100.

Chapters:
00:00 Cold Open: 16 Emulators, 17 Hand-Tuned Weights, 34 Bytes
00:54 One Max-Plus Wave for Overworld & Room Graphs
02:00 Treating Every Battle Menu as a Small Map
02:49 Held-Out Trials: 99/100 Red & Blue + Leave-One-Out Ablations
03:30 Bytes Frontier, 100 Unseen Dungeons & Full Boundaries

Foundational Papers, Research Blogs, Credits & Inspiration:
- Aviv Tamar, Yi Wu, Garrett Thomas, Sergey Levine & Pieter Abbeel (NeurIPS 2016), "Value Iteration Networks"
- Liwen Zhang, Gregory Naitzat & Lek-Heng Lim (ICML 2018), "Tropical Geometry of Deep Neural Networks"
- Peter Whidden (2023), "Training AI to Play Pokemon with Reinforcement Learning":
  https://www.youtube.com/watch?v=DcYLT37ImBY
  https://github.com/PWhiddy/PokemonRedExperiments
- Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan & Claude Opus 5.5 (MBZUAI), "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning" (research blog):
  https://mbzuai-oryx.github.io/LoopedWSP/
  https://github.com/mbzuai-oryx/LoopedWSP
- Jens Lehmann (2026), "Compiling Known Rules into Compact Neural Agents: Weight-Space Programming on Unseen Games":
  https://arxiv.org/abs/2611.16981
- Chaohao Yang, Jin Hong Moon & Anand Bhattad (Johns Hopkins, Dec 2026), "ConvNets Beat Transformers in Parameter-Matched Looped Vision Models" (Looped ConvNeXt):
  https://arxiv.org/abs/2612.37755
  https://github.com/LouisCroix/looped-convnext
- pret/pokered disassembly (Gen 1 WRAM & ROM symbol definitions):
  https://github.com/pret/pokered

Disclaimer:
This video is an independent educational research demonstration and is not affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokemon Company. No ROM files, BIOS files, savestates, or copyrighted game assets are distributed or shared anywhere in this repository or video; all footage was captured locally using legally owned copies on a local Game Boy emulator.
```
