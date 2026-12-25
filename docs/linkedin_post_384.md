# LinkedIn Post (WaveBrain v3: 17 Hand-Tuned Weights / 34 Bytes)

## Main Post (Exact 2 Sentences)

I wrote a 1,079-line, zero-training PyTorch agent whose Tropical (max-plus) Value Iteration Network uses 17 hand-tuned `float16` weights (`34 bytes`) and `4.58 KB` of persistent `uint8` state (smaller than the 1989 Game Boy's 8 KB Work RAM) to treat overworld maps, room graphs, and battle menus as one unified max-plus wave. Across 100 held-out RNG-shifted trials with zero warp-destination peeking, those 34 bytes beat Brock on 99/100 Pokémon Red and unmodified Pokémon Blue runs (50/50 Red, 49/50 Blue) and clear 100/100 unseen generated multi-room dungeons in `fp16` in both normal and bump-only modes.

---

## First Comment (Technical Breakdown, Disclosures, Citations & Repo)

Code, tracked `benchmarks/*.json` evidence, and all charts (MIT License, no ROMs included):
https://github.com/swarmt/zero-training-pokemon-transformer
*(The repo slug keeps `-transformer` from our earlier looped-transformer prototype and archived `v0.1-422param` tag; `main` evolved to `WaveBrain`.)*

**All 17 hand-tuned weights (`34 bytes` in `fp16`, `68 bytes` in `fp32`, `0` buffers, `0` gradient training, `0` `.backward()`):**
- Smells (2): `w_base=200`, `w_rematch=250`
- Tropical wave costs (3): `step_cost=0.25`, `hop_cost=12`, `pass_thresh=24`
- Integer-tick `uint8` memory dynamics (8): `visit_boredom=2`, `surprise_boredom=48`, `pushback_boredom=120`, `npc_boredom=254`, `edge_boredom=18`, `tile_decay=12`, `edge_decay=48`, `npc_decay=96`
- Battle `4×1` move wave (2): `w_log2_power=2.0`, `w_stab=1.25` (`2^(1.25/2) ≈ 1.54×` `fp16` approximation of Gen 1's `1.5×` STAB, no type chart)
- Policy scalars (2): `hp_heal_thresh=0.55`, `dlg_streak_max=25`

**Footprint & full disclosures:**
- Not machine learning and not raw-pixel RL (Peter Whidden's 2023 RL agent learning from raw pixels with RAM-derived rewards over ~50k simulated hours solves a far harder problem).
- Persistent recurrent state (`WaveMemory.nbytes()`): **`4,688 bytes` (`4.58 KB < 8 KB` 1989 Game Boy WRAM)**; transient forward scratch (`WaveBrain.scratch_nbytes()`): formula estimate `37*(h+2)*(w+2)*elem_bytes` (`~225 KB` in `fp16` on `72×40`, `~293 KB` live PyTorch CPU peak incl. `max_pool2d` `int64` indices; `~10.4 KB`/`~12.5 KB` on `10×10`), discarded after `forward()`.
- `models/wave_brain.py` is `1,079` lines: 5 AST-verified zero-`If`/zero-`torch.where` helpers (`nbr_max`, `wave`, `battle_wave`, `spatial_wave`, `policy_forward`) plus Python perception marshaling (`encode_wave_obs`), compact `uint8` table bookkeeping (`_update_memory`), state/goal assembly in `forward`, and structural heuristics (reverse-edge/landing-door inference, outdoor door step-off guess, locked-door cooldown `253->221`, pre-stamp story-NPC reset, collinear 2-tile counter talk, 2-step fade wait, `party/bag/badges` resets, indoor starter `YES` when `party_count==0`, fixed table capacities `128`/`64` and `72×40` clamp, and uncounted constants `0.5*step_cost`, `4*step_cost`, `5×5`/`8×8` coarse grid, `grid_iters=128`, `world_iters=12`).
- Strictly read-only WRAM + ROM inputs (zero WRAM writes, zero hardcoded coordinates or map IDs, zero warp-destination peeking `hide_warp_dest=True`): reads `map_id`, `map_dims`, `connections` keys (`is_indoor = len(connections) == 0`), `player_x/y`, `facing`, local `9×10` walkability, visible warps/NPCs (slot IDs + hidden flags), `dialogue_active`, battle/menu flags/cursors, `party_count`, `party_hp_ratio`, `party_fainted`, `badges_mask`, `bag_items`, `player_types`, `move_ids`, WRAM move PP (`0xD02D`), and ROM move power/type (`0x38000`). Scope is Pallet Town -> Pewter Gym from post-intro Bedroom 2F saves (`MAX_SLOTS=32`), picking nearest Pokéball Charmander. Built with AI-assisted coding agents and adversarial reviews.

**Key held-out numbers (all JSONs tracked in `benchmarks/`):**
- **Pokémon Red + Unmodified Blue (`100` held-out RNG-shifted trials, `fp16`):** **`99/100` (`99.0%`, 95% Wilson CI `[94.6%, 99.8%]`)** (Red `50/50` `[92.9%, 100.0%]`, Blue `49/50` `[89.5%, 99.6%]`, mean wins `12,721.5` raw buttons, `1` timeout on `Blue d=1579`). Bit-exact `fp32 == fp16` full-episode button-stream SHA-256 parity on `d=0` (`4` checks: Red `13,839`, Blue `11,480`; single-step logit test `atol=5e-2`).
- **17-weight leave-one-weight-out ablation (`340` runs on `10` smallest delays per ROM, `n=20`):** `7` statistically significant drops (Fisher's exact `p < 0.002`: `6` fatal `0/20` + `w_stab 11/20`), `5` smaller dips (`16-18/20`, `p >= 0.11`), `5` staying at `20/20` (`npc_decay` identical steps; `hp_heal_thresh`/`dlg_streak_max` form one coupled gate).
- **Bytes-vs-win-rate frontier (`80` additional runs + `20` shared default):** Random+3w (`6 B`) `0/20`; No `896 B` room graph (`3,826 B`) `0/20`; No cross-map `248 B` coarse mask (`4,474 B`, cleared on map change) `19/20` (`95.0%`, `+16.4%` more steps); Default (`4,722 B`) `20/20`; Bump-only walls (`4,722 B`, `35k` cap) `0/20` badges (`20/20` Starter/Parcel, `14/20` Pokédex, `12/20` Pewter Gym).
- **100 unseen generated multi-room dungeons (`seed_base=5000..5099`, `fp16` `34 B`, `>=95%` tile + `100%` room/NPC clear):** **`100/100` normal (`424.4` steps, `+30.2%` more steps than full-memory BFS `326.0`)** and **`100/100` bump-only (`544.4` steps, `+35.0%` more steps than BFS `403.4`)**, vs `random 0/100` and `greedy 44/100` / `50/100`.

**Foundational works, credits & inspiration:**
- Tamar et al. (NeurIPS 2016), *Value Iteration Networks*
- Zhang, Naitzat & Lim (ICML 2018), *Tropical Geometry of Deep Neural Networks*
- Peter Whidden (2023), *Training AI to Play Pokemon with Reinforcement Learning*: https://www.youtube.com/watch?v=DcYLT37ImBY
- Elsayed, Heakl, Shaker, Khan, Khan & Claude Opus 5.5 (MBZUAI), *Looped Weight-Space Programming* (research blog): https://mbzuai-oryx.github.io/LoopedWSP/
- Jens Lehmann (2026), *Compiling Known Rules into Compact Neural Agents: Weight-Space Programming on Unseen Games*: https://arxiv.org/abs/2611.16981
- Yang, Moon & Bhattad (Johns Hopkins, Dec 2026), *ConvNets Beat Transformers in Parameter-Matched Looped Vision Models*: https://arxiv.org/abs/2612.37755
- `pret/pokered` disassembly for Gen 1 WRAM/ROM symbol definitions: https://github.com/pret/pokered

*(Independent educational research demonstration; not affiliated with Nintendo, Game Freak, or The Pokémon Company. No ROMs, savestates, or game assets distributed.)*
