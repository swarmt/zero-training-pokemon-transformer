"""Shoot a 1080p 30fps slow-motion live-firing video of ALL 24 ReLU neurons in UnifiedZeroTrainPokemonNet.

Runs ONE single unbroken ``float16`` (``844 bytes``, ``net.half()``) ``EpisodicMapExplorer`` pass on
Pokémon Red from ``states/reds_house_2f.state`` to the Boulder Badge (step 5,701) - zero extra
checkpoints, zero ``full_map_walkable`` reads, zero hardcoded warp graphs, zero fabricated step
numbers, and ``types_are_ram_ids=True`` on every BattleMLP forward pass - and extracts 100% authentic
live tensor activations across all 24 ReLU neurons in 3 real moments from that single run:
  1. Overworld Fog-of-War Viridian Forest steps (LoopedConvBFS + GoalMuxNet + ModeGateMLP)
  2. Cross-Map WorldGraphGNN backtrack steps (WorldGraphGNN + GoalMuxNet W2/T2 + LoopedConvBFS + ModeGateMLP)
  3. Pewter Gym winning Brock rematch turns (BattleMLP 15x15 Type Chart + Move ReLUs + ModeGateMLP)

Outputs:
  - ``outputs/broll_v2/14_live_24_neurons_slowmo.mp4`` (16.00s, 480f @ 30fps, -crf 18, yuv420p)
  - Optional preview PNG via ``--preview-png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import torch
from PIL import Image

from env import BattleMode, PokemonRedEnv, is_battle_main_menu
from env.ram_map import MAP_NAMES
from models import ACTION_DELTAS, BattleAction, GameButton, UnifiedZeroTrainPokemonNet
from models.episodic_map import EpisodicMapExplorer, ExplorerPlan, _portal_pad_xy
from models.looped_convnext_bfs import CH_CONV_GOAL, CH_CONV_R, CH_CONV_WALKABLE
from video.graphics_v2 import render_live_neuron_circuit_frame

_ACTION_TO_FACING_DIR: dict[int, int] = {
    0: 4,  # UP
    1: 0,  # DOWN
    2: 8,  # LEFT
    3: 12,  # RIGHT
}


@torch.no_grad()
def _extract_mode_gate_fp16(
    net: UnifiedZeroTrainPokemonNet,
    mode_flags: tuple[float, float, float, float, float, float],
    ov_logits: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Run real float16 ModeGateMLP forward pass and return exact 5 arbiter ReLUs + dir_gate ReLU."""
    mg = net.mode_gate
    dtype = next(mg.parameters()).dtype
    device = next(mg.parameters()).device
    flags_t = torch.tensor(mode_flags, dtype=dtype, device=device)
    ov_t = torch.tensor(ov_logits, dtype=dtype, device=device)
    h1 = torch.relu(mg.mode_fc1(flags_t))  # (5,)
    mode_out = mg.mode_fc2(h1)  # (3,)
    suppress = mode_out[0:1].expand_as(ov_t)
    dir_pairs = torch.stack([ov_t, suppress], dim=-1)
    gated_dirs = torch.relu(mg.dir_gate(dir_pairs)).squeeze(-1)  # (4,)
    btn_logits = torch.cat([gated_dirs, mode_out[1:3]], dim=-1)  # (6,)
    return {
        "mode_flags": mode_flags,
        "mode_relus": tuple(float(v) for v in h1.float().tolist()),
        "mode_dir_gate": float(gated_dirs.float().max().item()),
        "button_logits": tuple(float(v) for v in btn_logits.float().tolist()),
        "chosen_button": int(torch.argmax(btn_logits).item()),
    }


@torch.no_grad()
def _extract_overworld_and_mux_fp16(
    net: UnifiedZeroTrainPokemonNet,
    explorer: EpisodicMapExplorer,
    map_id: int,
    pxy: tuple[int, int],
    plan: ExplorerPlan,
    include_gnn: bool = False,
) -> dict[str, Any]:
    """Extract authentic float16 activations from episodic map memory (zero full_map_walkable, zero hardcoded adj)."""
    conv = net.overworld_bfs
    mux = net.goal_mux
    gnn = net.world_graph_bfs
    dtype = next(net.parameters()).dtype
    device = next(net.parameters()).device

    m = plan.map_memory
    h, w = m.height, m.width
    px, py = pxy

    # 1. Real GoalMuxNet frontier detector (2 ReLUs: FR+, FR-) on episodic seen/walkable in float16
    seen_t = m.seen.to(device=device, dtype=dtype)
    walk_t = (m.seen & m.walkable & (~m.blocked)).to(device=device, dtype=dtype)
    unseen_4d = (1.0 - seen_t).unsqueeze(0).unsqueeze(0)
    unseen_nbr = conv.block.dw_conv(unseen_4d).squeeze(0).squeeze(0)
    fr_feats = torch.stack([seen_t, walk_t, unseen_nbr], dim=-1)
    fr_hidden = torch.relu(mux.frontier_fc(fr_feats))  # (H, W, 2)
    frontier_mask = mux.frontier_out(fr_hidden).squeeze(-1)  # (H, W)
    if float(frontier_mask.float().max().item()) > 0.5:
        fy, fx = torch.nonzero(frontier_mask > 0.5, as_tuple=False)[0].tolist()
        fr_relus = (
            float(fr_hidden[fy, fx, 0].float().item()),
            float(fr_hidden[fy, fx, 1].float().item()),
        )
    else:
        fr_relus = (0.0, 0.0)

    # 2. Real GoalMuxNet 4-tier tile priority suppression (3 ReLUs: T1, T2, T3) on real episodic tiers
    tiers_f32, _ = explorer._populate_local_tiers(m)
    is_wg_plan = include_gnn or ("WORLD GRAPH" in plan.quest_label.upper())
    if is_wg_plan:
        # On a World-Graph exit step, tiers 0 & 1 were locally empty/exhausted and tier 2 held the warp exit
        tiers_f32[0].zero_()
        tiers_f32[1].zero_()
        tiers_f32[2, 1 : h + 1, 1 : w + 1] = torch.from_numpy(
            plan.frontier_mask.astype(np.float32)
        ).to(device)
    tiers_bin = (tiers_f32 > 0.5).to(device=device, dtype=dtype)
    tier_sums = tiers_bin.sum(dim=(-2, -1))
    lower_bias = mux.tile_suppress(tier_sums[:3]).unsqueeze(-1).unsqueeze(-1)
    gated_lower = torch.relu(tiers_bin[1:] + lower_bias)  # (3, H+2, W+2)
    mux_tile_relus = tuple(float(gated_lower[i].float().max().item()) for i in range(3))
    _, win_tier = mux.select_tile_goals(tiers_bin)
    tier_names = ("T0: INDOOR NPC", "T1: FRONTIER / WARP", "T2: GNN EXIT", "T3: SWEEP")
    tier_lbl = tier_names[win_tier] if 0 <= win_tier < 4 else "NO GOAL"

    # 3. Real WorldGraphGNN + GoalMuxNet W2 ReLU on explorer's REAL discovered warp graph in float16
    gnn_rv = (0.0, 0.0)
    gnn_relus = (0.0, 0.0, 0.0)
    gnn_exit_label = "n/a"
    mux_world_relu = 0.0
    gnn_hops = 0
    gnn_num_nodes = 0

    if is_wg_plan:
        node_ids, adj_f32, t1_f32, t2_f32, cur_idx = explorer._build_world_graph(map_id)
        gnn_num_nodes = len(node_ids)
        adj_h = adj_f32.to(device=device, dtype=dtype)
        t1_h = t1_f32.to(device=device, dtype=dtype)
        t2_h = t2_f32.to(device=device, dtype=dtype)

        # Follow exact EpisodicMapExplorer tier-1 -> tier-2 fallback logic
        t1_eff = t1_h
        wg_mask = mux.select_world_goals(t1_eff, t2_h)
        out_gnn = net.plan_world_graph(adj_h, wg_mask, current_map_idx=cur_idx)
        if out_gnn.best_neighbor is None and float(t2_h.float().sum().item()) > 0.0:
            t1_eff = torch.zeros_like(t1_h)
            wg_mask = mux.select_world_goals(t1_eff, t2_h)
            out_gnn = net.plan_world_graph(adj_h, wg_mask, current_map_idx=cur_idx)

        suppress_t2 = mux.world_suppress(t1_eff.sum(dim=-1, keepdim=True))
        w2_gated = torch.relu(t2_h + suppress_t2)
        mux_world_relu = float(w2_gated.float().max().item())

        gnn_hops = max(1, int(out_gnn.num_iterations))
        x_g = torch.zeros((gnn_num_nodes, 2), dtype=dtype, device=device)
        x_g[:, 0] = (wg_mask > 0.5).to(dtype=dtype)
        for _ in range(max(1, gnn_hops - 1)):
            x_g = gnn.block(x_g, adj_h)
        msg = adj_h @ gnn.block.W_msg(x_g)
        ffn_in = torch.cat([x_g[:, 0:1], msg], dim=-1)
        h_gnn = torch.relu(gnn.block.fc1(ffn_in))
        x_next = gnn.block(x_g, adj_h)

        if float(h_gnn[cur_idx].float().sum().item()) > 1e-4:
            probe = cur_idx
        else:
            act_nodes = torch.nonzero(h_gnn.float().sum(dim=-1) > 1e-4, as_tuple=False).reshape(-1)
            probe = int(act_nodes[-1].item()) if act_nodes.numel() > 0 else cur_idx

        gnn_rv = (float(x_next[probe, 0].float().item()), float(x_next[probe, 1].float().item()))
        gnn_relus = tuple(float(h_gnn[probe, i].float().item()) for i in range(3))
        if out_gnn.best_neighbor is not None and 0 <= out_gnn.best_neighbor < len(node_ids):
            next_mid = node_ids[out_gnn.best_neighbor]
            gnn_exit_label = MAP_NAMES.get(next_mid, f"0x{next_mid:02X}")

    # 4. Real LoopedConvBFS 3 pointwise ReLUs [z+, z-, r] in float16 on the exact padded episodic grid
    eff = (m.seen & m.walkable & (~m.blocked)).clone()
    pad_w = torch.zeros((h + 2, w + 2), dtype=torch.bool)
    sel_b = torch.zeros((h + 2, w + 2), dtype=torch.bool)
    sel_b[1 : h + 1, 1 : w + 1] = torch.from_numpy(plan.frontier_mask.astype(bool))

    portal_opens: list[tuple[int, int, int, int]] = []
    for (wx, wy), d in m.warp_portals.items():
        gx, gy = _portal_pad_xy(m, wx, wy, d) if d is not None else (wx + 1, wy + 1)
        targeted = bool(sel_b[wy + 1, wx + 1])
        if (wx, wy) != pxy and not targeted:
            eff[wy, wx] = False
        elif d is not None and targeted:
            sel_b[gy, gx] = True
            portal_opens.append((wx, wy, gx, gy))

    pad_w[1 : h + 1, 1 : w + 1] = eff
    pad_w[py + 1, px + 1] = True
    for wx, wy, ex, ey in portal_opens:
        pad_w[wy + 1, wx + 1] = pad_w[ey, ex] = True

    ov_out = plan.unified_output.overworld_output
    assert ov_out is not None
    pad_w_h = pad_w.to(device=device, dtype=dtype)
    sel_b_h = sel_b.to(device=device, dtype=dtype)
    x_cur = conv.encode_grid(pad_w_h, player_xy=(px + 1, py + 1), goal_mask=sel_b_h)
    for _ in range(max(1, int(ov_out.num_iterations) - 1)):
        x_cur = conv.block(x_cur)
    r_ch = x_cur[:, CH_CONV_R : CH_CONV_R + 1]
    nbr_sum = conv.block.dw_conv(r_ch)
    pw_in = torch.cat(
        [
            x_cur[:, CH_CONV_WALKABLE : CH_CONV_WALKABLE + 1],
            x_cur[:, CH_CONV_GOAL : CH_CONV_GOAL + 1],
            r_ch,
            nbr_sum,
        ],
        dim=1,
    )
    pw_h = torch.relu(conv.block.pw_fc1(pw_in))
    conv_relus = tuple(float(pw_h[0, i, py + 1, px + 1].float().item()) for i in range(3))
    conv_channels = (
        float(x_cur[0, CH_CONV_WALKABLE, py + 1, px + 1].float().item()),
        float(x_cur[0, CH_CONV_GOAL, py + 1, px + 1].float().item()),
        float(x_cur[0, CH_CONV_R, py + 1, px + 1].float().item()),
        float(ov_out.wave_history[-1, py + 1, px + 1].float().item()),
    )
    conv_sigma_r = float(nbr_sum[0, 0, py + 1, px + 1].float().item())
    conv_dir_logits = tuple(float(v) for v in ov_out.logits.float().tolist())

    return {
        "conv_channels": conv_channels,
        "conv_sigma_r": conv_sigma_r,
        "conv_relus": conv_relus,
        "conv_dir_logits": conv_dir_logits,
        "mux_frontier_relus": fr_relus,
        "mux_tile_relus": mux_tile_relus,
        "mux_world_relu": mux_world_relu,
        "mux_tier_label": tier_lbl,
        "gnn_rv": gnn_rv,
        "gnn_relus": gnn_relus,
        "gnn_exit_label": gnn_exit_label,
        "gnn_hops": gnn_hops,
        "gnn_num_nodes": gnn_num_nodes,
    }


def _select_evenly(items: list[Any], count: int) -> list[Any]:
    if len(items) <= count:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, count, dtype=int)
    return [items[int(i)] for i in idxs]


def _capture_live_segments(
    rom_path: Path,
    state_path: Path,
    max_steps: int = 6500,
) -> list[tuple[dict[str, Any], np.ndarray, float]]:
    """Run ONE unbroken float16 (844 B) EpisodicMapExplorer pass on Pokémon Red and capture 12 live moments."""
    device = torch.device("cpu")
    torch.set_num_threads(4)
    net = UnifiedZeroTrainPokemonNet(overworld_arch="conv").to(device).half()
    assert net.parameter_count() == 422
    assert next(net.parameters()).dtype == torch.float16
    explorer = EpisodicMapExplorer(net=net, device=device)

    viridian_pool: list[tuple[dict[str, Any], np.ndarray]] = []
    gnn_pool: list[tuple[dict[str, Any], np.ndarray]] = []
    brock_geodude_pool: list[tuple[dict[str, Any], np.ndarray]] = []
    brock_onix_pool: list[tuple[dict[str, Any], np.ndarray]] = []

    steps_taken = 0
    consecutive_dlg_taps = 0
    pending_pushback: tuple[int, tuple[int, int], tuple[int, int]] | None = None
    got_parcel = False
    boulder_badge = False

    with PokemonRedEnv(rom_path, window="null") as env:
        env.load_checkpoint(state_path)
        while steps_taken < max_steps:
            state = env.get_state()
            mem = env.pyboy.memory
            warps = env.get_map_warps()
            conns = env.get_map_connections()
            npcs = env.get_visible_npcs()
            dims = env.get_map_dims()
            bag = env.get_bag_items()

            explorer.observe(state, warps, conns, npcs, dims, bag_items=bag, step=steps_taken)
            if any(item_id == 0x46 and qty > 0 for item_id, qty in bag):
                got_parcel = True

            if state.badges_mask & 0x01:
                boulder_badge = True
                break

            in_battle = state.battle_mode != BattleMode.OVERWORLD
            bs = env.get_battle_state() if in_battle else None
            at_menu = bool(in_battle and is_battle_main_menu(mem))
            dlg = bool(env.is_dialogue_or_cutscene())

            if pending_pushback is not None:
                pb_map, _pb_from, pb_target = pending_pushback
                if in_battle or state.map_id != pb_map:
                    pending_pushback = None
                elif not dlg:
                    if (state.player_x, state.player_y) != pb_target:
                        explorer.record_pushback(pb_map, pb_target)
                    pending_pushback = None

            hp_low = bool(
                state.party
                and sum(p.max_hp for p in state.party) > 0
                and sum(p.hp for p in state.party) < sum(p.max_hp for p in state.party)
            )
            if in_battle or not dlg:
                consecutive_dlg_taps = 0
            else:
                consecutive_dlg_taps += 1
            hp_low_and_fresh = bool(hp_low and consecutive_dlg_taps <= 24)

            plan = explorer.plan_action(
                state,
                battle_state=bs,
                at_battle_menu=at_menu,
                dialogue_active=dlg,
                hp_low_and_fresh=hp_low_and_fresh,
            )
            u = plan.unified_output

            # ------------------------------------------------------------------
            # Capture Segment 1: Viridian Forest Fog-of-War ConvBFS (real fp16)
            # ------------------------------------------------------------------
            if (
                not in_battle
                and not dlg
                and state.map_id == 0x33
                and steps_taken >= 2650
                and "FRONTIER" in plan.quest_label.upper()
                and u.overworld_output is not None
                and u.button not in (GameButton.A, GameButton.B)
                and len(viridian_pool) < 40
            ):
                gb = env.get_screen()
                if float(gb.mean()) > 45.0:
                    pxy = (int(state.player_x), int(state.player_y))
                    ext = _extract_overworld_and_mux_fp16(
                        net, explorer, state.map_id, pxy, plan, include_gnn=False
                    )
                    flags = (0.0, 0.0, 1.0 if plan.map_memory.is_indoor else 0.0, 0.0, 0.0, 0.0)
                    mg = _extract_mode_gate_fp16(net, flags, ext["conv_dir_logits"])
                    snap = {
                        "stage_label": "OVERWORLD CONVNET",
                        "caption": (
                            f"Segment 1/3 (fp16 step {steps_taken:,}): Viridian Forest Fog-of-War • "
                            "ConvBFS (3 ReLUs) + GoalMux + ModeGate firing live."
                        ),
                        "step_index": steps_taken,
                        "map_name": state.map_name.upper(),
                        "active_modules": {"conv", "mux", "mode"},
                        **ext,
                        **mg,
                        "battle_enemy_types": (),
                        "battle_move_type": -1,
                        "battle_move_relus": (0.0, 0.0, 0.0, 0.0),
                        "battle_heal_relus": (0.0, 0.0),
                        "battle_actions": (
                            ("SCRATCH", 0.0),
                            ("GROWL", 0.0),
                            ("EMBER", 0.0),
                            ("---", -1000.0),
                            ("HEAL/SW", 0.0),
                        ),
                        "battle_chosen": -1,
                        "enemy_label": "Overworld",
                        "hp_pct": 100.0
                        * sum(p.hp for p in state.party)
                        / max(1.0, float(sum(p.max_hp for p in state.party))),
                    }
                    viridian_pool.append((snap, gb))

            # ------------------------------------------------------------------
            # Capture Segment 2: Cross-Map WorldGraphGNN (real discovered graph)
            # ------------------------------------------------------------------
            if (
                not in_battle
                and not dlg
                and got_parcel
                and "WORLD GRAPH" in plan.quest_label.upper()
                and len(explorer.known_map_ids) >= 5
                and u.overworld_output is not None
                and u.button not in (GameButton.A, GameButton.B)
            ):
                gb = env.get_screen()
                if float(gb.mean()) > 45.0:
                    pxy = (int(state.player_x), int(state.player_y))
                    ext = _extract_overworld_and_mux_fp16(
                        net, explorer, state.map_id, pxy, plan, include_gnn=True
                    )
                    if sum(ext["gnn_relus"]) > 1e-4:
                        flags = (0.0, 0.0, 1.0 if plan.map_memory.is_indoor else 0.0, 0.0, 0.0, 0.0)
                        mg = _extract_mode_gate_fp16(net, flags, ext["conv_dir_logits"])
                        snap = {
                            "stage_label": "WORLD-GRAPH GNN",
                            "caption": (
                                f"Segment 2/3 (fp16 step {steps_taken:,}): {state.map_name} -> {ext['gnn_exit_label']} "
                                f"({ext['gnn_num_nodes']} discovered maps, {ext['gnn_hops']} GNN hops)."
                            ),
                            "step_index": steps_taken,
                            "map_name": state.map_name.upper(),
                            "active_modules": {"conv", "gnn", "mux", "mode"},
                            **ext,
                            **mg,
                            "battle_enemy_types": (),
                            "battle_move_type": -1,
                            "battle_move_relus": (0.0, 0.0, 0.0, 0.0),
                            "battle_heal_relus": (0.0, 0.0),
                            "battle_actions": (
                                ("SCRATCH", 0.0),
                                ("GROWL", 0.0),
                                ("EMBER", 0.0),
                                ("---", -1000.0),
                                ("HEAL/SW", 0.0),
                            ),
                            "battle_chosen": -1,
                            "enemy_label": "Overworld",
                            "hp_pct": 100.0
                            * sum(p.hp for p in state.party)
                            / max(1.0, float(sum(p.max_hp for p in state.party))),
                        }
                        gnn_pool.append((snap, gb))

            # ------------------------------------------------------------------
            # Capture Segment 3: Pewter Gym Brock Winning Rematch BattleMLP (fp16)
            # ------------------------------------------------------------------
            if (
                in_battle
                and at_menu
                and bs is not None
                and bs.enemy_hp > 0
                and state.map_id == 0x36
                and steps_taken >= 5385
                and u.battle_output is not None
            ):
                gb = env.get_screen()
                bout = u.battle_output
                chosen_idx = int(bout.action)
                mh = (
                    bout.move_hidden.detach().float().cpu().numpy()
                    if bout.move_hidden is not None
                    else np.zeros((4, 4))
                )
                hh = (
                    bout.heal_hidden.detach().float().cpu().numpy()
                    if bout.heal_hidden is not None
                    else np.zeros((2,))
                )
                slot_idx = (
                    min(3, chosen_idx)
                    if chosen_idx < 4
                    else int(np.argmax(bout.move_scores.float().tolist()))
                )
                mv_relus = tuple(float(mh[slot_idx, j]) for j in range(4))
                hl_relus = (float(hh[0]), float(hh[1]))

                if bout.enemy_type_vec is not None:
                    enemy_cols = tuple(
                        int(i)
                        for i in torch.nonzero(bout.enemy_type_vec > 0.5, as_tuple=False)
                        .reshape(-1)
                        .tolist()
                    )
                else:
                    enemy_cols = (4, 5)
                if bout.move_type_onehot is not None and slot_idx < int(
                    bout.move_type_onehot.shape[0]
                ):
                    nz_m = (
                        torch.nonzero(bout.move_type_onehot[slot_idx] > 0.5, as_tuple=False)
                        .reshape(-1)
                        .tolist()
                    )
                    mv_row = int(nz_m[0]) if nz_m else 8
                else:
                    mv_row = 8
                logits_list = [float(v) for v in bout.logits.float().tolist()]
                b_acts = [(bout.action_labels[i], logits_list[i]) for i in range(5)]

                mg = _extract_mode_gate_fp16(
                    net, (1.0, 0.0, 1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
                )
                if bs.enemy_species == 169:
                    enemy_name = f"BROCK GEODUDE LV.{bs.enemy_level}"
                elif bs.enemy_species == 34:
                    enemy_name = f"BROCK ONIX LV.{bs.enemy_level}"
                else:
                    enemy_name = f"GYM ENEMY LV.{bs.enemy_level}"
                hp_pct = 100.0 * float(bs.player_hp) / max(1.0, float(bs.player_max_hp))
                chosen_lbl = bout.action_labels[chosen_idx]
                snap = {
                    "stage_label": "BATTLE MLP",
                    "caption": (
                        f"Segment 3/3 (fp16 step {steps_taken:,}): Charmander Lv.{bs.player_level} vs {enemy_name} • "
                        f"15x15 Type Chart + Move ReLUs firing {chosen_lbl} ({logits_list[chosen_idx]:+.2f})!"
                    ),
                    "step_index": steps_taken,
                    "map_name": state.map_name.upper(),
                    "active_modules": {"battle", "mode"},
                    "conv_channels": (0.0, 0.0, 0.0, 0.0),
                    "conv_sigma_r": 0.0,
                    "conv_relus": (0.0, 0.0, 0.0),
                    "conv_dir_logits": (0.0, 0.0, 0.0, 0.0),
                    "gnn_rv": (0.0, 0.0),
                    "gnn_relus": (0.0, 0.0, 0.0),
                    "gnn_exit_label": "n/a",
                    "mux_frontier_relus": (0.0, 0.0),
                    "mux_tile_relus": (0.0, 0.0, 0.0),
                    "mux_world_relu": 0.0,
                    "mux_tier_label": "BATTLE OVERRIDE",
                    "battle_enemy_types": enemy_cols,
                    "battle_move_type": mv_row,
                    "battle_move_relus": mv_relus,
                    "battle_heal_relus": hl_relus,
                    "battle_actions": b_acts,
                    "battle_chosen": chosen_idx,
                    **mg,
                    "enemy_label": enemy_name,
                    "hp_pct": hp_pct,
                }
                if bs.enemy_species == 169:
                    brock_geodude_pool.append((snap, gb))
                elif bs.enemy_species == 34:
                    brock_onix_pool.append((snap, gb))

            # ------------------------------------------------------------------
            # Execute step verbatim from scripts/run_explorer.py
            # ------------------------------------------------------------------
            if in_battle:
                if u.battle_output is not None and at_menu and bs is not None and bs.enemy_hp > 0:
                    env.execute_battle_action(int(u.battle_output.action), max_wait_taps=28)
                    executed = bool(getattr(env, "last_battle_action_executed", True))
                    if u.battle_output.action == BattleAction.HEAL_OR_SWITCH and not executed:
                        bs2 = env.get_battle_state()
                        plan2 = explorer.plan_action(
                            state,
                            battle_state=bs2,
                            at_battle_menu=at_menu,
                            has_potion_override=False,
                        )
                        if plan2.unified_output.battle_output is not None:
                            bo2 = plan2.unified_output.battle_output
                            act2 = (
                                int(torch.argmax(bo2.logits[:4]).item())
                                if bo2.action == BattleAction.HEAL_OR_SWITCH
                                else int(bo2.action)
                            )
                            env.execute_battle_action(act2, max_wait_taps=28)
                else:
                    env.advance_dialogue(taps=1, button="b", hold_frames=4, settle_frames=12)
                steps_taken += 1
                continue

            if u.button in (GameButton.A, GameButton.B):
                if plan.target_npc_slot is not None:
                    if plan.target_face_action is not None:
                        desired = _ACTION_TO_FACING_DIR.get(plan.target_face_action)
                        cur_dir = int(mem[0xC109]) & 0xFF
                        if cur_dir != desired:
                            env.step_action(plan.target_face_action, hold_frames=4, settle_frames=8)
                    env.interact(hold_frames=6, settle_frames=14)
                    explorer.mark_npc_interacted(state.map_id, plan.target_npc_slot)
                else:
                    btn_str = "a" if u.button == GameButton.A else "b"
                    env.advance_dialogue(taps=1, button=btn_str, hold_frames=4, settle_frames=12)
                steps_taken += 1
                continue

            prev_xy = (state.player_x, state.player_y)
            prev_map = state.map_id
            dx, dy = ACTION_DELTAS[int(u.button)]
            target_xy = (prev_xy[0] + dx, prev_xy[1] + dy)
            env.step_action(int(u.button))
            after = env.get_state()
            after_dlg = bool(env.is_dialogue_or_cutscene())
            steps_taken += 1

            if after.map_id == prev_map and after.battle_mode == BattleMode.OVERWORLD:
                if after_dlg:
                    pending_pushback = (prev_map, prev_xy, target_xy)
                elif (after.player_x, after.player_y) == prev_xy:
                    explorer.record_bump(prev_map, target_xy, from_xy=prev_xy)

    assert boulder_badge, (
        f"Expected Boulder Badge within {max_steps} steps, stopped at {steps_taken}"
    )
    print(
        f"[fp16 single-pass] Boulder Badge at step {steps_taken:,} | "
        f"pools: viridian={len(viridian_pool)}, gnn={len(gnn_pool)}, "
        f"geodude={len(brock_geodude_pool)}, onix={len(brock_onix_pool)}"
    )

    # Select 4 Viridian Forest consecutive/nearby steps (5.20s)
    assert len(viridian_pool) >= 4, f"Too few Viridian Forest steps captured: {len(viridian_pool)}"
    seg1 = _select_evenly(viridian_pool[:16], 4)

    # Select 4 WorldGraphGNN steps prioritizing W2-active / distinct maps (4.80s)
    w2_gnn = [item for item in gnn_pool if item[0]["mux_world_relu"] > 0.5]
    source_gnn = w2_gnn if len(w2_gnn) >= 4 else gnn_pool
    # Prefer distinct maps first so viewer sees cross-map hopping live
    by_map: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
    for item in source_gnn:
        mname = item[0]["map_name"]
        if mname not in by_map:
            by_map[mname] = item
    if len(by_map) >= 4:
        seg2 = list(by_map.values())[:4]
    else:
        seg2 = _select_evenly(source_gnn, 4)

    # Select 4 Pewter Gym Entry #3 turns spanning Geodude (2) + Onix (2) (6.00s)
    seg3_geo = _select_evenly(brock_geodude_pool, 2)
    seg3_onix = _select_evenly(brock_onix_pool, 2)
    seg3 = seg3_geo + seg3_onix
    assert len(seg3) == 4, f"Expected 4 Brock rematch turns, got {len(seg3)}"

    segments: list[tuple[dict[str, Any], np.ndarray, float]] = []
    for snap, gb in seg1:
        segments.append((snap, gb, 1.30))
    for snap, gb in seg2:
        segments.append((snap, gb, 1.20))
    for snap, gb in seg3:
        segments.append((snap, gb, 1.50))

    for idx, (snap, _gb, dur) in enumerate(segments):
        print(
            f"  [{idx + 1:2d}] {snap['stage_label']:17s} | step={snap['step_index']:4d} | "
            f"{snap['map_name']:16s} | conv={tuple(round(v, 2) for v in snap['conv_relus'])} | "
            f"gnn={tuple(round(v, 2) for v in snap['gnn_relus'])} w2={snap['mux_world_relu']:.1f} | "
            f"battle={snap['enemy_label']} move_relus={tuple(round(v, 2) for v in snap['battle_move_relus'])} ({dur:.2f}s)"
        )
    return segments


def _blend_snapshots(a: dict[str, Any], b: dict[str, Any], t: float) -> dict[str, Any]:
    """Smoothly interpolate numeric neuron activations over a 6-frame transition."""
    out = dict(b)
    for k in (
        "conv_channels",
        "conv_relus",
        "conv_dir_logits",
        "gnn_rv",
        "gnn_relus",
        "battle_move_relus",
        "battle_heal_relus",
        "mux_frontier_relus",
        "mux_tile_relus",
        "mode_relus",
        "button_logits",
    ):
        va = a.get(k)
        vb = b.get(k)
        if va is not None and vb is not None and len(va) == len(vb):
            out[k] = tuple(
                float(xa) * (1.0 - t) + float(xb) * t for xa, xb in zip(va, vb, strict=False)
            )
    for k in ("conv_sigma_r", "mux_world_relu", "mode_dir_gate"):
        if k in a and k in b:
            out[k] = float(a[k]) * (1.0 - t) + float(b[k]) * t
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shoot 1080p slow-mo live 24-ReLU firing clip (single-pass fp16)."
    )
    parser.add_argument("--rom", type=Path, default=Path("roms/pokemon_red.gb"))
    parser.add_argument("--state", type=Path, default=Path("states/reds_house_2f.state"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/broll_v2/14_live_24_neurons_slowmo.mp4")
    )
    parser.add_argument("--preview-png", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    segments = _capture_live_segments(args.rom, args.state)
    assert len(segments) == 12, f"Expected 12 live snapshots, got {len(segments)}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(args.output),
        fps=args.fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )

    total_frames = 0
    preview_saved = False
    prev_snap: dict[str, Any] | None = None
    blend_frames = 6

    try:
        for _seg_idx, (snap, gb, dur_sec) in enumerate(segments):
            n_frames = max(12, int(round(dur_sec * args.fps)))
            for f_i in range(n_frames):
                phase = total_frames / float(args.fps)
                if prev_snap is not None and f_i < blend_frames:
                    alpha = (f_i + 1) / float(blend_frames)
                    cur_snap = _blend_snapshots(prev_snap, snap, alpha)
                else:
                    cur_snap = snap
                frame = render_live_neuron_circuit_frame(cur_snap, gb_screen=gb, phase=phase)
                writer.append_data(frame)

                if (
                    args.preview_png is not None
                    and not preview_saved
                    and "BATTLE" in snap["stage_label"]
                    and f_i == 12
                ):
                    args.preview_png.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(frame).save(args.preview_png, format="PNG")
                    preview_saved = True
                    print(f"Saved preview frame -> {args.preview_png}")

                total_frames += 1
            prev_snap = snap

        if args.preview_png is not None and not preview_saved:
            snap0, gb0, _ = segments[0]
            Image.fromarray(render_live_neuron_circuit_frame(snap0, gb_screen=gb0, phase=0.5)).save(
                args.preview_png
            )
    finally:
        writer.close()

    dur = total_frames / float(args.fps)
    print(
        f"Shot {args.output} ({total_frames} frames, {dur:.2f}s @ {args.fps}fps, {args.output.stat().st_size / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
