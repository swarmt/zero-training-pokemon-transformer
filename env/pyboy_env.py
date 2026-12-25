"""PyBoy v2.9+ wrapper for Pokémon Red (US)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from env.ram_map import (
    CUR_MAP_ADDR,
    PLAYER_X_ADDR,
    PLAYER_Y_ADDR,
    TILEMAP_COLS,
    TILEMAP_ROWS,
    BattleMenuState,
    BattleMode,
    BattleState,
    EnvObservation,
    GameState,
    WarpEntry,
    extract_walkable_from_tilemap,
    is_dialogue_active,
    read_bag_items,
    read_battle_menu_state,
    read_battle_state,
    read_full_map_walkable,
    read_map_connections,
    read_map_dims,
    read_map_warps,
    read_npc_local_positions,
    read_passable_tiles,
    read_player_facing_onehot,
    read_ram_state,
    read_rom_moves,
    read_visible_npcs,
    read_wram_tilemap,
)


class PokemonRedEnv:
    """Thin, deterministic wrapper around PyBoy v2.9+ for Pokémon Red (US).

    Supports wrapping an externally provided ``pyboy_instance`` (such as a mock
    emulator in ROM-less unit tests) as well as launching a real ``PyBoy`` instance.
    """

    ACTION_TO_BUTTON: dict[int, str] = {
        0: "up",
        1: "down",
        2: "left",
        3: "right",
    }
    RAW_BUTTONS: tuple[str, ...] = ("up", "down", "left", "right", "a", "b")
    LOCAL_GRID_SHAPE: tuple[int, int] = (TILEMAP_ROWS // 2, TILEMAP_COLS // 2)  # (9, 10)
    LOCAL_PLAYER_XY: tuple[int, int] = (4, 4)

    def __init__(
        self,
        rom_path: str | Path = "roms/pokemon_red.gb",
        window: str = "null",
        sound: bool = False,
        emulation_speed: int = 0,
        pyboy_instance: Any | None = None,
        hide_walkable: bool = False,
        hide_warp_dest: bool = False,
    ) -> None:
        self.rom_path = Path(rom_path)
        self.window = window
        self.sound = sound
        self.emulation_speed = emulation_speed
        self.hide_walkable = bool(hide_walkable)
        self.hide_warp_dest = bool(hide_warp_dest)
        self._closed = False
        self._rom_moves: dict[int, tuple[int, int, str]] = {}

        if pyboy_instance is not None:
            self.pyboy = pyboy_instance
            self._owns_pyboy = False
        else:
            if not self.rom_path.is_file():
                raise FileNotFoundError(
                    f"Pokémon Red ROM not found at '{self.rom_path}'. "
                    "Place your ROM at 'roms/pokemon_red.gb' or provide a valid rom_path."
                )
            self._rom_moves = read_rom_moves(self.rom_path.read_bytes())
            from pyboy import PyBoy

            self.pyboy = PyBoy(
                str(self.rom_path),
                window=window,
                sound_emulated=sound,
                sound_volume=100 if sound else 0,
            )
            self.pyboy.set_emulation_speed(emulation_speed)
            self._owns_pyboy = True

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save the complete PyBoy emulator state to ``path`` and return the saved ``Path``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            self.pyboy.save_state(f)
        return target

    def load_checkpoint(self, path: str | Path) -> GameState:
        """Load a PyBoy ``.state`` checkpoint from ``path`` and return the refreshed ``GameState``."""
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"PyBoy state file not found: '{target}'")
        with target.open("rb") as f:
            self.pyboy.load_state(f)
        return self.get_state()

    def save_manual_checkpoint(self, directory: str | Path = "states/manual") -> Path:
        """Save a timestamped manual ``.state`` checkpoint into ``directory`` and return its ``Path``."""
        out_dir = Path(directory)
        map_id = int(self.pyboy.memory[CUR_MAP_ADDR]) & 0xFF
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = out_dir / f"manual_{timestamp}_map_{map_id:02X}.state"
        suffix = 1
        while candidate.exists():
            candidate = out_dir / f"manual_{timestamp}_{suffix}_map_{map_id:02X}.state"
            suffix += 1
        return self.save_checkpoint(candidate)

    def reset_to_state(self, state_path: str | Path) -> GameState:
        """Backwards-compatible alias for :meth:`load_checkpoint`."""
        return self.load_checkpoint(state_path)

    def save_state(self, state_path: str | Path) -> None:
        """Backwards-compatible alias for :meth:`save_checkpoint`."""
        self.save_checkpoint(state_path)

    def get_screen(self) -> np.ndarray:
        """Return an owned ``(144, 160, 3)`` uint8 RGB copy of the current Game Boy screen."""
        raw = np.asarray(self.pyboy.screen.ndarray, dtype=np.uint8)
        if raw.ndim != 3 or raw.shape[2] not in (3, 4):
            raise ValueError(f"Expected screen ndarray with 3 or 4 channels, got shape {raw.shape}")
        return np.ascontiguousarray(raw[:, :, :3].copy(), dtype=np.uint8)

    def _extract_background_walkable(self) -> np.ndarray:
        """Extract the ``(9, 10)`` background walkability grid before NPC overlay."""
        # 1. Primary path: PyBoy's Pokémon Gen 1 game wrapper collision map (if implemented).
        collision_fn = getattr(self.pyboy, "game_area_collision", None)
        if callable(collision_fn):
            try:
                collision = collision_fn()
            except (AttributeError, NotImplementedError, RuntimeError):
                collision = None
            if collision is not None:
                arr = np.asarray(collision)
                if arr.shape == (TILEMAP_ROWS, TILEMAP_COLS):
                    return np.asarray(arr[1::2, ::2], dtype=bool).copy()
                if arr.shape == self.LOCAL_GRID_SHAPE:
                    return np.asarray(arr, dtype=bool).copy()

        # 2. Fallback path: Pokémon Red WRAM collision pointer (0xD530) + screen tilemap.
        mem = self.pyboy.memory
        passable_tiles = read_passable_tiles(mem)
        if passable_tiles:
            tilemap = read_wram_tilemap(mem)
            if not np.any(tilemap):
                game_area_fn = getattr(self.pyboy, "game_area", None)
                if callable(game_area_fn):
                    try:
                        ga = np.asarray(game_area_fn())
                        if ga.shape == (TILEMAP_ROWS, TILEMAP_COLS) and np.any(ga):
                            tilemap = ga
                    except (AttributeError, NotImplementedError, RuntimeError):
                        pass

            # PyBoy's tilemap/game_area uses +0x100 unified tile IDs for DMG 0x8800-mode tiles.
            if int(tilemap.max()) >= 0x100:
                effective_passable = passable_tiles | {t + 0x100 for t in passable_tiles}
            else:
                effective_passable = passable_tiles

            return extract_walkable_from_tilemap(tilemap, effective_passable).copy()

        return np.ones(self.LOCAL_GRID_SHAPE, dtype=bool)

    def get_local_walkable_grid(self) -> tuple[np.ndarray, tuple[int, int]]:
        """Return ``(walkable_9x10, local_player_xy)`` around the player at ``(4, 4)``.

        Combines terrain passability (via ``game_area_collision`` or WRAM collision
        tables) with active visible NPC sprites from ``wSpriteStateData1``/``2``,
        always guaranteeing that the player's own tile ``(4, 4)`` is walkable.
        """
        grid = self._extract_background_walkable()
        mem = self.pyboy.memory
        player_x = int(mem[PLAYER_X_ADDR]) & 0xFF
        player_y = int(mem[PLAYER_Y_ADDR]) & 0xFF

        for npc_x, npc_y in read_npc_local_positions(
            mem,
            player_x=player_x,
            player_y=player_y,
            local_player_xy=self.LOCAL_PLAYER_XY,
            grid_shape=self.LOCAL_GRID_SHAPE,
        ):
            grid[npc_y, npc_x] = False

        px, py = self.LOCAL_PLAYER_XY
        grid[py, px] = True
        return grid, self.LOCAL_PLAYER_XY

    def get_full_map_walkable(self) -> np.ndarray:
        """Return the full-map ``(2 * H_blocks, 2 * W_blocks)`` bool walkability grid.

        Falls back gracefully to the ``(9, 10)`` local collision grid on minimal mocks
        where ``wCurMapHeight`` / ``wCurMapWidth`` or tileset pointers are unset.
        """
        full = read_full_map_walkable(self.pyboy.memory)
        if full.size > 0:
            return full
        local_walkable, _ = self.get_local_walkable_grid()
        return local_walkable

    def get_map_warps(self) -> list[WarpEntry]:
        """Return decoded warp tile entries for the current map from WRAM."""
        return read_map_warps(self.pyboy.memory)

    def get_map_connections(self) -> dict[str, int]:
        """Return cardinal map edge connections (``N``/``S``/``W``/``E`` -> ``map_id``)."""
        return read_map_connections(self.pyboy.memory)

    def get_visible_npcs(self) -> list[tuple[int, int, int]]:
        """Return active non-hidden NPCs as ``[(x, y, sprite_slot), ...]`` in map coords."""
        return read_visible_npcs(self.pyboy.memory)

    def get_map_dims(self) -> tuple[int, int]:
        """Return current map dimensions ``(height_tiles, width_tiles)`` from WRAM."""
        return read_map_dims(self.pyboy.memory)

    def get_state(self) -> GameState:
        """Read current WRAM fields, local grid, and full-map grid as a ``GameState``."""
        local_walkable, local_player_xy = self.get_local_walkable_grid()
        full_map = read_full_map_walkable(self.pyboy.memory)
        full_map_walkable = full_map if full_map.size > 0 else local_walkable
        return read_ram_state(
            self.pyboy.memory,
            local_walkable=local_walkable,
            local_player_xy=local_player_xy,
            full_map_walkable=full_map_walkable,
        )

    def get_battle_state(self) -> BattleState:
        """Read active battle state (player/enemy mons + potion count + ROM move stats)."""
        return read_battle_state(self.pyboy.memory, rom_moves=self._rom_moves or None)

    def get_battle_menu_state(self) -> BattleMenuState:
        """Read current Gen 1 battle menu flags and cursor positions from WRAM + tilemap."""
        return read_battle_menu_state(self.pyboy.memory)

    def read_observation(
        self,
        *,
        hide_walkable: bool | None = None,
        hide_warp_dest: bool | None = None,
    ) -> EnvObservation:
        """Read a pure, choice-free WRAM + ROM observation snapshot for the recurrent agent.

        Args:
            hide_walkable: If True (or ``self.hide_walkable`` is True), returns an all-True
                ``(9, 10)`` ``local_walkable`` grid for bump-only wall-discovery ablations.
            hide_warp_dest: If True (or ``self.hide_warp_dest`` is True), masks
                ``WarpEntry.dest_map`` to ``-1`` to guarantee zero warp-destination peeking.
        """
        mem = self.pyboy.memory
        mask_walk = self.hide_walkable if hide_walkable is None else bool(hide_walkable)
        mask_dest = self.hide_warp_dest if hide_warp_dest is None else bool(hide_warp_dest)

        if mask_walk:
            local_walkable = np.ones(self.LOCAL_GRID_SHAPE, dtype=bool)
            local_player_xy = self.LOCAL_PLAYER_XY
        else:
            local_walkable, local_player_xy = self.get_local_walkable_grid()

        base_state = read_ram_state(
            mem,
            local_walkable=local_walkable,
            local_player_xy=local_player_xy,
        )
        map_dims = read_map_dims(mem)
        raw_warps = read_map_warps(mem)
        warps = (
            [WarpEntry(x=w.x, y=w.y, dest_warp=w.dest_warp, dest_map=-1) for w in raw_warps]
            if mask_dest
            else raw_warps
        )
        raw_connections = read_map_connections(mem)
        connections = {k: -1 for k in raw_connections} if mask_dest else raw_connections
        is_indoor = len(connections) == 0

        px, py = base_state.player_x, base_state.player_y
        lpx, lpy = local_player_xy
        lh, lw = local_walkable.shape
        vx0, vx1 = px - lpx, px + (lw - lpx)
        vy0, vy1 = py - lpy, py + (lh - lpy)
        visible_npcs = [
            (nx, ny, slot)
            for nx, ny, slot in read_visible_npcs(mem)
            if vx0 <= nx < vx1 and vy0 <= ny < vy1
        ]
        visible_warp_coords = [(w.x, w.y) for w in warps if vx0 <= w.x < vx1 and vy0 <= w.y < vy1]

        facing_onehot = read_player_facing_onehot(mem)
        battle_state = self.get_battle_state()
        menu_state = read_battle_menu_state(mem)
        in_battle = base_state.battle_mode != BattleMode.OVERWORLD
        dialogue_active = is_dialogue_active(mem)

        party = base_state.party
        party_count = base_state.party_count
        party_fainted = party_count > 0 and all(mon.hp == 0 for mon in party)
        total_hp = sum(mon.hp for mon in party)
        total_max_hp = sum(mon.max_hp for mon in party)
        party_hp_ratio = (float(total_hp) / float(total_max_hp)) if total_max_hp > 0 else 1.0

        bag_items = read_bag_items(mem)
        bag_presence_mask = np.zeros(256, dtype=bool)
        bag_hash = 0
        for idx, (iid, qty) in enumerate(bag_items):
            if qty > 0:
                bag_presence_mask[iid & 0xFF] = True
            bag_hash = (bag_hash + ((iid & 0xFF) * 257 + (qty & 0xFF)) * (idx + 1)) & 0x7FFFFFFF

        move_types = (
            tuple(battle_state.player_move_types[:4])
            if len(battle_state.player_move_types) == 4
            else (0, 0, 0, 0)
        )
        move_powers = (
            tuple(battle_state.player_move_powers[:4])
            if len(battle_state.player_move_powers) == 4
            else (0, 0, 0, 0)
        )
        move_names = (
            tuple(battle_state.player_move_names[:4])
            if len(battle_state.player_move_names) == 4
            else ("---", "---", "---", "---")
        )

        return EnvObservation(
            map_id=base_state.map_id,
            map_name=base_state.map_name,
            map_dims=map_dims,
            is_indoor=is_indoor,
            player_x=px,
            player_y=py,
            facing_onehot=facing_onehot,
            local_walkable=local_walkable,
            local_player_xy=local_player_xy,
            visible_npcs=visible_npcs,
            warps=warps,
            connections=connections,
            battle_mode=base_state.battle_mode,
            in_battle=in_battle,
            dialogue_active=dialogue_active,
            battle_main_menu=menu_state.main_menu,
            battle_move_menu=menu_state.move_menu,
            battle_bag_menu=menu_state.bag_menu,
            battle_party_menu=menu_state.party_menu,
            battle_menu_row=menu_state.menu_row,
            battle_menu_col=menu_state.menu_col,
            battle_move_cursor=menu_state.move_cursor,
            battle_bag_cursor=menu_state.bag_cursor,
            battle_potion_slot=menu_state.potion_slot,
            party_count=party_count,
            party=party,
            party_fainted=party_fainted,
            party_hp_ratio=party_hp_ratio,
            bag_items=bag_items,
            bag_presence_mask=bag_presence_mask,
            bag_hash=bag_hash,
            badges_mask=base_state.badges_mask,
            badge_count=base_state.badge_count,
            player_hp=battle_state.player_hp,
            player_max_hp=battle_state.player_max_hp,
            enemy_hp=battle_state.enemy_hp,
            enemy_max_hp=battle_state.enemy_max_hp,
            player_types=battle_state.player_types,
            enemy_types=battle_state.enemy_types,
            move_ids=battle_state.player_moves,
            move_types=move_types,
            move_powers=move_powers,
            move_pps=battle_state.player_pps,
            move_names=move_names,
            has_potion=battle_state.has_potion,
            potion_count=battle_state.potion_count,
            battle_state=battle_state,
            visible_warp_coords=visible_warp_coords,
        )

    def get_bag_items(self) -> list[tuple[int, int]]:
        """Return list of ``(item_id, quantity)`` pairs currently in the player's bag."""
        return read_bag_items(self.pyboy.memory)

    def has_item(self, item_id: int) -> bool:
        """Return True if at least one unit of ``item_id`` is in the player's bag."""
        target = int(item_id) & 0xFF
        return any(iid == target and qty > 0 for iid, qty in self.get_bag_items())

    def is_dialogue_or_cutscene(self) -> bool:
        """Return True if a text box, menu overlay, or scripted cutscene is active."""
        return is_dialogue_active(self.pyboy.memory)

    def advance_dialogue(
        self,
        taps: int = 1,
        button: str = "b",
        hold_frames: int = 4,
        settle_frames: int = 14,
        on_tick: Callable[[], None] | None = None,
    ) -> GameState:
        """Tap ``b`` (or ``a``) cleanly to advance dialogue without opening the Start menu."""
        if taps < 1:
            raise ValueError(f"taps must be >= 1, got {taps}")
        for _ in range(taps):
            self.press_button(button, hold_frames=hold_frames, settle_frames=settle_frames)
            if on_tick is not None:
                on_tick()
        return self.get_state()

    def interact(self, hold_frames: int = 6, settle_frames: int = 14) -> GameState:
        """Press ``a`` once to talk to an NPC, pick up an item, or confirm a prompt."""
        self.press_button("a", hold_frames=hold_frames, settle_frames=settle_frames)
        return self.get_state()

    def press_raw_button(
        self,
        button_idx: int,
        hold_frames: int = 6,
        settle_frames: int = 16,
    ) -> None:
        """Press one raw Game Boy button ``0..5`` = ``(up, down, left, right, a, b)``.

        Strictly uniform low-level actuation with ZERO decision logic.
        """
        idx = int(button_idx)
        if not (0 <= idx < len(self.RAW_BUTTONS)):
            raise ValueError(
                f"Invalid raw button_idx {button_idx!r}; expected 0..{len(self.RAW_BUTTONS) - 1}"
            )
        self.press_button(
            self.RAW_BUTTONS[idx], hold_frames=hold_frames, settle_frames=settle_frames
        )

    def press_button(self, button: str, hold_frames: int = 8, settle_frames: int = 8) -> None:
        """Press a Game Boy button for ``hold_frames`` and settle for ``settle_frames``."""
        if hold_frames < 1:
            raise ValueError(f"hold_frames must be >= 1, got {hold_frames}")
        if settle_frames < 0:
            raise ValueError(f"settle_frames must be >= 0, got {settle_frames}")
        self.pyboy.button(button, hold_frames)
        self.tick(hold_frames + settle_frames, render=True)

    def step_action(self, action: int, hold_frames: int = 8, settle_frames: int = 16) -> GameState:
        """Execute directional action ``0..3`` (UP/DOWN/LEFT/RIGHT) and return new ``GameState``."""
        action_id = int(action)
        if action_id not in self.ACTION_TO_BUTTON:
            raise ValueError(
                f"Invalid action {action!r}; expected one of {tuple(self.ACTION_TO_BUTTON.keys())}"
            )
        button = self.ACTION_TO_BUTTON[action_id]
        self.press_button(button, hold_frames=hold_frames, settle_frames=settle_frames)
        return self.get_state()

    def tick(self, count: int = 1, render: bool = True) -> bool:
        """Advance emulation by ``count`` frames."""
        return bool(self.pyboy.tick(count, render=render))

    def close(self) -> None:
        """Stop the underlying PyBoy instance without overwriting cartridge battery RAM."""
        if self._closed:
            return
        self._closed = True
        stop_fn = getattr(self.pyboy, "stop", None)
        if callable(stop_fn):
            try:
                stop_fn(save=False)
            except TypeError:
                stop_fn()

    def __enter__(self) -> PokemonRedEnv:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class AutoCheckpointer:
    """Automatic deterministic ``.state`` checkpointer for map, battle, and stuck events."""

    def __init__(
        self,
        output_dir: str | Path = "states/auto",
        stuck_threshold: int = 25,
        enabled: bool = True,
    ) -> None:
        if stuck_threshold < 1:
            raise ValueError(f"stuck_threshold must be >= 1, got {stuck_threshold}")
        self.output_dir = Path(output_dir)
        self.stuck_threshold = int(stuck_threshold)
        self.enabled = bool(enabled)
        self._prev_map_id: int | None = None
        self._prev_battle_mode: BattleMode | None = None
        self._last_pos: tuple[int, int] | None = None
        self._stuck_steps: int = 0

    def reset(self) -> None:
        """Reset tracked map, battle, and stuck history."""
        self._prev_map_id = None
        self._prev_battle_mode = None
        self._last_pos = None
        self._stuck_steps = 0

    def check_and_save(
        self,
        env: PokemonRedEnv,
        state: GameState,
        step: int,
    ) -> list[Path]:
        """Inspect ``state`` at ``step`` and save any triggered ``.state`` checkpoints."""
        if not self.enabled:
            return []

        saved: list[Path] = []
        pos = (state.player_x, state.player_y)
        map_changed = self._prev_map_id is not None and state.map_id != self._prev_map_id

        # 1. Map transition (wCurMap change)
        if map_changed:
            saved.append(env.save_checkpoint(self.output_dir / f"map_{state.map_id}_{step}.state"))

        # 2. Battle start (wIsInBattle: 0 -> 1 or 0 -> 2)
        if self._prev_battle_mode == BattleMode.OVERWORLD and state.battle_mode in (
            BattleMode.WILD,
            BattleMode.TRAINER,
        ):
            saved.append(
                env.save_checkpoint(
                    self.output_dir
                    / f"battle_{int(state.battle_mode)}_map_{state.map_id}_{step}.state"
                )
            )

        # 3. Stuck detection (unchanged (player_x, player_y) in overworld for >= stuck_threshold steps)
        if (
            map_changed
            or state.battle_mode != BattleMode.OVERWORLD
            or self._prev_battle_mode not in (None, BattleMode.OVERWORLD)
        ):
            self._stuck_steps = 0
        elif self._last_pos is not None and pos == self._last_pos:
            self._stuck_steps += 1
            if self._stuck_steps >= self.stuck_threshold:
                saved.append(
                    env.save_checkpoint(self.output_dir / f"stuck_map_{state.map_id}_{step}.state")
                )
                self._stuck_steps = 0
        else:
            self._stuck_steps = 0

        self._prev_map_id = state.map_id
        self._prev_battle_mode = state.battle_mode
        self._last_pos = pos
        return saved
