"""PyBoy v2.9+ wrapper for Pokémon Red (US)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from env.ram_map import (
    CUR_MAP_ADDR,
    CUR_MENU_ITEM_ADDR,
    ITEM_POTION,
    PLAYER_MON_NUMBER_ADDR,
    PLAYER_X_ADDR,
    PLAYER_Y_ADDR,
    TILEMAP_COLS,
    TILEMAP_ROWS,
    TOP_MENU_ITEM_Y_ADDR,
    BattleMode,
    BattleState,
    GameState,
    WarpEntry,
    extract_walkable_from_tilemap,
    is_battle_main_menu,
    is_dialogue_active,
    read_bag_items,
    read_battle_mode,
    read_battle_state,
    read_full_map_walkable,
    read_map_connections,
    read_map_dims,
    read_map_warps,
    read_npc_local_positions,
    read_passable_tiles,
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
    LOCAL_GRID_SHAPE: tuple[int, int] = (TILEMAP_ROWS // 2, TILEMAP_COLS // 2)  # (9, 10)
    LOCAL_PLAYER_XY: tuple[int, int] = (4, 4)

    def __init__(
        self,
        rom_path: str | Path = "roms/pokemon_red.gb",
        window: str = "null",
        sound: bool = False,
        emulation_speed: int = 0,
        pyboy_instance: Any | None = None,
    ) -> None:
        self.rom_path = Path(rom_path)
        self.window = window
        self.sound = sound
        self.emulation_speed = emulation_speed
        self._closed = False
        self.last_battle_action_executed: bool = False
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

    def _tap_battle(
        self,
        button: str,
        hold_frames: int = 4,
        settle_frames: int = 10,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        self.press_button(button, hold_frames=hold_frames, settle_frames=settle_frames)
        if on_tick is not None:
            on_tick()

    def _wait_battle_menu_or_over(
        self,
        max_taps: int = 40,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        mem = self.pyboy.memory
        for _ in range(max_taps):
            if read_battle_mode(mem) == BattleMode.OVERWORLD or is_battle_main_menu(mem):
                return
            self._tap_battle("b", hold_frames=4, settle_frames=18, on_tick=on_tick)

    def _execute_fight_move(
        self,
        move_slot: int,
        max_wait_taps: int = 40,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        mem = self.pyboy.memory
        # Position main battle cursor at FIGHT (top-left) and enter Move menu.
        self._tap_battle("up", hold_frames=4, settle_frames=8, on_tick=on_tick)
        self._tap_battle("left", hold_frames=4, settle_frames=8, on_tick=on_tick)
        self._tap_battle("a", hold_frames=4, settle_frames=18, on_tick=on_tick)

        # In Pokémon Red, Move menu has wTopMenuItemY == 12 and 1-indexed wCurrentMenuItem (1..4),
        # and remembers the previously selected move between turns.
        if int(mem[TOP_MENU_ITEM_Y_ADDR]) == 12 and 1 <= int(mem[CUR_MENU_ITEM_ADDR]) <= 4:
            for _ in range(4):
                cur_slot = (int(mem[CUR_MENU_ITEM_ADDR]) & 0xFF) - 1
                if cur_slot == move_slot:
                    break
                btn = "down" if cur_slot < move_slot else "up"
                self._tap_battle(btn, hold_frames=4, settle_frames=8, on_tick=on_tick)
        else:
            for _ in range(move_slot):
                self._tap_battle("down", hold_frames=4, settle_frames=8, on_tick=on_tick)

        self._tap_battle("a", hold_frames=4, settle_frames=20, on_tick=on_tick)
        self._wait_battle_menu_or_over(max_taps=max_wait_taps, on_tick=on_tick)

    def execute_battle_action(
        self,
        action_idx: int,
        max_wait_taps: int = 40,
        on_tick: Callable[[], None] | None = None,
    ) -> GameState:
        """Execute a ``BattleMLP`` action index in ``{0, 1, 2, 3, 4}``.

        - ``0..3``: select ``FIGHT`` -> move slot ``0..3`` and tick through the turn,
          setting ``self.last_battle_action_executed = True``.
        - ``4``: select ``ITEM`` -> ``Potion`` on the active Pokémon if available. If no
          potion is present or the item menu cancels without consuming a potion, cleanly
          backs out of any open bag menu and returns with
          ``self.last_battle_action_executed = False`` (never executing a Python fallback
          move, so the caller can immediately re-query ``BattleMLP(..., has_potion=False)``).
        """
        action = int(action_idx)
        if action not in (0, 1, 2, 3, 4):
            raise ValueError(f"Invalid battle action_idx {action_idx!r}; expected 0..4")

        self.last_battle_action_executed = False
        mem = self.pyboy.memory
        if read_battle_mode(mem) == BattleMode.OVERWORLD:
            return self.get_state()

        # Wait until the FIGHT/PKMN/ITEM/RUN main battle menu is ready if a battle intro/text is running.
        if not is_battle_main_menu(mem):
            self._wait_battle_menu_or_over(max_taps=max_wait_taps, on_tick=on_tick)
            if read_battle_mode(mem) == BattleMode.OVERWORLD:
                return self.get_state()

        if action == 4:
            bag = read_bag_items(mem)
            potion_slot = next(
                (idx for idx, (iid, qty) in enumerate(bag) if iid == ITEM_POTION and qty > 0),
                None,
            )
            if potion_slot is None:
                return self.get_state()

            before_potions = sum(qty for iid, qty in bag if iid == ITEM_POTION)
            # Position main battle cursor at ITEM (bottom-left) and open bag.
            self._tap_battle("left", hold_frames=4, settle_frames=8, on_tick=on_tick)
            self._tap_battle("down", hold_frames=4, settle_frames=8, on_tick=on_tick)
            self._tap_battle("a", hold_frames=4, settle_frames=20, on_tick=on_tick)

            for _ in range(potion_slot):
                self._tap_battle("down", hold_frames=4, settle_frames=8, on_tick=on_tick)
            # Select Potion -> party menu.
            self._tap_battle("a", hold_frames=4, settle_frames=24, on_tick=on_tick)

            # Select active party Pokémon (usually slot 0).
            active_slot = int(mem[PLAYER_MON_NUMBER_ADDR]) & 0xFF
            if 0 < active_slot < 6:
                for _ in range(active_slot):
                    self._tap_battle("down", hold_frames=4, settle_frames=8, on_tick=on_tick)
            self._tap_battle("a", hold_frames=4, settle_frames=36, on_tick=on_tick)
            self._wait_battle_menu_or_over(max_taps=max_wait_taps, on_tick=on_tick)

            after_potions = sum(qty for iid, qty in read_bag_items(mem) if iid == ITEM_POTION)
            if read_battle_mode(mem) == BattleMode.OVERWORLD or after_potions < before_potions:
                self.last_battle_action_executed = True
                return self.get_state()

            # Potion was refused/cancelled: back out cleanly if still in a sub-menu, no fallback move.
            if not is_battle_main_menu(mem):
                self._tap_battle("b", hold_frames=4, settle_frames=14, on_tick=on_tick)
            return self.get_state()

        self._execute_fight_move(action, max_wait_taps=max_wait_taps, on_tick=on_tick)
        self.last_battle_action_executed = True
        return self.get_state()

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
