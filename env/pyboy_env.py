"""PyBoy v2.9+ wrapper for Pokémon Red (US)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from env.ram_map import (
    PLAYER_X_ADDR,
    PLAYER_Y_ADDR,
    TILEMAP_COLS,
    TILEMAP_ROWS,
    GameState,
    extract_walkable_from_tilemap,
    read_npc_local_positions,
    read_passable_tiles,
    read_ram_state,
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

        if pyboy_instance is not None:
            self.pyboy = pyboy_instance
            self._owns_pyboy = False
        else:
            if not self.rom_path.is_file():
                raise FileNotFoundError(
                    f"Pokémon Red ROM not found at '{self.rom_path}'. "
                    "Place your ROM at 'roms/pokemon_red.gb' or provide a valid rom_path."
                )
            from pyboy import PyBoy

            self.pyboy = PyBoy(
                str(self.rom_path),
                window=window,
                sound_emulated=sound,
                sound_volume=100 if sound else 0,
            )
            self.pyboy.set_emulation_speed(emulation_speed)
            self._owns_pyboy = True

    def reset_to_state(self, state_path: str | Path) -> GameState:
        """Load a PyBoy ``.state`` snapshot from disk and return the refreshed ``GameState``."""
        path = Path(state_path)
        if not path.is_file():
            raise FileNotFoundError(f"PyBoy state file not found: '{path}'")
        with path.open("rb") as f:
            self.pyboy.load_state(f)
        return self.get_state()

    def save_state(self, state_path: str | Path) -> None:
        """Save the complete PyBoy emulator state to ``state_path``."""
        path = Path(state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            self.pyboy.save_state(f)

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

    def get_state(self) -> GameState:
        """Read current WRAM fields and local collision grid as a ``GameState``."""
        local_walkable, local_player_xy = self.get_local_walkable_grid()
        return read_ram_state(
            self.pyboy.memory,
            local_walkable=local_walkable,
            local_player_xy=local_player_xy,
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
