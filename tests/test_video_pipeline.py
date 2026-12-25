"""Tests for the video script, motion graphics, subtitle overlay, assembler, and ElevenLabs hook."""

from __future__ import annotations

import json
import re
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import assemble_video, generate_elevenlabs

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "video" / "script.json"
BROLL_DIR = REPO_ROOT / "outputs" / "broll"

VALID_BROLL_IDS = {
    "01_viridian_slowmo_wave",
    "02_synthetic_maze_montage",
    "03_pallet_npc_avoidance",
    "04_oaks_lab_and_rival",
    "05_viridian_forest_walkthrough",
    "06_squirtle_vs_brock",
    "07_bulbasaur_oneshot_brock",
    "08_charmander_hardmode_brock",
    "09_viridian_obstacle_reroute",
    "10_reds_house_escape",
    "11_route1_north_run",
    "12_viridian_city_and_mart",
    "13_route1_return_pokedex",
    "14_route2_and_forest_gate",
    "15_pewter_city_and_pokecenter",
    "16_zoom_activations_overworld",
    "17_zoom_battle_matrix",
    "18_random_start_generalization",
    "19_three_starters_triptych",
    "20_synthetic_snake_maze",
}

VALID_GRAPHIC_IDS = {
    "card_contrast",
    "card_papers",
    "card_token_anatomy",
    "card_attention_math",
    "card_wram_memory_map",
    "card_audit_before_after",
    "card_compression",
    "card_battle_mlp_diagram",
    "card_honest_verdict",
    "card_part2_teaser",
}

BANNED_CLICHES = (
    "dive deep",
    "groundbreaking",
    "game-changer",
    "buckle up",
    "mind-blowing",
    "in today's world",
    "revolutionize",
    "hey guys",
    "welcome back",
    "let's explore",
    "unleash",
    "without further ado",
)

_SRT_TIME_LINE_RE = re.compile(
    r"^\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}$"
)


def _write_test_wav(path: Path, duration_sec: float, sample_rate: int = 24000) -> None:
    n_samples = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    samples = (np.sin(2.0 * np.pi * 440.0 * t) * 4000.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def _parse_srt_blocks(srt_text: str) -> list[tuple[int, str, list[str]]]:
    blocks = [b.strip() for b in srt_text.strip().split("\n\n") if b.strip()]
    parsed: list[tuple[int, str, list[str]]] = []
    for block in blocks:
        lines = block.splitlines()
        assert len(lines) >= 3, f"Malformed SRT block: {block!r}"
        idx = int(lines[0].strip())
        timing = lines[1].strip()
        assert _SRT_TIME_LINE_RE.match(timing), f"Invalid SRT timestamp line: {timing!r}"
        parsed.append((idx, timing, lines[2:]))
    return parsed


def test_script_json_schema_integrity_and_citations() -> None:
    assert SCRIPT_PATH.is_file(), f"Missing {SCRIPT_PATH}"
    data = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))

    assert isinstance(data.get("title"), str) and data["title"].strip()
    assert data.get("fps") == 30
    assert data.get("resolution") == [1920, 1080]

    beats = data.get("beats")
    assert isinstance(beats, list) and len(beats) >= 20

    seen_ids: set[str] = set()
    full_narration_parts: list[str] = []

    for beat in beats:
        beat_id = beat["id"]
        assert beat_id not in seen_ids, f"Duplicate beat id: {beat_id}"
        seen_ids.add(beat_id)

        assert isinstance(beat.get("act"), str) and beat["act"].strip()
        text = beat.get("text", "")
        assert isinstance(text, str) and text.strip()
        full_narration_parts.append(text)

        dur = float(beat["duration_sec"])
        assert 1.5 <= dur <= 30.0, f"Unexpected duration_sec={dur} on {beat_id}"

        visual = beat["visual"]
        vtype = visual["type"]
        source = visual["source"]
        if vtype == "broll":
            assert source in VALID_BROLL_IDS, f"Unknown broll source {source!r} in {beat_id}"
        elif vtype == "graphic":
            assert source in VALID_GRAPHIC_IDS, f"Unknown graphic source {source!r} in {beat_id}"
        else:
            pytest.fail(f"Invalid visual type {vtype!r} in {beat_id}")

        # Validate subtitle line lengths (supports subtitle_lines and/or timed subtitles).
        sub_segments = beat.get("subtitles")
        sub_lines = beat.get("subtitle_lines")
        assert sub_segments or sub_lines, f"Beat {beat_id} has neither subtitles nor subtitle_lines"

        if sub_lines:
            assert 1 <= len(sub_lines) <= 2, f"Too many subtitle_lines in {beat_id}: {sub_lines}"
            for line in sub_lines:
                assert len(line) <= 62, f"Subtitle line too long ({len(line)} chars) in {beat_id}: {line!r}"

        if sub_segments:
            for seg in sub_segments:
                lines = seg["lines"]
                assert 1 <= len(lines) <= 2, f"Too many lines in timed subtitle segment of {beat_id}"
                for line in lines:
                    assert len(line) <= 62, f"Timed subtitle line too long ({len(line)} chars) in {beat_id}: {line!r}"

    full_text_lower = " ".join(full_narration_parts).lower()

    # Zero banned AI-slop clichés.
    for cliche in BANNED_CLICHES:
        assert cliche not in full_text_lower, f"Banned cliché {cliche!r} found in narration"

    # Foundational papers and verified numbers must be accurately cited.
    assert "whidden" in full_text_lower
    assert "weiss" in full_text_lower or "rasp" in full_text_lower
    assert "tracr" in full_text_lower or "lindner" in full_text_lower
    assert "giannou" in full_text_lower
    assert "elsayed" in full_text_lower or "loopedwsp" in full_text_lower
    assert "659" in full_text_lower
    assert "394" in full_text_lower
    assert "265" in full_text_lower


def test_script_anti_repetition_and_non_overlapping_broll() -> None:
    data = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))
    beats = data["beats"]

    graphic_counts: dict[str, int] = {}
    broll_windows: dict[str, list[tuple[float, float, str]]] = {}
    prev_source: str | None = None
    consecutive_run = 0

    for beat in beats:
        beat_id = beat["id"]
        visual = beat["visual"]
        vtype = visual["type"]
        source = visual["source"]

        if source == prev_source:
            consecutive_run += 1
        else:
            prev_source = source
            consecutive_run = 1
        assert consecutive_run <= 2, (
            f"Visual source {source!r} repeated {consecutive_run} consecutive times at {beat_id}"
        )

        if vtype == "graphic":
            graphic_counts[source] = graphic_counts.get(source, 0) + 1
            assert graphic_counts[source] <= 1, (
                f"Graphic card {source!r} used {graphic_counts[source]} times (max 1)"
            )
        elif vtype == "broll":
            start = float(visual.get("start_sec", 0.0))
            speed = float(visual.get("speed", 1.0))
            dur = float(beat["duration_sec"])
            end = start + dur * (speed if speed > 0 else 1.0)
            broll_windows.setdefault(source, []).append((start, end, beat_id))

    for source, windows in broll_windows.items():
        assert len(windows) <= 2, (
            f"B-roll clip {source!r} used {len(windows)} times (max 2): {windows}"
        )
        ordered = sorted(windows, key=lambda w: w[0])
        for (s1, e1, id1), (s2, e2, id2) in zip(ordered, ordered[1:], strict=False):
            assert e1 <= s2 + 1e-3, (
                f"Overlapping B-roll windows on {source!r}: "
                f"{id1} [{s1:.2f}, {e1:.2f}] overlaps {id2} [{s2:.2f}, {e2:.2f}]"
            )


def test_script_zero_em_dashes_canonical_subtitles_and_safe_glyphs() -> None:
    data = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))
    beats = data["beats"]

    def _norm(text: str) -> str:
        return " ".join(text.split()).lower()

    for beat in beats:
        beat_id = beat["id"]
        text = str(beat["text"])
        act = str(beat.get("act", ""))
        badge = str(beat["visual"].get("caption_badge", ""))

        assert "\u2014" not in text, f"Em-dash found in {beat_id} text: {text!r}"
        assert "\u2016" not in badge, f"Unsupported glyph '‖' in {beat_id} caption_badge: {badge!r}"
        assert "\u2016" not in act, f"Unsupported glyph '‖' in {beat_id} act: {act!r}"
        assert "\u2016" not in text, f"Unsupported glyph '‖' in {beat_id} text: {text!r}"

        for line in beat.get("subtitle_lines") or []:
            assert "\u2014" not in line, f"Em-dash found in {beat_id} subtitle_lines: {line!r}"
            assert "\u2016" not in line, f"Unsupported glyph '‖' in {beat_id} subtitle_lines: {line!r}"

        timed = beat.get("subtitles") or []
        assert timed, f"Expected timed subtitles array on {beat_id}"
        joined_parts: list[str] = []
        for seg in timed:
            for line in seg.get("lines") or []:
                assert "\u2014" not in line, f"Em-dash found in {beat_id} subtitles: {line!r}"
                assert "\u2016" not in line, f"Unsupported glyph '‖' in {beat_id} subtitles: {line!r}"
                joined_parts.append(line)

        assert _norm(" ".join(joined_parts)) == _norm(text), (
            f"Subtitle wording drift in {beat_id}:\n"
            f"  text:      {text!r}\n"
            f"  subtitles: {' '.join(joined_parts)!r}"
        )


def test_render_graphic_clip_and_burn_subtitle_overlay() -> None:
    from video.graphics import burn_subtitle_overlay, render_graphic_clip

    for graphic_id in sorted(VALID_GRAPHIC_IDS):
        frames = list(render_graphic_clip(graphic_id, duration_sec=0.2, fps=10))
        assert len(frames) >= 2, f"{graphic_id} yielded too few frames"
        frame = frames[-1]
        assert frame.shape == (1080, 1920, 3)
        assert frame.dtype == np.uint8
        assert frame.std() > 1.0, f"{graphic_id} appears blank"

        overlaid = burn_subtitle_overlay(
            frame,
            ["Six hundred fifty-nine hand-written weights.", "Zero gradient steps."],
            act_label="ACT 1 • COLD OPEN",
            badge_text="659 PARAMS • 2.57 KB",
        )
        assert overlaid.shape == (1080, 1920, 3)
        assert overlaid.dtype == np.uint8
        assert not np.array_equal(frame, overlaid)


def test_assemble_video_max_beats_2_and_audio_sync(tmp_path: Path) -> None:
    # 1. Smoke test directly on video/script.json (with --max-beats 2) if B-roll exists,
    # otherwise test on a 2-beat graphic-only script derived from video/script.json.
    out_mp4 = tmp_path / "draft_2beats.mp4"
    out_srt = tmp_path / "draft_2beats.srt"

    data = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))
    first_two = data["beats"][:2]
    broll_ready = all(
        (BROLL_DIR / f"{b['visual']['source']}.mp4").is_file()
        for b in first_two
        if b["visual"]["type"] == "broll"
    )
    assert broll_ready, f"Expected B-roll clips for first 2 beats in {BROLL_DIR}"

    ret = assemble_video.main(
        [
            "--script",
            str(SCRIPT_PATH),
            "--broll-dir",
            str(BROLL_DIR),
            "--audio-dir",
            str(tmp_path / "empty_audio"),
            "--output",
            str(out_mp4),
            "--srt",
            str(out_srt),
            "--max-beats",
            "2",
            "--preset",
            "ultrafast",
        ]
    )
    assert ret == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 10_000
    assert out_srt.is_file()

    cap = cv2.VideoCapture(str(out_mp4))
    try:
        assert cap.isOpened()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        assert ok and frame is not None
        assert (width, height) == (1920, 1080)
        assert frame_count > 30
    finally:
        cap.release()

    srt_blocks = _parse_srt_blocks(out_srt.read_text(encoding="utf-8"))
    assert len(srt_blocks) >= 2
    assert [b[0] for b in srt_blocks] == list(range(1, len(srt_blocks) + 1))

    # 2. Verify ElevenLabs audio auto-sync adapts beat duration and muxes AAC audio cleanly.
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_test_wav(audio_dir / "sync_01.wav", duration_sec=2.1)

    mini_script = tmp_path / "mini_script.json"
    mini_script.write_text(
        json.dumps(
            {
                "title": "Audio Sync Smoke",
                "fps": 30,
                "resolution": [1920, 1080],
                "beats": [
                    {
                        "id": "sync_01",
                        "act": "ACT 1",
                        "text": "Short narration test beat.",
                        "subtitle_lines": ["Short narration test beat."],
                        "duration_sec": 6.0,
                        "visual": {
                            "type": "graphic",
                            "source": "card_contrast",
                            "start_sec": 0.0,
                            "speed": 1.0,
                            "caption_badge": "TEST",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    synced_mp4 = tmp_path / "synced.mp4"
    synced_srt = tmp_path / "synced.srt"
    summary = assemble_video.assemble_video(
        script_path=mini_script,
        broll_dir=BROLL_DIR,
        audio_dir=audio_dir,
        output_path=synced_mp4,
        srt_path=synced_srt,
        burn_subs=False,
        preset="ultrafast",
        verbose=False,
    )
    assert summary["has_audio"] is True
    # 2.1s wav + 0.35s tail padding = 2.45s (instead of script's 6.0s).
    assert 2.35 <= summary["duration_sec"] <= 2.60
    assert synced_mp4.is_file() and synced_mp4.stat().st_size > 5_000


def test_generate_elevenlabs_dry_run_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    out_dir = tmp_path / "audio_out"

    rc = generate_elevenlabs.main(
        [
            "--script",
            str(SCRIPT_PATH),
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert "[dry-run]" in captured.out
    assert "beat_001" in captured.out

    # Without --dry-run and without API key, exits cleanly with non-zero error code.
    rc_missing_key = generate_elevenlabs.main(
        [
            "--script",
            str(SCRIPT_PATH),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_missing_key != 0
