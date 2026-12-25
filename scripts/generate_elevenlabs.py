"""Zero-extra-dependency ElevenLabs voiceover generator for video/script.json."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ELEVENLABS_API_BASE = "https://api.elevenlabs.io/v1"
DEFAULT_VOICE_ID = "pNInz6obpgDQGcFmaJgB"
DEFAULT_MODEL_ID = "eleven_multilingual_v2"


def build_tts_request_payload(
    text: str,
    *,
    model_id: str,
    stability: float,
    similarity_boost: float,
    style: float,
    previous_text: str | None = None,
    next_text: str | None = None,
) -> dict[str, Any]:
    """Construct the JSON body for ElevenLabs text-to-speech."""
    payload: dict[str, Any] = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": float(stability),
            "similarity_boost": float(similarity_boost),
            "style": float(style),
            "use_speaker_boost": True,
        },
    }
    if previous_text:
        payload["previous_text"] = previous_text
    if next_text:
        payload["next_text"] = next_text
    return payload


def synthesize_beat(
    *,
    api_key: str,
    voice_id: str,
    output_format: str,
    payload: dict[str, Any],
    timeout: float = 60.0,
) -> bytes:
    """Call ElevenLabs TTS endpoint via stdlib urllib and return raw MP3 bytes."""
    query = urllib.parse.urlencode({"output_format": output_format})
    url = f"{ELEVENLABS_API_BASE}/text-to-speech/{urllib.parse.quote(voice_id, safe='')}?{query}"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"ElevenLabs API error HTTP {exc.code}: {err_body[:400]}"
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate per-beat ElevenLabs narration MP3s from video/script.json.",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=Path("video/script.json"),
        help="Path to storyboard script JSON (default: video/script.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/audio"),
        help="Directory for generated MP3 files (default: outputs/audio)",
    )
    parser.add_argument(
        "--voice-id",
        type=str,
        default=DEFAULT_VOICE_ID,
        help=f"ElevenLabs voice ID (default: {DEFAULT_VOICE_ID})",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"ElevenLabs TTS model ID (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--stability",
        type=float,
        default=0.45,
        help="Voice stability [0.0..1.0] (default: 0.45)",
    )
    parser.add_argument(
        "--similarity-boost",
        type=float,
        default=0.75,
        help="Voice similarity boost [0.0..1.0] (default: 0.75)",
    )
    parser.add_argument(
        "--style",
        type=float,
        default=0.10,
        help="Voice style exaggeration [0.0..1.0] (default: 0.10)",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        default="mp3_44100_128",
        help="ElevenLabs output_format query parameter (default: mp3_44100_128)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Generate only specific beat ID(s), comma-separated (e.g. beat_001 or beat_001,beat_002)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing audio files instead of skipping them",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned requests and character counts without calling the API or requiring an API key",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    script_data = json.loads(args.script.read_text(encoding="utf-8"))
    all_beats: list[dict[str, Any]] = list(script_data.get("beats", []))

    only_set: set[str] | None = None
    if args.only:
        only_set = {item.strip() for item in args.only.split(",") if item.strip()}

    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not args.dry_run and not api_key:
        print(
            "Error: ELEVENLABS_API_KEY environment variable is required unless --dry-run is set.",
            file=sys.stderr,
        )
        return 2

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    selected_count = 0
    total_chars = 0
    skipped = 0
    generated = 0

    for idx, beat in enumerate(all_beats):
        beat_id = str(beat["id"])
        if only_set is not None and beat_id not in only_set:
            continue

        selected_count += 1
        text = str(beat.get("text", "")).strip()
        out_path = args.out_dir / f"{beat_id}.mp3"
        note = str(beat.get("elevenlabs_note", "")).strip()

        if out_path.exists() and not args.force:
            skipped += 1
            print(f"[skip] {beat_id} -> {out_path} (already exists; use --force to overwrite)")
            continue

        prev_text = str(all_beats[idx - 1].get("text", "")).strip() if idx > 0 else None
        next_text = (
            str(all_beats[idx + 1].get("text", "")).strip()
            if idx + 1 < len(all_beats)
            else None
        )
        payload = build_tts_request_payload(
            text,
            model_id=args.model_id,
            stability=args.stability,
            similarity_boost=args.similarity_boost,
            style=args.style,
            previous_text=prev_text,
            next_text=next_text,
        )
        total_chars += len(text)

        if args.dry_run:
            note_suffix = f" | note: {note}" if note else ""
            print(
                f"[dry-run] {beat_id} ({len(text)} chars) -> {out_path} "
                f"(voice={args.voice_id}, model={args.model_id}){note_suffix}"
            )
            continue

        audio_bytes = synthesize_beat(
            api_key=api_key,
            voice_id=args.voice_id,
            output_format=args.output_format,
            payload=payload,
        )
        tmp_path = out_path.with_suffix(".mp3.tmp")
        tmp_path.write_bytes(audio_bytes)
        tmp_path.replace(out_path)
        generated += 1
        print(f"[ok] {beat_id} -> {out_path} ({len(audio_bytes) / 1024:.1f} KB)")

    if only_set is not None and selected_count == 0:
        print(f"Error: no beats matched --only={args.only!r}", file=sys.stderr)
        return 1

    mode_label = "DRY RUN" if args.dry_run else "DONE"
    print(
        f"[{mode_label}] selected={selected_count}, generated={generated}, "
        f"skipped={skipped}, chars={total_chars}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
