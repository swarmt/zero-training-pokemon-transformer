"""Draft & master 1080p YouTube video assembler with SRT and ElevenLabs audio auto-sync."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

# Ensure repository root is importable when invoked as `python scripts/assemble_video.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_CROSSFADE_SEC = 0.25
AUDIO_TAIL_PAD_SEC = 0.35
MIN_AUDIO_BEAT_SEC = 2.0

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_TIME_RE = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class SubtitleSegment:
    """Timed subtitle segment relative to a beat's start (in seconds)."""

    start_sec: float
    end_sec: float
    lines: tuple[str, ...]


@dataclass(frozen=True)
class SrtEntry:
    """Global SRT subtitle cue."""

    start_sec: float
    end_sec: float
    lines: tuple[str, ...]


@dataclass(frozen=True)
class BeatPlan:
    """Resolved timeline and source metadata for a single script beat."""

    index: int
    beat_id: str
    act: str
    text: str
    visual_type: str
    source: str
    start_sec_in_clip: float
    speed: float
    caption_badge: str
    duration_sec: float
    num_frames: int
    timeline_start_frame: int
    timeline_start_sec: float
    crossfade_in_frames: int
    audio_path: Path | None
    audio_duration_sec: float | None
    segments: tuple[SubtitleSegment, ...]


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    total_ms = max(0, int(round(seconds * 1000.0)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def write_srt(entries: list[SrtEntry], srt_path: Path) -> None:
    """Write sequential, non-overlapping SRT subtitles to disk."""
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    idx = 1
    for entry in entries:
        lines = [line.strip() for line in entry.lines if line.strip()]
        if not lines:
            continue
        start_s = max(0.0, entry.start_sec)
        end_s = max(start_s + 0.05, entry.end_sec)
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}\n"
            + "\n".join(lines)
        )
        idx += 1

    srt_path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


def probe_audio_duration(audio_path: Path, ffmpeg_exe: str | None = None) -> float:
    """Probe exact duration (seconds) of a WAV or MP3 audio file."""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                if rate > 0 and frames > 0:
                    return frames / float(rate)
        except wave.Error:
            pass

    exe = ffmpeg_exe or imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [exe, "-hide_banner", "-i", str(audio_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    match = _DURATION_RE.search(proc.stderr)
    if match:
        hours, mins, secs = int(match.group(1)), int(match.group(2)), float(match.group(3))
        dur = hours * 3600.0 + mins * 60.0 + secs
        if dur > 0.0:
            return dur

    # Fallback: decode to null and inspect the final reported time.
    proc_null = subprocess.run(
        [exe, "-hide_banner", "-i", str(audio_path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    matches = _TIME_RE.findall(proc_null.stderr)
    if matches:
        h_s, m_s, s_s = matches[-1]
        dur = int(h_s) * 3600.0 + int(m_s) * 60.0 + float(s_s)
        if dur > 0.0:
            return dur

    raise RuntimeError(f"Unable to probe audio duration for {audio_path}")


def _find_beat_audio(audio_dir: Path | None, beat_id: str) -> Path | None:
    if audio_dir is None or not audio_dir.exists():
        return None
    for ext in (".mp3", ".wav"):
        candidate = audio_dir / f"{beat_id}{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _resolve_beat_subtitles(
    beat: dict[str, Any],
    script_duration: float,
    actual_duration: float,
) -> tuple[SubtitleSegment, ...]:
    """Normalize either timed `subtitles` or static `subtitle_lines` onto actual duration."""
    timed = beat.get("subtitles")
    if isinstance(timed, list) and timed:
        scale = (actual_duration / script_duration) if script_duration > 0 else 1.0
        segments: list[SubtitleSegment] = []
        for seg in timed:
            raw_lines = seg.get("lines") or []
            lines = tuple(str(line).strip() for line in raw_lines if str(line).strip())
            if not lines:
                continue
            seg_start = max(0.0, min(actual_duration, float(seg.get("start", 0.0)) * scale))
            seg_end = max(
                seg_start + 0.05,
                min(actual_duration, float(seg.get("end", script_duration)) * scale),
            )
            segments.append(SubtitleSegment(start_sec=seg_start, end_sec=seg_end, lines=lines))
        if segments:
            return tuple(segments)

    raw_lines = beat.get("subtitle_lines")
    if isinstance(raw_lines, list) and raw_lines:
        lines = tuple(str(line).strip() for line in raw_lines if str(line).strip())
        if lines:
            return (SubtitleSegment(start_sec=0.0, end_sec=actual_duration, lines=lines),)

    text = str(beat.get("text", "")).strip()
    if text:
        wrapped = tuple(textwrap.wrap(text, width=52)[:2])
        if wrapped:
            return (SubtitleSegment(start_sec=0.0, end_sec=actual_duration, lines=wrapped),)

    return ()


def get_active_subtitle_lines(
    segments: tuple[SubtitleSegment, ...],
    t_local: float,
) -> list[str]:
    """Return subtitle lines active at beat-local time ``t_local``."""
    if not segments:
        return []
    for idx, seg in enumerate(segments):
        is_last = idx == len(segments) - 1
        if seg.start_sec <= t_local < seg.end_sec or (is_last and t_local >= seg.start_sec):
            return list(seg.lines)
    if t_local < segments[0].start_sec:
        return list(segments[0].lines)
    return list(segments[-1].lines)


def build_beat_plans(
    script_data: dict[str, Any],
    audio_dir: Path | None,
    fps: int,
    crossfade_sec: float = DEFAULT_CROSSFADE_SEC,
    max_beats: int | None = None,
    ffmpeg_exe: str | None = None,
) -> tuple[list[BeatPlan], list[SrtEntry], int]:
    """Build exact frame-aligned beat plans and non-overlapping SRT cues."""
    raw_beats = list(script_data.get("beats", []))
    if max_beats is not None and max_beats > 0:
        raw_beats = raw_beats[:max_beats]
    if not raw_beats:
        raise ValueError("Script contains no beats to assemble")

    base_cf_frames = max(0, int(round(crossfade_sec * fps)))
    plans: list[BeatPlan] = []
    cursor_frame = 0
    prev_num_frames = 0

    for idx, beat in enumerate(raw_beats):
        beat_id = str(beat["id"])
        act = str(beat.get("act", ""))
        text = str(beat.get("text", ""))
        script_dur = float(beat.get("duration_sec", 5.0))
        visual = beat["visual"]
        visual_type = str(visual["type"])
        source = str(visual["source"])
        start_sec_in_clip = float(visual.get("start_sec", 0.0))
        speed = float(visual.get("speed", 1.0))
        caption_badge = str(visual.get("caption_badge", ""))

        audio_path = _find_beat_audio(audio_dir, beat_id)
        audio_dur: float | None = None
        if audio_path is not None:
            audio_dur = probe_audio_duration(audio_path, ffmpeg_exe=ffmpeg_exe)
            duration_sec = max(MIN_AUDIO_BEAT_SEC, audio_dur + AUDIO_TAIL_PAD_SEC)
        else:
            duration_sec = max(0.2, script_dur)

        num_frames = max(1, int(round(duration_sec * fps)))
        actual_duration_sec = num_frames / float(fps)

        if idx == 0:
            cf_in = 0
        else:
            cf_in = min(base_cf_frames, prev_num_frames // 2, num_frames // 2)

        start_frame = cursor_frame - cf_in
        start_sec = start_frame / float(fps)
        segments = _resolve_beat_subtitles(beat, script_dur, actual_duration_sec)

        plans.append(
            BeatPlan(
                index=idx,
                beat_id=beat_id,
                act=act,
                text=text,
                visual_type=visual_type,
                source=source,
                start_sec_in_clip=start_sec_in_clip,
                speed=speed,
                caption_badge=caption_badge,
                duration_sec=actual_duration_sec,
                num_frames=num_frames,
                timeline_start_frame=start_frame,
                timeline_start_sec=start_sec,
                crossfade_in_frames=cf_in,
                audio_path=audio_path,
                audio_duration_sec=audio_dur,
                segments=segments,
            )
        )
        cursor_frame = start_frame + num_frames
        prev_num_frames = num_frames

    total_frames = cursor_frame

    # Build strictly non-overlapping SRT cues aligned to the final timeline.
    srt_entries: list[SrtEntry] = []
    for idx, plan in enumerate(plans):
        next_start = (
            plans[idx + 1].timeline_start_sec if idx + 1 < len(plans) else total_frames / float(fps)
        )
        for seg in plan.segments:
            cue_start = plan.timeline_start_sec + seg.start_sec
            cue_end = min(plan.timeline_start_sec + seg.end_sec, next_start)
            if cue_end <= cue_start + 0.02:
                cue_end = min(next_start, cue_start + 0.1)
            if cue_end > cue_start:
                srt_entries.append(SrtEntry(start_sec=cue_start, end_sec=cue_end, lines=seg.lines))

    return plans, srt_entries, total_frames


def iter_broll_frames(
    clip_path: Path,
    start_sec: float,
    speed: float,
    num_frames: int,
    out_fps: int,
    width: int,
    height: int,
) -> Iterator[np.ndarray]:
    """Stream RGB frames from an MP4 B-roll clip with speed and clean EOF hold."""
    if not clip_path.is_file():
        raise FileNotFoundError(f"B-roll clip not found: {clip_path}")

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open B-roll video: {clip_path}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 0.0:
            src_fps = float(out_fps)
        total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        effective_speed = speed if speed > 0.0 else 1.0

        raw_start_frame = max(0, int(round(max(0.0, start_sec) * src_fps)))
        if total_src > 0 and raw_start_frame >= total_src:
            start_frame = raw_start_frame % total_src
        else:
            start_frame = raw_start_frame

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        current_src_idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0))
        last_rgb: np.ndarray | None = None
        eof = False

        def _convert_frame(bgr: np.ndarray) -> np.ndarray:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[0] != height or rgb.shape[1] != width:
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            return rgb

        for k in range(num_frames):
            target_idx = start_frame + int(round((k / float(out_fps)) * effective_speed * src_fps))

            if not eof:
                # Decode first frame or advance until current_src_idx > target_idx.
                while last_rgb is None or current_src_idx <= target_idx:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        eof = True
                        break
                    last_rgb = _convert_frame(frame_bgr)
                    current_src_idx += 1

            if last_rgb is None:
                # Fallback black frame if video had zero decodable frames.
                last_rgb = np.zeros((height, width, 3), dtype=np.uint8)

            yield last_rgb
    finally:
        cap.release()


def _decode_audio_to_pcm(
    audio_path: Path,
    ffmpeg_exe: str,
    sample_rate: int = 48000,
    channels: int = 2,
) -> np.ndarray:
    """Decode any audio file into a ``(N, channels)`` int16 numpy array via ffmpeg."""
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    raw = proc.stdout
    usable = (len(raw) // (2 * channels)) * (2 * channels)
    if usable == 0:
        return np.zeros((0, channels), dtype=np.int16)
    return np.frombuffer(raw[:usable], dtype=np.int16).reshape(-1, channels)


def _build_master_audio_wav(
    plans: list[BeatPlan],
    total_duration_sec: float,
    wav_path: Path,
    ffmpeg_exe: str,
    sample_rate: int = 48000,
    channels: int = 2,
) -> None:
    """Mix beat audio tracks onto exact timeline offsets with silence padding."""
    total_samples = max(1, int(round(total_duration_sec * sample_rate)))
    mix_buf = np.zeros((total_samples, channels), dtype=np.int32)

    for plan in plans:
        if plan.audio_path is None:
            continue
        pcm = _decode_audio_to_pcm(
            plan.audio_path,
            ffmpeg_exe=ffmpeg_exe,
            sample_rate=sample_rate,
            channels=channels,
        )
        if pcm.shape[0] == 0:
            continue
        start_sample = max(0, int(round(plan.timeline_start_sec * sample_rate)))
        if start_sample >= total_samples:
            continue
        end_sample = min(total_samples, start_sample + pcm.shape[0])
        take = end_sample - start_sample
        mix_buf[start_sample:end_sample] += pcm[:take].astype(np.int32)

    clipped = np.clip(mix_buf, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(clipped.tobytes())


def _mux_video_and_audio(
    video_path: Path,
    audio_wav_path: Path,
    output_path: Path,
    ffmpeg_exe: str,
) -> None:
    """Mux encoded H.264 video with AAC 192k narration audio without re-encoding video."""
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-i",
            str(audio_wav_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio mux failed: {proc.stderr.strip()}")


def _iter_beat_frames(
    plan: BeatPlan,
    broll_dir: Path,
    fps: int,
    width: int,
    height: int,
    burn_subs: bool,
    render_graphic_clip: Any,
    burn_subtitle_overlay: Any,
) -> Iterator[np.ndarray]:
    """Generate all frames for a single beat, optionally with burned subtitles."""
    if plan.visual_type == "broll":
        filename = plan.source if plan.source.endswith(".mp4") else f"{plan.source}.mp4"
        raw_iter = iter_broll_frames(
            clip_path=broll_dir / filename,
            start_sec=plan.start_sec_in_clip,
            speed=plan.speed,
            num_frames=plan.num_frames,
            out_fps=fps,
            width=width,
            height=height,
        )
    elif plan.visual_type == "graphic":
        raw_iter = render_graphic_clip(plan.source, plan.duration_sec, fps=fps)
    else:
        raise ValueError(f"Unsupported visual.type={plan.visual_type!r} in {plan.beat_id}")

    last_frame: np.ndarray | None = None
    produced = 0
    for frame in raw_iter:
        if produced >= plan.num_frames:
            break
        if frame.shape[0] != height or frame.shape[1] != width:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        last_frame = frame

        if burn_subs:
            t_local = produced / float(fps)
            lines = get_active_subtitle_lines(plan.segments, t_local)
            out = burn_subtitle_overlay(
                frame,
                lines,
                act_label=plan.act,
                badge_text=plan.caption_badge,
            )
            yield np.ascontiguousarray(out, dtype=np.uint8)
        else:
            yield np.ascontiguousarray(frame, dtype=np.uint8)
        produced += 1

    # Guarantee exact planned frame count even if a graphic generator yields 1 frame short.
    while produced < plan.num_frames:
        fallback = (
            last_frame if last_frame is not None else np.zeros((height, width, 3), dtype=np.uint8)
        )
        if burn_subs:
            t_local = produced / float(fps)
            lines = get_active_subtitle_lines(plan.segments, t_local)
            out = burn_subtitle_overlay(
                fallback,
                lines,
                act_label=plan.act,
                badge_text=plan.caption_badge,
            )
            yield np.ascontiguousarray(out, dtype=np.uint8)
        else:
            yield np.ascontiguousarray(fallback, dtype=np.uint8)
        produced += 1


def _load_graphics_backend(
    script_data: dict[str, Any],
    graphics_version: str = "v2",
) -> tuple[Any, Any]:
    """Load the obsidian-black 422-parameter graphics & subtitle overlay engine."""
    from video.graphics_v2 import burn_subtitle_overlay, render_graphic_clip

    return burn_subtitle_overlay, render_graphic_clip


def assemble_video(
    script_path: Path,
    broll_dir: Path,
    audio_dir: Path | None,
    output_path: Path,
    srt_path: Path,
    *,
    burn_subs: bool = True,
    max_beats: int | None = None,
    crossfade_sec: float = DEFAULT_CROSSFADE_SEC,
    preset: str = "fast",
    graphics_version: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Assemble the complete draft or audio-synced YouTube MP4 and SRT file."""
    t0 = time.perf_counter()
    script_data = json.loads(script_path.read_text(encoding="utf-8"))
    burn_subtitle_overlay, render_graphic_clip = _load_graphics_backend(
        script_data,
        graphics_version=graphics_version,
    )
    fps = int(script_data.get("fps", 30))
    res = script_data.get("resolution", [1920, 1080])
    width, height = int(res[0]), int(res[1])

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    plans, srt_entries, total_frames = build_beat_plans(
        script_data=script_data,
        audio_dir=audio_dir,
        fps=fps,
        crossfade_sec=crossfade_sec,
        max_beats=max_beats,
        ffmpeg_exe=ffmpeg_exe,
    )

    has_audio = any(p.audio_path is not None for p in plans)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_srt(srt_entries, srt_path)

    with tempfile.TemporaryDirectory(prefix="poke_assemble_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        video_target = (tmp_root / "video_only.mp4") if has_audio else output_path

        cmd = [
            ffmpeg_exe,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            preset,
            "-movflags",
            "+faststart",
            str(video_target),
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None
        assert proc.stderr is not None

        frames_written = 0
        try:
            prev_tail: list[np.ndarray] = []

            for i, plan in enumerate(plans):
                next_cf = plans[i + 1].crossfade_in_frames if i + 1 < len(plans) else 0
                cf_in = plan.crossfade_in_frames

                # Flush any excess frames from prev_tail before blending.
                if len(prev_tail) > cf_in:
                    for extra in prev_tail[: len(prev_tail) - cf_in]:
                        proc.stdin.write(extra.tobytes())
                        frames_written += 1
                    prev_tail = prev_tail[len(prev_tail) - cf_in :]

                new_tail: list[np.ndarray] = []
                tail_start = plan.num_frames - next_cf

                for f_idx, frame in enumerate(
                    _iter_beat_frames(
                        plan=plan,
                        broll_dir=broll_dir,
                        fps=fps,
                        width=width,
                        height=height,
                        burn_subs=burn_subs,
                        render_graphic_clip=render_graphic_clip,
                        burn_subtitle_overlay=burn_subtitle_overlay,
                    )
                ):
                    if f_idx < cf_in and f_idx < len(prev_tail):
                        alpha = (f_idx + 1) / float(cf_in + 1)
                        out_frame = cv2.addWeighted(
                            prev_tail[f_idx],
                            1.0 - alpha,
                            frame,
                            alpha,
                            0.0,
                        )
                    else:
                        out_frame = frame

                    if f_idx >= tail_start:
                        new_tail.append(out_frame)
                    else:
                        proc.stdin.write(out_frame.tobytes())
                        frames_written += 1

                prev_tail = new_tail
                if verbose:
                    print(
                        f"[{i + 1:02d}/{len(plans):02d}] {plan.beat_id} "
                        f"({plan.visual_type}:{plan.source}) "
                        f"{plan.duration_sec:.2f}s"
                        + (" [audio]" if plan.audio_path else " [silent]")
                    )

            for tail_frame in prev_tail:
                proc.stdin.write(tail_frame.tobytes())
                frames_written += 1
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
            ret = proc.wait()

        if ret != 0:
            raise RuntimeError(f"ffmpeg video encoding failed (exit {ret}): {stderr_text.strip()}")

        total_duration_sec = frames_written / float(fps)
        if has_audio:
            master_wav = tmp_root / "master_audio.wav"
            _build_master_audio_wav(
                plans=plans,
                total_duration_sec=total_duration_sec,
                wav_path=master_wav,
                ffmpeg_exe=ffmpeg_exe,
            )
            _mux_video_and_audio(
                video_path=video_target,
                audio_wav_path=master_wav,
                output_path=output_path,
                ffmpeg_exe=ffmpeg_exe,
            )

    elapsed = time.perf_counter() - t0
    size_bytes = output_path.stat().st_size
    summary = {
        "output_path": str(output_path),
        "srt_path": str(srt_path),
        "beats": len(plans),
        "srt_entries": len(srt_entries),
        "frames": frames_written,
        "fps": fps,
        "duration_sec": round(frames_written / float(fps), 2),
        "has_audio": has_audio,
        "size_bytes": size_bytes,
        "elapsed_sec": round(elapsed, 2),
    }
    if verbose:
        print(
            f"Assembled {output_path} ({summary['duration_sec']:.2f}s, "
            f"{size_bytes / (1024 * 1024):.2f} MB, {len(plans)} beats, "
            f"{len(srt_entries)} SRT cues) in {elapsed:.1f}s"
        )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble draft or ElevenLabs-synced 1080p YouTube video from video/script_384.json.",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=Path("video/script_384.json"),
        help="Path to storyboard script JSON (default: video/script_384.json)",
    )
    parser.add_argument(
        "--broll-dir",
        type=Path,
        default=Path("outputs/broll_v2"),
        help="Directory containing hero B-roll MP4 clips (default: outputs/broll_v2)",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("outputs/audio"),
        help="Optional directory with per-beat ElevenLabs MP3/WAV files (default: outputs/audio)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/draft_video_subtitled.mp4"),
        help="Output MP4 path (default: outputs/draft_video_subtitled.mp4)",
    )
    parser.add_argument(
        "--srt",
        type=Path,
        default=Path("outputs/draft_video.srt"),
        help="Output SRT subtitle path (default: outputs/draft_video.srt)",
    )
    parser.add_argument(
        "--no-burn-subs",
        action="store_true",
        help="Export clean master video without burned-in subtitles",
    )
    parser.add_argument(
        "--max-beats",
        type=int,
        default=None,
        help="Optional cap on number of beats for fast smoke testing",
    )
    parser.add_argument(
        "--crossfade",
        type=float,
        default=DEFAULT_CROSSFADE_SEC,
        help="Cross-dissolve transition duration in seconds (default: 0.25)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="fast",
        help="x264 encoder preset (default: fast)",
    )
    parser.add_argument(
        "--graphics-version",
        choices=("auto", "v1", "v2"),
        default="auto",
        help="Graphics/subtitle module (default: auto-detect v1 vs obsidian v2)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    assemble_video(
        script_path=args.script,
        broll_dir=args.broll_dir,
        audio_dir=args.audio_dir,
        output_path=args.output,
        srt_path=args.srt,
        burn_subs=not args.no_burn_subs,
        max_beats=args.max_beats,
        crossfade_sec=args.crossfade,
        preset=args.preset,
        graphics_version=args.graphics_version,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
