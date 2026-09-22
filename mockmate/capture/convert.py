"""Epic 3 / Story 13: the ffmpeg conversion seam.

Turns one Story 12 raw clip (a browser-native webm/mp4 that carries both the
audio and video tracks) into the ``mockmate.storage`` suffixes — ``.wav`` audio
+ ``.mp4`` video. This module is the only place that runs ffmpeg; everything
later (Epics 4+) consumes the persisted segments, never the raw clip.

Why a seam: ffmpeg probes/encodes locally, is optional at runtime, and can be
swapped for another demuxer later — so callers depend on
:func:`normalize` / :class:`Conversion`, not on a concrete binary. The
:class:`Conversion` reports success so the caller (``capture/segmenter.py``)
can gracefully keep the raw format and flag the segment instead of crashing.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Conversion:
    """Outcome of normalizing one raw clip: paths plus a converted/fallback bit."""

    audio_path: str
    video_path: str
    converted: bool
    note: str | None


def ffmpeg_available(name: str | None = None) -> str | None:
    """Resolve an ffmpeg binary, or ``None`` if it cannot be found.

    ``None`` (the production path) searches ``PATH``. An explicit ``name`` —
    e.g. a fake script under test — is accepted when the file exists; a
    nonexistent path resolves to ``None`` so callers take the fallback.
    """
    if name is None:
        return shutil.which("ffmpeg")
    return name if Path(name).exists() else None


def normalize(
    raw_path: str | Path,
    audio_path: str | Path,
    video_path: str | Path,
    *,
    ffmpeg_bin: str,
) -> Conversion:
    """Demux ``raw_path`` into ``audio_path`` (``.wav``) and ``video_path`` (``.mp4``).

    One ffmpeg invocation writes both outputs: an uncompressed PCM audio track
    (librosa / faster-whisper friendly) and an H.264 video with faststart, so
    the ``.mp4`` plays in browsers/Gradio. Returns ``converted=True`` only when
    the process exited 0 and both files exist; otherwise a ``converted=False``
    :class:`Conversion` the caller can fall back on (partial outputs ignored).
    """
    src = str(raw_path)
    args = [
        ffmpeg_bin,
        "-y",
        "-i",
        src,
        "-vn",
        "-acodec",
        "pcm_s16le",
        str(audio_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    result = subprocess.run(args, capture_output=True, text=True)
    audio = Path(audio_path)
    video = Path(video_path)
    if result.returncode == 0 and audio.is_file() and video.is_file():
        return Conversion(str(audio), str(video), True, None)
    return Conversion(
        str(audio),
        str(video),
        False,
        f"ffmpeg failed (exit {result.returncode}) — kept the raw clip",
    )
