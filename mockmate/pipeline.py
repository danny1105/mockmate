"""Epic 4 / Story 21: the orchestrator — per-answer voice analysis + scoring.

Runs the Epic 4 stages over a ``COMPLETED`` session's answers, in answer order,
and writes the output back onto the live :class:`~mockmate.models.Session`:

- :func:`analyze_answer` — one answer: transcribe (Story 15), then the voice
  metrics (Stories 16–19). Idempotent — a stage already present is not
  recomputed, so re-running a partially analyzed session only fills the gaps.
- :func:`analyze_session` — the entry point: enriches ``session.answers`` and
  stores one Story 20 :class:`~mockmate.models.AnswerResult` per answer on
  ``session.results`` (index-paired with ``answers``). Mutates the session in
  place and returns it, mirroring how ``interview.session``'s state machine
  functions mutate.
- :func:`start_background_analysis` — the heavy path: kicks :func:`analyze_session`
  onto a daemon thread so Whisper never blocks the UI; the Results tab polls
  ``session.results`` (the ``gr.Timer`` wired in ``ui/tabs.py``) until it fills.

Boundary rules (the folder map is the contract):
- This module depends only on the *abstractions* — ``perception.voice``'s
  ``transcribe_answer`` / ``analyze_*`` adapters and ``scoring.heuristics`` /
  ``scoring.rubric``. faster-whisper and librosa stay behind
  ``perception/voice.py``; swapping either touches one module, not here.
- Pitch/energy (Story 19) runs only for ``converted`` segments: the raw
  fallback (``converted=False``) keeps an ffmpeg-free container (webm/mp4) that
  librosa cannot read, so ``voice.pitch_energy`` stays ``None`` there and the
  Results panel shows "n/a" — a deliberate skip, not a swallowed error. A
  missing file on a converted segment still raises (data loss, same stance as
  ``segmenter``).

Threading: ``start_background_analysis`` writes ``session.answers`` and
``session.results`` from a daemon thread while the single local user may read
them from a Gradio handler. Torn reads are benign — a half-written enrichment
renders the panel's "analysis running" state until the next poll tick repaints
it, and no handler runs mid-interview once the session is ``COMPLETED``.
"""

from __future__ import annotations

import threading

from mockmate.models import AnswerMeta, Session, SessionStatus
from mockmate.perception.voice import (
    analyze_fillers,
    analyze_pace,
    analyze_pauses,
    analyze_pitch_energy,
    transcribe_answer,
)
from mockmate.scoring.heuristics import score_answer
from mockmate.scoring.rubric import Rubric, get_rubric


def analyze_answer(
    meta: AnswerMeta,
    *,
    whisper_model: object | None = None,
    language: str | None = None,
) -> AnswerMeta:
    """Run every Epic 4 stage over one answer; return an updated copy.

    Order matters: transcription feeds pace/fillers/pauses, while pitch/energy
    reads the waveform and needs only the file. Each stage is skipped when its
    output is already present (``analyze_session`` may be re-run over a
    partially analyzed session). Does not mutate ``meta`` (frozen).

    ``whisper_model`` is any duck-typed engine accepted by
    ``perception.voice.transcribe`` (``None`` = the configured cached engine) —
    the injection seam that keeps tests off a real checkpoint.
    """

    current = meta
    if current.transcript is None:
        current = transcribe_answer(current, model=whisper_model, language=language)
    if current.voice is None or current.voice.pace is None:
        current = analyze_pace(current)
    if current.voice is None or current.voice.fillers is None:
        current = analyze_fillers(current)
    if current.voice is None or current.voice.pauses is None:
        current = analyze_pauses(current)
    if current.converted and (current.voice is None or current.voice.pitch_energy is None):
        current = analyze_pitch_energy(current)
    return current


def analyze_session(
    session: Session,
    *,
    whisper_model: object | None = None,
    language: str | None = None,
    rubric: Rubric | None = None,
) -> Session:
    """Analyze every answer of a completed session and store its results.

    Enriches each ``session.answers`` entry (transcript + voice metrics), then
    scores each with the Story 20 heuristics — one :class:`AnswerResult` per
    answer on ``session.results``, index-paired with ``answers``. The live
    session object the Results tab reads is mutated in place and returned.

    Precondition: status is ``COMPLETED`` — same stance as ``summarize``: a
    half-run session is a mistake, not something to half-score. ``rubric``
    defaults to the process-wide one from ``docs/rubric.md``.
    """

    if session.status is not SessionStatus.COMPLETED:
        raise ValueError(
            f"cannot analyze session in status {session.status.value!r}, expected 'completed'"
        )
    session.answers = [
        analyze_answer(meta, whisper_model=whisper_model, language=language)
        for meta in session.answers
    ]
    loaded = rubric or get_rubric()
    session.results = [score_answer(meta, loaded) for meta in session.answers]
    return session


def start_background_analysis(
    session: Session,
    *,
    whisper_model: object | None = None,
    language: str | None = None,
) -> threading.Thread:
    """Kick :func:`analyze_session` onto a daemon thread and return it.

    Whisper over a whole interview is minutes of work, so the heavy path never
    runs on a UI handler: the interview's completion callback starts this
    thread, and the Results tab polls until ``session.results`` fills.
    ``daemon=True`` keeps the thread from holding the app open at shutdown.
    """

    thread = threading.Thread(
        target=analyze_session,
        kwargs={"session": session, "whisper_model": whisper_model, "language": language},
        daemon=True,
        name="mockmate-voice-analysis",
    )
    thread.start()
    return thread
