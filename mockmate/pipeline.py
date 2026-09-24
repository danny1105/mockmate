"""Epic 4–5: the orchestrator — per-answer voice + body analysis, then scoring.

Runs the Epic 4 and Epic 5 stages over a ``COMPLETED`` session's answers, in
answer order, and writes the output back onto the live
:class:`~mockmate.models.Session`:

- :func:`analyze_answer` — one answer: transcribe (Story 15), then the voice
  metrics (Stories 16–19) and body landmarks + eye contact + posture + gesture
  (Stories 22a–25). Idempotent — a stage already present is not recomputed, so
  re-running a partially analyzed session only fills the gaps.
- :func:`analyze_session` — the entry point: enriches ``session.answers`` and
  stores one Story 20 :class:`~mockmate.models.AnswerResult` per answer on
  ``session.results`` (index-paired with ``answers``). Mutates the session in
  place and returns it, mirroring how ``interview.session``'s state machine
  functions mutate.
- :func:`start_background_analysis` — the heavy path: kicks :func:`analyze_session`
  onto a daemon thread so Whisper and MediaPipe never block the UI; the Results
  tab polls ``session.results`` (the ``gr.Timer`` wired in ``ui/tabs.py``)
  until it fills.

Boundary rules (the folder map is the contract):
- This module depends only on the *abstractions* — ``perception.voice``'s and
  ``perception.body``'s adapters (``transcribe_answer`` / ``analyze_*``) and
  ``scoring.heuristics`` / ``scoring.rubric``. faster-whisper, librosa,
  mediapipe and cv2 stay behind their ``perception/*`` modules; swapping any
  backend touches one module, not here.
- Pitch/energy (Story 19) and landmarks (Story 22b) run only for ``converted``
  segments: the raw fallback (``converted=False``) keeps an ffmpeg-free
  container (webm/mp4) that librosa and cv2 cannot read reliably, so
  ``voice.pitch_energy`` and ``landmarks_path`` stay ``None``/unset there and
  the Results panel shows "n/a" — a deliberate skip, not a swallowed error. A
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

from mockmate.llm.client import LLMClient
from mockmate.llm.review import score_content
from mockmate.models import AnswerMeta, Session, SessionStatus
from mockmate.perception.body import (
    analyze_eye_contact,
    analyze_gesture,
    analyze_landmarks,
    analyze_posture,
)
from mockmate.perception.voice import (
    analyze_fillers,
    analyze_pace,
    analyze_pauses,
    analyze_pitch_energy,
    transcribe_answer,
)
from mockmate.scoring.aggregate import overall_score, session_overall
from mockmate.scoring.heuristics import score_answer
from mockmate.scoring.rubric import Rubric, get_rubric


def analyze_answer(
    meta: AnswerMeta,
    *,
    whisper_model: object | None = None,
    language: str | None = None,
    landmarker_engine: object | None = None,
    llm_client: LLMClient | None = None,
    rubric: Rubric | None = None,
) -> AnswerMeta:
    """Run every Epic 4 + Epic 5 stage over one answer; return an updated copy.

    Order matters: transcription feeds pace/fillers/pauses, pitch/energy reads
    the waveform, and landmarks read the video — each independent once the
    transcript exists; eye contact, posture, and gesture re-derive from the
    cached landmarks (Stories 23–25), never a MediaPipe re-run. The Story 39
    LLM content stage runs last, once the transcript exists (Epic 7 — slow,
    like Whisper). Every stage is skipped when its output is already present
    (``analyze_session`` may be re-run over a partially analyzed session).
    Doesn't mutate ``meta`` (frozen).

    ``whisper_model`` / ``landmarker_engine`` are duck-typed injection seams
    accepted by ``perception.voice.transcribe`` and ``perception.body``
    respectively (``None`` = the configured cached engine) — the seams that
    keep tests off real checkpoints. ``llm_client`` is the same seam for the
    LLM (``None`` = :func:`mockmate.llm.client.get_client`); an unavailable
    backend degrades inside the stage to ``note="… pending"``, never raising.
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
    if current.converted and current.landmarks_path is None:
        current = analyze_landmarks(current, engine=landmarker_engine)
    if current.landmarks_path is not None and (
        current.body is None or current.body.eye_contact is None
    ):
        current = analyze_eye_contact(current)
    if current.landmarks_path is not None and (
        current.body is None or current.body.posture is None
    ):
        current = analyze_posture(current)
    if current.landmarks_path is not None and (
        current.body is None or current.body.gesture is None
    ):
        current = analyze_gesture(current)
    if current.transcript is not None and current.llm_content is None:
        current = score_content(current, client=llm_client, rubric=rubric)
    return current


def analyze_session(
    session: Session,
    *,
    whisper_model: object | None = None,
    language: str | None = None,
    rubric: Rubric | None = None,
    landmarker_engine: object | None = None,
    llm_client: LLMClient | None = None,
) -> Session:
    """Analyze every answer of a completed session and store its results.

    Enriches each ``session.answers`` entry (transcript + voice metrics), then
    scores each with the Story 20 heuristics — one :class:`AnswerResult` per
    answer on ``session.results``, index-paired with ``answers``. Story 32 then
    fills each result's ``overall.delivery_score`` (honest delivery-only rollup)
    and sets ``session.overall`` to the session-wide mean of those scores. The
    live session object the Results tab reads is mutated in place and returned.

    With ``llm_client`` given (or ``None`` → the cached default), the Story 39
    LLM content stage fills ``structure`` / ``ownership`` per answer; an
    unavailable backend degrades inside the stage (those stay ``None``), so the
    delivery half of ``overall`` is unaffected. ``rubric`` defaults to the
    process-wide one from ``docs/rubric.md``.

    Precondition: status is ``COMPLETED`` — same stance as ``summarize``: a
    half-run session is a mistake, not something to half-score.
    """

    if session.status is not SessionStatus.COMPLETED:
        raise ValueError(
            f"cannot analyze session in status {session.status.value!r}, expected 'completed'"
        )
    session.answers = [
        analyze_answer(
            meta,
            whisper_model=whisper_model,
            language=language,
            landmarker_engine=landmarker_engine,
            llm_client=llm_client,
            rubric=rubric,
        )
        for meta in session.answers
    ]
    loaded = rubric or get_rubric()
    results = []
    for meta in session.answers:
        answer = score_answer(meta, loaded)
        answer.overall = overall_score(answer.competencies, loaded)
        results.append(answer)
    session.results = results
    session.overall = session_overall(results)
    return session


def start_background_analysis(
    session: Session,
    *,
    whisper_model: object | None = None,
    language: str | None = None,
    landmarker_engine: object | None = None,
    llm_client: LLMClient | None = None,
) -> threading.Thread:
    """Kick :func:`analyze_session` onto a daemon thread and return it.

    Whisper over a whole interview is minutes of work, so the heavy path never
    runs on a UI handler: the interview's completion callback starts this
    thread, and the Results tab polls until ``session.results`` fills. The
    Story 39 LLM stage rides the same thread (equally slow). ``daemon=True``
    keeps the thread from holding the app open at shutdown.
    """

    thread = threading.Thread(
        target=analyze_session,
        kwargs={
            "session": session,
            "whisper_model": whisper_model,
            "language": language,
            "landmarker_engine": landmarker_engine,
            "llm_client": llm_client,
        },
        daemon=True,
        name="mockmate-voice-analysis",
    )
    thread.start()
    return thread
