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
  ``session.results`` (index-paired with ``answers``), each carrying its Epic 7
  persona narrative (Story 41d). Mutates the session in place and returns it,
  mirroring how ``interview.session``'s state machine functions mutate.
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

from mockmate.interview.questions import QuestionBank
from mockmate.llm.checker import write_checkers
from mockmate.llm.client import LLMClient
from mockmate.llm.depth import score_depth
from mockmate.llm.persona import write_narrative
from mockmate.llm.review import score_content
from mockmate.models import AnswerMeta, AnswerResult, Session, SessionStatus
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
    question_bank: QuestionBank | None = None,
) -> AnswerMeta:
    """Run every Epic 4 + Epic 5 stage over one answer; return an updated copy.

    Order matters: transcription feeds pace/fillers/pauses, pitch/energy reads
    the waveform, and landmarks read the video — each independent once the
    transcript exists; eye contact, posture, and gesture re-derive from the
    cached landmarks (Stories 23–25), never a MediaPipe re-run. The Epic 7 LLM
    content stages run last, once the transcript exists (slow, like Whisper):
    Story 39 fills structure/ownership, Story 40 adds reference-anchored depth.
    Each stage is skipped when its output is already present
    (``analyze_session`` may be re-run over a partially analyzed session).
    Doesn't mutate ``meta`` (frozen).

    ``whisper_model`` / ``landmarker_engine`` are duck-typed injection seams
    accepted by ``perception.voice.transcribe`` and ``perception.body``
    respectively (``None`` = the configured cached engine) — the seams that
    keep tests off real checkpoints. ``llm_client`` is the same seam for the
    LLM (``None`` = :func:`mockmate.llm.client.get_client`); an unavailable
    backend degrades inside a stage to ``note="… pending"``, never raising.
    ``question_bank`` is Story 40's seam for the reference points a depth grade
    is anchored to (``None`` = the cached ``get_question_bank``); the two LLM
    stages read it independently, so a session analyzed before Story 40 landed
    gains depth on a re-run without re-grading structure/ownership.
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
    if current.transcript is not None and (
        current.llm_content is None or current.llm_content.technical_depth is None
    ):
        current = score_depth(current, client=llm_client, rubric=rubric, bank=question_bank)
    return current


def _narrate_answer(
    meta: AnswerMeta,
    answer: AnswerResult,
    prior: AnswerResult | None,
    *,
    client: LLMClient | None = None,
    rubric: Rubric | None = None,
) -> AnswerResult:
    """Story 41d: one answer's persona narrative, carried forward across re-runs.

    ``answer`` must already carry its ``overall`` rollup — the narrative
    synthesizes the scores and the full score, so it cannot be written before
    :func:`~mockmate.scoring.aggregate.overall_score` has run.

    ``analyze_session`` rebuilds ``session.results`` from scratch every run, so a
    prior result is passed in to keep its narrative from being silently thrown
    away. It is *seeded* first, before anything can fail, so the value is never
    lost: a degraded stage returns the same object, and a re-run that cannot
    reach the model leaves the previous debrief intact rather than blanking it.

    A seeded narrative is then reused only while it still describes what the
    scores now say. Reusing it across a re-run that filled in ``full_score``
    would leave "not fully scored yet" prose sitting beside a real score, so when
    the rolled-up numbers moved the narrative is regenerated instead — and if
    that regeneration degrades, the seeded copy is what survives.
    """
    if prior is not None and prior.narrative is not None:
        answer = answer.model_copy(update={"narrative": prior.narrative})
        if (prior.competencies, prior.overall) == (answer.competencies, answer.overall):
            return answer
    transcript = meta.transcript.text if meta.transcript is not None else ""
    return write_narrative(answer, transcript, client=client, rubric=rubric)


def _check_answer(
    meta: AnswerMeta,
    answer: AnswerResult,
    prior: AnswerResult | None,
    *,
    client: LLMClient | None = None,
    rubric: Rubric | None = None,
) -> AnswerResult:
    """Story 42c: one answer's checker report, carried forward across re-runs.

    Mirrors :func:`_narrate_answer`. The report is *seeded* from the prior result
    before anything can fail, so the value is never lost: a degraded stage returns
    the same object, and a re-run that cannot reach the model leaves the previous
    calibration data intact rather than blanking it.

    A seeded report is reused only while the competencies it diffs are unchanged:
    the checks carry the pipeline's own scores, so once those moved the diff is
    stale and the report is regenerated — and if that regeneration degrades, the
    seeded copy is what survives.
    """
    if prior is not None and prior.checker is not None:
        answer = answer.model_copy(update={"checker": prior.checker})
        if prior.competencies == answer.competencies:
            return answer
    transcript = meta.transcript.text if meta.transcript is not None else ""
    return write_checkers(answer, transcript, client=client, rubric=rubric)


def analyze_session(
    session: Session,
    *,
    whisper_model: object | None = None,
    language: str | None = None,
    rubric: Rubric | None = None,
    landmarker_engine: object | None = None,
    llm_client: LLMClient | None = None,
    question_bank: QuestionBank | None = None,
) -> Session:
    """Analyze every answer of a completed session and store its results.

    Enriches each ``session.answers`` entry (transcript + voice metrics), then
    scores each with the Story 20 heuristics — one :class:`AnswerResult` per
    answer on ``session.results``, index-paired with ``answers``. Story 32 then
    fills each result's ``overall.delivery_score`` (honest delivery-only rollup)
    and sets ``session.overall`` to the session-wide mean of those scores. The
    live session object the Results tab reads is mutated in place and returned.

    With ``llm_client`` given (or ``None`` → the cached default), the Epic 7 LLM
    content stages fill ``structure`` / ``ownership`` (Story 39) and
    ``technical_depth`` (Story 40) per answer; an unavailable backend degrades
    inside a stage (those stay ``None``), so the delivery half of ``overall`` is
    unaffected. Story 41d then narrates each answer — strictly after
    ``overall_score`` has filled ``full_score`` / ``recommendation``, because the
    narrative is a synthesis of them — carrying any narrative a previous run wrote
    forward by ``answer_id`` (see :func:`_narrate_answer`). Story 42c writes each
    answer's diagnostic checker report right after (calibration data, never merged
    into the scores), with the same carry-forward rule. ``rubric`` defaults to
    the process-wide one from ``docs/rubric.md``; ``question_bank`` to the cached
    one from ``settings.questions_root``.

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
            question_bank=question_bank,
        )
        for meta in session.answers
    ]
    loaded = rubric or get_rubric()
    # Snapshot before the rebuild: session.results is reassigned wholesale below,
    # so the prior narratives have to be captured while they still exist.
    prior = {result.answer_id: result for result in session.results}
    results = []
    for meta in session.answers:
        answer = score_answer(meta, loaded)
        answer.overall = overall_score(answer.competencies, loaded)
        answered = _narrate_answer(
            meta,
            answer,
            prior.get(answer.answer_id),
            client=llm_client,
            rubric=loaded,
        )
        results.append(
            _check_answer(
                meta,
                answered,
                prior.get(answer.answer_id),
                client=llm_client,
                rubric=loaded,
            )
        )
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
    question_bank: QuestionBank | None = None,
) -> threading.Thread:
    """Kick :func:`analyze_session` onto a daemon thread and return it.

    Whisper over a whole interview is minutes of work, so the heavy path never
    runs on a UI handler: the interview's completion callback starts this
    thread, and the Results tab polls until ``session.results`` fills. The
    Epic 7 LLM stages ride the same thread (equally slow). ``daemon=True``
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
            "question_bank": question_bank,
        },
        daemon=True,
        name="mockmate-voice-analysis",
    )
    thread.start()
    return thread
