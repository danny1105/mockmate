"""Epic 1 / Story 2: the data model.

Typed structures for the three things the app persists:
- :class:`Question`    — one entry from the question bank (AGENTS.md schema).
- :class:`Session`     — one interview run + per-answer segment boundaries.
- :class:`AnswerResult` — per-answer scoring output (rubric.md output contract).

Pydantic models enforce field types and value ranges on load; ``model_dump(mode="json")``
yields the on-disk JSON shape. ``to_dict()`` / ``from_dict()`` are the thin stable API
surface used across epic boundaries.

No rubric thresholds live here — scoring thresholds and weights belong to
``docs/rubric.md`` and are loaded by ``scoring/rubric.py`` (Story 29).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SessionStatus(str, Enum):
    """Lifecycle of an interview session (Story 9 drives the transitions)."""

    STARTED = "started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class Question(BaseModel):
    """One question-bank entry. Schema fixed by AGENTS.md; stay strict on it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    role: str
    topic: str
    difficulty: int = Field(ge=1, le=5, description="1 (junior) to 5 (staff)")
    prompt: str
    reference_points: list[str] = Field(description="key points a strong answer covers")
    depth_notes: str = Field(description="what separates senior from junior answers")

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> Question:
        return cls.model_validate(data)


class RawClip(BaseModel):
    """One browser-produced clip held against an answer boundary (Story 12).

    Raw means untouched: the webm/mp4 Gradio hands back from the webcam
    recorder, not yet normalized, converted, or written to disk. Story 13's
    ``capture/convert.py`` consumes these and produces :class:`AnswerMeta`
    entries — this class only holds the clip against its question.
    """

    model_config = ConfigDict(frozen=True)

    answer_id: str
    question_id: str
    start_ts: float = Field(description="injectable-clock seconds when recording began")
    end_ts: float
    video_path: str = Field(description="raw webm/mp4; carries the audio track")

    @model_validator(mode="after")
    def _end_not_before_start(self) -> RawClip:
        if self.end_ts < self.start_ts:
            raise ValueError("RawClip.end_ts must be >= start_ts")
        return self

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> RawClip:
        return cls.model_validate(data)


class AnswerMeta(BaseModel):
    """Boundaries + media paths of one answer segment — the analysis unit.

    ``converted`` / ``format_note`` flag segments Story 13 couldn't normalize
    (ffmpeg missing or failed): then the raw clip is kept unchanged and both
    paths point at it, so later stages know the media is not ``.wav``/``.mp4``.
    """

    model_config = ConfigDict(frozen=True)

    answer_id: str
    question_id: str
    start_ts: float = Field(description="seconds within the session recording")
    end_ts: float
    audio_path: str
    video_path: str
    converted: bool = Field(
        default=True,
        description="False when ffmpeg was unavailable/failed and the raw format was kept",
    )
    format_note: str | None = Field(
        default=None,
        description="why the segment is not normalized, e.g. 'ffmpeg not found'",
    )
    transcript: TranscriptionResult | None = Field(
        default=None,
        description="Epic 4 / Story 15: whisper transcription of this segment's audio",
    )
    voice: VoiceMetrics | None = Field(
        default=None,
        description=(
            "Epic 4 / Stories 16–19: per-answer voice metrics (pace, fillers, pauses, pitch/energy)"
        ),
    )
    landmarks_path: str | None = Field(
        default=None,
        description=(
            "Epic 5 / Story 22a: JSONL path of this answer's sampled landmark "
            "cache; None until extraction ran. Stories 23–25 re-derive from it."
        ),
    )
    body: BodyMetrics | None = Field(
        default=None,
        description=(
            "Epic 5 / Stories 22a–25: derived-signals accumulator; raw "
            "landmarks live in the landmarks_path file, never inlined here."
        ),
    )
    llm_content: LLMContentScores | None = Field(
        default=None,
        description=(
            "Epic 7 / Stories 39–40: LLM-scored content CompetencyScores with "
            "evidence (structure, ownership, technical_depth); None until the LLM "
            "review stage runs"
        ),
    )

    @model_validator(mode="after")
    def _end_not_before_start(self) -> AnswerMeta:
        if self.end_ts < self.start_ts:
            raise ValueError("AnswerMeta.end_ts must be >= start_ts")
        return self


class WordTimestamp(BaseModel):
    """One word with its timing within the answer segment (Story 15)."""

    model_config = ConfigDict(frozen=True)

    word: str
    start: float = Field(ge=0, description="seconds from segment start")
    end: float = Field(ge=0, description="seconds from segment start")
    prob: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _end_not_before_start(self) -> WordTimestamp:
        if self.end < self.start:
            raise ValueError("WordTimestamp.end must be >= start")
        return self

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> WordTimestamp:
        return cls.model_validate(data)


class TranscriptionResult(BaseModel):
    """faster-whisper output for one answer segment — text + word timestamps.

    Words are flattened across whisper segments (Story 15's unit of analysis).
    ``duration`` and ``language`` come from the model's info when available.
    """

    model_config = ConfigDict(frozen=True)

    text: str = Field(description="joined transcript text")
    language: str | None = None
    duration: float | None = None
    words: list[WordTimestamp] = Field(default_factory=list)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> TranscriptionResult:
        return cls.model_validate(data)


class PaceMetrics(BaseModel):
    """Story 16: words-per-minute plus the two numbers it is built from.

    ``wpm`` is ``word_count * 60 / speaking_seconds``; ``None`` when there are no
    words or the word span is empty (nothing to pace, not a judgment). The raw
    components ride along so Story 20's rubric scoring can cite them as evidence.
    """

    model_config = ConfigDict(frozen=True)

    wpm: float | None = Field(default=None, ge=0, description="words per minute of speaking time")
    word_count: int = Field(default=0, ge=0)
    speaking_seconds: float = Field(
        default=0.0,
        ge=0,
        description="first word start → last word end (excludes lead/tail silence)",
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> PaceMetrics:
        return cls.model_validate(data)


class FillerMetrics(BaseModel):
    """Story 17: filler-word count plus the rate it is built from.

    ``count`` counts single-word and multi-word filler occurrences; ``rate_per_minute``
    is ``count * 60 / speaking_seconds``, ``None`` when there are no words or the span
    is empty (nothing to measure, not a judgment). The speaking-span denominator rides
    along so Story 20's rubric scoring can cite it as evidence.
    """

    model_config = ConfigDict(frozen=True)

    count: int = Field(default=0, ge=0, description="filler occurrences in the answer")
    rate_per_minute: float | None = Field(
        default=None, ge=0, description="fillers per minute of speaking time"
    )
    speaking_seconds: float = Field(
        default=0.0,
        ge=0,
        description="first word start → last word end (same span as pace)",
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> FillerMetrics:
        return cls.model_validate(data)


class PauseMetrics(BaseModel):
    """Story 18: pauses measured from gaps between consecutive word timestamps.

    A pause is an inter-word silence at or above ``measure_pauses``'s
    ``min_gap_seconds`` floor (0.25s default) — a measurement definition, not a
    judgment about whether any pause is "too long" (Story 20 applies the
    rubric's ``silence_flag_seconds`` for that). Lead/tail silence before the
    first and after the last word is excluded: only gaps between words count.
    Zero/overlapping gaps are not pauses. An empty transcript or a single word
    leaves all three at zero — nothing to measure, not a judgment.
    """

    model_config = ConfigDict(frozen=True)

    count: int = Field(default=0, ge=0, description="number of pauses at or above the floor")
    total_seconds: float = Field(default=0.0, ge=0, description="sum of all pause gaps")
    longest_seconds: float = Field(default=0.0, ge=0, description="longest single pause gap")

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> PauseMetrics:
        return cls.model_validate(data)


class PitchEnergyMetrics(BaseModel):
    """Story 19: pitch (F0) and energy (RMS) statistics from the answer waveform.

    The one voice metric that reads the audio file directly (``AnswerMeta.audio_path``),
    never the transcript. Computed with librosa: ``pyin`` for F0, ``feature.rms``
    for energy, on the same frame grid. Pitch stats are over *voiced* frames only
    (a voicing probability gate) and are ``None`` when no frame is voiced —
    nothing to measure, not a judgment. The energy halves split the RMS frame
    array by index (first 50% vs second 50%), matching the rubric's
    ``energy_dropoff_flag`` wording that Story 20 applies. Measurement only;
    no idea whether any number is "good".
    """

    model_config = ConfigDict(frozen=True)

    duration_seconds: float = Field(default=0.0, ge=0, description="length of the analyzed audio")
    pitch_mean_hz: float | None = Field(
        default=None, ge=0, description="mean F0 over voiced frames; None when unvoiced"
    )
    pitch_std_hz: float | None = Field(
        default=None, ge=0, description="F0 variability over voiced frames; None when unvoiced"
    )
    pitch_voiced_seconds: float = Field(
        default=0.0, ge=0, description="duration of voiced frames (F0 detectable)"
    )
    energy_mean_rms: float = Field(default=0.0, ge=0, description="mean RMS energy over all frames")
    energy_std_rms: float = Field(
        default=0.0, ge=0, description="RMS energy variability over all frames"
    )
    energy_half1_rms: float | None = Field(
        default=None, ge=0, description="mean RMS of the first half of frames"
    )
    energy_half2_rms: float | None = Field(
        default=None, ge=0, description="mean RMS of the second half of frames"
    )
    energy_half2_over_half1: float | None = Field(
        default=None,
        ge=0,
        description="half2 / half1; None when half1 is ~0 or half2 is empty",
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> PitchEnergyMetrics:
        return cls.model_validate(data)


class VoiceMetrics(BaseModel):
    """Per-answer voice metrics container — the accumulation target on AnswerMeta.

    Stories 16–20 each add their extraction field here (pace, fillers, pauses,
    pitch/energy); scoring in Story 20 reads the whole container.
    """

    model_config = ConfigDict(frozen=True)

    pace: PaceMetrics | None = Field(default=None, description="Story 16: WPM over speaking span")
    fillers: FillerMetrics | None = Field(
        default=None, description="Story 17: filler-word count and rate"
    )
    pauses: PauseMetrics | None = Field(
        default=None, description="Story 18: inter-word silence gaps (count, total, longest)"
    )
    pitch_energy: PitchEnergyMetrics | None = Field(
        default=None,
        description=(
            "Story 19: waveform pitch (F0) + energy (RMS) stats — reads audio_path, not transcript"
        ),
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> VoiceMetrics:
        return cls.model_validate(data)


class Landmark(BaseModel):
    """One MediaPipe landmark: normalized coordinates in the frame's pixel space.

    Kept free of ge/le bounds — z is rough depth that can drift outside [0, 1].
    Measurement only, no judgment.
    """

    model_config = ConfigDict(frozen=True)

    x: float
    y: float
    z: float = Field(default=0.0, description="normalized depth; approximately [0, 1]")
    visibility: float | None = Field(default=None, ge=0, le=1)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> Landmark:
        return cls.model_validate(data)


class FrameLandmarks(BaseModel):
    """Landmark outputs for one sampled frame (Story 22a) — the analysis unit.

    Detectors that found nothing map to empty lists, not ``None``. Stories
    23–25 read these from the ``landmarks_path`` cache file, never MediaPipe.
    """

    model_config = ConfigDict(frozen=True)

    t_seconds: float = Field(ge=0, description="frame timestamp within the answer segment")
    face: list[Landmark] = Field(default_factory=list, description="face mesh landmarks")
    pose: list[Landmark] = Field(default_factory=list, description="body-pose landmarks")
    left_hand: list[Landmark] = Field(default_factory=list)
    right_hand: list[Landmark] = Field(default_factory=list)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> FrameLandmarks:
        return cls.model_validate(data)


class EyeContactMetrics(BaseModel):
    """Story 23: per-frame looking-at-camera classification, aggregated per answer.

    Derived from the cached face mesh, never a MediaPipe re-run. Frames without
    a usable face are excluded from the denominator (``measurable_frames``) —
    nothing to measure, not a judgment. ``eye_contact_percent`` is the share of
    measurable frames classified as looking at the camera, ``None`` when none
    was measurable. Measurement only; whether the percentage is "good" (the
    rubric's ``eye_contact_target``) is Story 27's scoring, never here.
    """

    model_config = ConfigDict(frozen=True)

    eye_contact_percent: float | None = Field(
        default=None,
        ge=0,
        le=100,
        description="share of measurable frames classified as looking at the camera",
    )
    looked_frames: int = Field(
        default=0, ge=0, description="measurable frames classified as looking at the camera"
    )
    measurable_frames: int = Field(
        default=0, ge=0, description="frames with a usable face (the denominator)"
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> EyeContactMetrics:
        return cls.model_validate(data)


class PostureMetrics(BaseModel):
    """Story 24: per-frame spine-angle-from-upright stats, aggregated per answer.

    Derived from the cached pose landmarks, never a MediaPipe re-run. Each
    ``spine_angles_deg`` entry is one frame's torso-lean angle (0–90°, hip→
    shoulder axis vs the image vertical, symmetric left/right). Frames without
    a usable pose are excluded from the denominator (``measurable_frames``) —
    nothing to measure, not a judgment. ``mean_angle_deg`` is the rounded mean,
    ``None`` when none was measurable. Raw angles only — no band, no "upright"
    percentage, no judgment; Story 27 reads the rubric's ``posture_angle_ok``
    and derives "% frames upright" + the score from ``spine_angles_deg``.
    """

    model_config = ConfigDict(frozen=True)

    spine_angles_deg: list[float] = Field(
        default_factory=list,
        description="one spine-angle-from-upright (0–90) per measurable sampled frame",
    )
    mean_angle_deg: float | None = Field(
        default=None,
        ge=0,
        le=90,
        description="mean of ``spine_angles_deg`` rounded to one decimal; None when unmeasurable",
    )
    measurable_frames: int = Field(
        default=0, ge=0, description="frames with a usable pose (the denominator)"
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> PostureMetrics:
        return cls.model_validate(data)


class GestureMetrics(BaseModel):
    """Story 25: per-transition hand-movement stats, aggregated per answer.

    Derived from the cached hand landmarks, never a MediaPipe re-run. Each
    ``left_movements`` / ``right_movements`` entry is one hand's wrist
    displacement (normalized units) between two consecutive sampled frames where
    that hand was present in both; a present-but-still hand contributes a real
    ``0.0``, an absent one is skipped — nothing to measure, not a judgment.
    ``mean_movement`` and ``movement_variance`` pool BOTH hands' transitions
    into one set of observations (left and right interleaved per frame pair), so
    a one-armed or intermittently-tracking hand still yields a single answer
    level number. ``movement_variance`` is the population variance over those
    pooled transitions (descriptive statistic, no band) — whether it is "too
    fidgety" is Story 27's rubric ``fidget_variance_max`` judgment, never here.
    ``measurable_transitions`` counts the consecutive-frame pairs that yielded
    at least one measured hand transition (the denominator).
    """

    model_config = ConfigDict(frozen=True)

    left_movements: list[float] = Field(
        default_factory=list,
        description="per-transition wrist displacements of the left hand (normalized)",
    )
    right_movements: list[float] = Field(
        default_factory=list,
        description="per-transition wrist displacements of the right hand (normalized)",
    )
    mean_movement: float | None = Field(
        default=None,
        ge=0,
        description=(
            "mean of pooled hand transitions rounded to one decimal; None when "
            "unmeasurable"
        ),
    )
    movement_variance: float | None = Field(
        default=None,
        ge=0,
        description=(
            "population variance over pooled hand transitions (no band); None "
            "when unmeasurable"
        ),
    )
    measurable_transitions: int = Field(
        default=0,
        ge=0,
        description="frame-pairs that yielded at least one measured hand transition",
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> GestureMetrics:
        return cls.model_validate(data)


class BodyMetrics(BaseModel):
    """Per-answer body-metrics accumulator — derived signals only (Story 22a).

    Mirrors :class:`VoiceMetrics` as the accumulation target on ``AnswerMeta``.
    Raw landmarks never live here: they are cached in the ``landmarks_path``
    JSONL so Stories 23–25 can re-derive signals cheaply when tuning. Holds
    sampling metadata plus Stories 23/24/25's aggregated fields. Measuring only
    — no idea whether any number is "good" (that is Story 27).
    """

    model_config = ConfigDict(frozen=True)

    sample_fps: float = Field(default=0.0, ge=0, description="rate the frames were sampled at")
    frame_count: int = Field(default=0, ge=0, description="sampled frames in the cache file")
    eye_contact: EyeContactMetrics | None = Field(
        default=None,
        description=(
            "Story 23: per-answer eye contact (percent + counts) derived from the "
            "cached face mesh; measurement only, no judgment (that is Story 27)"
        ),
    )
    posture: PostureMetrics | None = Field(
        default=None,
        description=(
            "Story 24: per-frame spine lean angles + mean derived from the cached "
            "pose landmarks; measurement only, no judgment (that is Story 27)"
        ),
    )
    gesture: GestureMetrics | None = Field(
        default=None,
        description=(
            "Story 25: per-transition hand movement + variance derived from the "
            "cached hand landmarks; measurement only, no judgment (that is Story 27)"
        ),
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> BodyMetrics:
        return cls.model_validate(data)


class Session(BaseModel):
    """One interview run: the questions asked, lifecycle, and its answer segments."""

    session_id: str
    role: str
    question_ids: list[str] = Field(default_factory=list)
    status: SessionStatus = SessionStatus.STARTED
    created_at: datetime = Field(default_factory=datetime.now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    current_question_id: str | None = Field(
        default=None,
        description=(
            "logical answer boundary: question being answered; "
            "None before the first answer begins and after completion"
        ),
    )
    answers: list[AnswerMeta] = Field(default_factory=list)
    results: list[AnswerResult] = Field(
        default_factory=list,
        description=(
            "Epic 4 / Story 21: per-answer scoring output, written by "
            "``pipeline.analyze_session``; paired with ``answers`` by index"
        ),
    )
    overall: OverallScore | None = Field(
        default=None,
        description=(
            "Epic 6a / Story 32: session-wide delivery rollup — the mean of the "
            "per-answer delivery scores (skipping unscored answers), written by "
            "``pipeline.analyze_session``; ``None`` until it runs"
        ),
    )
    raw_clips: list[RawClip] = Field(
        default_factory=list,
        description="Story 12: raw clips held against answer boundaries; Story 13 converts them",
    )
    recording_question_id: str | None = Field(
        default=None,
        description="boundary whose recording is active; cleared when its clip lands",
    )
    recording_started_ts: float | None = Field(
        default=None,
        description="injectable-clock seconds when the active recording began",
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> Session:
        return cls.model_validate(data)


class CompetencyStatus(str, Enum):
    """Whether a competency has reached a verdict, and what kind (Epic 7 / Story 41b).

    PENDING and NOT_APPLICABLE are the *same* stored value (``score=None``) with
    opposite meanings, which is exactly why they must be told apart: a PENDING
    competency is an open question a re-run may still answer, while a
    NOT_APPLICABLE one is settled — nothing about it can change, so a re-run must
    not retry it. Story 41b's ``full_score`` gates on *finality*, so treating the
    two alike would either withhold every behavioral answer's score (depth is
    not-applicable there) or report a score over a competency nobody ever judged.
    """

    PENDING = "pending"
    SCORED = "scored"
    NOT_APPLICABLE = "not_applicable"


class CompetencyScore(BaseModel):
    """One competency's 1-4 score (None until scored) plus supporting evidence.

    Content competencies (technical_depth, structure, ownership) keep ``score=None``
    and surface ``flags`` until the LLM layer lands in Epic 7.

    ``status`` records *finality* separately from the score, because ``score=None``
    is ambiguous on its own. It is inferred — a non-null score is SCORED — so every
    existing construction site keeps working unchanged and only the one
    not-applicable site (``llm/depth.py``) annotates it explicitly.
    """

    score: int | None = Field(default=None, ge=1, le=4)
    evidence: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    note: str | None = None
    status: CompetencyStatus = Field(
        default=CompetencyStatus.PENDING,
        description=(
            "inferred SCORED from a non-null score; only NOT_APPLICABLE is ever set "
            "explicitly (a settled 'this competency does not apply', e.g. Technical "
            "Depth on a question with no reference points)"
        ),
    )

    @model_validator(mode="after")
    def _infer_status(self) -> CompetencyScore:
        """A score is a verdict, so infer SCORED; reject a self-contradicting score.

        Inferred rather than passed in, so the many existing sites that build a
        ``CompetencyScore(score=3)`` need no change. The contradiction check is
        the point of typing the field: an explicit NOT_APPLICABLE *with* a score
        would otherwise read as "settled, nothing to score" and silently drop a
        real score out of the rollup. Only an *explicit* status is treated as a
        claim — the default PENDING is just "not inferred yet", which is why the
        check reads ``model_fields_set`` rather than the current value.
        """
        explicit = self.model_fields_set
        if self.score is None:
            return self
        if "status" in explicit and self.status is not CompetencyStatus.SCORED:
            raise ValueError(
                f"CompetencyScore with a score must be {CompetencyStatus.SCORED.value}, "
                f"not {self.status.value}"
            )
        self.status = CompetencyStatus.SCORED
        return self


class LLMContentScores(BaseModel):
    """Epic 7 / Stories 39–40: per-answer LLM content scores on its AnswerMeta.

    Holds the three content competencies: Structure and Ownership (Story 39,
    graded from the transcript against the rubric's machine-read bands) and
    Technical Depth (Story 40, graded by coverage of the question's
    ``reference_points``). Each is a full :class:`CompetencyScore` (1–4 +
    evidence), or ``None`` when that competency stayed *pending* (LLM
    unavailable / output unparseable — never a crash).

    ``technical_depth`` may be a *final* ``score=None`` carrying a "not
    applicable" note — a behavioral question has no reference points to cover.
    That is an honest answer, not a pending one: it must not be retried.
    """

    model_config = ConfigDict(frozen=True)

    structure: CompetencyScore | None = Field(default=None)
    ownership: CompetencyScore | None = Field(default=None)
    technical_depth: CompetencyScore | None = Field(
        default=None,
        description=(
            "Story 40: coverage-graded depth; score=None + a 'not applicable' note "
            "for a question with no reference_points, or None while still pending"
        ),
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> LLMContentScores:
        return cls.model_validate(data)


class CompetencyScores(BaseModel):
    """The five rubric competencies. Serializes to the rubric.md contract keys."""

    presence: CompetencyScore = Field(default_factory=CompetencyScore)
    communication: CompetencyScore = Field(default_factory=CompetencyScore)
    technical_depth: CompetencyScore = Field(default_factory=CompetencyScore)
    structure: CompetencyScore = Field(default_factory=CompetencyScore)
    ownership: CompetencyScore = Field(default_factory=CompetencyScore)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> CompetencyScores:
        return cls.model_validate(data)


class CompetencyCheck(BaseModel):
    """Story 42: one competency's A/B read — the checker's independent verdict
    versus the pipeline's authoritative one.

    Diagnostic only. ``authoritative_score`` is a copy of the real
    :class:`CompetencyScore` verdict (taken only when its status is SCORED);
    ``checker_score`` comes from an independent LLM re-grade of the transcript
    against the rubric's own band table, so the two numbers were reached without
    either seeing the other. ``diff`` is ``checker_score - authoritative_score``
    (positive = the independent read is higher) and ``agree`` is ``diff == 0``.
    Nothing here ever writes back into ``competencies`` — the record exists so
    the calibration layer (Epic 7 / Story 43) can show where the two reads
    diverge.
    """

    model_config = ConfigDict(frozen=True)

    competency: str = Field(description="rubric key, e.g. 'structure'")
    label: str = Field(description="display name, matching the rubric section title")
    authoritative_score: int = Field(ge=1, le=4, description="pipeline's verdict (SCORED)")
    checker_score: int = Field(ge=1, le=4, description="independent LLM verdict")
    diff: int = Field(description="checker_score - authoritative_score; 0 when they agree")
    agree: bool = Field(description="diff == 0")
    checker_evidence: list[str] = Field(default_factory=list)
    note: str | None = Field(
        default=None,
        description="disagreement flag text; None when the two reads agree",
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> CompetencyCheck:
        return cls.model_validate(data)


class CheckerReport(BaseModel):
    """Epic 7 / Story 42: per-answer calibration data — diagnostic only.

    The independent LLM re-scores for one answer, each carrying its diff against
    the pipeline's authoritative score. ``checks`` holds one entry per competency
    the checker actually re-graded: only competencies the pipeline had SCORED,
    and only when the checker's verdict was usable. A competency the checker
    degraded on is simply absent, and a checker that re-graded nothing is
    represented by ``AnswerResult.checker`` staying ``None`` (never an empty
    report). ``note`` is a report-level caveat — unused in v1, kept so a
    partial-coverage story can be recorded later.

    This is a second opinion recorded alongside the real scores. The pipeline
    writes it after ``overall_score`` and nothing reads it back into the
    authoritative ``competencies``/``overall``.
    """

    model_config = ConfigDict(frozen=True)

    checks: list[CompetencyCheck] = Field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> CheckerReport:
        return cls.model_validate(data)


class OverallScore(BaseModel):
    """Per-answer rollup: the delivery score (Story 32) and the full score (Story 41b).

    ``delivery_score`` is a weighted mean over whichever delivery competencies
    scored. ``full_score`` is the all-five-competency mean, populated **only when
    every competency is final** — a PENDING one withholds the number rather than
    reporting over partial weight. ``full_coverage`` says how much rubric weight
    that score actually spans (1.0 normally; 0.70 on a behavioral answer where
    Technical Depth is NOT_APPLICABLE and its weight leaves the denominator), so a
    real score is never presented as a whole-rubric verdict when it isn't one.
    ``None`` on both means "not rolled up yet", never zero.
    """

    delivery_score: float | None = Field(default=None, ge=1, le=4)
    full_score: float | None = Field(default=None, ge=1, le=4)
    full_coverage: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "rubric weight the full_score actually spans, rounded to 2dp; None "
            "whenever full_score is withheld"
        ),
    )
    recommendation: str = "delivery-only"

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> OverallScore:
        return cls.model_validate(data)


class AnswerResult(BaseModel):
    """Per-answer scoring output: the rubric.md output contract plus linkage."""

    answer_id: str
    question_id: str
    competencies: CompetencyScores = Field(default_factory=CompetencyScores)
    overall: OverallScore
    narrative: str | None = Field(
        default=None,
        description=(
            "hiring-manager-voiced prose for this answer (Epic 7 / Story 41c), a "
            "synthesis of the scores and evidence above; None when the persona "
            "degraded or has not run, never an empty string"
        ),
    )
    checker: CheckerReport | None = Field(
        default=None,
        description=(
            "Epic 7 / Story 42: independent LLM re-scores + their diff against "
            "this answer's authoritative competencies (calibration); diagnostic "
            "only — never overwrites competencies/overall; None until the checker "
            "ran and re-graded at least one competency"
        ),
    )

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> AnswerResult:
        return cls.model_validate(data)
