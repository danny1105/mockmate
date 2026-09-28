"""Epic 4 / Story 21 + Epic 5 / Story 22b (+ Epic 7 / Story 39c): pipeline tests.

Hermetic: the fake whisper model bypasses the real checkpoint, ``analyze_session``
is only ever called on a COMPLETED session, and the Epic 5 landmark stage is
stubbed (its real adapter is covered in ``test_body_landmarks``). The Story 39c
tests use a fake LLM client (valid JSON or a raise) so the content stage's happy
path, idempotency, and graceful degradation are verified without a network/model.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from mockmate import pipeline
from mockmate.interview.questions import QuestionBank
from mockmate.llm.client import LLMError
from mockmate.models import (
    AnswerMeta,
    AnswerResult,
    BodyMetrics,
    CompetencyScore,
    EyeContactMetrics,
    GestureMetrics,
    LLMContentScores,
    OverallScore,
    PostureMetrics,
    Question,
    Session,
    SessionStatus,
    TranscriptionResult,
)
from mockmate.perception import voice
from mockmate.scoring.rubric import get_rubric


@pytest.fixture(autouse=True)
def _stub_landmarks(monkeypatch):
    """Replace the real landmark stage; record (meta, engine) per call.

    Marks the answer analyzed by setting ``landmarks_path`` (the pipeline's
    idempotency marker for extraction) and stubs the derived Story 23 eye
    contact + Story 24 posture + Story 25 gesture stages the same way
    (idempotency markers: ``body.eye_contact`` / ``body.posture`` /
    ``body.gesture``).
    """

    records: list[dict] = []
    eye_records: list[dict] = []
    posture_records: list[dict] = []
    gesture_records: list[dict] = []

    def stub(meta, *, engine=None):
        records.append({"meta": meta, "engine": engine})
        return meta.model_copy(
            update={"landmarks_path": f"/cache/{meta.answer_id}.landmarks.jsonl"}
        )

    def stub_eye(meta, **kwargs):
        eye_records.append({"meta": meta, "kwargs": kwargs})
        body = BodyMetrics(sample_fps=5.0, frame_count=3, eye_contact=EyeContactMetrics())
        return meta.model_copy(update={"body": body})

    def stub_posture(meta, **kwargs):
        posture_records.append({"meta": meta, "kwargs": kwargs})
        body = BodyMetrics(
            sample_fps=5.0, frame_count=3, eye_contact=EyeContactMetrics(), posture=PostureMetrics()
        )
        return meta.model_copy(update={"body": body})

    def stub_gesture(meta, **kwargs):
        gesture_records.append({"meta": meta, "kwargs": kwargs})
        body = BodyMetrics(
            sample_fps=5.0,
            frame_count=3,
            eye_contact=EyeContactMetrics(),
            posture=PostureMetrics(),
            gesture=GestureMetrics(),
        )
        return meta.model_copy(update={"body": body})

    monkeypatch.setattr(pipeline, "analyze_landmarks", stub)
    monkeypatch.setattr(pipeline, "analyze_eye_contact", stub_eye)
    monkeypatch.setattr(pipeline, "analyze_posture", stub_posture)
    monkeypatch.setattr(pipeline, "analyze_gesture", stub_gesture)
    return {
        "landmarks": records,
        "eye_contact": eye_records,
        "posture": posture_records,
        "gesture": gesture_records,
    }


def fake_segment(text: str, start: float, end: float, words: list[tuple]) -> SimpleNamespace:
    return SimpleNamespace(text=text, start=start, end=end, words=words)


def fake_word(word: str, start: float, end: float, probability: float | None) -> SimpleNamespace:
    return SimpleNamespace(word=word, start=start, end=end, probability=probability)


def fake_info(language: str | None = "en", duration: float | None = 3.0) -> SimpleNamespace:
    return SimpleNamespace(language=language, duration=duration)


class FakeModel:
    """Duck-typed whisper engine that records calls."""

    def __init__(self, segments, info=None) -> None:
        self.segments = list(segments)
        self.info = info if info is not None else fake_info()
        self.calls: list[dict] = []

    def transcribe(self, audio_path, *, word_timestamps, language=None):
        self.calls.append(
            {"path": audio_path, "word_timestamps": word_timestamps, "language": language}
        )
        return iter(self.segments), self.info


#: One canned reply that satisfies every grader: Story 39's score+evidence shape
#: and Story 40's coverage attribution, so a single fake client can serve all.
BAND_REPLY = json.dumps(
    {
        "score": 3,
        "evidence": ["names a decision they drove"],
        "covered": [1],
        "missed": [2, 3, 4, 5],
    }
)


def technical_bank() -> QuestionBank:
    """A bank holding only q_001 — the technical question, with reference points.

    Injected rather than read from disk so the pipeline tests never depend on
    ``data/questions`` shipping a question whose reference points change.
    """
    entries = json.loads(
        (Path("data/questions") / "sample_senior_backend.json").read_text(encoding="utf-8")
    )
    return QuestionBank(
        questions=tuple(Question.from_dict(e) for e in entries if e["id"] == "q_001")
    )


def meta(
    *,
    answer_id: str = "a_001",
    question_id: str = "q_001",
    converted: bool = True,
    audio_path: str = "/media/a_001.wav",
    video_path: str = "/media/a_001.mp4",
) -> AnswerMeta:
    return AnswerMeta(
        answer_id=answer_id,
        question_id=question_id,
        start_ts=0.0,
        end_ts=10.0,
        audio_path=audio_path,
        video_path=video_path,
        converted=converted,
    )


def completed_session(metas: list[AnswerMeta]) -> Session:
    return Session(
        session_id="s_test",
        role="senior_backend",
        question_ids=["q_001", "q_002"],
        status=SessionStatus.COMPLETED,
        started_at=datetime(2026, 1, 1, 10, 0, 0),
        completed_at=datetime(2026, 1, 1, 10, 5, 0),
        answers=list(metas),
    )


class TestAnalyzeAnswer:
    def test_transcribes_and_fills_voice_metrics(self, tmp_path, monkeypatch):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"fake")
        m = meta(audio_path=str(wav))
        model = FakeModel(
            [
                fake_segment(
                    "hello world",
                    0.0,
                    1.5,
                    [fake_word("hello", 0.0, 0.7, 0.8), fake_word("world", 0.7, 1.5, 0.8)],
                )
            ]
        )
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        updated = pipeline.analyze_answer(m, whisper_model=model)
        assert updated.transcript is not None and updated.transcript.text == "hello world"
        assert updated.voice is not None and updated.voice.pace is not None
        assert updated.voice.fillers is not None
        assert updated.voice.pauses is not None
        assert model.calls[0]["word_timestamps"] is True

    def test_skips_pitch_energy_for_unconverted(self, tmp_path, monkeypatch):
        wav = tmp_path / "a_001.webm"
        wav.write_bytes(b"fake")
        m = meta(audio_path=str(wav), video_path=str(wav), converted=False)
        model = FakeModel([fake_segment("hi", 0.0, 0.5, [fake_word("hi", 0.0, 0.5, 0.9)])])
        calls: list[str] = []

        def fake_pe(path: str):
            calls.append(path)
            raise AssertionError("pitch/energy must not run for unconverted segments")

        monkeypatch.setattr(voice, "measure_pitch_energy", fake_pe)
        updated = pipeline.analyze_answer(m, whisper_model=model)
        assert calls == []
        assert updated.converted is False
        assert updated.voice is not None and updated.voice.pitch_energy is None

    def test_idempotent_when_already_analyzed(self, tmp_path, monkeypatch):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"fake")
        m = meta(audio_path=str(wav))
        model1 = FakeModel([fake_segment("a", 0.0, 0.3, [fake_word("a", 0.0, 0.3, 0.9)])])
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        first = pipeline.analyze_answer(m, whisper_model=model1)
        model2 = FakeModel([fake_segment("b", 0.0, 0.3, [fake_word("b", 0.0, 0.3, 0.9)])])
        second = pipeline.analyze_answer(first, whisper_model=model2)
        assert second.transcript is first.transcript
        assert len(model1.calls) == 1 and len(model2.calls) == 0


class TestAnalyzeSession:
    def test_requires_completed(self):
        s = Session(session_id="s", role="senior_backend", status=SessionStatus.IN_PROGRESS)
        with pytest.raises(ValueError, match="expected 'completed'"):
            pipeline.analyze_session(s)

    def test_enriches_and_scores_all_answers(self, tmp_path, monkeypatch):
        wav1 = tmp_path / "a_001.wav"
        wav2 = tmp_path / "a_002.wav"
        wav1.write_bytes(b"f")
        wav2.write_bytes(b"f")
        s = completed_session(
            [
                meta(answer_id="a_001", audio_path=str(wav1)),
                meta(answer_id="a_002", audio_path=str(wav2)),
            ]
        )
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        out = pipeline.analyze_session(s, whisper_model=model)
        assert out is s
        assert len(s.results) == 2
        assert all(isinstance(r, AnswerResult) for r in s.results)
        assert s.answers[0].transcript is not None
        assert s.answers[1].transcript is not None
        assert out.results[0].answer_id == "a_001"
        assert out.results[1].answer_id == "a_002"
        assert s.overall is not None
        assert s.overall.delivery_score is not None


class TestBackgroundAnalysis:
    def test_starts_daemon_thread_and_returns_it(self, tmp_path, monkeypatch):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        s = completed_session([meta(audio_path=str(wav))])
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        th = pipeline.start_background_analysis(
            s, whisper_model=model, llm_client=ProseLLMClient()
        )
        th.join(timeout=5)
        assert th.daemon is True
        assert len(s.results) == 1


class TestBodyStage:
    def test_runs_landmarks_for_converted(self, tmp_path, monkeypatch, _stub_landmarks):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        updated = pipeline.analyze_answer(meta(audio_path=str(wav)), whisper_model=model)
        assert len(_stub_landmarks["landmarks"]) == 1
        assert len(_stub_landmarks["eye_contact"]) == 1
        assert len(_stub_landmarks["posture"]) == 1
        assert len(_stub_landmarks["gesture"]) == 1
        assert updated.landmarks_path == "/cache/a_001.landmarks.jsonl"

    def test_skips_landmarks_for_unconverted(self, tmp_path, monkeypatch, _stub_landmarks):
        wav = tmp_path / "a_001.webm"
        wav.write_bytes(b"f")
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        updated = pipeline.analyze_answer(
            meta(audio_path=str(wav), video_path=str(wav), converted=False),
            whisper_model=model,
        )
        assert _stub_landmarks["landmarks"] == []
        assert _stub_landmarks["eye_contact"] == []
        assert _stub_landmarks["posture"] == []
        assert _stub_landmarks["gesture"] == []
        assert updated.landmarks_path is None

    def test_idempotent_across_runs(self, tmp_path, monkeypatch, _stub_landmarks):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        first = pipeline.analyze_answer(meta(audio_path=str(wav)), whisper_model=model)
        pipeline.analyze_answer(first, whisper_model=model)
        assert len(_stub_landmarks["landmarks"]) == 1
        assert len(_stub_landmarks["eye_contact"]) == 1
        assert len(_stub_landmarks["posture"]) == 1
        assert len(_stub_landmarks["gesture"]) == 1

    def test_passes_injected_engine(self, tmp_path, monkeypatch, _stub_landmarks):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        fake_engine = object()
        pipeline.analyze_answer(
            meta(audio_path=str(wav)), whisper_model=model, landmarker_engine=fake_engine
        )
        assert _stub_landmarks["landmarks"][0]["engine"] is fake_engine


class FakeLLMClient:
    """Duck-typed LLMClient: valid JSON by default, or raises when told to."""

    def __init__(self, response: str | Exception | None = None) -> None:
        self.response = response if response is not None else BAND_REPLY
        self.calls: list[list[str]] = []

    def complete(self, prompt, **kwargs) -> str:
        self.calls.append([prompt, dict(kwargs)])
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class ProseLLMClient(FakeLLMClient):
    """One client serving both the graders and the persona stage.

    The graders need a score-shaped reply and the persona needs debrief prose, so
    this keys on the persona's ``system`` prompt (the only call whose instructions
    open with the reviewer role) and answers in kind. Storing a JSON band reply
    as a candidate's debrief would be nonsense, and a single client keeps the
    happy path and the partial-failure paths honest about sharing a backend.
    """

    NARRATIVE = "Clear on trade-offs; the rollout plan never lands."

    def __init__(
        self, response=None, *, narrative=None, persona_error=None, checker_error=None
    ) -> None:
        super().__init__(response)
        self.narrative = self.NARRATIVE if narrative is None else narrative
        self.persona_error = persona_error
        self.checker_error = checker_error
        self.persona_calls = 0
        self.persona_prompts: list[str] = []
        self.checker_calls = 0
        self.checker_prompts: list[str] = []

    def complete(self, prompt, **kwargs) -> str:
        system = str(kwargs.get("system", ""))
        if "hiring manager or principal engineer" in system:
            self.persona_calls += 1
            self.persona_prompts.append(prompt)
            if self.persona_error is not None:
                raise self.persona_error
            return self.narrative
        if "independent interview grader" in system:
            self.checker_calls += 1
            self.checker_prompts.append(prompt)
            if self.checker_error is not None:
                raise self.checker_error
            return BAND_REPLY
        return super().complete(prompt, **kwargs)


class TestPersonaStage:
    """Story 41d: the narrative stage, its ordering, and what a re-run preserves."""

    def _session(self, tmp_path, monkeypatch, **meta_kwargs):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        s = completed_session([meta(audio_path=str(wav), **meta_kwargs)])
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        return s, model

    def test_writes_a_narrative_when_the_backend_is_up(self, tmp_path, monkeypatch):
        s, model = self._session(tmp_path, monkeypatch)
        client = ProseLLMClient()

        out = pipeline.analyze_session(s, whisper_model=model, llm_client=client)

        assert out.results[0].narrative == ProseLLMClient.NARRATIVE

    def test_the_narrative_is_written_after_the_scores_exist(self, tmp_path, monkeypatch):
        """The ordering guarantee: the persona describes scores, so it must be
        handed them. This fails if anyone moves the stage above ``overall_score``."""
        s, model = self._session(tmp_path, monkeypatch)
        client = ProseLLMClient()

        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=client, question_bank=technical_bank()
        )

        result = out.results[0]
        assert result.overall.full_score is not None  # precondition
        prompt = client.persona_prompts[0]
        assert str(result.overall.full_score) in prompt
        assert result.overall.recommendation in prompt

    def test_a_down_backend_leaves_the_scores_and_narrative_alone(self, tmp_path, monkeypatch):
        s, model = self._session(tmp_path, monkeypatch)
        client = ProseLLMClient(persona_error=LLMError("down"))

        out = pipeline.analyze_session(s, whisper_model=model, llm_client=client)

        result = out.results[0]
        assert client.persona_calls == 1
        assert result.narrative is None
        assert result.overall.delivery_score is not None  # scoring untouched
        assert result.competencies.presence.score is not None
        assert out.answers[0].transcript is not None
        assert out.overall is not None and out.overall.delivery_score is not None

    def test_a_rerun_reuses_the_narrative_without_calling_the_llm(self, tmp_path, monkeypatch):
        s, model = self._session(tmp_path, monkeypatch)
        pipeline.analyze_session(
            s, whisper_model=model, llm_client=ProseLLMClient(), question_bank=technical_bank()
        )
        second = ProseLLMClient()

        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=second, question_bank=technical_bank()
        )

        assert second.persona_calls == 0
        assert out.results[0].narrative == ProseLLMClient.NARRATIVE

    def test_a_rerun_regenerates_when_the_scores_moved(self, tmp_path, monkeypatch):
        """Run 1's graders fail, so the narrative honestly reports an answer that
        is not fully scored; run 2 resolves Technical Depth, and reusing that
        narrative would contradict the full score now beside it."""
        s, model = self._session(tmp_path, monkeypatch)
        graders_down = ProseLLMClient(LLMError("down"))
        first = pipeline.analyze_session(s, whisper_model=model, llm_client=graders_down)
        assert first.results[0].overall.full_score is None  # depth not gradable yet
        assert first.results[0].narrative == ProseLLMClient.NARRATIVE

        second = ProseLLMClient()
        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=second, question_bank=technical_bank()
        )

        assert out.results[0].overall.full_score is not None
        assert second.persona_calls == 1  # regenerated, not reused
        assert out.results[0].narrative == ProseLLMClient.NARRATIVE

    def test_a_rerun_keeps_the_previous_narrative_when_it_cannot_reach_the_model(
        self, tmp_path, monkeypatch
    ):
        """The silent-data-loss case: the scores moved, the persona stage
        degraded, so the stale-but-real debrief must survive rather than the field
        going blank — a re-run must never trade a real review for a missing one."""
        s, model = self._session(tmp_path, monkeypatch)
        pipeline.analyze_session(
            s, whisper_model=model, llm_client=ProseLLMClient(LLMError("down"))
        )
        blind = ProseLLMClient(persona_error=LLMError("down"))

        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=blind, question_bank=technical_bank()
        )

        assert out.results[0].overall.full_score is not None  # scores did move
        assert blind.persona_calls == 1  # regeneration was attempted
        assert out.results[0].narrative == ProseLLMClient.NARRATIVE  # and still there

    def test_an_untranscribed_answer_costs_no_call(self):
        """Nothing to narrate, so the stage must not ask the backend at all.

        Driven through the helper rather than ``analyze_session`` on purpose: the
        voice stages hard-require a transcript (``voice.analyze_pace`` raises
        without one), so an untranscribed answer can never reach the results loop
        through the orchestrator. The guard is still the wrapper's contract, so it
        is pinned here rather than by contriving a session the pipeline cannot
        produce.
        """
        client = ProseLLMClient()
        answer = AnswerResult(
            answer_id="a_001", question_id="q_001", overall=OverallScore()
        )

        out = pipeline._narrate_answer(
            meta(), answer, None, client=client, rubric=get_rubric()
        )

        assert out.narrative is None
        assert client.persona_calls == 0

    def test_each_answer_gets_its_own_narrative(self, tmp_path, monkeypatch):
        wav2 = tmp_path / "a_002.wav"
        wav2.write_bytes(b"f")
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        s = completed_session(
            [
                meta(answer_id="a_001", audio_path=str(tmp_path / "a_001.wav")),
                meta(answer_id="a_002", audio_path=str(wav2)),
            ]
        )
        (tmp_path / "a_001.wav").write_bytes(b"f")
        model = FakeModel(
            [
                fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)]),
                fake_segment("y", 0.2, 0.4, [fake_word("y", 0.2, 0.4, 0.9)]),
            ]
        )
        client = ProseLLMClient()

        out = pipeline.analyze_session(s, whisper_model=model, llm_client=client)

        assert [r.answer_id for r in out.results] == ["a_001", "a_002"]
        assert client.persona_calls == 2
        assert all(r.narrative == ProseLLMClient.NARRATIVE for r in out.results)

    def _performance_voice(self, monkeypatch):
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())

    def test_scores_content_when_transcript_exists(self, tmp_path, monkeypatch):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        self._performance_voice(monkeypatch)
        client = FakeLLMClient(BAND_REPLY)

        updated = pipeline.analyze_answer(
            meta(audio_path=str(wav)),
            whisper_model=model,
            llm_client=client,
            question_bank=technical_bank(),
        )

        assert len(client.calls) == 3  # structure + ownership + technical depth
        assert updated.llm_content is not None
        assert updated.llm_content.structure.score == 3
        assert updated.llm_content.ownership.score == 3
        assert updated.llm_content.technical_depth.score == 3

    def test_gives_up_when_llm_unavailable_without_losing_delivery(self, tmp_path, monkeypatch):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        self._performance_voice(monkeypatch)
        client = FakeLLMClient(LLMError("down"))

        updated = pipeline.analyze_answer(
            meta(audio_path=str(wav)), whisper_model=model, llm_client=client
        )

        assert updated.llm_content is None
        assert updated.transcript is not None and updated.transcript.text == "x"
        assert updated.voice is not None and updated.voice.pace is not None

    def test_skips_stage_when_content_already_scored(self, tmp_path, monkeypatch):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        m = meta(audio_path=str(wav)).model_copy(
            update={
                "transcript": TranscriptionResult(text="done"),
                "llm_content": LLMContentScores(
                    structure=CompetencyScore(score=2),
                    ownership=CompetencyScore(score=2),
                    technical_depth=CompetencyScore(score=2),
                ),
            }
        )
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        self._performance_voice(monkeypatch)
        client = FakeLLMClient()

        pipeline.analyze_answer(
            m, whisper_model=model, llm_client=client, question_bank=technical_bank()
        )

        assert client.calls == []

    def test_depth_stage_runs_when_only_structure_is_scored(self, tmp_path, monkeypatch):
        """A session analyzed before Story 40 gains depth without re-grading 39."""
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        m = meta(audio_path=str(wav)).model_copy(
            update={
                "transcript": TranscriptionResult(text="done"),
                "llm_content": LLMContentScores(
                    structure=CompetencyScore(score=2),
                    ownership=CompetencyScore(score=2),
                ),
            }
        )
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        self._performance_voice(monkeypatch)
        client = FakeLLMClient(BAND_REPLY)

        updated = pipeline.analyze_answer(
            m, whisper_model=model, llm_client=client, question_bank=technical_bank()
        )

        assert len(client.calls) == 1  # depth only; 39's scores are kept as-is
        assert updated.llm_content.structure.score == 2
        assert updated.llm_content.technical_depth.score == 3

    def test_session_results_carry_content_scores(self, tmp_path, monkeypatch):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        s = completed_session([meta(audio_path=str(wav))])
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        self._performance_voice(monkeypatch)

        out = pipeline.analyze_session(s, whisper_model=model, llm_client=FakeLLMClient())

        result = out.results[0]
        assert result.competencies.structure.score == 3
        assert result.competencies.ownership.score == 3
        assert result.overall.delivery_score is not None  # delivery rollup unaffected


class TestCheckerStage:
    """Story 42c: the diagnostic checker report, its ordering, and what a re-run preserves."""

    def _session(self, tmp_path, monkeypatch, **meta_kwargs):
        wav = tmp_path / "a_001.wav"
        wav.write_bytes(b"f")
        monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())
        s = completed_session([meta(audio_path=str(wav), **meta_kwargs)])
        model = FakeModel([fake_segment("x", 0.0, 0.2, [fake_word("x", 0.0, 0.2, 0.9)])])
        return s, model

    def test_writes_a_checker_report_when_the_backend_is_up(self, tmp_path, monkeypatch):
        s, model = self._session(tmp_path, monkeypatch)
        client = ProseLLMClient()

        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=client, question_bank=technical_bank()
        )

        result = out.results[0]
        assert result.checker is not None
        assert [c.competency for c in result.checker.checks] == [
            "communication", "technical_depth", "structure", "ownership"
        ]
        for check in result.checker.checks:
            assert check.authoritative_score == getattr(
                result.competencies, check.competency
            ).score

    def test_a_down_backend_leaves_the_scores_and_report_alone(self, tmp_path, monkeypatch):
        s, model = self._session(tmp_path, monkeypatch)
        client = ProseLLMClient(checker_error=LLMError("down"))

        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=client, question_bank=technical_bank()
        )

        result = out.results[0]
        assert client.checker_calls == 4
        assert result.checker is None
        assert result.competencies.presence.score is not None  # scoring untouched
        assert result.overall.delivery_score is not None

    def test_a_rerun_reuses_the_report_without_calling_the_llm(self, tmp_path, monkeypatch):
        s, model = self._session(tmp_path, monkeypatch)
        pipeline.analyze_session(
            s, whisper_model=model, llm_client=ProseLLMClient(), question_bank=technical_bank()
        )
        second = ProseLLMClient()

        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=second, question_bank=technical_bank()
        )

        assert second.checker_calls == 0
        assert out.results[0].checker is not None

    def test_a_rerun_regenerates_when_the_competencies_moved(self, tmp_path, monkeypatch):
        """Run 1's graders fail, so only Communication is checkable; run 2 fills the
        content competencies, so reusing run 1's one-check report would under-report."""
        s, model = self._session(tmp_path, monkeypatch)
        graders_down = ProseLLMClient(LLMError("down"))
        first = pipeline.analyze_session(s, whisper_model=model, llm_client=graders_down)
        assert [c.competency for c in first.results[0].checker.checks] == ["communication"]

        second = ProseLLMClient()
        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=second, question_bank=technical_bank()
        )

        assert second.checker_calls == 4  # regenerated, not reused
        assert [c.competency for c in out.results[0].checker.checks] == [
            "communication", "technical_depth", "structure", "ownership"
        ]

    def test_a_rerun_keeps_the_previous_report_when_it_cannot_reach_the_model(
        self, tmp_path, monkeypatch
    ):
        """The silent-data-loss case: run 1 could only check Communication, run 2
        fills the content competencies but the checker backend dies during
        regeneration — the stale-but-real report must survive rather than the
        field going blank."""
        s, model = self._session(tmp_path, monkeypatch)
        graders_down = ProseLLMClient(LLMError("down"))
        pipeline.analyze_session(s, whisper_model=model, llm_client=graders_down)
        blind = ProseLLMClient(checker_error=LLMError("down"))

        out = pipeline.analyze_session(
            s, whisper_model=model, llm_client=blind, question_bank=technical_bank()
        )

        assert blind.checker_calls == 4  # regeneration was attempted
        assert out.results[0].checker is not None  # and the seeded report survived
        assert [c.competency for c in out.results[0].checker.checks] == ["communication"]
