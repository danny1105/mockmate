"""ISSUE-7: the guard that keeps the suite offline must itself hold.

``tests/conftest.py`` documents the design; this file tests it, from three
directions — **coverage** (every module holding ``get_client`` is patched, so the
hole cannot re-open), **closure** (with ``urlopen`` armed to hard-fail, a real
pipeline call still completes, which proves no socket was opened rather than
assuming the patch held), and **escape hatch** (``@pytest.mark.real_llm`` really
restores the accessor, so opting in is a mechanism, not a claim). A guard that
quietly stops guarding is worse than no guard, and nothing else would notice.

Deliberately does **not** import ``tests.conftest``: a guard test that reused the
fixture's own helpers would share its bugs, so the module scan below is
re-derived from ``mockmate.llm`` independently and the two must agree.
"""

from __future__ import annotations

import importlib
import pkgutil
import urllib.request
from datetime import datetime
from types import SimpleNamespace

import pytest

import mockmate.llm as llm_package
from mockmate import pipeline
from mockmate.interview.questions import QuestionBank
from mockmate.llm import checker, depth, persona, review
from mockmate.llm import client as llm_client_module
from mockmate.llm.client import LLMError, OllamaClient
from mockmate.models import (
    AnswerMeta,
    BodyMetrics,
    EyeContactMetrics,
    GestureMetrics,
    PostureMetrics,
    Question,
    Session,
    SessionStatus,
)
from mockmate.perception import voice

#: The four Epic 7 stages that default to the cached real client when a caller
#: passes none — the exact hole ISSUE-7 found.
LLM_MODULES = [checker, review, depth, persona]


def _no_socket(*args, **kwargs):
    raise AssertionError("a test opened a real network connection (ISSUE-7)")


class _DeadLLMClient:
    """A backend that is down, the way a real ``OllamaClient`` behaves when Ollama isn't running."""

    def complete(self, prompt, *, system=None, temperature=0.2, max_tokens=512):
        raise LLMError("ollama unreachable")


class _FakeWhisper:
    def transcribe(self, audio_path, *, word_timestamps, language=None):
        segment = SimpleNamespace(
            text="the answer",
            start=0.0,
            end=0.2,
            words=[SimpleNamespace(word="the", start=0.0, end=0.1, probability=0.9)],
        )
        return iter([segment]), SimpleNamespace(language="en", duration=0.2)


@pytest.fixture
def answer(tmp_path, monkeypatch) -> AnswerMeta:
    """A transcribable, converted answer with the slow non-LLM stages stubbed.

    Everything the LLM half depends on stays real: a transcript, the real
    heuristic voice metrics, real landmarks, and a question with reference
    points. Only the stages that need a model or a media file are replaced, so
    the call under test is the pipeline a user actually runs.
    """
    wav = tmp_path / "a_001.wav"
    wav.write_bytes(b"fake")
    monkeypatch.setattr(voice, "measure_pitch_energy", lambda path: voice.PitchEnergyMetrics())

    def stub_landmarks(meta, *, engine=None):
        body = BodyMetrics(
            sample_fps=5.0,
            frame_count=3,
            eye_contact=EyeContactMetrics(),
            posture=PostureMetrics(),
            gesture=GestureMetrics(),
        )
        return meta.model_copy(
            update={"landmarks_path": f"/cache/{meta.answer_id}.landmarks.jsonl", "body": body}
        )

    monkeypatch.setattr(pipeline, "analyze_landmarks", stub_landmarks)
    for stage in ("analyze_eye_contact", "analyze_posture", "analyze_gesture"):
        monkeypatch.setattr(pipeline, stage, lambda meta, **kwargs: meta)
    return AnswerMeta(
        answer_id="a_001",
        question_id="q_001",
        start_ts=0.0,
        end_ts=10.0,
        audio_path=str(wav),
        video_path="/media/a_001.mp4",
    )


def _technical_bank() -> QuestionBank:
    """One question carrying reference points, so depth grading is applicable."""
    points = ["token bucket", "per-key quota", "Retry-After header"]
    return QuestionBank(
        questions=(
            Question(
                id="q_001",
                role="senior_backend",
                topic="system_design",
                difficulty=3,
                prompt="Design a rate limiter for a public API.",
                reference_points=points,
                depth_notes="the trade-offs, not just a name",
            ),
        )
    )


def _session(metas: list[AnswerMeta]) -> Session:
    return Session(
        session_id="s_test",
        role="senior_backend",
        question_ids=["q_001"],
        status=SessionStatus.COMPLETED,
        started_at=datetime(2026, 1, 1, 10, 0, 0),
        completed_at=datetime(2026, 1, 1, 10, 5, 0),
        answers=metas,
    )


def _analyze(meta: AnswerMeta, **kwargs) -> AnswerMeta:
    return pipeline.analyze_answer(
        meta, whisper_model=_FakeWhisper(), question_bank=_technical_bank(), **kwargs
    )


def _analyze_session(session: Session) -> Session:
    return pipeline.analyze_session(
        session, whisper_model=_FakeWhisper(), question_bank=_technical_bank()
    )


class TestEveryConsumerIsPatched:
    """Coverage: offline is the default in *every* module that can default to a real client."""

    @pytest.mark.parametrize("module", LLM_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
    def test_each_stage_default_returns_the_offline_fake(self, module, offline_llm):
        assert isinstance(module.get_client(), type(offline_llm))

    @pytest.mark.parametrize("module", LLM_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
    def test_no_stage_still_holds_the_real_accessor(self, module):
        assert module.get_client is not llm_client_module.get_client

    def test_the_definition_site_is_left_alone(self):
        """``client.py`` is where the real accessor lives. Patching it would make
        ``test_llm_client``'s caching test assert nothing, so the fixture must
        leave the ``lru_cache`` wrapper it checks in place."""
        assert hasattr(llm_client_module.get_client, "cache_info")

    def test_every_module_holding_the_name_is_patched(self):
        """The self-maintaining invariant: re-derive the consumer set from the
        package and require that *only* the definition site is left unpatched, so a
        new Epic 7 module fails here instead of reaching the network."""
        holders = {
            module.__name__
            for module in (
                importlib.import_module(f"{llm_package.__name__}.{info.name}")
                for info in pkgutil.iter_modules(llm_package.__path__)
            )
            if hasattr(module, "get_client")
        }
        assert holders - {m.__name__ for m in LLM_MODULES} == {llm_client_module.__name__}


class TestNoSocketIsOpened:
    """Closure, proven rather than assumed: the pipeline runs to completion with
    ``urlopen`` wired to hard-fail and no ``llm_client`` passed."""

    def test_analyze_answer_completes_without_a_client(self, answer, monkeypatch):
        monkeypatch.setattr(urllib.request, "urlopen", _no_socket)

        updated = _analyze(answer)

        assert updated.transcript is not None
        assert updated.voice is not None and updated.voice.pace is not None
        assert updated.llm_content is not None

    def test_analyze_session_completes_without_a_client(self, answer, monkeypatch):
        monkeypatch.setattr(urllib.request, "urlopen", _no_socket)

        out = _analyze_session(_session([answer]))

        assert out.results[0].narrative
        assert out.overall is not None and out.overall.delivery_score is not None

    def test_the_tripwire_itself_would_catch_a_real_call(self, monkeypatch):
        """Guards the guard: if the fixture ever stopped patching, this shows the
        tripwire can still see it — so a green suite means offline, not blind."""
        monkeypatch.setattr(urllib.request, "urlopen", _no_socket)

        with pytest.raises(AssertionError, match="real network connection"):
            urllib.request.urlopen("http://127.0.0.1:11434/api/generate")


class TestTheFakeAnswersInKind:
    """The fake returns a *usable* reply, so these stay success-path tests rather
    than silently becoming degradation-path tests."""

    def test_the_graders_receive_a_parseable_verdict(self, answer, offline_llm):
        updated = _analyze(answer)

        content = updated.llm_content
        assert content is not None
        assert (content.structure.score, content.ownership.score) == (3, 3)
        assert content.structure.evidence and content.ownership.evidence
        assert content.technical_depth is not None
        assert content.technical_depth.score == 3
        assert offline_llm.calls, "every stage must actually reach the client seam"

    def test_the_persona_receives_prose_not_json(self, answer):
        out = _analyze_session(_session([answer]))

        narrative = out.results[0].narrative
        assert narrative and "{" not in narrative, "the persona must not be handed a JSON verdict"

    def test_a_dead_backend_still_degrades_rather_than_raising(self, answer, monkeypatch):
        """Offline by default must not mean *insulated*: a stage that cannot get a
        verdict still degrades to pending, keeping the finished voice analysis."""
        for module in (persona, review, depth):
            monkeypatch.setattr(module, "get_client", lambda: _DeadLLMClient())

        updated = _analyze(answer)

        assert updated.voice is not None and updated.voice.pace is not None
        assert updated.llm_content is None, "no verdict means no content scores, not a crash"


class TestTheOptInIsReal:
    """Reaching a real backend is deliberate and visible, never the default."""

    @pytest.mark.real_llm
    def test_the_marker_restores_the_real_accessor(self):
        assert isinstance(persona.get_client(), OllamaClient)

    def test_without_the_marker_the_default_stays_offline(self, offline_llm):
        assert isinstance(depth.get_client(), type(offline_llm))

    def test_an_injected_client_still_wins_over_the_default(self, answer, offline_llm):
        """The fixture replaces only the *default*. An explicit ``llm_client`` is the
        caller's own choice, which is how the pipeline's own tests stay precise."""
        injected = type(offline_llm)()

        updated = _analyze(answer, llm_client=injected)

        assert injected.calls, "the injected client must receive the calls"
        assert not offline_llm.calls, "the default must not be consulted as well"
        assert updated.llm_content is not None
