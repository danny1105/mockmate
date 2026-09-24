"""Epic 7 / Story 39b+c: LLM content-scoring tests — hermetic fake client.

The fake client answers out-of-band (no network, no model) with either a canned
completion string or an exception, so every happy path and every degradation path
is exercised exactly: both competencies score with evidence, the prompt carries
the rubric's band text verbatim (the "bands from the rubric, not the prompt"
guarantee), any LLM failure stays pending — score=None, never a raise — and the
Story 39c ``score_content`` stage writes ``AnswerMeta.llm_content`` only when at
least one competency scored (so a down-server run is retried).
"""

from __future__ import annotations

import json

from mockmate.llm.client import LLMError
from mockmate.llm.review import (
    _band_prompt,
    _parse_score_response,
    score_content,
    score_ownership,
    score_structure,
)
from mockmate.models import AnswerMeta, TranscriptionResult
from mockmate.scoring.rubric import Rubric


class FakeClient:
    """Duck-typed ``LLMClient`` returning a canned response or raising."""

    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.prompts: list[str] = []
        self.calls: list[dict] = []

    def complete(self, prompt, *, system=None, temperature=0.2, max_tokens=512) -> str:
        self.prompts.append(prompt)
        self.calls.append({"system": system, "temperature": temperature, "max_tokens": max_tokens})
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def sample_rubric() -> Rubric:
    """Distinctive fake bands — tests assert these travel into the prompt verbatim."""
    return Rubric(
        structure_signal="STAR adherence (Situation, Task, Action, Result)",
        structure_bands={
            1: "STRUCTURE BAND ONE: no arc",
            2: "STRUCTURE BAND TWO: partial",
            3: "STRUCTURE BAND THREE: clear arc",
            4: "STRUCTURE BAND FOUR: tight stepwise",
        },
        ownership_signal='personal "I" vs "we" ratio',
        ownership_bands={
            1: "OWNERSHIP BAND ONE: all we",
            2: "OWNERSHIP BAND TWO: mostly we",
            3: "OWNERSHIP BAND THREE: owns decisions",
            4: "OWNERSHIP BAND FOUR: drove key decisions",
        },
    )


def scored() -> dict:
    return {"score": 4, "evidence": ["frames the problem", "states the outcome"]}


def meta_with_transcript(text: str = "We shipped the migration.") -> AnswerMeta:
    return AnswerMeta(
        answer_id="a_001",
        question_id="q_001",
        start_ts=0.0,
        end_ts=10.0,
        audio_path="/media/a_001.wav",
        video_path="/media/a_001.mp4",
        transcript=TranscriptionResult(text=text),
    )


class TestStructureAndOwnership:
    def test_structure_scores_with_evidence(self):
        client = FakeClient(json.dumps(scored()))
        result = score_structure("transcript", sample_rubric(), client)

        assert result.score == 4
        assert result.evidence == ["frames the problem", "states the outcome"]
        assert "rubric bands" in (result.note or "")

    def test_ownership_scores_with_evidence(self):
        client = FakeClient(json.dumps({"score": 3, "evidence": ["names a decision they drove"]}))
        result = score_ownership("transcript", sample_rubric(), client)

        assert result.score == 3
        assert result.evidence == ["names a decision they drove"]

    def test_ownership_declines_2_point_float_to_int(self):
        client = FakeClient(json.dumps({"score": 2.0, "evidence": ["vague on personal role"]}))
        result = score_ownership("transcript", sample_rubric(), client)

        assert result.score == 2

    def test_prompt_carries_rubric_bands_verbatim(self):
        client = FakeClient(json.dumps(scored()))
        score_structure("the candidate's answer text", sample_rubric(), client)

        prompt = client.prompts[0]
        assert "STRUCTURE BAND ONE: no arc" in prompt
        assert "STRUCTURE BAND FOUR: tight stepwise" in prompt
        assert "STAR adherence (Situation, Task, Action, Result)" in prompt
        assert "the candidate's answer text" in prompt

    def test_prompt_carries_the_requested_competency_only(self):
        client = FakeClient(json.dumps(scored()))
        score_ownership("transcript", sample_rubric(), client)

        prompt = client.prompts[0]
        assert "OWNERSHIP BAND ONE: all we" in prompt
        assert "STRUCTURE BAND ONE" not in prompt

    def test_call_uses_strict_system_and_low_temperature(self):
        client = FakeClient(json.dumps(scored()))
        score_structure("transcript", sample_rubric(), client)

        call = client.calls[0]
        assert call["system"] is not None and "1-4" in call["system"]
        assert call["temperature"] == 0.1
        assert call["max_tokens"] == 256

    def test_parses_fenced_json(self):
        raw = '```json\n{"score": 3, "evidence": ["reaches a conclusion"]}\n```'
        assert _parse_score_response(raw) == (3, ["reaches a conclusion"])

    def test_score_without_evidence_is_unusable(self):
        assert _parse_score_response('{"score": 3}') is None
        assert _parse_score_response('{"score": 3, "evidence": []}') is None


class TestDegradation:
    def test_server_unavailable_is_pending(self):
        client = FakeClient(LLMError("down"))
        result = score_structure("transcript", sample_rubric(), client)

        assert result.score is None
        assert "unavailable" in (result.note or "")

    def test_garbage_output_is_pending(self):
        client = FakeClient("definitely not JSON")
        result = score_structure("transcript", sample_rubric(), client)

        assert result.score is None
        assert "unparseable" in (result.note or "")

    def test_score_out_of_range_is_pending(self):
        client = FakeClient(json.dumps({"score": 9, "evidence": ["n/a"]}))
        result = score_structure("transcript", sample_rubric(), client)

        assert result.score is None

    def test_missing_rubric_bands_is_pending(self):
        client = FakeClient(json.dumps(scored()))
        result = score_structure("transcript", Rubric(), client)

        assert result.score is None
        assert "bands missing" in (result.note or "")

    def test_pending_results_never_raise(self):
        for response in (LLMError("down"), "garbage", '{"score": 0, "evidence": ["x"]}'):
            for scorer in (score_structure, score_ownership):
                result = scorer("transcript", sample_rubric(), FakeClient(response))
                assert result.score is None
                assert result.evidence == []


class TestBandPrompt:
    def test_omits_signal_line_when_absent(self):
        bands = {1: "a", 2: "b", 3: "c", 4: "d"}
        prompt = _band_prompt("Structure", None, bands, "t")

        assert "Signals to weigh" not in prompt
        assert "t" in prompt


class TestScoreContent:
    def test_enriches_meta_when_scored(self):
        meta = meta_with_transcript()
        client = FakeClient(json.dumps(scored()))

        updated = score_content(meta, client=client, rubric=sample_rubric())

        assert updated.llm_content is not None
        assert updated.llm_content.structure.score == 4
        assert updated.llm_content.ownership.score == 4
        assert updated is not meta  # model_copy, original untouched
        assert meta.llm_content is None

    def test_skips_without_transcript(self):
        meta = AnswerMeta(
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=10.0,
            audio_path="/media/a_001.wav",
            video_path="/media/a_001.mp4",
        )
        client = FakeClient(json.dumps(scored()))

        assert score_content(meta, client=client, rubric=sample_rubric()) is meta
        assert client.prompts == []

    def test_leaves_meta_unchanged_when_all_pending(self):
        meta = meta_with_transcript()
        client = FakeClient(LLMError("down"))

        updated = score_content(meta, client=client, rubric=sample_rubric())

        assert updated is meta
        assert meta.llm_content is None

    def test_writes_partial_when_one_competency_scored(self):
        meta = meta_with_transcript()
        client = FakeClient(json.dumps({"score": 2, "evidence": ["names one task"]}))
        rubric = Rubric(
            structure_signal="s",
            structure_bands={1: "a", 2: "b", 3: "c", 4: "d"},
            # ownership bands absent → ownership stays pending
        )

        updated = score_content(meta, client=client, rubric=rubric)

        assert updated.llm_content is not None
        assert updated.llm_content.ownership.score is None
        note = "Ownership / Seniority: rubric bands missing; pending"
        assert updated.llm_content.ownership.note == note

    def test_defaults_to_cached_client_and_rubric(self, monkeypatch):
        monkeypatch.setattr(
            "mockmate.llm.review.get_client", lambda: FakeClient(json.dumps(scored()))
        )
        monkeypatch.setattr("mockmate.llm.review.get_rubric", sample_rubric)

        updated = score_content(meta_with_transcript())

        assert updated.llm_content is not None
        assert updated.llm_content.structure.score == 4
