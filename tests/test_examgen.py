import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from agent import graph
from core.blueprint import build_blueprint
from core.models import PaperRequest, BLOOM_LEVELS
from core.validation import (
    BLOOM_VERBS, build_bloom_mark_targets, build_difficulty_mark_targets,
    question_similarity,
)
from generators.pdf_export import create_question_paper_pdf, create_answer_key_pdf


def make_request(**changes):
    data = {
        "subject": "Artificial Intelligence",
        "syllabus": "Search algorithms, heuristics, propositional logic and inference.",
        "total_marks": 20,
        "modules": [
            {"name": "Module 1", "marks": 10, "topics": ["Search Algorithms", "Heuristics"]},
            {"name": "Module 2", "marks": 10, "topics": ["Propositional Logic", "Inference"]},
        ],
        "course_outcomes": [
            {"code": "CO1", "description": "Search"},
            {"code": "CO2", "description": "Logic"},
        ],
        "bloom_distribution": dict(zip(BLOOM_LEVELS, [10, 20, 25, 20, 15, 10])),
        "difficulty": "Mixed",
    }
    data.update(changes)
    return PaperRequest.model_validate(data)


class FakeClient:
    """Stands in for Ollama so tests run without a model."""

    def __init__(self, bad_calls=(), always_bad_marks=None, offline_after=None,
                 review=None, extra_fields=None, repeat=False):
        self.calls = 0          # generation calls only
        self.review_calls = 0
        self.review = review
        self.extra_fields = extra_fields or {}
        self.repeat = repeat
        self.prompts = []
        self.bad_calls = set(bad_calls)
        self.always_bad_marks = always_bad_marks
        self.offline_after = offline_after

    def chat(self, **kwargs):
        if "bloom_level_observed" in kwargs["format"]["properties"]:
            return self.review_reply(kwargs["messages"][1]["content"])
        self.calls += 1
        self.prompts.append(kwargs["messages"][1]["content"])
        if self.offline_after is not None and self.calls > self.offline_after:
            raise ConnectionError("offline")
        prompt = kwargs["messages"][1]["content"]
        level = re.search(r"BLOOM LEVEL: (\w+)", prompt).group(1)
        marks = int(re.search(r"MARKS: (\d+)", prompt).group(1))
        topic = re.search(r"TOPIC TO ASSESS: (.+)", prompt).group(1)
        n = 1 if self.repeat else self.calls
        if n in self.bad_calls or marks == self.always_bad_marks:
            content = "not json"
        else:
            content = json.dumps({
                "question_text": f"{BLOOM_VERBS[level][0].capitalize()} {topic} for case{n} "
                                 f"involving item{n} and limit{n}, considering the stated "
                                 f"constraint in situation{n} carefully.",
                "expected_answer": f"A complete answer about {topic} that covers the definition, "
                                   "the working steps, a worked example and the main limitation.",
                "marking_points": ["Correct definition", "Correct steps (2 marks)", "Example"],
                "evaluation_rubric": ["Full credit: complete", "Partial credit: some gaps"],
                **self.extra_fields,
            })
        return SimpleNamespace(message=SimpleNamespace(content=content))

    def review_reply(self, prompt):
        """Default reviewer cannot judge, so it returns unusable text."""
        self.review_calls += 1
        content = self.review(self.review_calls, prompt) if self.review else "no opinion"
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(message=SimpleNamespace(content=content))


def opinion(**changes):
    data = {"bloom_level_observed": "Apply", "difficulty_observed": "Medium",
            "on_module_topic": True, "matches_course_outcome": True,
            "answer_correct": "yes", "comment": "Checked."}
    data.update(changes)
    return json.dumps(data)


@pytest.fixture(autouse=True)
def no_audit_files(monkeypatch):
    monkeypatch.setattr(graph, "AUDIT_DIR", "off")


def run(monkeypatch, client, request, paper=None):
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: client)
    return graph.build_agent().invoke({
        "request": request.model_dump(), "paper": paper,
        "validation": None, "status": "pending", "error": None,
    })


@pytest.mark.parametrize("total", [1, 7, 20, 33, 100, 300])
@pytest.mark.parametrize("difficulty", ["Easy", "Medium", "Hard", "Mixed"])
@pytest.mark.parametrize("maximum", [2, 5, 15])
def test_plan_is_exact(total, difficulty, maximum):
    parts = [total] if total < 3 else [total // 3, total // 3, total - 2 * (total // 3)]
    request = make_request(
        total_marks=total, difficulty=difficulty, max_marks_per_question=maximum,
        modules=[{"name": f"M{i}", "marks": m, "topics": ["Logic"]} for i, m in enumerate(parts)],
    )
    slots = build_blueprint(request)
    assert all(1 <= s["marks"] <= maximum for s in slots)
    for key, targets in (
        ("module", {m.name: m.marks for m in request.modules}),
        ("bloom_level", build_bloom_mark_targets(request)),
        ("difficulty", build_difficulty_mark_targets(request)),
    ):
        for name, target in targets.items():
            assert sum(s["marks"] for s in slots if s[key] == name) == target


def test_complete_run_and_pdfs(monkeypatch):
    result = run(monkeypatch, FakeClient(), make_request())
    assert result["status"] == "completed", result["validation"]["errors"]
    assert create_question_paper_pdf(result["paper"], "Mixed").startswith(b"%PDF")
    assert create_answer_key_pdf(result["paper"], "Mixed").startswith(b"%PDF")


def test_bad_responses_are_retried(monkeypatch):
    result = run(monkeypatch, FakeClient(bad_calls={1, 2, 5}), make_request())
    assert result["status"] == "completed"


def test_question_that_fails_three_times_is_not_retried_again(monkeypatch):
    bad = set(range(2, 2 + graph.MAX_RETRIES))
    client = FakeClient(bad_calls=bad)
    result = run(monkeypatch, client, make_request())
    planned = len(result["blueprint"])
    assert result["status"] == "incomplete"
    assert result["validation"]["missing"] == ["Q002"]
    assert result["attempts"]["Q002"] == 3 and result["repair_round"] == 0
    assert len(result["paper"]["questions"]) == planned - 1
    assert client.calls == planned - 1 + 3


def test_partial_paper_is_kept_and_can_resume(monkeypatch):
    request = make_request()
    first = run(monkeypatch, FakeClient(offline_after=3), request)
    assert first["status"] == "incomplete"
    assert len(first["paper"]["questions"]) == 3
    assert "Ollama" in first["error"]
    client = FakeClient()
    client.calls = 100
    second = run(monkeypatch, client, request, first["paper"])
    assert second["status"] == "completed", second["validation"]["errors"]
    assert second["paper"]["questions"][:3] == first["paper"]["questions"]


def test_offline_and_garbage_do_not_crash(monkeypatch):
    for client in (FakeClient(offline_after=0), FakeClient(bad_calls=range(1, 999))):
        result = run(monkeypatch, client, make_request())
        assert result["status"] == "failed" and result["paper"] is None


def test_repair_replaces_a_faulty_question(monkeypatch):
    request = make_request()
    good = run(monkeypatch, FakeClient(), request)["paper"]
    good["questions"][1]["question_text"] = good["questions"][0]["question_text"]
    client = FakeClient()
    client.calls = 100
    result = run(monkeypatch, client, request, good)
    assert result["status"] == "completed"
    assert result["repair_round"] == 1 and client.calls == 101


def test_similarity():
    assert question_similarity("Compare BFS and DFS.", "Differentiate between BFS and DFS.") >= 0.9
    assert question_similarity("Solve x+y for the matrix.", "Solve x-y for the matrix.") < 0.9
    assert question_similarity("செயற்கை நுண்ணறிவு என்றால் என்ன", "தேடல் வழிமுறை என்றால் என்ன") < 0.9


def test_marking_scheme_totals():
    for marks in range(1, 16):
        scheme = graph.build_marking_scheme(["a", "b", "c (4 marks)"], marks)
        assert sum(int(re.search(r"(\d+) marks?$", s).group(1)) for s in scheme) == marks


def assert_matches_blueprint(result, request):
    slots = build_blueprint(request)
    for question, slot in zip(result["paper"]["questions"], slots, strict=True):
        for field in graph.BLUEPRINT_FIELDS:
            assert question[field] == slot[field], field


def test_python_controls_blueprint_fields(monkeypatch):
    request = make_request()
    client = FakeClient()
    result = run(monkeypatch, client, request)
    assert_matches_blueprint(result, request)
    assert "course_outcome" not in graph.build_output_schema(5)["properties"]
    assert "COURSE OUTCOME TO ASSESS: CO" in client.prompts[0]


def test_model_cannot_override_marks(monkeypatch):
    result = run(monkeypatch, FakeClient(extra_fields={"marks": 99}), make_request())
    assert result["status"] == "failed" and result["paper"] is None
    assert {r["category"] for r in result["rejections"]} == {"schema_error"}


def test_audit_record_and_rejection_history(monkeypatch):
    result = run(monkeypatch, FakeClient(bad_calls={1}), make_request())
    audit = result["audit_record"]
    assert audit["status"] == "completed" and audit["faculty_approval"] == "pending"
    assert audit["rejections"][0]["category"] == "malformed_output"
    stages = {event["stage"] for event in audit["events"]}
    assert {"input_analysis", "blueprint", "generation", "academic_review",
            "validation", "final_validation"} <= stages
    json.dumps(audit)


def test_retry_exhaustion_stops_safely(monkeypatch):
    client = FakeClient(bad_calls=range(1, 999))
    result = run(monkeypatch, client, make_request())
    assert result["status"] == "failed" and "Stopped safely" in result["error"]
    assert client.calls == graph.MAX_RETRIES * graph.MAX_CONSECUTIVE_FAILURES


def test_repeated_duplicates_are_rejected(monkeypatch):
    request = make_request(
        total_marks=10, difficulty="Medium",
        bloom_distribution=dict(zip(BLOOM_LEVELS, [0, 0, 100, 0, 0, 0])),
        modules=[{"name": "Module 1", "marks": 10, "topics": ["Search"]}],
    )
    result = run(monkeypatch, FakeClient(repeat=True), request)
    assert result["status"] == "incomplete"
    assert "duplicate" in {r["category"] for r in result["rejections"]}


@pytest.mark.parametrize("disagreement", [
    {"answer_correct": "no"}, {"on_module_topic": False},
    {"bloom_level_observed": "Remember"}, {"difficulty_observed": "Hard"},
    {"matches_course_outcome": False},
])
def test_reviewer_disagreement_never_regenerates(monkeypatch, disagreement):
    client = FakeClient(review=lambda n, p: opinion(**disagreement))
    result = run(monkeypatch, client, make_request())
    planned = len(result["blueprint"])
    assert result["status"] == "completed" and result["validation"]["valid"]
    assert client.calls == planned and client.review_calls == planned
    assert result["repair_round"] == 0 and not result["rejections"]
    assert any("AI review Q001" in w for w in result["validation"]["warnings"])


@pytest.mark.parametrize("reply", ["not json", ConnectionError("down"), TimeoutError("slow")])
def test_review_failure_keeps_paper(monkeypatch, reply):
    result = run(monkeypatch, FakeClient(review=lambda n, p: reply), make_request())
    assert result["status"] == "completed"
    assert {r["status"] for r in result["validation"]["ai_review"].values()} == {"not reviewed"}


def test_review_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(graph, "AI_REVIEW_ENABLED", False)
    client = FakeClient()
    result = run(monkeypatch, client, make_request())
    assert result["status"] == "completed" and client.review_calls == 0


def test_reviewer_is_not_told_intended_level():
    from agent.review import build_review_prompt
    question = SimpleNamespace(question_text="q", marks=2, expected_answer="a",
                               marking_scheme=["x"], bloom_level="Create", difficulty="Hard")
    prompt = build_review_prompt(question, ["Logic"], "Reasoning")
    assert "blueprint" not in prompt.lower() and "REQUIRED" not in prompt


def test_invalid_input_fails_safely(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: client)
    data = make_request().model_dump()
    data["total_marks"] = 99
    result = graph.build_agent().invoke({"request": data, "paper": None,
                                         "validation": None, "status": "pending",
                                         "error": None})
    assert result["status"] == "failed" and client.calls == 0
    assert result["audit_record"]["status"] == "failed"
