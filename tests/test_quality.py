"""
Regression tests for the quality rules and the incomplete 20-mark paper.

The question texts are written for these tests. They are NOT real
qwen2.5:1.5b output.
"""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from core.blueprint import build_blueprint, BLUEPRINT_FIELDS
from core.export_gate import export_problems
from core.models import PaperRequest, BLOOM_LEVELS
from core.quality import bloom_assessment, topic_problem
from core.validation import assess_question_content

SYLLABUS = ("Search algorithms including breadth first search, depth first search and "
            "heuristics. Propositional logic and inference rules.")
MODULES = {"Module 1": ["Search Algorithms", "Heuristics"],
           "Module 2": ["Propositional Logic", "Inference Rules"]}


def sample_request():
    return PaperRequest.model_validate({
        "subject": "Artificial Intelligence", "syllabus": SYLLABUS, "total_marks": 20,
        "modules": [{"name": n, "marks": 10, "topics": t} for n, t in MODULES.items()],
        "course_outcomes": [
            {"code": "CO1", "description": "Explain and apply search techniques"},
            {"code": "CO2", "description": "Analyze and design logic based solutions"},
        ],
        "bloom_distribution": dict(zip(BLOOM_LEVELS, [10, 20, 25, 20, 15, 10])),
    })


def test_slots_of_the_failed_questions():
    slots = {s["question_id"]: s for s in build_blueprint(sample_request())}
    assert [(slots[q]["marks"], slots[q]["bloom_level"]) for q in ("Q003", "Q004", "Q008")] == [
        (4, "Apply"), (1, "Analyze"), (3, "Analyze")]


@pytest.mark.parametrize("level,module,marks,question,answer", [
    ("Apply", "Module 1", 4,
     "Given a graph with edges A-B, A-C and B-D, trace BFS from A and report the visit order.",
     "BFS visits A, then B and C, then D, using a first in first out queue."),
    ("Analyze", "Module 1", 1,
     "Why might DFS fail to return the shortest route?",
     "It follows one branch deeply."),
    ("Analyze", "Module 2", 3,
     "From P and P implies Q, which step lets an agent conclude Q, and how does it differ from guessing?",
     "Modus ponens derives Q from both premises, so it is guaranteed to be sound."),
    ("Understand", "Module 1", 1,
     "Why does an admissible estimate help A* stay optimal?",
     "It never overestimates cost."),
])
def test_reasonable_questions_are_not_rejected(level, module, marks, question, answer):
    blocking, _ = assess_question_content(
        question, answer, marks, level, "Medium", module, MODULES, SYLLABUS)
    assert blocking == []


@pytest.mark.parametrize("level", ["Apply", "Analyze", "Evaluate", "Create"])
def test_pure_recall_is_rejected_for_higher_levels(level):
    assert bloom_assessment("Define breadth first search.", level)[0]


def test_starting_with_the_right_verb_is_not_enough_or_required():
    assert bloom_assessment("What is a heuristic?", "Evaluate")[0]
    problem, note = bloom_assessment(
        "A robot has two routes. Which one is better, and what supports your choice?", "Evaluate")
    assert problem is None and note is None


@pytest.mark.parametrize("text,expected", [
    ("Explain how chlorophyll captures sunlight during photosynthesis.", "No link"),
    ("Explain the business strategy used to propose a marketing budget.", "No link"),
    ("Build a truth table for a tautology.", "belongs to Module 2"),
])
def test_off_topic_content_is_rejected(text, expected):
    assert expected in topic_problem(text, "Module 1", MODULES, SYLLABUS)


class Client:
    """Fake model. Fails chosen question IDs, identified by their slot."""

    def __init__(self, fail=()):
        self.fail = set(fail)      # (marks, level, module)
        self.prompts = {}
        self.n = 0

    def chat(self, **kwargs):
        if "bloom_level_observed" in kwargs["format"]["properties"]:
            return SimpleNamespace(message=SimpleNamespace(content="no opinion"))
        prompt = kwargs["messages"][1]["content"]
        self.n += 1
        marks = int(re.search(r"MARKS: (\d+)", prompt).group(1))
        level = re.search(r"BLOOM LEVEL: (\w+)", prompt).group(1)
        module = re.search(r"MODULE: (.+)", prompt).group(1)
        key = (marks, level, module)
        self.prompts.setdefault(key, []).append(prompt)
        topic = re.search(r"TOPIC TO ASSESS: (.+)", prompt).group(1)
        question = (f"Define {topic}." if key in self.fail else
                    f"Apply, compare, justify and design {topic} for case{self.n} with item{self.n} "
                    f"under limit{self.n} in setting{self.n}.")
        content = json.dumps({
            "question_text": question,
            "expected_answer": f"A full answer on {topic} giving steps, an example, a result, "
                               "a limitation and a short conclusion for the student.",
            "marking_points": ["Method", "Result"],
            "evaluation_rubric": ["Full credit", "Partial credit"],
        })
        return SimpleNamespace(message=SimpleNamespace(content=content))


def run(monkeypatch, client):
    graph = pytest.importorskip("agent.graph")
    monkeypatch.setattr(graph, "AUDIT_DIR", "off")
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: client)
    request = sample_request()
    return request, graph.build_agent().invoke({
        "request": request.model_dump(), "paper": None, "validation": None,
        "status": "pending", "error": None})


FAILED_SLOTS = [(4, "Apply", "Module 1"), (1, "Analyze", "Module 1"), (3, "Analyze", "Module 2")]


def test_q003_q004_q008_failing_stops_safely(monkeypatch):
    client = Client(fail=FAILED_SLOTS)
    request, result = run(monkeypatch, client)
    assert result["status"] == "incomplete"
    assert result["validation"]["missing"] == ["Q003", "Q004", "Q008"]
    assert len(result["paper"]["questions"]) == 7
    for key in FAILED_SLOTS:
        prompts = client.prompts[key]
        assert len(prompts) == 3 and len(set(prompts)) == 3
        assert "recall facts" in prompts[1] and "Rejected question" in prompts[2]
    assert export_problems(request.model_dump(), result)


def test_blueprint_never_changes(monkeypatch):
    request, result = run(monkeypatch, Client(fail=FAILED_SLOTS[:1]))
    original = build_blueprint(request)
    assert result["blueprint"] == original
    by_id = {s["question_id"]: s for s in original}
    for question in result["paper"]["questions"]:
        for field in BLUEPRINT_FIELDS:
            assert question[field] == by_id[question["question_id"]][field]


def test_pdf_export_gate(monkeypatch, tmp_path):
    request, result = run(monkeypatch, Client())
    data = request.model_dump()
    assert result["status"] == "completed", result["validation"]["errors"]
    assert export_problems(data, result) == []
    for field, value in [("marks", 9), ("difficulty", "Hard"), ("course_outcome", "CO9")]:
        broken = json.loads(json.dumps(result))
        broken["paper"]["questions"][0][field] = value
        broken["validation"]["valid"] = True   # a stale "pass" must not be trusted
        assert export_problems(data, broken)


def test_audit_file_contains_rejection_reasons(monkeypatch, tmp_path):
    graph = pytest.importorskip("agent.graph")
    client = Client(fail=FAILED_SLOTS[:1])
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: client)
    monkeypatch.setattr(graph, "AUDIT_DIR", str(tmp_path))
    graph.build_agent().invoke({
        "request": sample_request().model_dump(), "paper": None, "validation": None,
        "status": "pending", "error": None})
    audit = json.loads(next(tmp_path.glob("audit_*.json")).read_text())
    assert audit["rejections"][0]["reason"] and audit["rejections"][0]["rejected_question"]
