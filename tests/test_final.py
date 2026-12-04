"""Overlap on a sample paper, invalid input, Ollama failures and audit fixes."""

import io
from pathlib import Path

import pytest
from pydantic import ValidationError
from reportlab.pdfgen import canvas

from test_quality import Client, sample_request

from core.blueprint import build_blueprint
from core.export_gate import export_problems
from core.models import PaperRequest
from core.previous_papers import check_overlap, extract_text
from core.quality import missing_data_problem

graph = pytest.importorskip("agent.graph")
SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "previous_paper_sample.txt"

NEW = [
    {"question_id": "Q001", "question_text":
     "Compare depth first search and breadth first search with respect to completeness and memory."},
    {"question_id": "Q002", "question_text":
     "Design a timetable assistant that schedules laboratory sessions under room limits."},
]


def as_pdf(text):
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer)
    for number, line in enumerate(text.replace("→", "->").replace("∧", "AND").splitlines()):
        page.drawString(30, 800 - 16 * number, line)
    page.save()
    return buffer.getvalue()


@pytest.mark.parametrize("name", ["old.txt", "old.pdf"])
def test_overlap_with_sample_paper(name):
    text = SAMPLE.read_text(encoding="utf-8")
    data = as_pdf(text) if name.endswith("pdf") else text.encode()
    results = check_overlap(NEW, {name: extract_text(name, data)})
    assert results[0]["flagged"] and results[0]["overlap"] >= 20
    assert "breadth first search" in results[0]["match"].lower()
    assert not results[1]["flagged"]


@pytest.mark.parametrize("field,value", [
    ("subject", " "), ("total_marks", -5), ("course_outcomes", []), ("modules", []),
    ("bloom_distribution", {"Remember": 100}), ("difficulty", "Impossible"),
])
def test_invalid_input_is_rejected(field, value):
    data = sample_request().model_dump()
    data[field] = value
    with pytest.raises(ValidationError):
        PaperRequest.model_validate(data)


class ModelMissing(Exception):
    status_code = 404


@pytest.mark.parametrize("error,message", [
    (ConnectionError("refused"), "Cannot connect to Ollama"),
    (ModelMissing("no model"), "ollama pull"),
    (TimeoutError("slow"), "Stopped safely"),
])
def test_ollama_failures_are_safe(monkeypatch, error, message):
    class Broken:
        def chat(self, **kwargs):
            raise error

    monkeypatch.setattr(graph, "AUDIT_DIR", "off")
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: Broken())
    request = sample_request().model_dump()
    result = graph.build_agent().invoke({
        "request": request, "paper": None, "validation": None,
        "status": "pending", "error": None})
    assert result["status"] == "failed" and result["paper"] is None
    assert message in result["error"]
    assert export_problems(request, result)


@pytest.mark.parametrize("text", [
    "Given a graph with vertices A, B, C and D connected by edges AB, AC, AD, BC, BD, CD, apply BFS.",
    "Given a graph with edges AB, AC and BD, trace DFS from A.",
])
def test_listed_edges_are_accepted(text):
    assert missing_data_problem(text) is None


def test_graph_without_edges_is_still_rejected():
    assert missing_data_problem("Given a graph of cities, apply BFS and DFS from A.")


def test_course_outcome_fits_the_bloom_level():
    data = sample_request().model_dump()
    data["course_outcomes"] = [
        {"code": "CO1", "description": "Explain fundamental concepts and knowledge representation"},
        {"code": "CO3", "description": "Analyze propositional logic and inference rules"},
    ]
    for module in data["modules"]:
        module["course_outcomes"] = ["CO1", "CO3"]
    for slot in build_blueprint(PaperRequest.model_validate(data)):
        if slot["bloom_level"] in ("Analyze", "Evaluate", "Create"):
            assert slot["course_outcome"] == "CO3"


def test_other_module_questions_stay_out_of_prompt(monkeypatch):
    client = Client()
    monkeypatch.setattr(graph, "AUDIT_DIR", "off")
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: client)
    result = graph.build_agent().invoke({
        "request": sample_request().model_dump(), "paper": None, "validation": None,
        "status": "pending", "error": None})
    first_module = [q["question_text"] for q in result["paper"]["questions"] if q["module"] == "Module 1"]
    for (marks, level, module), prompts in client.prompts.items():
        if module == "Module 2":
            assert not any(text in prompt for text in first_module for prompt in prompts)
    assert result["audit_record"]["paper"] == result["paper"]


def test_uninformative_reviewer_is_reported(monkeypatch):
    import json
    from types import SimpleNamespace

    class AllEasy(Client):
        def chat(self, **kwargs):
            if "bloom_level_observed" not in kwargs["format"]["properties"]:
                return super().chat(**kwargs)
            return SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                "comment": "ok", "bloom_level_observed": "Apply", "difficulty_observed": "Easy",
                "on_module_topic": True, "matches_course_outcome": True, "answer_correct": "yes"})))

    monkeypatch.setattr(graph, "AUDIT_DIR", "off")
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: AllEasy())
    result = graph.build_agent().invoke({
        "request": sample_request().model_dump(), "paper": None, "validation": None,
        "status": "pending", "error": None})
    warnings = result["validation"]["warnings"]
    assert sum("Reviewer reliability" in w for w in warnings) == 2
    assert any("blueprint requires Medium" in w for w in warnings)  # nothing hidden


def test_dfs_shortest_path_task_is_rejected():
    from core.logic_check import logic_problems
    assert logic_problems("Apply Depth-First Search (DFS) to find the shortest path from A to D.", "x")
    assert not logic_problems("Apply BFS to find the shortest path from A to D.", "x")
    assert not logic_problems("Explain why DFS may miss the shortest path.", "x")
