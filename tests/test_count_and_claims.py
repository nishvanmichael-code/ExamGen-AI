"""Configurable question count, answer/rubric checks and the 20% overlap boundary."""

import io

import pytest
from pydantic import ValidationError
from pypdf import PdfReader

from test_quality import Client, sample_request, MODULES, SYLLABUS

from core.blueprint import build_blueprint
from core.export_gate import export_problems
from core.logic_check import claim_problems
from core.models import PaperRequest, GeneratedPaper
from core.previous_papers import check_overlap
from core.quality import answer_problems, missing_data_problem, unrelated_techniques
from core.validation import (
    build_bloom_mark_targets, build_difficulty_mark_targets, validate_paper,
)
from generators.pdf_export import create_question_paper_pdf, create_answer_key_pdf


def request_with(count, **changes):
    data = sample_request().model_dump()
    data.update({"difficulty": "Mixed", "num_questions": count}, **changes)
    return PaperRequest.model_validate(data)


def check_allocations(request, slots):
    assert len(slots) == request.num_questions
    assert all(1 <= s["marks"] <= request.max_marks_per_question for s in slots)
    assert sum(s["marks"] for s in slots) == request.total_marks
    for key, targets in (
        ("module", {m.name: m.marks for m in request.modules}),
        ("bloom_level", build_bloom_mark_targets(request)),
        ("difficulty", build_difficulty_mark_targets(request)),
    ):
        for name, target in targets.items():
            assert sum(s["marks"] for s in slots if s[key] == name) == target, name


@pytest.mark.parametrize("count", [8, 9, 10, 11, 12, 15, 20])
def test_requested_count_keeps_every_allocation(count):
    request = request_with(count)
    check_allocations(request, build_blueprint(request))


def test_impossible_counts_are_explained_never_changed():
    with pytest.raises(ValueError, match="at least 1 mark"):
        build_blueprint(request_with(21))
    with pytest.raises(ValueError, match="smallest number found is"):
        build_blueprint(request_with(2))
    with pytest.raises(ValidationError):
        request_with(0)


def test_every_count_either_works_exactly_or_raises():
    for count in range(1, 21):
        request = request_with(count)
        try:
            slots = build_blueprint(request)
        except ValueError:
            continue
        check_allocations(request, slots)


def test_large_paper_with_requested_count():
    modules = [{"name": f"M{i}", "marks": 20, "topics": ["Logic"]} for i in range(5)]
    request = request_with(30, total_marks=100, modules=modules)
    check_allocations(request, build_blueprint(request))


def run(monkeypatch, request, client):
    graph = pytest.importorskip("agent.graph")
    monkeypatch.setattr(graph, "AUDIT_DIR", "off")
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: client)
    return graph.build_agent().invoke({
        "request": request.model_dump(), "paper": None, "validation": None,
        "status": "pending", "error": None})


def test_agent_returns_exact_count_and_pdfs_match(monkeypatch):
    request = request_with(9)
    result = run(monkeypatch, request, Client())
    assert result["status"] == "completed", result["validation"]["errors"]
    questions = result["paper"]["questions"]
    assert len(questions) == 9
    texts = []
    for build in (create_question_paper_pdf, create_answer_key_pdf):
        pages = PdfReader(io.BytesIO(build(result["paper"], "Mixed"))).pages
        texts.append(" ".join(" ".join(p.extract_text() for p in pages).split()))
    for number, question in enumerate(questions, 1):
        start = " ".join(question["question_text"].split()[:5])
        assert all(f"Q{number}" in text and start in text for text in texts)
        mark = f"{question['marks']} Mark"
        assert f"[{mark}" in texts[0] and f"Q{number} ({mark}" in texts[1]
    assert "Q10" not in texts[0] and "Expected Answer" not in texts[0]

    short = GeneratedPaper.model_validate(result["paper"])
    short.questions.pop()
    assert any("9 were requested" in e for e in validate_paper(request, short)["errors"])


def test_impossible_count_fails_before_calling_the_model(monkeypatch):
    client = Client()
    result = run(monkeypatch, request_with(2), client)
    assert result["status"] == "failed" and "Cannot create exactly 2" in result["error"]
    assert client.n == 0 and export_problems(request_with(2).model_dump(), result)


@pytest.mark.parametrize("text", [
    "DFS follows one branch deeply without backtracking.",
    "Depth-First Search fails due to its inability to backtrack.",
    "BFS always finds the shortest path.",
    "Uniform Cost Search fails to be optimal when compared to DFS.",
    "Compare two simple reflex agents, Agent A (a model-based agent) and Agent B.",
])
def test_false_technical_claims_are_rejected(text):
    assert claim_problems(text, "")


@pytest.mark.parametrize("text", [
    "DFS follows one branch deeply and backtracks at dead ends.",
    "BFS always finds the shortest path when all step costs are equal.",
    "Uniform cost search is optimal for positive step costs.",
    "DFS does not guarantee the shortest path.",
])
def test_correct_claims_are_accepted(text):
    assert claim_problems(text, "") == []


@pytest.mark.parametrize("text", [
    "Given a maze from point A to B, calculate the shortest path if the agent moves in four directions.",
    "Design a search method for states represented as follows: (state A-B-A-C).",
    "Summarize how the concept of intelligent agents behaves, providing a reason.",
])
def test_unsolvable_or_vague_questions_are_rejected(text):
    assert missing_data_problem(text)


@pytest.mark.parametrize("text", [
    "In a 4x4 grid, find the shortest path from (0,0) to (3,3) with no walls.",
    "Given edges A-B, B-C and A-C with costs 1, 1 and 5, find the cheapest path from A to C.",
])
def test_solvable_path_questions_are_accepted(text):
    assert missing_data_problem(text) is None


def test_incomplete_or_missing_design_answers_are_rejected():
    assert answer_problems("Explain state spaces.", "The initial state could be", "Understand")
    assert answer_problems("Design a search method.", "Uniform cost search is better than DFS.", "Create")
    assert not answer_problems("Design a rule base.", "1. Store facts. 2. Add rules.", "Create")


def test_rubric_cannot_introduce_unrelated_technique():
    assert unrelated_techniques("Explain state spaces.", "They hold states.", ["Shows how A* finds paths"])
    assert not unrelated_techniques("Trace BFS.", "BFS visits A.", ["Correct breadth-first order"])


def test_incorrect_bloom_task_is_rejected():
    from core.validation import assess_question_content
    blocking, _ = assess_question_content(
        "Define heuristics.", "A heuristic estimates the remaining cost to a goal state.",
        2, "Create", "Hard", "Module 1", MODULES, SYLLABUS)
    assert blocking


@pytest.mark.parametrize("new,expected,flagged", [
    ("alpha bravo charlie delta echo", 100.0, True),
    ("alpha", 20.0, True),
    ("alpha foxtrot", 16.7, False),
])
def test_overlap_threshold_boundary(new, expected, flagged):
    result = check_overlap([{"question_id": "Q1", "question_text": new}],
                           {"old.txt": "alpha bravo charlie delta echo"})[0]
    assert result["overlap"] == expected and result["flagged"] is flagged


def test_review_asks_for_every_field_and_reports_problems():
    from agent.review import ReviewOpinion, compare_with_blueprint, review_schema
    assert {"answers_the_question", "task_fits_marks"} <= set(review_schema()["required"])
    question = type("Q", (), {"bloom_level": "Apply", "difficulty": "Medium", "course_outcome": "CO1"})
    opinion = ReviewOpinion(comment="x", bloom_level_observed="Apply", difficulty_observed="Medium",
                            on_module_topic=True, matches_course_outcome=True, answer_correct="unsure",
                            answers_the_question=False, task_fits_marks=False)
    assert len(compare_with_blueprint(opinion, question)["concerns"]) == 3


@pytest.mark.parametrize("text", [
    "DBSCAN is a dimensionality reduction technique that preserves variance.",
    "Classification typically requires a larger dataset than regression.",
    "Least-squares coefficients are always unique because they minimize residual error.",
    "Use cross-validation on a separate test set to report final test performance.",
])
def test_common_machine_learning_category_errors_are_rejected(text):
    assert claim_problems(text, "")


@pytest.mark.parametrize("text", [
    "DBSCAN is a density-based clustering algorithm that can identify noise points.",
    "Classification and regression data requirements depend on task complexity and data quality.",
    "Least-squares coefficients are unique when the design matrix has full column rank.",
    "Use cross-validation within the training set and reserve a separate held-out test set for final evaluation.",
])
def test_qualified_machine_learning_claims_are_accepted(text):
    assert claim_problems(text, "") == []
