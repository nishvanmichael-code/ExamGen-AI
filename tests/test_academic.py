"""Tests for defect types found in a real generated paper and its audit."""

from io import BytesIO

import pytest
from pypdf import PdfReader

from core.export_gate import academic_concerns, paper_fingerprint, final_export_allowed
from core.logic_check import logic_problems
from core.previous_papers import check_overlap, extract_text
from core.quality import (
    bloom_assessment, cross_module_problem, missing_data_problem, scoring_problems,
)
from generators.pdf_export import create_question_paper_pdf, create_answer_key_pdf

MODULES = {"Module 1": ["Search Algorithms", "BFS", "DFS", "Heuristics"],
           "Module 2": ["Propositional Logic", "Truth Tables", "Inference Rules", "Backward Chaining"]}


def test_other_module_question_is_rejected():
    text = "Compare two hill climbing situations and justify using DFS instead of BFS."
    assert "Module 1" in cross_module_problem(text, "Module 2", MODULES)
    assert cross_module_problem("Justify using backward chaining here.", "Module 2", MODULES) is None


@pytest.mark.parametrize("text", [
    "Given a graph with nodes representing cities, use BFS to find the shortest path from A to Z.",
    "Given a set of statements, determine whether two given propositions are equivalent.",
    "Given a truth table for a simple expression involving A and B, analyze why it fails.",
])
def test_missing_data_is_rejected(text):
    assert missing_data_problem(text)


@pytest.mark.parametrize("text", [
    "Given a graph with edges A-B, A-C and B-D, trace BFS from A.",
    "Given the following statements: P → Q and ¬Q. Which rule applies?",
    "Explain how a truth table is built.",
])
def test_supplied_data_is_accepted(text):
    assert missing_data_problem(text) is None


def test_false_logic_claims_are_detected():
    assert logic_problems("Compare P ∨ Q with ¬P ∧ Q.", "P ∨ Q and ¬P ∧ Q are logically equivalent.")
    assert not logic_problems("Compare P → Q with ¬P ∨ Q.", "P → Q and ¬P ∨ Q are logically equivalent.")
    assert not logic_problems("Compare P ∨ Q with P ∧ Q.", "P ∨ Q and P ∧ Q are not logically equivalent.")
    assert logic_problems("Classify P ∨ Q.", "P ∨ Q is a tautology.")
    assert not logic_problems("Classify P ∨ ¬P.", "P ∨ ¬P is a tautology.")
    assert logic_problems("Build it.", "| P | Q | A | B |\n|---|---|---|---|\n| T | T | T |")


def test_rubric_cannot_exceed_question_marks():
    assert scoring_problems(1, ["Point — 1 mark"], ["3 - good answer"])
    assert scoring_problems(2, ["Point — 2 marks"], ["Award 4 marks for detail"])
    assert scoring_problems(1, ["2 — 1 mark"], ["Full"])
    assert not scoring_problems(2, ["Point — 2 marks"], ["Full credit: 2 marks"])


@pytest.mark.parametrize("level,text", [
    ("Create", "Describe a need that necessitates the use of backward chaining."),
    ("Evaluate", "Compare these two situations and explain why one needs more memory."),
])
def test_wrong_cognitive_task_is_rejected(level, text):
    assert bloom_assessment(text, level)[0]


def test_concepts_come_from_the_syllabus():
    graph = pytest.importorskip("agent.graph")
    syllabus = ("MODULE 1: SEARCH ALGORITHMS AND HEURISTICS\n\n1. Breadth First Search (BFS).\n"
                "2. Heuristic functions.\n")
    assert graph.concept_pool("BFS", syllabus) == ["Breadth First Search (BFS)"]
    assert "hill climbing" not in graph.concept_pool("Heuristics", syllabus)
    assert not any(c.isupper() for c in graph.concept_pool("Search Algorithms", syllabus))


def test_export_needs_faculty_confirmation():
    result = {"status": "completed", "validation": {
        "ai_review": {"Q001": {"status": "flagged", "concerns": ["Wrong level"]}},
        "outcome_sources": {"Q001": "keyword suggestion"}}}
    assert len(academic_concerns(result)) == 2
    assert not final_export_allowed({}, result, False)
    assert paper_fingerprint({"a": 1}) != paper_fingerprint({"a": 2})


def test_previous_year_overlap():
    old = "1. Explain admissible heuristics in A* search.\n2. Describe truth tables for implication."
    sources = {"2025.txt": extract_text("2025.txt", old.encode())}
    results = check_overlap([
        {"question_id": "Q001", "question_text": "Explain admissible heuristics in A* search."},
        {"question_id": "Q002", "question_text": "Design a rota planner for hospital staff."},
    ], sources)
    assert results[0]["overlap"] == 100 and results[0]["flagged"]
    assert not results[1]["flagged"]
    with pytest.raises(ValueError):
        extract_text("broken.pdf", b"not a pdf")


def test_previous_year_pdf_and_suggested_co_label():
    question = {"question_id": "Q001", "module": "M", "marks": 2, "bloom_level": "Apply",
                "difficulty": "Medium", "course_outcome": "CO1",
                "question_text": "Apply modus ponens to P → Q and P.",
                "expected_answer": "Q follows.", "marking_scheme": ["Result — 2 marks"],
                "evaluation_rubric": ["Full credit"]}
    paper = {"subject": "AI", "total_marks": 2, "questions": [question]}
    student = create_question_paper_pdf(paper, suggested_outcomes=["Q001"])
    text = extract_text("p.pdf", student)
    assert "CO1*" in text and "not verified" in text and "Q follows" not in text
    key = create_answer_key_pdf(paper, suggested_outcomes=["Q001"])
    assert "(suggested)" in "".join(p.extract_text() for p in PdfReader(BytesIO(key)).pages)
