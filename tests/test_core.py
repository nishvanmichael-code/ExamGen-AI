"""Tests for models, blueprint and validation. No Ollama or LangGraph needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from pydantic import ValidationError

from core.blueprint import build_blueprint
from core.models import PaperRequest, GeneratedPaper, Question, BLOOM_LEVELS
from core.validation import (
    BLOOM_VERBS, build_bloom_mark_targets, build_difficulty_mark_targets,
    normalize_question_text, validate_paper,
)


def request_data(**changes):
    data = {
        "subject": "Test Subject",
        "syllabus": "Search algorithms and propositional logic.",
        "total_marks": 100,
        "modules": [
            {"name": f"Module {i}", "marks": 20,
             "topics": [f"alpha{i}", f"beta{i}"]}
            for i in range(1, 6)
        ],
        "course_outcomes": [
            {"code": f"CO{i}", "description": f"Study alpha{i}"} for i in range(1, 6)
        ],
        "bloom_distribution": dict(zip(BLOOM_LEVELS, [10, 20, 25, 20, 15, 10])),
        "difficulty": "Mixed",
    }
    data.update(changes)
    return data


def make_paper(request):
    """Build a structurally valid paper that follows the blueprint."""

    questions = []

    for n, slot in enumerate(build_blueprint(request)):
        verb = BLOOM_VERBS[slot["bloom_level"]][0].capitalize()
        marks = slot["marks"]
        questions.append(Question(
            question_id=slot["question_id"],
            module=slot["module"],
            question_text=f"{verb} {slot['topics'][0]} for case{n} with item{n} and "
                          f"limit{n} while handling constraint{n} in setting{n} today.",
            marks=marks,
            bloom_level=slot["bloom_level"],
            difficulty=slot["difficulty"],
            course_outcome=slot["course_outcome"],
            question_type=slot["question_type"],
            expected_answer=f"The answer explains {slot['topics'][0]} with definition, "
                            "steps, one worked example, the result and a clear limitation "
                            "of the approach.",
            marking_scheme=[f"Complete answer — {marks} marks"],
            evaluation_rubric=["Full credit", "Partial credit"],
        ))

    return GeneratedPaper(subject=request.subject,
                          total_marks=request.total_marks, questions=questions)


def setup():
    request = PaperRequest.model_validate(request_data())
    return request, make_paper(request)


def test_valid_100_mark_paper():
    request, paper = setup()
    report = validate_paper(request, paper)
    assert report["valid"], report["errors"]
    assert sum(q.marks for q in paper.questions) == 100
    assert all(row["questions"] > 0 for row in report["summary"]["course_outcomes"])


@pytest.mark.parametrize("changes", [
    {"total_marks": 90},
    {"bloom_distribution": dict(zip(BLOOM_LEVELS, [10, 10, 10, 10, 10, 10]))},
    {"mixed_distribution": {"Easy": 50, "Medium": 50, "Hard": 50}},
    {"modules": [{"name": "M", "marks": 100, "topics": ["x"],
                  "course_outcomes": ["CO9"]}]},
    {"max_marks_per_question": 1},
    {"syllabus": ""},
])
def test_bad_inputs_are_rejected(changes):
    with pytest.raises(ValidationError):
        PaperRequest.model_validate(request_data(**changes))


def test_rounding_is_exact_and_explained():
    request = PaperRequest.model_validate(request_data(
        total_marks=7,
        modules=[{"name": "M", "marks": 7, "topics": ["alpha1"]}],
    ))
    assert sum(build_bloom_mark_targets(request).values()) == 7
    assert sum(build_difficulty_mark_targets(request).values()) == 7
    assert validate_paper(request, make_paper(request))["notes"]


def test_faculty_co_mapping_is_followed_and_enforced():
    data = request_data()
    data["modules"][0]["course_outcomes"] = ["co2"]
    request = PaperRequest.model_validate(data)
    slots = [s for s in build_blueprint(request) if s["module"] == "Module 1"]
    assert {s["course_outcome"] for s in slots} == {"CO2"}
    paper = make_paper(request)
    paper.questions[0].course_outcome = "CO3"
    assert not validate_paper(request, paper)["valid"]


@pytest.mark.parametrize("field,value,text", [
    ("course_outcome", "CO99", "Unknown Course Outcome"),
    ("marks", 1, "Marking scheme totals"),
    ("module", "Nowhere", "Unknown module"),
    ("question_text", "[insert question here]", "placeholder"),
    ("marking_scheme", ["No marks stated"], "must state its marks"),
])
def test_invalid_question_fails(field, value, text):
    request, paper = setup()
    setattr(paper.questions[0], field, value)
    report = validate_paper(request, paper)
    assert not report["valid"]
    assert any(text in error for error in report["errors"])


def test_duplicate_questions_and_ids():
    request, paper = setup()
    paper.questions[1].question_text = paper.questions[0].question_text
    report = validate_paper(request, paper)
    assert not report["valid"] and report["duplicates"]
    request, paper = setup()
    paper.questions[1].question_id = paper.questions[0].question_id
    assert "Duplicate question IDs found." in validate_paper(request, paper)["errors"]


@pytest.mark.parametrize("field,value", [
    ("expected_answer", "  "),
    ("marking_scheme", []),
    ("evaluation_rubric", [" "]),
    ("difficulty", "Extreme"),
])
def test_missing_or_invalid_content_is_rejected(field, value):
    data = setup()[1].questions[0].model_dump()
    data[field] = value
    with pytest.raises(ValidationError):
        Question.model_validate(data)


def test_incomplete_paper_fails():
    request, paper = setup()
    paper.questions.pop()
    assert not validate_paper(request, paper)["valid"]


def test_wording_rules_warn_but_do_not_block():
    request, paper = setup()
    paper.questions[0].question_text = "What about alpha1 in this particular situation?"
    report = validate_paper(request, paper)
    assert report["valid"] and report["quality_warnings"]


def test_normalization_keeps_numbers():
    assert "2.5" in normalize_question_text("Compute f(2.5).")
    assert normalize_question_text("Define (x).") == "define x"
