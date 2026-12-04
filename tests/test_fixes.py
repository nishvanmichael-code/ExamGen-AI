"""Regression tests for the 18/20 run. Model replies here are simulated."""

import json
import re
from types import SimpleNamespace

import pytest

from test_quality import Client, sample_request

from core.blueprint import build_blueprint
from core.export_gate import export_problems
from core.models import PaperRequest
from generators.pdf_export import create_question_paper_pdf, create_answer_key_pdf

graph = pytest.importorskip("agent.graph")


class CopyingClient(Client):
    """Repeats an earlier question for Q004 and Q009 until told it was a duplicate."""

    def __init__(self):
        super().__init__()
        self.first = {}
        self.retry_prompts = []

    def chat(self, **kwargs):
        reply = super().chat(**kwargs)
        if "bloom_level_observed" in kwargs["format"]["properties"]:
            return reply
        prompt = kwargs["messages"][1]["content"]
        key = (re.search(r"MARKS: (\d+)", prompt).group(1),
               re.search(r"BLOOM LEVEL: (\w+)", prompt).group(1),
               re.search(r"MODULE: (.+)", prompt).group(1))
        data = json.loads(reply.message.content)
        self.first.setdefault(key, data["question_text"])
        source = {("1", "Analyze", "Module 1"): ("1", "Understand", "Module 1"),
                  ("1", "Evaluate", "Module 2"): ("1", "Apply", "Module 2")}.get(key)
        if source:
            if "repeated an earlier one" in prompt:
                self.retry_prompts.append((prompt, self.first[source]))
            else:
                data["question_text"] = self.first[source]
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))


def test_duplicates_recover_to_full_paper_and_pdfs(monkeypatch):
    client = CopyingClient()
    monkeypatch.setattr(graph, "AUDIT_DIR", "off")
    monkeypatch.setattr(graph.ollama, "Client", lambda **kwargs: client)
    request = sample_request()
    result = graph.build_agent().invoke({
        "request": request.model_dump(), "paper": None, "validation": None,
        "status": "pending", "error": None})

    assert result["status"] == "completed", result["validation"]["errors"]
    questions = result["paper"]["questions"]
    assert len(questions) == 10 and sum(q["marks"] for q in questions) == 20
    for key in ("modules", "bloom"):
        assert all(r["target"] == r["actual"] for r in result["validation"]["summary"][key])
    assert [r["category"] for r in result["rejections"]] == ["duplicate", "duplicate"]
    assert len(client.retry_prompts) == 2
    for prompt, copied in client.retry_prompts:
        assert copied not in prompt
    assert export_problems(request.model_dump(), result) == []
    for build in (create_question_paper_pdf, create_answer_key_pdf):
        assert build(result["paper"], "Medium").startswith(b"%PDF")


@pytest.mark.parametrize("first,second", [
    ("Explain and apply search and logic techniques", "Solve real world cases"),
    ("Apply search algorithms and propositional logic", "Analyze and design agents"),
])
def test_every_outcome_gets_a_question(first, second):
    data = sample_request().model_dump()
    data["course_outcomes"] = [{"code": "CO1", "description": first},
                               {"code": "CO2", "description": second}]
    slots = build_blueprint(PaperRequest.model_validate(data))
    assert {s["course_outcome"] for s in slots} == {"CO1", "CO2"}
    assert len(slots) == 10 and sum(s["marks"] for s in slots) == 20


def test_faculty_mapping_is_not_overridden():
    data = sample_request().model_dump()
    for module in data["modules"]:
        module["course_outcomes"] = ["CO1"]
    slots = build_blueprint(PaperRequest.model_validate(data))
    assert {s["course_outcome"] for s in slots} == {"CO1"}


def test_unused_concepts_are_chosen():
    syllabus = sample_request().syllabus
    first = graph.pick_concept("Search Algorithms", syllabus, [], 0)
    assert graph.pick_concept("Search Algorithms", syllabus, [f"Explain {first}."], 0) != first
    assert graph.pick_concept("Unknown Topic", "", [], 3) == "Unknown Topic"
