"""Final check performed immediately before any PDF is offered."""

import hashlib
import json

from core.blueprint import build_blueprint, BLUEPRINT_FIELDS
from core.models import PaperRequest, GeneratedPaper
from core.validation import validate_paper


def export_problems(request_data: dict, result: dict) -> list:
    """Return reasons why PDFs must be blocked. An empty list means allowed."""

    if not result or result.get("status") != "completed":
        return ["Generation did not complete successfully."]

    try:
        request = PaperRequest.model_validate(request_data)
        paper = GeneratedPaper.model_validate(result["paper"])
        report = validate_paper(request, paper)
        slots = build_blueprint(request)
    except Exception as exc:
        return [f"The paper could not be validated: {exc}"]

    problems = list(report["errors"])

    expected = [tuple(slot[f] for f in BLUEPRINT_FIELDS) for slot in slots]
    actual = [tuple(getattr(q, f) for f in BLUEPRINT_FIELDS) for q in paper.questions]

    if expected != actual:
        problems.append("The paper does not match the examination blueprint.")

    return problems


def academic_concerns(result: dict, overlaps: list = ()) -> list:
    """Unresolved matters that faculty must look at before final export."""

    report = (result or {}).get("validation") or {}
    concerns = [
        f"{qid}: {message}"
        for qid, review in report.get("ai_review", {}).items()
        for message in review.get("concerns", [])
    ]
    concerns += [f"AI review did not run for {qid}." for qid, r in report.get("ai_review", {}).items()
                 if r.get("status") == "not reviewed"]
    concerns += report.get("quality_warnings", [])
    concerns += [f"{qid}: CO mapping is an unverified suggestion."
                 for qid in suggested_outcome_ids(result)]
    concerns += [f"{o['question_id']}: {o['overlap']}% wording overlap with {o['source']}."
                 for o in overlaps if o["flagged"]]

    return concerns


def suggested_outcome_ids(result: dict) -> list:
    sources = ((result or {}).get("validation") or {}).get("outcome_sources", {})

    return [qid for qid, source in sources.items() if source != "faculty mapping"]


def paper_fingerprint(paper: dict) -> str:
    """Changes whenever the paper changes, so old approvals do not carry over."""

    return hashlib.sha256(json.dumps(paper, sort_keys=True).encode()).hexdigest()[:16]


def final_export_allowed(request_data: dict, result: dict, faculty_confirmed: bool) -> bool:
    """Valid structure AND explicit faculty confirmation."""

    return faculty_confirmed is True and not export_problems(request_data, result)
