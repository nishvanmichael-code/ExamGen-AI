
import sys
import json
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from pydantic import ValidationError

from agent.graph import exam_agent
from core.blueprint import build_blueprint, minimum_realistic_marks
from core.export_gate import (
    export_problems, academic_concerns, suggested_outcome_ids,
    paper_fingerprint, final_export_allowed,
)
from core.previous_papers import extract_text, check_overlap, OVERLAP_LIMIT
from core.models import (
    PaperRequest,
    BLOOM_LEVELS,
    DIFFICULTY_LEVELS,
    DEFAULT_MIXED_DISTRIBUTION,
)

from generators.pdf_export import (
    create_question_paper_pdf,
    create_answer_key_pdf,
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ExamGen AI",
    page_icon="📚",
    layout="wide",
)


# ==================================================
# APPLICATION HEADER
# ==================================================

st.title("📚 ExamGen AI")

st.subheader("AI-Powered Question Paper Generator")

st.write(
    "Generate examination papers using local AI, "
    "Course Outcomes and Bloom's Taxonomy."
)

st.divider()


# ==================================================
# INPUT PARSING
# ==================================================

def parse_modules(text: str):

    modules = []

    for number, line in enumerate(text.splitlines(), start=1):

        if not line.strip():
            continue

        parts = [part.strip() for part in line.split("|")]

        if len(parts) not in (3, 4):
            raise ValueError(
                f"Module line {number} must use: "
                "Module name | marks | topics | CO codes (optional)"
            )

        if not parts[1].isdecimal():
            raise ValueError(f"Module line {number}: marks must be a whole number.")

        modules.append({
            "name": parts[0],
            "marks": int(parts[1]),
            "topics": [t.strip() for t in parts[2].split(",") if t.strip()],
            "course_outcomes": [
                c.strip() for c in (parts[3] if len(parts) == 4 else "").split(",")
                if c.strip()
            ],
        })

    if not modules:
        raise ValueError("Please enter at least one module.")

    return modules


def parse_outcomes(text: str):

    outcomes = []

    for number, line in enumerate(text.splitlines(), start=1):

        if not line.strip():
            continue

        parts = [part.strip() for part in line.split("|", 1)]

        if len(parts) != 2:
            raise ValueError(
                f"Course Outcome line {number} must use: CO code | description"
            )

        outcomes.append({"code": parts[0], "description": parts[1]})

    if not outcomes:
        raise ValueError("Please enter at least one Course Outcome.")

    return outcomes


def friendly_errors(exc: Exception):
    """Turn Pydantic errors into short readable messages."""

    if isinstance(exc, ValidationError):
        messages = []

        for error in exc.errors():
            place = " > ".join(str(part) for part in error["loc"])
            message = error["msg"].removeprefix("Value error, ")
            messages.append(f"{place}: {message}" if place else message)

        return messages

    return [str(exc)]


def run_agent(request_data: dict, previous_paper=None):
    """Run the workflow and keep the result across Streamlit reruns."""

    try:
        with st.spinner(
            "ExamGen AI is generating questions one by one. Large papers "
            "can take several minutes. Progress is shown in the Terminal."
        ):
            result = exam_agent.invoke({
                "request": request_data,
                "paper": previous_paper,
                "validation": None,
                "status": "pending",
                "error": None,
            })

        # A failed retry must never erase questions we already have.
        if previous_paper and not result.get("paper"):
            result["paper"] = previous_paper

        st.session_state["result"] = result
        st.session_state["request_data"] = request_data

    except Exception as exc:
        st.error(f"Unable to generate the question paper: {exc}")


# ==================================================
# EXAMINATION INPUTS
# ==================================================

st.header("1. Paper Configuration")

subject = st.text_input(
    "Subject Name",
    placeholder="Enter subject name, e.g. Artificial Intelligence",
)

syllabus = st.text_area(
    "Complete Syllabus",
    height=130,
    placeholder="Enter the complete subject syllabus...",
)

col1, col2, col3 = st.columns(3)

with col1:
    total_marks = st.number_input(
        "Total Marks", min_value=1, max_value=300, value=20, step=1
    )

with col2:
    difficulty = st.selectbox(
        "Difficulty Level", ["Easy", "Medium", "Hard", "Mixed"], index=1
    )

with col3:
    max_marks = st.selectbox("Maximum marks per question", [2, 5, 10, 15], index=1)

num_questions = st.number_input(
    "Number of Questions", min_value=1, max_value=300, value=10, step=1,
    help="Exactly this many questions are planned. Analyze, Evaluate, Create and "
         "Hard questions need at least 2 marks each to be realistic.",
)

mixed_distribution = dict(DEFAULT_MIXED_DISTRIBUTION)

if difficulty != "Mixed":
    st.caption(f"All marks will be {difficulty}. Choose Mixed to set Easy/Medium/Hard shares.")

if difficulty == "Mixed":
    st.caption("Share of marks at each difficulty. Must total 100%.")

    for column, level in zip(st.columns(3), DIFFICULTY_LEVELS):
        with column:
            mixed_distribution[level] = st.number_input(
                f"{level} %",
                min_value=0,
                max_value=100,
                value=DEFAULT_MIXED_DISTRIBUTION[level],
                step=5,
            )

with st.expander("Optional PDF header details"):
    institution = st.text_input("Institution Name")
    duration = st.text_input("Exam Duration", placeholder="e.g. 3 Hours")
    instructions = st.text_area("Instructions to Students", value="Answer all questions.")

st.divider()

st.header("2. Module Configuration")

module_input = st.text_area(
    "Enter modules (one per line)",
    height=150,
    placeholder=(
        "Module 1 | 10 | Search Algorithms, Heuristics\n"
        "Module 2 | 10 | Propositional Logic, Inference"
    ),
    help=(
        "Format: Module name | marks | topic1, topic2 | CO1, CO2. "
        "The CO part is optional; without it mappings are only suggestions. "
        "Module marks must equal total marks."
    ),
)

st.divider()

st.header("3. Course Outcomes")

outcome_input = st.text_area(
    "Enter Course Outcomes (one per line)",
    height=130,
    placeholder=(
        "CO1 | Explain fundamental concepts\n"
        "CO2 | Apply relevant methods and techniques"
    ),
    help="Format: CO code | description",
)

st.divider()

st.header("4. Bloom's Taxonomy Distribution")

st.caption("Enter percentages for all six levels. The total must equal 100%.")

defaults = dict(zip(BLOOM_LEVELS, [10, 20, 25, 20, 15, 10]))
bloom_distribution = {}
columns = st.columns(3)

for index, level in enumerate(BLOOM_LEVELS):
    with columns[index % 3]:
        bloom_distribution[level] = st.number_input(
            level,
            min_value=0,
            max_value=100,
            value=defaults[level],
            step=1,
            key=f"bloom_{level}",
        )

bloom_total = sum(bloom_distribution.values())

if bloom_total == 100:
    st.success(f"Bloom's distribution total: {bloom_total}%")
else:
    st.warning(
        f"Bloom's distribution total: {bloom_total}%. "
        "Please make the total equal 100%."
    )

st.divider()


# ==================================================
# PAPER GENERATION
# ==================================================

if st.button("🚀 Generate Question Paper", type="primary"):

    # Remove the previous paper so it is not mistaken for the new one.
    st.session_state.pop("result", None)

    try:
        if not subject.strip():
            raise ValueError("Please enter the subject name.")

        if len(syllabus.strip()) < 10:
            raise ValueError("Please enter the syllabus (at least 10 characters).")

        request = PaperRequest.model_validate({
            "subject": subject.strip(),
            "syllabus": syllabus.strip(),
            "total_marks": int(total_marks),
            "modules": parse_modules(module_input),
            "course_outcomes": parse_outcomes(outcome_input),
            "bloom_distribution": bloom_distribution,
            "difficulty": difficulty,
            "mixed_distribution": mixed_distribution,
            "max_marks_per_question": max_marks,
            "num_questions": int(num_questions),
        })

        # Reject an impossible question count before calling the model.
        planned = build_blueprint(request)
        thin = [
            s["question_id"] for s in planned
            if s["marks"] < minimum_realistic_marks(s["bloom_level"], s["difficulty"])
        ]

        if thin:
            st.session_state["notice"] = (
                f"{', '.join(thin)} carry only 1 mark for a higher-order or Hard task. "
                "Consider fewer questions."
            )

        run_agent(request.model_dump())

    except Exception as exc:
        for message in friendly_errors(exc):
            st.error(message)


def replace_question(request_data: dict, paper: dict, question_id: str):
    """Regenerate one question and keep the old one if that fails."""

    old_result = st.session_state["result"]
    remaining = dict(paper)
    remaining["questions"] = [q for q in paper["questions"] if q["question_id"] != question_id]
    run_agent(request_data, previous_paper=remaining)
    new_paper = st.session_state["result"].get("paper") or {}

    if question_id not in {q["question_id"] for q in new_paper.get("questions", [])}:
        st.session_state["result"] = old_result
        st.session_state["notice"] = f"{question_id} could not be replaced; the original was kept."

    st.rerun()


st.header("Previous-Year Papers (optional)")
uploads = st.file_uploader(
    "Upload previous papers (PDF or TXT) for a wording overlap check",
    type=["pdf", "txt"], accept_multiple_files=True,
)


# ==================================================
# DISPLAY RESULTS
# ==================================================

def show_results():

    result = st.session_state["result"]
    request_data = st.session_state["request_data"]
    paper = result.get("paper")
    validation = result.get("validation") or {}
    blockers = export_problems(request_data, result)
    is_valid = bool(validation.get("valid")) and not blockers

    st.divider()
    st.header("5. Generated Examination Paper")
    st.caption(
        "This shows the last generated paper. If you change any input above, "
        "click Generate again."
    )

    if st.session_state.get("notice"):
        st.warning(st.session_state.pop("notice"))

    if is_valid:
        st.success("Structural validation passed. This is NOT academic approval.")
    else:
        st.error(result.get("error") or "Question paper generation failed.")

    if validation.get("errors"):
        with st.expander("Validation Errors", expanded=True):
            for error in validation["errors"]:
                st.write(f"- {error}")

    for warning in validation.get("warnings", []):
        st.warning(warning)

    if not is_valid:
        if st.button("🔁 Retry missing or failed questions (keeps the good ones)"):
            run_agent(request_data, previous_paper=paper)
            st.rerun()

    if not paper:
        return

    questions = paper["questions"]

    st.write("**Subject:**", paper["subject"])
    st.write("**Total Marks:**", paper["total_marks"])
    st.write("**Difficulty:**", request_data["difficulty"])
    st.write(
        "**Number of Questions:**",
        f"{len(questions)} generated of "
        f"{validation.get('planned_questions', len(questions))} planned "
        f"(requested: {request_data.get('num_questions') or 'automatic'})",
    )

    summary = validation.get("summary", {})

    for key, title in (
        ("modules", "Module-wise Marks"),
        ("bloom", "Bloom's Taxonomy Marks"),
        ("difficulty", "Difficulty Marks"),
    ):
        if key in summary:
            st.subheader(title)
            st.table([
                {"Name": row["name"], "Required": row["target"], "Generated": row["actual"]}
                for row in summary[key]
            ])

    if validation.get("notes"):
        with st.expander("How percentages were rounded to whole marks"):
            for note in validation["notes"]:
                st.write(f"- {note}")

    st.subheader("Generated Questions")

    for question in questions:
        number = int(question["question_id"][1:])
        label = "Mark" if question["marks"] == 1 else "Marks"

        with st.expander(
            f"Q{number} | {question['marks']} {label} | "
            f"{question['bloom_level']} | {question['difficulty']}"
        ):
            st.write("**Module:**", question["module"])
            st.write("**Course Outcome:**", question["course_outcome"])
            st.write("**Question:**")
            st.text(question["question_text"])
            st.write("**Expected Answer:**")
            st.text(question["expected_answer"])

            if st.button("♻️ Replace this question", key=f"replace_{question['question_id']}"):
                replace_question(request_data, paper, question["question_id"])

            for title, field in (
                ("Marking Scheme", "marking_scheme"),
                ("Evaluation Rubric", "evaluation_rubric"),
            ):
                st.write(f"**{title}:**")

                for item in question[field]:
                    st.write(f"- {item}")

    overlaps = []

    if uploads:
        sources = {}

        for upload in uploads:
            try:
                sources[upload.name] = extract_text(upload.name, upload.getvalue())
            except ValueError as exc:
                st.error(str(exc))

        if sources:
            overlaps = check_overlap(questions, sources)
            st.subheader("Previous-Year Wording Overlap")
            st.caption(
                f"Flag limit {OVERLAP_LIMIT}%. Lexical comparison only; a low score "
                "does not prove originality."
            )
            st.table([
                {"Question": o["question_id"], "Overlap %": o["overlap"],
                 "Flagged": "YES" if o["flagged"] else "no", "Source": o["source"],
                 "Closest previous question": o["match"][:150]}
                for o in overlaps
            ])

    st.divider()
    st.header("6. Faculty Review and Download")

    if is_valid:
        concerns = academic_concerns(result, overlaps)

        if concerns:
            with st.expander(f"{len(concerns)} unresolved academic concerns", expanded=True):
                for concern in concerns:
                    st.write(f"- {concern}")

        confirmed = st.checkbox(
            "I am the faculty reviewer. I have checked every question, answer, "
            "rubric, Bloom level, difficulty and CO mapping, and resolved or "
            "accept the concerns listed.",
            key=f"approve_{paper_fingerprint(paper)}_{len(concerns)}",
        )

        if not final_export_allowed(request_data, result, confirmed):
            st.info("PDF downloads unlock after faculty confirmation.")
        else:
            try:
                suggested = suggested_outcome_ids(result)
                question_pdf = create_question_paper_pdf(
                    paper, request_data["difficulty"],
                    institution=institution, duration=duration,
                    instructions=instructions, suggested_outcomes=suggested,
                )
                answer_pdf = create_answer_key_pdf(
                    paper, request_data["difficulty"],
                    institution=institution, duration=duration,
                    suggested_outcomes=suggested,
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.download_button(
                        label="📄 Download Question Paper (PDF)",
                        data=question_pdf,
                        file_name="ExamGenAI_Question_Paper.pdf",
                        mime="application/pdf",
                    )

                with col2:
                    st.download_button(
                        label="📘 Download Answer Key & Rubric (PDF)",
                        data=answer_pdf,
                        file_name="ExamGenAI_Answer_Key_Rubric.pdf",
                        mime="application/pdf",
                    )

            except Exception as pdf_error:
                st.error(f"The paper passed validation, but PDF creation failed: {pdf_error}")

    else:
        st.warning("PDFs are available only after the paper passes validation.")

        for reason in blockers[:10]:
            st.write(f"- {reason}")

    st.subheader("Technical Data")
    st.caption("Contains the answers. For faculty use only.")

    st.download_button(
        label="Download Question Paper (JSON)",
        data=json.dumps(paper, indent=2, ensure_ascii=False),
        file_name="ExamGenAI_Question_Paper.json",
        mime="application/json",
    )


if "result" in st.session_state:
    show_results()
