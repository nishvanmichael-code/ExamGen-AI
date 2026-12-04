
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

from core.logic_check import logic_problems
from core.quality import (
    bloom_assessment, topic_evidence, topic_problem, cross_module_problem,
    missing_data_problem, scoring_problems, answer_problems, useful_words,
)
from core.models import (
    PaperRequest,
    GeneratedPaper,
    BLOOM_LEVELS,
    DIFFICULTY_LEVELS,
)


# ==================================================
# RULES USED TO CHECK QUESTION CONTENT
# ==================================================

# A question must give at least one instruction that starts
# with a verb from its Bloom level.
BLOOM_VERBS = {
    "Remember": ["define", "list", "name", "state", "identify", "recall", "label"],
    "Understand": ["explain", "describe", "summarize", "summarise", "classify",
                   "interpret", "illustrate", "discuss"],
    "Apply": ["apply", "calculate", "solve", "demonstrate", "implement",
              "use", "compute", "show"],
    "Analyze": ["analyze", "analyse", "compare", "differentiate", "examine",
                "distinguish", "contrast", "investigate"],
    "Evaluate": ["evaluate", "justify", "assess", "critique", "judge",
                 "defend", "recommend"],
    "Create": ["design", "create", "develop", "propose", "construct",
               "formulate", "devise", "plan"],
}

# Word limits are only a rough support for difficulty.
# They cannot prove that a question is easy or hard.
EASY_MAX_WORDS = 45
HARD_MIN_WORDS = 12

SIMILARITY_THRESHOLD = 0.90

STOP_WORDS = {
    "a", "an", "the", "of", "and", "or", "in", "on", "to", "for", "with",
    "is", "are", "be", "by", "as", "its", "it", "this", "that", "how",
    "what", "why", "which", "from", "between", "using", "briefly", "detail",
    "suitable", "example", "examples", "given", "your", "their",
}

# Topic words too general to show that a question is about a topic.
GENERIC_TOPIC_WORDS = {
    "introduction", "basic", "basics", "concept", "concepts", "fundamental",
    "fundamentals", "application", "applications", "method", "methods",
    "technique", "techniques", "overview", "types", "core",
}

ALL_BLOOM_VERBS = {verb for verbs in BLOOM_VERBS.values() for verb in verbs}

MARKS_SUFFIX = re.compile(r"— (\d+) marks?$")


# ==================================================
# MARK ALLOCATION TARGETS
# ==================================================

def largest_remainder(total: int, percentages: dict, order: list):
    """
    Convert percentages into whole marks that add up to total.

    Each level first gets the whole-number part of its share. Leftover
    marks go to the levels with the largest fractional parts. Ties are
    resolved in the order the levels are listed.
    """

    exact = {level: total * percentages[level] / 100 for level in order}
    targets = {level: int(exact[level]) for level in order}
    remaining = total - sum(targets.values())

    ranked = sorted(
        order,
        key=lambda level: exact[level] - targets[level],
        reverse=True,
    )

    for level in ranked[:remaining]:
        targets[level] += 1

    return targets


def build_bloom_mark_targets(request: PaperRequest):
    """Convert Bloom percentages into integer mark targets."""

    return largest_remainder(
        request.total_marks,
        request.bloom_distribution,
        BLOOM_LEVELS,
    )


def build_difficulty_mark_targets(request: PaperRequest):
    """Return the marks required at each difficulty level."""

    if request.difficulty == "Mixed":
        return largest_remainder(
            request.total_marks,
            request.mixed_distribution,
            DIFFICULTY_LEVELS,
        )

    return {
        level: request.total_marks if level == request.difficulty else 0
        for level in DIFFICULTY_LEVELS
    }


# ==================================================
# TEXT NORMALIZATION AND SIMILARITY
# ==================================================

def normalize_question_text(text: str) -> str:
    """
    Normalize text for duplicate comparison.

    Letters from all languages and mathematical symbols are kept.
    """

    text = unicodedata.normalize("NFC", text).casefold()
    # "multi-agent" becomes "multi agent", but "x-y" stays unchanged.
    text = re.sub(r"(?<=\w\w)-(?=\w\w)", " ", text)
    # Keep decimal points and thousands separators inside numbers.
    text = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", text)
    text = re.sub(r"[;:!?\"'()\[\]{}“”‘’…]", " ", text)
    return " ".join(text.split())


def content_words(text: str) -> set:
    """Words left after removing instruction verbs and filler words."""

    return {
        word
        for word in normalize_question_text(text).split()
        if word not in STOP_WORDS and word not in ALL_BLOOM_VERBS
    }


def question_similarity(first: str, second: str) -> float:
    """
    Return a lexical (wording based) similarity score from 0 to 1.

    It catches repeated and lightly reworded questions. It does not
    understand meaning, so heavy paraphrases can be missed.
    """

    first_normalized = normalize_question_text(first)
    second_normalized = normalize_question_text(second)

    if not first_normalized or not second_normalized:
        return 0.0

    if first_normalized == second_normalized:
        return 1.0

    first_words = set(first_normalized.split())
    second_words = set(second_normalized.split())

    word_score = len(first_words & second_words) / len(first_words | second_words)

    character_score = SequenceMatcher(
        None,
        first_normalized,
        second_normalized,
        autojunk=False,
    ).ratio()

    score = min(word_score, character_score)

    # Same subject matter with only the verb or filler words changed.
    first_content = content_words(first)
    second_content = content_words(second)

    if len(first_content) >= 2 and len(second_content) >= 2:
        overlap = len(first_content & second_content) / len(
            first_content | second_content
        )

        if overlap >= SIMILARITY_THRESHOLD:
            score = max(score, overlap)

    return score


def find_duplicate_questions(questions, similarity_threshold=SIMILARITY_THRESHOLD):
    """Find exact and highly similar question pairs."""

    duplicates = []

    for first_index, first in enumerate(questions):
        for second in questions[first_index + 1:]:

            exact = (
                normalize_question_text(first.question_text)
                == normalize_question_text(second.question_text)
            )

            score = question_similarity(first.question_text, second.question_text)

            if exact or score >= similarity_threshold:
                duplicates.append({
                    "first_id": first.question_id,
                    "second_id": second.question_id,
                    "similarity": round(score * 100, 1),
                    "exact": exact,
                })

    return duplicates


# ==================================================
# SINGLE QUESTION CONTENT CHECKS
# ==================================================

def mentions_module_topic(text: str, topics: list) -> bool:
    """Check that the text uses terminology linked to the topics."""

    return bool(topic_evidence(text, topics))


def minimum_answer_words(marks: int) -> int:
    return 3 if marks <= 2 else min(15, marks * 3)


def assess_question_content(
    question_text: str,
    expected_answer: str,
    marks: int,
    bloom_level: str,
    difficulty: str,
    module_name: str,
    modules: dict,
    syllabus: str = "",
):
    """
    Return (blocking, advisory) lists.

    Blocking problems reject a generated question. Advisory notes are only
    shown to faculty. modules maps module name to its topic list.
    """

    blocking = find_placeholders(question_text, expected_answer)
    advisory = []

    problem, note = bloom_assessment(question_text, bloom_level)

    if problem:
        blocking.append(problem)

    if note:
        advisory.append(note)

    off_topic = cross_module_problem(question_text, module_name, modules) or topic_problem(
        f"{question_text} {expected_answer}", module_name, modules, syllabus
    )

    if off_topic:
        blocking.append(off_topic)

    missing = missing_data_problem(question_text)

    if missing:
        blocking.append(missing)

    blocking.extend(logic_problems(question_text, expected_answer))
    blocking.extend(answer_problems(question_text, expected_answer, bloom_level))

    needed = minimum_answer_words(marks)

    if len(expected_answer.split()) < needed:
        blocking.append(
            f"Expected answer is too short for {marks} marks "
            f"(write at least {needed} words)."
        )

    word_count = len(question_text.split())

    if difficulty == "Easy" and word_count > EASY_MAX_WORDS:
        advisory.append(f"Long for an Easy question ({word_count} words).")

    if difficulty == "Hard" and word_count < HARD_MIN_WORDS:
        advisory.append(f"Little context for a Hard question ({word_count} words).")

    return blocking, advisory


def find_placeholders(question_text: str, expected_answer: str) -> list:
    """Unfinished template text is always a mandatory failure."""

    if re.search(
        r"\[insert|lorem ipsum|\bTODO\b",
        f"{question_text} {expected_answer}",
        re.IGNORECASE,
    ):
        return ["Question or answer contains placeholder text."]

    return []


# ==================================================
# MAIN PAPER VALIDATION
# ==================================================

def validate_paper(request: PaperRequest, paper: GeneratedPaper):

    errors = []
    warnings = []
    question_issues = defaultdict(list)
    quality_warnings = []

    def question_error(question_id, message):
        errors.append(f"{question_id}: {message}")
        question_issues[question_id].append(message)

    # 1. Subject and paper marks

    if paper.subject.strip() != request.subject.strip():
        errors.append("Generated subject does not match input subject.")

    if paper.total_marks != request.total_marks:
        errors.append(
            f"Paper total marks {paper.total_marks}, "
            f"expected {request.total_marks}."
        )

    questions = paper.questions

    # 2. Question IDs

    question_ids = [question.question_id for question in questions]

    if len(question_ids) != len(set(question_ids)):
        errors.append("Duplicate question IDs found.")

    # 3. Duplicate questions (the later question of each pair is repaired)

    duplicates = find_duplicate_questions(questions)

    for duplicate in duplicates:
        kind = "Same text as" if duplicate["exact"] else "Highly similar to"
        question_error(
            duplicate["second_id"],
            f"{kind} {duplicate['first_id']} "
            f"({duplicate['similarity']}% wording similarity).",
        )

    if request.num_questions and len(questions) != request.num_questions:
        errors.append(
            f"Paper has {len(questions)} questions, "
            f"{request.num_questions} were requested."
        )

    # 4. Total question marks

    actual_total = sum(question.marks for question in questions)

    if actual_total != request.total_marks:
        errors.append(
            f"Question marks total {actual_total}, "
            f"expected {request.total_marks}."
        )

    # 5. Per-question checks

    modules = {module.name: module for module in request.modules}
    outcome_codes = {outcome.code for outcome in request.course_outcomes}

    for question in questions:
        qid = question.question_id

        if question.course_outcome not in outcome_codes:
            question_error(qid, f"Unknown Course Outcome '{question.course_outcome}'.")

        if question.marks > request.max_marks_per_question:
            question_error(qid, "Marks exceed the maximum per question.")

        scheme_matches = [MARKS_SUFFIX.search(item) for item in question.marking_scheme]

        if not all(scheme_matches):
            question_error(qid, "Every marking scheme point must state its marks.")
        else:
            scheme_total = sum(int(match.group(1)) for match in scheme_matches)

            if scheme_total != question.marks:
                question_error(
                    qid,
                    f"Marking scheme totals {scheme_total}, "
                    f"question carries {question.marks}.",
                )

        if question.module not in modules:
            question_error(qid, f"Unknown module '{question.module}'.")
            continue

        # Problems Python can prove are mandatory failures.
        for problem in (
            find_placeholders(question.question_text, question.expected_answer)
            + scoring_problems(question.marks, question.marking_scheme, question.evaluation_rubric)
            + logic_problems(
                question.question_text,
                " ".join([question.expected_answer] + question.evaluation_rubric),
            )
            + answer_problems(
                question.question_text, question.expected_answer, question.bloom_level
            )
        ):
            question_error(qid, problem)

        allowed = modules[question.module].course_outcomes

        if allowed and question.course_outcome not in allowed:
            question_error(
                qid,
                f"{question.course_outcome} is not mapped to {question.module} "
                f"(allowed: {', '.join(allowed)}).",
            )

        # Wording rules are indicators, so in final validation they are
        # warnings. The generator rejects only the blocking ones.
        blocking, advisory = assess_question_content(
            question.question_text,
            question.expected_answer,
            question.marks,
            question.bloom_level,
            question.difficulty,
            question.module,
            {name: module.topics for name, module in modules.items()},
            request.syllabus,
        )

        for note in blocking + advisory:
            if "placeholder" not in note:
                quality_warnings.append(f"{qid}: {note}")

    # 6. Module, Bloom and difficulty mark distributions

    def compare(title, targets, attribute):
        actual = defaultdict(int)

        for question in questions:
            actual[getattr(question, attribute)] += question.marks

        rows = []

        for name, target in targets.items():
            rows.append({"name": name, "target": target, "actual": actual[name]})

            if actual[name] != target:
                errors.append(
                    f"{title} {name}: required {target} marks, "
                    f"got {actual[name]}."
                )

        return rows

    summary = {
        "modules": compare(
            "Module",
            {module.name: module.marks for module in request.modules},
            "module",
        ),
        "bloom": compare("Bloom level", build_bloom_mark_targets(request), "bloom_level"),
        "difficulty": compare(
            "Difficulty",
            build_difficulty_mark_targets(request),
            "difficulty",
        ),
    }

    # Heavy overlap between two answers suggests the same concept twice.
    for index, first in enumerate(questions):
        for second in questions[index + 1:]:
            a, b = useful_words(first.expected_answer), useful_words(second.expected_answer)

            if a and b and len(a & b) / len(a | b) >= 0.5:
                quality_warnings.append(
                    f"{second.question_id}: expected answer overlaps heavily with "
                    f"{first.question_id}; check that they do not test the same concept."
                )

    for question in questions:
        higher = BLOOM_LEVELS.index(question.bloom_level) >= BLOOM_LEVELS.index("Analyze")

        if question.marks == 1 and (higher or question.difficulty == "Hard"):
            quality_warnings.append(
                f"{question.question_id}: 1 mark is unrealistic for a "
                f"{question.difficulty} {question.bloom_level} task."
            )

    for row in summary["bloom"]:
        row["target_percent"] = request.bloom_distribution[row["name"]]
        row["actual_percent"] = round(row["actual"] * 100 / request.total_marks, 2)

    summary["course_outcomes"] = [
        {
            "name": outcome.code,
            "questions": sum(q.course_outcome == outcome.code for q in questions),
            "marks": sum(q.marks for q in questions if q.course_outcome == outcome.code),
        }
        for outcome in request.course_outcomes
    ]

    # 7. Rounding explanation and warnings

    percentage_sets = [("Bloom", request.bloom_distribution, build_bloom_mark_targets(request))]

    if request.difficulty == "Mixed":
        percentage_sets.append(
            ("Difficulty", request.mixed_distribution, build_difficulty_mark_targets(request))
        )

    notes = []

    for title, percentages, targets in percentage_sets:
        for level, target in targets.items():
            exact = request.total_marks * percentages[level] / 100

            if exact != target:
                notes.append(
                    f"{title} {level}: {percentages[level]}% of "
                    f"{request.total_marks} is {exact:.2f} marks, "
                    f"rounded to {target} so the total stays exact."
                )

    unused = outcome_codes - {question.course_outcome for question in questions}

    if unused:
        warnings.append(
            "No question is mapped to: " + ", ".join(sorted(unused)) + "."
        )

    warnings.append(
        "Automatic checks cover structure and wording only. Faculty must "
        "confirm answer correctness, Bloom level, difficulty and CO mapping."
    )

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "notes": notes,
        "summary": summary,
        "question_issues": dict(question_issues),
        "quality_warnings": quality_warnings,
        "duplicates": duplicates,
    }
