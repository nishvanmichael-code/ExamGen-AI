"""
Examination blueprint.

Python decides every question's ID, module, marks, Bloom level, difficulty,
Course Outcome and format before the language model is called.
"""

from itertools import islice, permutations

from core.models import PaperRequest, BLOOM_LEVELS, DIFFICULTY_LEVELS
from core.validation import (
    STOP_WORDS,
    GENERIC_TOPIC_WORDS,
    build_bloom_mark_targets,
    build_difficulty_mark_targets,
    content_words,
)


# Values fixed by Python that no model or repair step may change.
BLUEPRINT_FIELDS = (
    "question_id", "module", "marks", "bloom_level",
    "difficulty", "course_outcome", "question_type",
)


def split_marks_into_questions(marks: int, maximum: int = 5):
    """Split allocated marks into question sizes no larger than maximum."""

    if maximum < 2:
        raise ValueError("Maximum marks per question must be at least 2.")

    result = []
    remaining = marks

    while remaining > maximum:
        # Avoid leaving a single 1-mark question at the end.
        chunk = maximum - 1 if remaining - maximum == 1 and maximum > 2 else maximum
        result.append(chunk)
        remaining -= chunk

    if remaining > 0:
        result.append(remaining)

    return result


def allocate_module_bloom_marks(request: PaperRequest):
    """
    Return a table [module][bloom level] of whole marks whose rows equal the
    module marks and whose columns equal the Bloom targets.
    """

    targets = build_bloom_mark_targets(request)
    module_left = [module.marks for module in request.modules]
    bloom_left = [targets[level] for level in BLOOM_LEVELS]
    table = [[0] * len(BLOOM_LEVELS) for _ in request.modules]

    for _ in range(request.total_marks):
        candidates = [
            (
                (module_left[m] / module.marks) * (bloom_left[b] / request.total_marks),
                -m,
                -b,
            )
            for m, module in enumerate(request.modules)
            for b in range(len(BLOOM_LEVELS))
            if module_left[m] > 0 and bloom_left[b] > 0
        ]

        if not candidates:
            raise ValueError("Unable to construct a complete mark allocation.")

        _, negative_m, negative_b = max(candidates)
        m, b = -negative_m, -negative_b
        table[m][b] += 1
        module_left[m] -= 1
        bloom_left[b] -= 1

    return table


def keyword_overlap(description: str, topics: list) -> int:
    """Number of meaningful words shared by a CO description and topics."""

    ignored = STOP_WORDS | GENERIC_TOPIC_WORDS
    topic_words = content_words(" ".join(topics)) - ignored

    return len(topic_words & (content_words(description) - ignored))


# Typical first verbs of CO statements and the Bloom level they indicate.
OUTCOME_VERB_LEVELS = {
    "define": 0, "list": 0, "recall": 0, "identify": 0,
    "explain": 1, "understand": 1, "describe": 1, "summarize": 1,
    "apply": 2, "solve": 2, "implement": 2, "use": 2, "demonstrate": 2,
    "analyze": 3, "analyse": 3, "compare": 3,
    "evaluate": 4, "assess": 4, "justify": 4,
    "design": 5, "create": 5, "develop": 5,
}


def bloom_distance(description: str, bloom_level: str) -> int:
    """How far a CO statement's verb is from the question's Bloom level."""

    words = description.casefold().split()
    level = OUTCOME_VERB_LEVELS.get(words[0].strip(",.:")) if words else None

    return 0 if level is None else abs(level - BLOOM_LEVELS.index(bloom_level))


def choose_course_outcome(request: PaperRequest, module, marks_per_outcome: dict,
                          bloom_level: str):
    """
    Pick a CO for one question and say how it was chosen.

    1. The faculty's module-to-CO mapping, if supplied.
    2. Otherwise a suggestion from shared keywords.
    3. Otherwise the least used CO. Faculty must confirm suggestions.
    """

    candidates = [
        outcome for outcome in request.course_outcomes
        if not module.course_outcomes or outcome.code in module.course_outcomes
    ]

    scores = {
        outcome.code: keyword_overlap(outcome.description, module.topics)
        for outcome in candidates
    }

    if module.course_outcomes:
        source = "faculty mapping"
        # Fit comes first; coverage of unused COs is handled afterwards.
        best = min(candidates, key=lambda co: (
            bloom_distance(co.description, bloom_level),
            -scores[co.code],
            marks_per_outcome[co.code],
        ))
    else:
        source = "keyword suggestion" if any(scores.values()) else "balanced default"
        best = min(candidates, key=lambda co: (
            -scores[co.code],
            bloom_distance(co.description, bloom_level),
            marks_per_outcome[co.code],
        ))

    return best.code, source


def ensure_outcome_coverage(request: PaperRequest, slots: list):
    """
    Give every Course Outcome a question when the blueprint allows it.
    Faculty module-to-CO mappings are never overridden.
    """

    allowed = {m.name: m.course_outcomes for m in request.modules}
    modules = {m.name: m for m in request.modules}
    fair_share = max(1, request.total_marks // (2 * len(request.course_outcomes)))

    def count(code):
        return sum(s["course_outcome"] == code for s in slots)

    for outcome in request.course_outcomes:
        if count(outcome.code):
            continue

        words = set(outcome.description.casefold().replace(",", " ").split())
        marks = 0

        while marks < fair_share:
            candidates = [
                s for s in slots
                if s["course_outcome"] != outcome.code
                and count(s["course_outcome"]) > 1
                and (not allowed[s["module"]] or outcome.code in allowed[s["module"]])
            ]

            if not candidates:
                break

            # Prefer a matching Bloom verb in the CO text, then shared topics.
            best = max(candidates, key=lambda s: (
                s["bloom_level"].casefold() in words,
                keyword_overlap(outcome.description, modules[s["module"]].topics),
                s["marks"],
            ))
            best["course_outcome"] = outcome.code
            best["outcome_source"] = "coverage balancing"
            marks += best["marks"]


def choose_question_type(marks: int, bloom_level: str) -> str:
    if marks <= 2:
        return "Short answer"

    return {
        "Remember": "Descriptive",
        "Understand": "Descriptive",
        "Apply": "Application-based",
        "Analyze": "Analytical",
        "Evaluate": "Case-based",
        "Create": "Design task",
    }[bloom_level]


# Analyze, Evaluate, Create and Hard tasks are unrealistic for 1 mark.
def minimum_realistic_marks(bloom_level: str, difficulty: str) -> int:
    higher = BLOOM_LEVELS.index(bloom_level) >= BLOOM_LEVELS.index("Analyze")

    return 2 if higher or difficulty == "Hard" else 1


# Second order fills Evaluate before Analyze, which can avoid 1-mark cuts.
LEVEL_ORDERS = ((0, 1, 2, 3, 4, 5), (0, 1, 2, 4, 3, 5))


def pieces_from_table(request: PaperRequest, table, order=LEVEL_ORDERS[0]):
    """Cut each module/Bloom cell by difficulty: low levels get Easy marks."""

    difficulty_left = build_difficulty_mark_targets(request)
    pieces = []

    for b in order:
        bloom_level = BLOOM_LEVELS[b]

        for m in range(len(request.modules)):
            left = table[m][b]

            while left > 0:
                difficulty = next(d for d in DIFFICULTY_LEVELS if difficulty_left[d] > 0)
                take = min(left, difficulty_left[difficulty])
                pieces.append((m, b, bloom_level, difficulty, take))
                difficulty_left[difficulty] -= take
                left -= take

    pieces.sort(key=lambda piece: (piece[0], piece[1]))

    return pieces


def compact_tables(request: PaperRequest, limit: int = 4000):
    """
    Alternative module/Bloom tables with few non-empty cells, needed when
    fewer questions are requested. Rows and columns keep their exact totals.
    """

    targets = build_bloom_mark_targets(request)

    def orders():
        for module_order in islice(permutations(range(len(request.modules))), 24):
            for bloom_order in permutations(range(len(BLOOM_LEVELS))):
                yield module_order, bloom_order

    for module_order, bloom_order in islice(orders(), limit):
        module_left = [module.marks for module in request.modules]
        bloom_left = [targets[level] for level in BLOOM_LEVELS]
        table = [[0] * len(BLOOM_LEVELS) for _ in request.modules]
        columns = iter(bloom_order)
        b = next(columns)

        for m in module_order:
            while module_left[m]:
                while not bloom_left[b]:
                    b = next(columns)

                take = min(module_left[m], bloom_left[b])
                table[m][b] += take
                module_left[m] -= take
                bloom_left[b] -= take

        yield table


def divide_into(pieces, count: int, maximum: int):
    """
    Split pieces into exactly count questions, or return None.
    Returns (number of unrealistic questions, list of mark lists).
    """

    parts = [-(-piece[4] // maximum) for piece in pieces]

    if not sum(parts) <= count <= sum(piece[4] for piece in pieces):
        return None

    for _ in range(count - sum(parts)):
        candidates = [i for i, piece in enumerate(pieces) if parts[i] < piece[4]]

        def preference(i):
            m, b, level, difficulty, marks = pieces[i]
            size = marks / (parts[i] + 1)

            return (size >= minimum_realistic_marks(level, difficulty), size)

        parts[max(candidates, key=preference)] += 1

    sizes = []
    unrealistic = 0

    for (m, b, level, difficulty, marks), number in zip(pieces, parts):
        base, extra = divmod(marks, number)
        chunk = [base + (1 if i < extra else 0) for i in range(number)]
        sizes.append(chunk)
        unrealistic += sum(v < minimum_realistic_marks(level, difficulty) for v in chunk)

    return unrealistic, sizes


def plan_questions(request: PaperRequest):
    """Return (piece, marks) pairs, one per question."""

    pieces = pieces_from_table(request, allocate_module_bloom_marks(request))
    wanted = request.num_questions
    maximum = request.max_marks_per_question

    if wanted is None:
        return [
            (piece, marks)
            for piece in pieces
            for marks in split_marks_into_questions(piece[4], maximum)
        ]

    if wanted > request.total_marks:
        raise ValueError(
            f"{wanted} questions cannot be made from {request.total_marks} marks "
            "(each question needs at least 1 mark). Reduce the number of questions."
        )

    best = None
    fewest = sum(-(-piece[4] // maximum) for piece in pieces)
    proportional = allocate_module_bloom_marks(request)
    options = [pieces_from_table(request, proportional, order) for order in LEVEL_ORDERS]
    options += (
        pieces_from_table(request, table, order)
        for table in compact_tables(request, 2000)
        for order in LEVEL_ORDERS
    )

    for index, option in enumerate(options):
        fewest = min(fewest, sum(-(-piece[4] // maximum) for piece in option))
        result = divide_into(option, wanted, maximum)

        # The proportional table (index 0) wins ties: it spreads levels better.
        if result and (best is None or result[0] < best[0]):
            best = (result[0], option, result[1])

        if best and best[0] == 0:
            break

    if best is None:
        raise ValueError(
            f"Cannot create exactly {wanted} questions with these module, Bloom, "
            f"difficulty and maximum-marks settings. The smallest number found is "
            f"{fewest}. Increase Number of Questions, raise the maximum marks per "
            "question, or adjust the distributions."
        )

    _, chosen, sizes = best

    return [(piece, marks) for piece, chunk in zip(chosen, sizes) for marks in chunk]


def build_blueprint(request: PaperRequest):
    """Return one dictionary ("slot") for every question to be generated."""

    slots = []
    question_count = {}
    marks_per_outcome = {outcome.code: 0 for outcome in request.course_outcomes}

    for (m, _, bloom_level, difficulty, _), marks in plan_questions(request):
            module = request.modules[m]
            count = question_count.get(module.name, 0)
            question_count[module.name] = count + 1
            code, source = choose_course_outcome(
                request, module, marks_per_outcome, bloom_level
            )
            marks_per_outcome[code] += marks

            slots.append({
                "question_id": f"Q{len(slots) + 1:03d}",
                "module": module.name,
                "topics": module.topics,
                "focus_index": count % len(module.topics),
                "marks": marks,
                "bloom_level": bloom_level,
                "difficulty": difficulty,
                "course_outcome": code,
                "outcome_source": source,
                "question_type": choose_question_type(marks, bloom_level),
            })

    ensure_outcome_coverage(request, slots)

    return slots
