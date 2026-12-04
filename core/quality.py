"""
Wording-based quality analysis for Bloom level and module relevance.

These rules cannot understand meaning. Only clear failures reject a
generated question; everything else is a note for faculty.
"""

import json
import re
from pathlib import Path

from core.models import BLOOM_LEVELS

RELATED_TERMS_FILE = Path(__file__).with_name("related_terms.json")


# ==================================================
# BLOOM: WHAT TASK DOES THE QUESTION SET?
# ==================================================

# Signals may appear anywhere in the question, not only at the start.
TASK_PATTERNS = {
    "Remember": r"\b(define|list|name|state|recall|label|identify|what (is|are))\b",
    "Understand": (
        r"\b(explain|describe|summari[sz]e|classify|interpret|illustrate|discuss|"
        r"why|how (does|do|is|are|can)|in your own words|what does .+ mean)\b"
    ),
    "Apply": (
        r"\b(apply|calculate|solve|compute|trace|implement|demonstrate|simulate|"
        r"derive|determine|find|use|using|show|perform|given|convert|prove|"
        r"how would you)\b"
    ),
    "Analyze": (
        r"\b(analy[sz]e|compare|contrast|differentiate|distinguish|examine|"
        r"investigate|break down|diagnose|trade-?offs?|relationship|difference|"
        r"differ|what causes|why .+ (fail|fails|failed|happen|happens)|"
        r"which (assumption|factor|step|part))\b"
    ),
    "Evaluate": (
        r"\b(evaluate|justify|assess|critique|judge|defend|recommend|"
        r"do you agree|is it (appropriate|suitable|valid)|"
        r"which .+ (better|best|preferable|more suitable))\b"
    ),
    "Create": (
        r"\b(design|create|develop|propose|construct|formulate|devise|plan|"
        r"compose|invent|draft)\b"
    ),
}

PURE_RECALL = re.compile(r"^\s*(define|list|name|state|recall|label|what is|what are)\b", re.I)
PURE_RECALL_MAX_WORDS = 15


def detected_task_levels(question_text: str) -> list:
    text = question_text.casefold()

    return [level for level in BLOOM_LEVELS if re.search(TASK_PATTERNS[level], text)]


def is_pure_recall(question_text: str) -> bool:
    """A short define/list/what-is question that asks for nothing more."""

    if not PURE_RECALL.search(question_text):
        return False

    if len(question_text.split()) > PURE_RECALL_MAX_WORDS:
        return False

    return set(detected_task_levels(question_text)) <= {"Remember"}


def bloom_assessment(question_text: str, required: str):
    """Return (blocking problem or None, advisory note or None)."""

    if BLOOM_LEVELS.index(required) >= BLOOM_LEVELS.index("Apply") and is_pure_recall(question_text):
        return (
            f"This only asks the student to recall facts, but {required} is "
            "required. Give a situation or data and ask the student to work with it.",
            None,
        )

    levels = detected_task_levels(question_text)

    if required not in levels:
        found = ", ".join(levels) or "no recognised task wording"

        if BLOOM_LEVELS.index(required) >= BLOOM_LEVELS.index("Apply"):
            return (
                f"The task does not ask the student to {required.lower()} "
                f"(found: {found}). Rewrite the task itself.",
                None,
            )

        return None, (
            f"Wording does not clearly show a {required} task (found: {found}). "
            "Faculty should confirm the Bloom level."
        )

    return None, None


# ==================================================
# IS THE NECESSARY DATA IN THE QUESTION?
# ==================================================

GRAPH_REFERENCE = re.compile(
    r"\bgiven (a|an|the) (\w+ )?(graph|tree|map|network)\b|\b(following|this) (graph|tree|map|network)\b", re.I)
LOGIC_REFERENCE = re.compile(
    r"\bgiven (a|an|the)( set of)? (\w+ )?(truth table|statements|propositions|expression|formula|knowledge base|rules|facts)\b"
    r"|\btwo given (propositions|statements|expressions)\b"
    r"|\b(following|this) (truth table|statements|propositions|expression|formula|knowledge base|rules|facts)\b", re.I)
EDGE = re.compile(r"\b[A-Z]\d?\s*(?:-|–|—|->|→|↔|:)\s*\(?[A-Z]\d?\b")
LOGIC_DATA = re.compile(r"[¬~∧∨→↔]|->|\b[A-Z]\b\s+(?:AND|OR|(?i:implies|if and only if))\s+(?:NOT\s+)?\b[A-Z]\b|(?i:\bif\b.+\bthen\b)")


PAIR_LIST = re.compile(r"(?i:\bedges?)\b[^.?]*?(\b[A-Z]{2}\b(?:\s*(?:,|and)\s*(?:and\s+)?[A-Z]{2}\b)+)")


def edge_count(text: str) -> int:
    """Edges written as A-B, or as a list such as "edges AB, AC and BD"."""

    listed = PAIR_LIST.search(text)
    pairs = re.findall(r"\b[A-Z]{2}\b", listed.group(1)) if listed else []

    return len(EDGE.findall(text)) + len(pairs)


PATH_TASK = re.compile(
    r"\b(calculate|compute|find|determine|trace)\b[^.?]{0,40}\b(shortest|optimal|cheapest|lowest[- ]cost)\s+(path|route)", re.I)
COORDINATE = re.compile(r"\(\s*\d+\s*,\s*\d+\s*\)")
STATE_CHAIN = re.compile(r"\(\s*states?\s+[A-Z](\s*-\s*[A-Z]){2,}\s*\)", re.I)
VAGUE_TASK = re.compile(r"\bthe concept\b[^.?]*\bbehaves\b|\bagainst a criterion\b", re.I)


# ==================================================
# DOES THE ANSWER DO WHAT WAS ASKED?
# ==================================================

DANGLING = re.compile(
    r"([,;:]|\b(a|an|the|be|to|of|and|or|with|is|are|could|would|should|that|which|for|in|by))$")
DESIGN_EVIDENCE = re.compile(
    r"\bsteps?\b|\bpropos|\bdesign|(^|\n)\s*\d[.)]|\brules?\b|\bfirst\b.+\bthen\b|\bcomponents?\b|\bpseudocode\b",
    re.I | re.S)
TECHNIQUES = {
    "A* search": r"\ba\*|\ba[- ]star\b",
    "breadth-first search": r"\bbfs\b|breadth[- ]first",
    "depth-first search": r"\bdfs\b|depth[- ]first",
    "uniform cost search": r"\bucs\b|uniform[- ]cost",
    "hill climbing": r"hill[- ]climbing",
    "greedy best-first search": r"greedy best",
    "Modus Ponens": r"modus ponens",
    "Modus Tollens": r"modus tollens",
    "forward chaining": r"forward[- ]chaining",
    "backward chaining": r"backward[- ]chaining",
}


def answer_problems(question_text: str, answer: str, bloom_level: str) -> list:
    problems = []

    if DANGLING.search(answer.strip()):
        problems.append("The expected answer is incomplete (it stops mid-sentence).")

    if bloom_level == "Create" and not DESIGN_EVIDENCE.search(answer):
        problems.append(
            "The question asks for a design but the answer does not present one. "
            "Give the proposed design as numbered steps or rules."
        )

    return problems


def unrelated_techniques(question_text: str, answer: str, criteria: list) -> list:
    """Marking criteria must not demand a technique that was never discussed."""

    asked = f"{question_text} {answer}"
    marked = " ".join(criteria)
    extra = [
        name for name, pattern in TECHNIQUES.items()
        if re.search(pattern, marked, re.I) and not re.search(pattern, asked, re.I)
    ]

    if not extra:
        return []

    return [f"The marking criteria introduce {', '.join(extra)}, which neither the "
            "question nor the answer discusses."]


def missing_data_problem(question_text: str):
    """Reject questions that refer to data which is never supplied."""

    if GRAPH_REFERENCE.search(question_text) and edge_count(question_text) < 2:
        return "It refers to a graph but gives no edges. List every edge, for example A-B, A-C."

    if (PATH_TASK.search(question_text) and edge_count(question_text) < 2
            and len(COORDINATE.findall(question_text)) < 2):
        return ("It asks for a path but gives no solvable data. List every edge and "
                "cost, or give grid size and start/goal coordinates.")

    if STATE_CHAIN.search(question_text):
        return ("A chain such as (state A-B-A-C) does not define a state space. "
                "List each transition separately, for example A-B, B-C.")

    if VAGUE_TASK.search(question_text):
        return "The wording is vague. Name the exact concept, situation and criterion."

    if LOGIC_REFERENCE.search(question_text) and not LOGIC_DATA.search(question_text):
        return "It refers to logic data that is missing. Write the actual statements or formulas."

    return None


# ==================================================
# MARKS INSIDE RUBRICS AND MARKING POINTS
# ==================================================

def scoring_problems(marks: int, marking_scheme: list, rubric: list) -> list:
    """No criterion may award more than the question carries."""

    problems = []

    for item in list(marking_scheme) + list(rubric):
        values = [int(v) for v in re.findall(r"(\d+)\s*marks?\b", item, re.I)]
        leading = re.match(r"\s*(\d+)\s*[-–—:)]", item)
        values += [int(leading.group(1))] if leading else []

        if any(value > marks for value in values):
            problems.append(f"A criterion awards more than {marks} mark(s): {item[:60]}")

    for item in marking_scheme:
        if not re.search(r"[^\W\d_]", item.rsplit("—", 1)[0]):
            problems.append("A marking point has no description.")

    return problems


# ==================================================
# TOPIC RELEVANCE
# ==================================================

IGNORED_WORDS = {
    "a", "an", "the", "of", "and", "or", "in", "on", "to", "for", "with", "by",
    "is", "are", "be", "as", "its", "it", "this", "that", "from", "using",
    "introduction", "basic", "basics", "concept", "concepts", "fundamental",
    "fundamentals", "application", "applications", "method", "methods",
    "technique", "techniques", "overview", "types", "core", "including",
    "include", "includes", "such", "various", "different", "module", "unit",
    "rule", "rules", "algorithm", "algorithms", "system", "systems", "first",
    "study", "problem", "problems",
}


def words_of(text: str) -> list:
    text = text.casefold().replace("-", " ")
    # Splitting on spaces keeps non-Latin words and terms such as "a*" whole.
    words = (w.strip(".,;:!?\"'()[]{}“”‘’…") for w in re.split(r"[\s,;/]+", text))
    return [w for w in words if w]


def useful_words(text: str) -> set:
    return {w for w in words_of(text) if w not in IGNORED_WORDS and len(w) > 1}


def same_word(keyword: str, word: str) -> bool:
    """Equal, or sharing a long stem (search/searching, heuristic/heuristics)."""

    if keyword == word:
        return True

    shared = 0

    for a, b in zip(keyword, word):
        if a != b:
            break
        shared += 1

    return shared >= 5 and shared >= 0.75 * max(len(keyword), len(word)) - 0.5


def contains_phrase(text_words: list, phrase: str) -> bool:
    target = words_of(phrase)
    size = len(target)

    return bool(size) and any(
        all(same_word(t, w) for t, w in zip(target, text_words[i:i + size]))
        for i in range(len(text_words) - size + 1)
    )


def cross_module_problem(question_text: str, module_name: str, modules: dict):
    """The question itself must not be about another module only."""

    if topic_evidence(question_text, modules[module_name]):
        return None

    for name, topics in modules.items():
        if name == module_name:
            continue

        found = topic_evidence(question_text, topics)

        if found:
            return (
                f"The question is about {name} ({', '.join(found[:3])}), not "
                f"{module_name}. Ask only about {', '.join(modules[module_name])}."
            )

    return None


def load_related_terms() -> dict:
    """Editable list of related terminology: {"topic": ["term", ...]}."""

    try:
        data = json.loads(RELATED_TERMS_FILE.read_text(encoding="utf-8"))
        return {
            key.casefold(): [str(term) for term in value]
            for key, value in data.items()
            if isinstance(value, list)
        }
    except (OSError, ValueError, AttributeError):
        return {}


def module_vocabulary(topics: list, syllabus: str = "", other_topics: list = ()):
    """
    Collect (topic keywords, related phrases, syllabus context words).

    Context words come from syllabus sentences that mention this module's
    topics and no other module's topics.
    """

    keywords = set()

    for topic in topics:
        keywords |= useful_words(topic) or set(words_of(topic))

    related = []
    glossary = load_related_terms()

    for topic in topics:
        related.extend(glossary.get(topic.casefold(), []))

    other = set()

    for topic in other_topics:
        other |= useful_words(topic)

    context = set()
    acronym_source = list(topics)

    for sentence in re.split(r"\n+|(?<=[.;])\s+", syllabus):
        words = useful_words(sentence)
        mine = any(same_word(k, w) for k in keywords for w in words)
        theirs = any(same_word(k, w) for k in other - keywords for w in words)

        if mine and not theirs:
            context |= words - keywords
            acronym_source.extend(re.split(r",|\band\b|\bincluding\b|:", sentence))

    for phrase in acronym_source:
        parts = words_of(phrase)

        # "breadth first search" -> "bfs"
        if 3 <= len(parts) <= 5:
            related.append("".join(part[0] for part in parts))

    return keywords, related, context


def topic_evidence(text: str, topics: list, syllabus: str = "", other_topics: list = ()):
    """Return the words or phrases that link the text to these topics."""

    keywords, related, context = module_vocabulary(topics, syllabus, other_topics)

    if not keywords:
        return ["(no keywords to check)"]

    text_words = words_of(text)
    found = [k for k in keywords if any(same_word(k, w) for w in text_words)]
    found += [phrase for phrase in related if contains_phrase(text_words, phrase)]

    # One general syllabus word is weak evidence, so require two.
    hits = [c for c in context if any(same_word(c, w) for w in text_words)]

    if len(hits) >= 2:
        found += hits

    return sorted(set(found))


def topic_problem(text: str, module_name: str, modules: dict, syllabus: str = ""):
    """modules maps module name to its topics. Return a problem or None."""

    def evidence(name):
        others = [t for n, topics in modules.items() if n != name for t in topics]
        return topic_evidence(text, modules[name], syllabus, others)

    if evidence(module_name):
        return None

    for name in modules:
        if name != module_name and evidence(name):
            return f"The content belongs to {name}, not {module_name}."

    return (
        f"No link to the topics or syllabus text of {module_name}. "
        f"Use terminology from: {', '.join(modules[module_name])}."
    )
