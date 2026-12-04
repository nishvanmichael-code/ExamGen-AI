"""Wording overlap between generated questions and previous-year papers."""

import io
import re

from core.quality import useful_words

OVERLAP_LIMIT = 20  # percent
QUESTION_WORDS = {"explain", "define", "describe", "what", "how", "why", "give",
                  "given", "marks", "mark", "compare", "list", "state"}


def extract_text(filename: str, data: bytes) -> str:
    """Return the text of a .txt or .pdf file. Raise ValueError if unusable."""

    try:
        if filename.lower().endswith(".pdf"):
            from pypdf import PdfReader

            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
        else:
            text = data.decode("utf-8-sig")
    except Exception as exc:
        raise ValueError(f"{filename} could not be read: {exc}") from exc

    if len(text.split()) < 3:
        raise ValueError(f"{filename} contains no readable text (scanned PDFs need OCR).")

    return text


def split_questions(text: str) -> list:
    """Split on question numbers, blank lines and question marks."""

    parts = re.split(r"\n\s*(?=(?:Q\s*)?\d{1,2}\s*[.)])|\n\s*\n|(?<=\?)\s+", text)
    cleaned = (" ".join(re.sub(r"^\s*(Q\s*)?\d{1,2}\s*[.)]", "", p).split()) for p in parts)

    return [p for p in cleaned if len(p.split()) >= 3]


def overlap_percent(first: str, second: str) -> float:
    a = useful_words(first) - QUESTION_WORDS
    b = useful_words(second) - QUESTION_WORDS

    return round(100 * len(a & b) / len(a | b), 1) if a and b else 0.0


def check_overlap(questions: list, sources: dict) -> list:
    """sources maps file name to text. Return the best match of each question."""

    previous = [(name, q) for name, text in sources.items() for q in split_questions(text)]
    results = []

    for question in questions:
        scored = [(overlap_percent(question["question_text"], q), name, q) for name, q in previous]
        score, name, match = max(scored, default=(0.0, "", ""))
        results.append({
            "question_id": question["question_id"], "overlap": score,
            "source": name, "match": match, "flagged": score >= OVERLAP_LIMIT,
        })

    return results
