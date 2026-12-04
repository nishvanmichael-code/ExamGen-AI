
import os
import re
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle,
)
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
)


# ==================================================
# FONTS
# ==================================================

def register_fonts():
    """
    Use a font with wide symbol support if one is installed.
    Returns (regular font name, bold font name).
    """

    candidates = [
        (os.getenv("PDF_FONT_PATH"), os.getenv("PDF_BOLD_FONT_PATH")),
        ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", None),
        ("/Library/Fonts/Arial Unicode.ttf", None),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]

    for regular, bold in candidates:
        if not regular or not os.path.exists(regular):
            continue

        try:
            pdfmetrics.registerFont(TTFont("Exam", regular))
            bold_path = bold if bold and os.path.exists(bold) else regular
            pdfmetrics.registerFont(TTFont("Exam-Bold", bold_path))
            pdfmetrics.registerFontFamily(
                "Exam", normal="Exam", bold="Exam-Bold",
                italic="Exam", boldItalic="Exam-Bold",
            )
            return "Exam", "Exam-Bold"
        except Exception:
            continue

    return "Helvetica", "Helvetica-Bold"


FONT, BOLD_FONT = register_fonts()


def marks_label(marks):
    return f"{marks} {'Mark' if marks == 1 else 'Marks'}"


# ==================================================
# PDF STYLES
# ==================================================

def get_pdf_styles():

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ExamTitle",
            parent=styles["Title"],
            fontName=BOLD_FONT,
            fontSize=19,
            leading=24,
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )

    styles.add(
        ParagraphStyle(
            name="ExamSubtitle",
            parent=styles["Normal"],
            fontName=FONT,
            fontSize=10,
            leading=14,
            alignment=TA_CENTER,
            spaceAfter=15,
        )
    )

    styles.add(
        ParagraphStyle(
            name="QuestionText",
            parent=styles["Normal"],
            fontName=FONT,
            fontSize=10.5,
            leading=15,
            leftIndent=26,
            firstLineIndent=-26,
            spaceAfter=3,
        )
    )

    styles.add(
        ParagraphStyle(
            name="BodySmall",
            parent=styles["Normal"],
            fontName=FONT,
            fontSize=9,
            leading=13,
            spaceAfter=4,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontName=BOLD_FONT,
            fontSize=12,
            leading=16,
            spaceBefore=12,
            spaceAfter=7,
            keepWithNext=1,
        )
    )

    styles.add(
        ParagraphStyle(
            name="QuestionMeta",
            parent=styles["Normal"],
            fontName=FONT,
            fontSize=8.5,
            leading=12,
            leftIndent=26,
            textColor=colors.HexColor("#444444"),
        )
    )

    styles.add(
        ParagraphStyle(
            name="Label",
            parent=styles["Normal"],
            fontName=BOLD_FONT,
            fontSize=9,
            leading=13,
            spaceBefore=5,
            spaceAfter=2,
            keepWithNext=1,
        )
    )

    styles.add(
        ParagraphStyle(
            name="Bullet9",
            parent=styles["Normal"],
            fontName=FONT,
            fontSize=9,
            leading=13,
            leftIndent=14,
            bulletIndent=3,
        )
    )

    styles.add(
        ParagraphStyle(
            name="Metadata",
            parent=styles["Normal"],
            fontName=FONT,
            fontSize=9,
            leading=13,
        )
    )

    return styles


# ==================================================
# COMMON PDF DOCUMENT
# ==================================================

def create_pdf_document(buffer, title):

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=title,
        author="ExamGen AI",
    )

    return document


def draw_page_number(canvas, document):

    canvas.saveState()

    canvas.setFont(FONT, 8)

    canvas.setFillColor(colors.grey)

    canvas.drawString(
        18 * mm,
        10 * mm,
        "Generated using ExamGen AI",
    )

    canvas.drawRightString(
        A4[0] - 18 * mm,
        10 * mm,
        f"Page {document.page}",
    )

    canvas.restoreState()


# ==================================================
# SAFE PARAGRAPH TEXT
# ==================================================

def safe_text(value):
    """Escape user and AI text so it is never read as markup."""

    if value is None:
        return ""

    text = re.sub(r"[\x00-\x08\x0b-\x1f]", "", str(value))

    return escape(text).replace("\n", "<br/>")


def make_paragraph(value, style):
    """For user or AI text."""

    return Paragraph(safe_text(value), style)


def make_label(label, style):
    """For fixed bold labels written by this program."""

    return Paragraph(f"<b>{escape(label)}</b>", style)


def build_details_table(rows, styles):

    table = Table(
        [
            [make_label(label, styles["Metadata"]),
             make_paragraph(value, styles["Metadata"])]
            for label, value in rows
        ],
        colWidths=[42 * mm, 132 * mm],
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )

    return table


def header_rows(paper, difficulty, duration):

    rows = [
        ("Subject", paper.get("subject", "")),
        ("Maximum Marks", paper.get("total_marks", "")),
        ("Difficulty", difficulty),
        ("Total Questions", len(paper.get("questions", []))),
    ]

    if duration.strip():
        rows.append(("Duration", duration.strip()))

    return rows


def build_pdf(story, title):

    buffer = BytesIO()
    document = create_pdf_document(buffer, title)

    document.build(
        story,
        onFirstPage=draw_page_number,
        onLaterPages=draw_page_number,
    )

    return buffer.getvalue()


# ==================================================
# STUDENT QUESTION PAPER PDF
# ==================================================

def create_question_paper_pdf(
    paper,
    difficulty="Medium",
    institution="",
    duration="",
    instructions="Answer all questions.",
    suggested_outcomes=(),
):

    styles = get_pdf_styles()
    story = []

    if institution.strip():
        story.append(make_paragraph(institution.strip(), styles["ExamSubtitle"]))

    story.append(Paragraph("QUESTION PAPER", styles["ExamTitle"]))
    story.append(build_details_table(header_rows(paper, difficulty, duration), styles))
    story.append(Spacer(1, 10))

    if instructions.strip():
        story.append(
            Paragraph(
                f"<b>Instructions:</b> {safe_text(instructions.strip())}",
                styles["BodySmall"],
            )
        )

    questions = paper.get("questions", [])
    current_module = None

    for number, question in enumerate(questions, start=1):

        block = []

        if question.get("module") != current_module:
            current_module = question.get("module")
            block.append(make_paragraph(current_module, styles["SectionHeading"]))

        block.extend([
            Paragraph(
                f"<b>Q{number}.</b>&nbsp; "
                f"{safe_text(question.get('question_text', ''))} "
                f"<b>[{marks_label(question.get('marks', 0))}]</b>",
                styles["QuestionText"],
            ),
            Paragraph(
                f"Module: {safe_text(question.get('module', ''))} &nbsp;|&nbsp; "
                f"CO: {safe_text(question.get('course_outcome', ''))}"
                f"{'*' if question.get('question_id') in suggested_outcomes else ''} &nbsp;|&nbsp; "
                f"Bloom: {safe_text(question.get('bloom_level', ''))}",
                styles["QuestionMeta"],
            ),
            Spacer(1, 9),
        ])

        story.append(KeepTogether(block))

    total = sum(question.get("marks", 0) for question in questions)

    story.append(Spacer(1, 8))
    story.append(make_label(f"Total: {marks_label(total)}", styles["BodySmall"]))

    if suggested_outcomes:
        story.append(Paragraph(
            "* Suggested Course Outcome mapping, not verified NBA alignment.",
            styles["BodySmall"],
        ))

    return build_pdf(story, "ExamGen AI - Question Paper")


# ==================================================
# FACULTY ANSWER KEY AND EVALUATION RUBRIC PDF
# ==================================================

def create_answer_key_pdf(
    paper,
    difficulty="Medium",
    institution="",
    duration="",
    suggested_outcomes=(),
):

    styles = get_pdf_styles()
    story = []

    if institution.strip():
        story.append(make_paragraph(institution.strip(), styles["ExamSubtitle"]))

    story.append(Paragraph("ANSWER KEY &amp; EVALUATION RUBRIC", styles["ExamTitle"]))
    story.append(Paragraph("Confidential - Faculty Copy", styles["ExamSubtitle"]))
    story.append(build_details_table(header_rows(paper, difficulty, duration), styles))
    story.append(Spacer(1, 8))

    for number, question in enumerate(paper.get("questions", []), start=1):

        story.append(
            Paragraph(
                f"Q{number} ({marks_label(question.get('marks', 0))})",
                styles["SectionHeading"],
            )
        )

        story.append(make_paragraph(question.get("question_text", ""), styles["BodySmall"]))

        story.append(
            Paragraph(
                f"<b>Module:</b> {safe_text(question.get('module', ''))}<br/>"
                f"<b>Course Outcome:</b> "
                f"{safe_text(question.get('course_outcome', ''))}"
                f"{' (suggested)' if question.get('question_id') in suggested_outcomes else ''} &nbsp;|&nbsp; "
                f"<b>Bloom Level:</b> "
                f"{safe_text(question.get('bloom_level', ''))} &nbsp;|&nbsp; "
                f"<b>Difficulty:</b> {safe_text(question.get('difficulty', ''))}",
                styles["BodySmall"],
            )
        )

        story.append(make_label("Expected Answer", styles["Label"]))
        story.append(make_paragraph(question.get("expected_answer", ""), styles["BodySmall"]))

        for title, key in (
            ("Marking Scheme", "marking_scheme"),
            ("Evaluation Rubric", "evaluation_rubric"),
        ):
            story.append(make_label(title, styles["Label"]))

            for item in question.get(key, []):
                story.append(
                    Paragraph(safe_text(item), styles["Bullet9"], bulletText="\u2022")
                )

        story.append(Spacer(1, 6))

    return build_pdf(story, "ExamGen AI - Answer Key and Rubric")
