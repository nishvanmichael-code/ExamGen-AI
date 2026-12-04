
from typing import Literal, Optional

from pydantic import (
    BaseModel,
    Field,
    StrictInt,
    ConfigDict,
    model_validator
)


BloomLevel = Literal[
    "Remember",
    "Understand",
    "Apply",
    "Analyze",
    "Evaluate",
    "Create"
]

Difficulty = Literal["Easy", "Medium", "Hard"]
RequestedDifficulty = Literal["Easy", "Medium", "Hard", "Mixed"]

DIFFICULTY_LEVELS = ["Easy", "Medium", "Hard"]

# Used only when the requested difficulty is "Mixed".
DEFAULT_MIXED_DISTRIBUTION = {"Easy": 30, "Medium": 50, "Hard": 20}

BLOOM_LEVELS = [
    "Remember",
    "Understand",
    "Apply",
    "Analyze",
    "Evaluate",
    "Create"
]


class CourseOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1)
    description: str = Field(min_length=1)

    @model_validator(mode="after")
    def clean_fields(self):
        self.code = self.code.strip()
        self.description = self.description.strip()

        if not self.code or not self.description:
            raise ValueError("Course Outcome code and description are required.")

        return self


class Module(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    topics: list[str] = Field(min_length=1)
    marks: int = Field(gt=0)
    # Optional faculty-supplied mapping of this module to CO codes.
    course_outcomes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_module(self):
        self.name = self.name.strip()
        self.topics = [
            topic.strip()
            for topic in self.topics
            if topic.strip()
        ]

        if not self.name:
            raise ValueError("Module name cannot be empty.")

        self.course_outcomes = [
            code.strip() for code in self.course_outcomes if code.strip()
        ]

        if not self.topics:
            raise ValueError(f"Module {self.name} must contain topics.")

        return self


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    module: str = Field(min_length=1)
    question_text: str = Field(min_length=5)
    marks: int = Field(gt=0)
    bloom_level: BloomLevel
    course_outcome: str = Field(min_length=1)
    difficulty: Difficulty
    expected_answer: str = Field(min_length=1)
    marking_scheme: list[str] = Field(min_length=1)
    evaluation_rubric: list[str] = Field(min_length=1)
    question_type: str = "Descriptive"

    @model_validator(mode="after")
    def validate_question(self):
        self.question_id = self.question_id.strip()
        self.module = self.module.strip()
        self.question_text = self.question_text.strip()
        self.course_outcome = self.course_outcome.strip()
        self.expected_answer = self.expected_answer.strip()

        self.marking_scheme = [
            item.strip()
            for item in self.marking_scheme
            if item.strip()
        ]

        self.evaluation_rubric = [
            item.strip()
            for item in self.evaluation_rubric
            if item.strip()
        ]

        if not all([
            self.question_id,
            self.module,
            self.question_text,
            self.course_outcome,
            self.expected_answer
        ]):
            raise ValueError("Question fields cannot be empty.")

        if not self.marking_scheme:
            raise ValueError("A marking scheme is required.")

        if not self.evaluation_rubric:
            raise ValueError("An evaluation rubric is required.")

        return self


class PaperRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1)
    syllabus: str = Field(min_length=10)
    total_marks: int = Field(gt=0)
    modules: list[Module] = Field(min_length=1)
    course_outcomes: list[CourseOutcome] = Field(min_length=1)
    bloom_distribution: dict[str, StrictInt]
    difficulty: RequestedDifficulty = "Medium"
    mixed_distribution: dict[str, StrictInt] = Field(
        default_factory=lambda: dict(DEFAULT_MIXED_DISTRIBUTION)
    )
    max_marks_per_question: int = Field(default=5, ge=2, le=20)
    # None lets Python choose. A number is honoured exactly or rejected.
    num_questions: Optional[int] = Field(default=None, ge=1, le=300)

    # Optional details printed on the examination paper.
    institution: str = ""
    programme: str = ""
    course_code: str = ""
    regulation: str = ""
    exam_title: str = ""
    duration: str = ""
    instructions: str = "Answer all questions."

    @model_validator(mode="after")
    def validate_allocations(self):
        self.subject = self.subject.strip()
        self.syllabus = self.syllabus.strip()

        if not self.subject:
            raise ValueError("Subject cannot be empty.")

        if not self.syllabus:
            raise ValueError("Syllabus cannot be empty.")

        for name in (
            "institution", "programme", "course_code", "regulation",
            "exam_title", "duration", "instructions",
        ):
            setattr(self, name, getattr(self, name).strip())

        module_total = sum(module.marks for module in self.modules)

        if module_total != self.total_marks:
            raise ValueError(
                f"Module marks total {module_total} does not match "
                f"paper total {self.total_marks}."
            )

        module_names = [module.name for module in self.modules]

        if len(module_names) != len(set(module_names)):
            raise ValueError("Duplicate module names are not allowed.")

        co_codes = [co.code.casefold() for co in self.course_outcomes]

        if len(co_codes) != len(set(co_codes)):
            raise ValueError("Duplicate Course Outcome codes found.")

        # Match module CO mappings to the defined codes, ignoring case.
        known = {co.code.casefold(): co.code for co in self.course_outcomes}

        for module in self.modules:
            unknown = [c for c in module.course_outcomes if c.casefold() not in known]

            if unknown:
                raise ValueError(
                    f"Module {module.name} refers to undefined Course "
                    f"Outcome(s): {', '.join(unknown)}."
                )

            module.course_outcomes = [known[c.casefold()] for c in module.course_outcomes]

        if set(self.bloom_distribution) != set(BLOOM_LEVELS):
            raise ValueError(
                "All six Bloom levels are required: "
                + ", ".join(BLOOM_LEVELS)
            )

        for level, percentage in self.bloom_distribution.items():
            if percentage < 0 or percentage > 100:
                raise ValueError(f"Invalid percentage for {level}.")

        bloom_total = sum(self.bloom_distribution.values())

        if bloom_total != 100:
            raise ValueError(
                f"Bloom distribution totals {bloom_total}%, expected 100%."
            )

        if self.difficulty == "Mixed":
            if set(self.mixed_distribution) != set(DIFFICULTY_LEVELS):
                raise ValueError(
                    "Mixed difficulty needs Easy, Medium and Hard percentages."
                )

            if any(value < 0 for value in self.mixed_distribution.values()):
                raise ValueError("Difficulty percentages cannot be negative.")

            mixed_total = sum(self.mixed_distribution.values())

            if mixed_total != 100:
                raise ValueError(
                    f"Difficulty distribution totals {mixed_total}%, "
                    "expected 100%."
                )

        return self


class GeneratedPaper(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1)
    total_marks: int = Field(gt=0)
    questions: list[Question] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_generated_paper(self):
        self.subject = self.subject.strip()

        if not self.subject:
            raise ValueError("Generated paper subject is empty.")

        return self
