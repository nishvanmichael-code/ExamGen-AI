# ExamGen AI

AI-assisted internal assessment question paper generator for college faculty.

## Problem
Preparing question papers that respect module marks, Course Outcomes (COs) and
Bloom's Taxonomy takes faculty many hours.

## Solution
Python fixes the examination blueprint, a local language model drafts each
question, Python checks the result, and faculty review and approve it.

## Architecture

```mermaid
flowchart LR
  UI[Streamlit] --> A[Input analysis] --> B[Blueprint] --> G[Generate one question<br/>max 3 attempts]
  G --> R[AI review - advisory] --> V[Validate]
  V -->|missing or invalid| P[Repair] --> R
  V --> F[Final validation + audit] --> H[Faculty review] --> PDF[Two PDFs + JSON]
```

| Part | File |
|---|---|
| Interface | `ui/main.py` |
| LangGraph workflow, AI review | `agent/graph.py`, `agent/review.py` |
| Models, blueprint | `core/models.py`, `core/blueprint.py` |
| Validation and quality rules | `core/validation.py`, `core/quality.py`, `core/logic_check.py` |
| Export and approval gate | `core/export_gate.py` |
| Previous-paper overlap | `core/previous_papers.py` |
| PDFs | `generators/pdf_export.py` |

## Stack
Python 3.12, Streamlit, LangGraph, Pydantic, Ollama (`qwen2.5:1.5b`), ReportLab,
pypdf, pytest. No paid APIs.

## Setup (macOS)
Install and open Ollama, then from this folder:

    ollama pull qwen2.5:1.5b
    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp -n .env.example .env
    python -m pytest -q
    streamlit run ui/main.py

## Input format
Modules, one per line (the CO part is optional but recommended):

    Module 1 | 10 | Search Algorithms, BFS, DFS, Heuristics, A* Search | CO1, CO2
    Module 2 | 10 | Propositional Logic, Truth Tables, Inference Rules | CO3

Course Outcomes:

    CO1 | Explain intelligent agents and problem formulation
    CO2 | Apply search techniques to state-space problems
    CO3 | Analyze propositional logic and inference

Put each syllabus topic on its own numbered line for better grounding.

## Features
- Exact **Number of Questions** chosen by faculty; impossible counts are rejected
  with the smallest workable number, before the model is called
- Rejects known false claims (for example "DFS does not backtrack"), unsolvable
  path questions, answers that stop mid-sentence, design questions without a
  design, and rubrics that introduce techniques never discussed
- Total, module, six Bloom levels and Easy/Medium/Hard/Mixed mark allocation
- Expected answer, marking scheme and rubric per question
- Duplicate detection, regeneration, and a "Replace this question" button
- Rejects: other-module questions, missing graph or logic data, tasks that do not
  fit Apply/Analyze/Evaluate/Create, criteria exceeding question marks, and
  false symbolic logic claims
- Previous-year wording overlap (TXT/PDF), flagged at 20% or more
- Faculty confirmation before PDF download; suggested CO mappings are labelled
- Separate question paper and answer key PDFs, JSON, audit file in `logs/`

## Safe failure
| Situation | Behaviour |
|---|---|
| Ollama not running or model missing | Stops with the command to fix it |
| Malformed or poor model output | Rejected with a reason, retried (3 attempts) |
| Duplicate question | Rejected; retried on another concept |
| Questions still missing | Status `incomplete`, good questions kept, no PDFs |
| Validation failure | No PDFs |
| AI reviewer fails | Paper kept; "not reviewed" is shown as a concern |

## Testing

    python -m pytest -q
    python -m compileall -q agent core generators ui tests

Tests use a fake model, so they check program logic, not academic quality.

| Run (4 December 2026) | Result |
|---|---|
| This version, Linux build environment, Python 3.13, stand-ins for Ollama and LangGraph | 206 passed; compilation passed |
| Earlier version (155 tests), developer's Mac | Passed; real runs completed but contained academic errors |
| This version on macOS with real Ollama | Not yet recorded |

Covered: allocation, invalid input, Ollama unreachable / model missing / timeout,
malformed output, retry exhaustion, duplicates, PDF export gate, and overlap
against `sample_data/previous_paper_sample.txt` (synthetic) as TXT and PDF.

## Safe-failure demonstration
1. Quit the Ollama app.
2. Click **Generate Question Paper**.
3. Expected: "Cannot connect to Ollama ..." and no PDF buttons.

## Reading the academic concerns
The default reviewer is the same 1.5B model that writes the questions. In one
real run it rated all 11 questions Easy and all answers correct. Its opinions
are shown, never hidden, but they are weak evidence in both directions. A larger
reviewer can be set with `REVIEW_MODEL` in `.env`.

## Temporary live demo (free, optional)
Ollama runs on your computer, so ordinary free web hosting cannot run this app
as it is. While your Mac is on, a Cloudflare quick tunnel can expose it:

    brew install cloudflared
    streamlit run ui/main.py            # terminal 1
    cloudflared tunnel --url http://localhost:8501   # terminal 2

Anyone with the printed link can use the app and your computer's model. Share it
only for evaluation and stop it afterwards. This route has not been verified by
the project tests.

## Limitations
- The technical-claim checks cover a short list of known errors only. Other wrong
  statements pass and must be caught by faculty.
- Stricter checks and a small model can leave a paper `incomplete`.
- The reviewer is the same model as the generator unless `REVIEW_MODEL` is set.
- **Academic correctness is not guaranteed.** Only symbolic logic claims and some
  structural defects are checked. Algorithm explanations (for example BFS/DFS)
  can still be wrong.
- The 1.5B reviewer is unreliable and can approve wrong answers.
- Difficulty is a requested label; it cannot be measured automatically.
- Stricter rules can leave a paper `incomplete` with a small model.
- Overlap is lexical, not semantic, and is a flag for faculty rather than a block.
- Scanned PDFs need OCR first. Complex scripts may not render in PDFs.
- No in-app text editing; replace a question or fix the content before use.
- CO mappings without faculty input are suggestions, not verified NBA alignment.

## Publish to GitHub
Create an empty public repository on github.com, then:

    git init
    git add .
    git status        # confirm .env, .venv and logs/ are NOT listed
    git commit -m "ExamGen AI"
    git branch -M main
    git remote add origin https://github.com/YOUR-NAME/examgen-ai.git
    git push -u origin main

Add screenshots and a reviewed sample paper before sharing the link.

## Demonstration script (2-3 minutes)
1. 0:00 "Faculty spend hours aligning papers with COs and Bloom levels."
2. 0:15 Show syllabus, modules with CO codes, marks, Bloom split, Mixed difficulty, Number of Questions.
3. 0:40 "Python fixes the blueprint; a local model writes one question at a time." Generate (cut the wait).
4. 1:05 Show mark tables, one question, answer, marking scheme, rubric.
5. 1:30 Show academic concerns; replace one weak question.
6. 1:50 Upload the sample previous paper; show the 20% overlap table.
7. 2:05 Confirm review; download both PDFs.
8. 2:20 Quit Ollama and generate: safe error, no PDF.
9. 2:40 "Structure is verified automatically; academic correctness needs faculty."

## Interview explanation
"A small local model is unreliable at arithmetic and constraints, so Python owns
the blueprint: IDs, modules, marks, Bloom levels, difficulty and COs. The model
writes one question at a time. LangGraph routes each paper through generation,
review, validation and bounded repair. Failures keep accepted work and never
produce a passing result. Passing validation means the structure is right, not
that the content is academically correct, so export needs faculty confirmation."


## Final targeted academic guardrails (4 December 2026)

This package adds conservative deterministic checks for several common ML
category errors observed in the supplied Machine Learning Fundamentals sample:
DBSCAN is clustering (not dimensionality reduction), classification does not
universally require more data than regression, least-squares coefficient
uniqueness requires a full-column-rank design matrix, and cross-validation
must not be confused with a separate held-out test set. It also narrows the
syllabus excerpt supplied to generation to the selected module's topic lines
and reinforces module isolation in the prompt.

These checks are deliberately limited pattern-based safeguards. They do not
prove that generated answers are correct, detect every false claim, or replace
subject-expert review. The submitted sample PDFs still contain incorrect and
unsupported content and must not be represented as academically approved.

Verification in the packaging environment:
- Focused tests: 88 passed, 9 skipped.
- Full suite: collection blocked because the packaging environment does not
  have the `ollama` Python package installed (`ModuleNotFoundError`).
- Python compile check: see final package notes; no real Ollama inference,
  Streamlit browser session, macOS integration, or faculty validation was run.
