# ExamGen AI — Personalized Question Paper Generator

An AI-powered examination question paper generator built using Python, LangGraph, Pydantic, Streamlit and locally hosted Ollama models.

## Project Overview

ExamGen AI helps educators generate structured examination papers based on syllabus modules, Course Outcomes (COs), Bloom's Taxonomy and difficulty levels.

## Key Features

- Syllabus and module-based question generation
- Course Outcome mapping
- Bloom's Taxonomy distribution across six cognitive levels
- Configurable question count and marks
- Easy, Medium, Hard and Mixed difficulty settings
- Expected answers and marking schemes
- Evaluation rubrics
- Student question paper and faculty answer-key PDFs
- Previous-year question wording-overlap checking
- Structural and academic validation checks
- Local AI inference using Ollama

## Technology Stack

- Python
- LangGraph
- Pydantic
- Streamlit
- Ollama
- ReportLab
- Pytest

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nishvanmichael-code/ExamGen-AI.git
cd ExamGen-AI
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up Ollama

Install Ollama and download the model:

```bash
ollama pull qwen2.5:1.5b
```

Ensure the Ollama service is running.

### 5. Launch the application

```bash
python -m streamlit run ui/main.py
```

Open `http://localhost:8501` in your browser.

## Run Tests

```bash
pytest -q
```

## Project Structure

```text
ExamGen-AI/
├── agent/
├── core/
├── generators/
├── sample_data/
├── tests/
├── ui/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Testing and Limitations

The project includes automated tests for core functionality, validation and academic quality checks.

Generated questions, answers, CO mappings and rubrics should be reviewed by faculty before official examination use. Academic correctness is not guaranteed solely by automated validation.

## Author

Developed as an AI Agent Development project for the Ziro recruitment assignment.
