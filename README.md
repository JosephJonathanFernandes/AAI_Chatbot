# AAI Chatbot

[![CI](https://github.com/JosephJonathanFernandes/AAI_Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/JosephJonathanFernandes/AAI_Chatbot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A domain-grounded assistant chatbot over a **synthetic/fictional college dataset** ("Advanced Academic Institute", `555-1234`, `@aai.edu`), built with Python, Streamlit, classical NLP + sentence embeddings, and LLM orchestration (Groq primary, Google Gemini fallback).

> **Live Demo:** Not yet deployed to a public host. The app is ready for Streamlit Community Cloud (`app.py`) with `st.secrets` support and basic in-memory daily/session rate limits (`DAILY_QUERY_LIMIT`, `SESSION_QUERY_LIMIT`). Because these counters live in per-process memory (resetting on restart and per new session), configure provider-side spending and usage limits in the Groq and Gemini dashboards as well. Once deployed, add the public URL here.

## Overview

AAI Chatbot answers questions grounded in a fictional college knowledge base (`data/college_data.json`: fees, exams, placements, hostel facilities, admissions, faculty, library access, and timetables). It is intended as a portfolio/demo architecture for guided NLP + LLM pipelines handling informal student-style phrasing.

Instead of sending raw user text straight to an LLM, every turn passes through:

1. **Input hygiene** (`input_guardrails.py`) — strips control characters, caps message length, and runs basic phrase-based checks for common prompt-injection strings (not a security boundary; novel phrasing can bypass regex rules).
2. **Intent classification** (`intent_model.py`) — weighted ensemble combining sentence embeddings (`all-MiniLM-L6-v2`, 75%) and TF-IDF + Logistic Regression (25%).
3. **Emotion & tone detection** (`emotion_detector.py`, `emotional_tone_detector.py`) — detects user sentiment/urgency to adapt response tone.
4. **Scope control** (`scope_detector.py`) — rejects out-of-domain queries **before any LLM API call is made**.
5. **Grounded prompt engineering** (`prompt_engineering.py`, `time_context.py`, `context_manager.py`) — injects relevant entries from `data/college_data.json`, time context, and recent conversation turns.
6. **LLM generation with fallback** (`llm_handler.py`) — calls Groq (`llama-3.1-8b-instant`) with API key rotation (`GROQ_API_KEY_1..5`), throttling, bounded exponential backoff with jitter, and automatic fallback to Google Gemini (`gemini-2.5-flash`).
7. **Local SQLite logging** (`database.py`) — records interaction metadata locally (can be disabled via `DISABLE_DB_LOGGING=true`).

## Tech Stack

- **Runtime:** Python 3.10–3.12
- **UI & CLI:** Streamlit (`app.py`), argparse CLI (`main.py`)
- **NLP:** `scikit-learn`, `sentence-transformers`, `transformers`, `torch`
- **LLMs:** Groq API (`llama-3.1-8b-instant`), Google GenAI fallback (`gemini-2.5-flash`)
- **Storage:** SQLite (`chatbot.db`, local only)

## Repository Map

- **Application**
  - `app.py` — Streamlit chat UI with debug panel, analytics, and demo rate limiting
  - `main.py` — CLI interactive mode, model training, and log inspection
- **AI Pipeline & Guardrails**
  - `input_guardrails.py` — message length cap, control-character stripping, prompt-injection detection
  - `intent_model.py` — ensemble intent classifier (semantic + TF-IDF)
  - `intent_refiner.py` — context-aware intent refinement
  - `emotion_detector.py` & `emotional_tone_detector.py` — emotion and tone analysis
  - `scope_detector.py` — in-scope / out-of-scope gating
  - `confidence_threshold_manager.py` — dynamic clarification thresholds
  - `prompt_engineering.py` — structured grounded prompt builder
  - `llm_handler.py` — Groq primary, key rotation, bounded retries, Gemini fallback
  - `context_manager.py` & `time_context.py` — multi-turn memory and academic calendar awareness
- **Data & Persistence**
  - `data/intents.json` — labeled intent training patterns
  - `data/college_data.json` — synthetic college knowledge base for Advanced Academic Institute (AAI)
  - `data/out_of_scope_eval.json` — 25-question out-of-scope refusal test set
  - `database.py` & `view_database.py` — local SQLite logging and inspection
- **Evaluation & Testing**
  - `scripts/evaluate.py` — reproducible held-out intent & out-of-scope evaluation script
  - `tests/` — pytest unit/integration suites (`test_reliability.py`, `test_emotion_improvements.py`, `test_scope_improvements.py`, etc.) plus batch runners (`tests/enhanced_test_suite.py`, `tests/run_test_suite.py`, `tests/run_all_tests.py`)

## Quick Setup

### Local Python

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Set at least one API key in `.env`:

- `GROQ_API_KEY` (or `GROQ_API_KEY_1`, `GROQ_API_KEY_2`, ... for rotation)
- `GEMINI_API_KEY` (optional fallback)

Run the Streamlit UI:

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

### Docker (under 5 minutes)

```bash
docker build -t aai-chatbot .
docker run --rm -p 8501:8501 \
  -e GROQ_API_KEY="your_groq_key" \
  -e GEMINI_API_KEY="your_gemini_key" \
  aai-chatbot
```

Open `http://localhost:8501`. Pass `-e DISABLE_DB_LOGGING=true` to disable local SQLite logging inside the container.

### CLI Commands

```bash
# interactive chatbot
python main.py

# train intent model
python main.py --train

# inspect recent logs
python main.py --logs
python main.py --logs 50
```

## Testing

All automated `pytest` tests run **without API keys** (external Groq and Gemini calls are mocked):

```bash
pip install pytest pytest-cov pytest-timeout pytest-mock colorama
pytest --cov=. --cov-report=term-missing
```

Additional batch test scripts (for live end-to-end testing with API keys):

```bash
python tests/run_all_tests.py
python tests/enhanced_test_suite.py
python tests/run_test_suite.py
```

## Evaluation

Measured on **2026-12-19** using `python scripts/evaluate.py`.

### Methodology

- **Intent dataset:** `data/intents.json` contains 651 raw patterns across 18 intents. Patterns are deduplicated by normalized lowercase text (639 unique patterns) before splitting so no exact string appears in both sets.
- **Train/test split:** Deterministic stratified 80/20 split (`random_state=42`): **511 training** / **128 held-out test** utterances, verified **0 exact overlap**.
- **Caveats:**
  - The held-out test set is **small** (128 utterances total, 2–19 examples per intent). At n = 128, 85.94% carries a ~±6 percentage point 95% confidence interval (roughly **80%–92%**), and smaller classes have high variance.
  - Because the test set is drawn from the same template-style pattern file (`data/intents.json`) as the training set, near-duplicates across the split likely inflate the measured accuracy compared to unseen real-world user queries.

### Intent Classification Results (Held-Out Set, n = 128)

| Metric | Score |
| --- | --- |
| **Accuracy** | **85.94%** (110 / 128; ~80–92% at 95% CI) |
| **Macro F1** | **0.8559** |
| **Weighted F1** | **0.8550** |

| Intent | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `admission` | 0.7368 | 0.7368 | 0.7368 | 19 |
| `affirmation` | 0.6667 | 1.0000 | 0.8000 | 4 |
| `campus_life` | 1.0000 | 1.0000 | 1.0000 | 3 |
| `comparison` | 1.0000 | 0.7500 | 0.8571 | 4 |
| `eligibility` | 0.5000 | 0.4286 | 0.4615 | 7 |
| `exams` | 0.8750 | 0.9333 | 0.9032 | 15 |
| `faculty` | 0.8000 | 1.0000 | 0.8889 | 4 |
| `fees` | 0.9375 | 1.0000 | 0.9677 | 15 |
| `general_info` | 1.0000 | 0.5000 | 0.6667 | 4 |
| `gratitude` | 1.0000 | 1.0000 | 1.0000 | 4 |
| `greetings` | 1.0000 | 1.0000 | 1.0000 | 4 |
| `hostel` | 1.0000 | 1.0000 | 1.0000 | 5 |
| `library` | 0.8000 | 1.0000 | 0.8889 | 4 |
| `negation` | 1.0000 | 0.7500 | 0.8571 | 4 |
| `out_of_scope` | 1.0000 | 0.8000 | 0.8889 | 5 |
| `placements` | 0.8889 | 0.8889 | 0.8889 | 18 |
| `timetable` | 0.8750 | 1.0000 | 0.9333 | 7 |
| `unknown` | 1.0000 | 0.5000 | 0.6667 | 2 |

Most misclassifications (7 of 18) occur between `admission` and `eligibility`, which share overlapping phrasing (e.g., *"What's the eligibility criteria?"*, *"12th percentage requirement?"*). Run `python scripts/evaluate.py` to reproduce the full confusion matrix and error list.

### Out-of-Scope Refusal Smoke Test (n = 25)

Evaluated on [`data/out_of_scope_eval.json`](data/out_of_scope_eval.json) (21 off-topic queries across weather, cooking, entertainment, finance, coding homework, hobbies, and trivia + 4 common prompt-injection phrases):

- **Refused before LLM call:** **25 / 25** on this smoke-test set.
- **Caveat:** These 25 prompts were written alongside the scope detector as a regression smoke test; they verify the guard triggers on those examples, not a general 100% refusal rate on arbitrary adversarial inputs.

## Screenshots

Captured from a live local run of `streamlit run app.py` (no API keys configured):

- **Welcome Screen:** ![Welcome Screen](docs/screenshots/01_welcome.png)
- **Out-of-Scope Refusal** (`"Can you give me a pasta recipe?"` — rejected before any LLM call): ![Out-of-Scope Refusal](docs/screenshots/02_out_of_scope_refusal.png)
- **Missing API Key State** (`"What are the engineering tuition fees?"` — graceful message instead of a traceback): ![Missing API Key State](docs/screenshots/03_missing_api_key_state.png)

## Privacy

- **What is stored:** When interaction logging is enabled, `database.py` writes each turn to a **local** SQLite file (`chatbot.db` in the working directory): timestamp, session ID, user message, detected intent/confidence/emotion, scope flag, response text, response time, and LLM source.
- **Local only:** `chatbot.db` is excluded in `.gitignore` and is never sent to any external analytics service. (In-scope user prompts are sent to Groq or Gemini solely to generate replies.)
- **How to disable logging:** Set `DISABLE_DB_LOGGING=true` in `.env`, your shell, or Streamlit secrets.
- **How to delete logs:** Remove the local database file (`rm chatbot.db`) or call `ChatbotDatabase().clear_logs()`.

## License

MIT License — see [LICENSE](LICENSE).