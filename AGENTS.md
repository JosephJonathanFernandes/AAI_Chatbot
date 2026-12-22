# AGENTS.md

Repository instructions for **AAI_Chatbot**, a single-app Python project implementing a guided NLP + LLM assistant over a synthetic/fictional college dataset.

## Exact Commands

Install (matches `.github/workflows/ci.yml` and `Dockerfile`):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pip install pytest pytest-cov pytest-timeout pytest-mock colorama
```

Test (must pass offline with `GROQ_API_KEY`, `GROQ_API_KEY_1..5`, and `GEMINI_API_KEY` empty):
```bash
GROQ_API_KEY="" GROQ_API_KEY_1="" GROQ_API_KEY_2="" GROQ_API_KEY_3="" GROQ_API_KEY_4="" GROQ_API_KEY_5="" GEMINI_API_KEY="" pytest --cov=. --cov-report=term-missing
GROQ_API_KEY="" GROQ_API_KEY_1="" GROQ_API_KEY_2="" GROQ_API_KEY_3="" GROQ_API_KEY_4="" GROQ_API_KEY_5="" GEMINI_API_KEY="" pytest tests/test_reliability.py -v
```

Evaluate: `python scripts/evaluate.py` (held-out intent split + out-of-scope smoke test)

Run / Build:
```bash
streamlit run app.py
python main.py                  # --train | --logs 50
docker build -t aai-chatbot .
```

Lint / Typecheck: none configured in CI or root config files (`dev-requirements.txt` lists optional `black`, `flake8`, and `isort`, with no `mypy`/`pyright` config).

## Architecture Map

- **Entrypoints:** `app.py` (Streamlit UI; calls `input_guardrails.py` upfront), `main.py` (CLI; relies on downstream `scope_detector.py` + `llm_handler.py` sanitization)
- **Pipeline:** `intent_model.py` + `intent_refiner.py` -> `emotion_detector.py` + `emotional_tone_detector.py` -> `scope_detector.py` -> `confidence_threshold_manager.py` -> `prompt_engineering.py` + `context_manager.py` + `time_context.py` -> `llm_handler.py` (Groq primary, Gemini fallback) -> `database.py` (local SQLite)
- **Data & Eval:** `data/intents.json`, `data/college_data.json`, `data/out_of_scope_eval.json`, `scripts/evaluate.py`
- **Tests & Ops:** `tests/` (`pytest.ini` sets `testpaths = tests`, `pythonpath = .`), `.github/workflows/ci.yml`, `Dockerfile`
- **Non-code assets:** `Paper/` holds academic report files only.

## Critical Invariants

- All `pytest` runs must pass with `GROQ_API_KEY`, `GROQ_API_KEY_1..5`, and `GEMINI_API_KEY` empty.
- Never commit, print, or log at `INFO` level any API key, `.env`, `chatbot.db`, or real PII.
- Out-of-scope queries must return before any LLM API call (`source="scope_guard"`).
- `data/college_data.json` is synthetic/fictional ("Advanced Academic Institute", `555-1234`, `@aai.edu`). Always describe it as synthetic, never as a real college.
- Never invent metrics; report only outputs from commands you actually ran, with sample-size caveats.
- Keep `requirements.txt` resolvable across Python 3.10–3.12 and keep CPU-only `torch==2.14.1` installed explicitly before `-r requirements.txt` in `.github/workflows/ci.yml` and `Dockerfile`.

## Scoped Guidance

- Domain rules (loaded by file glob in Antigravity): `.agents/rules/`
- Reusable multi-step workflows (shared by Antigravity and OpenCode): `.agents/skills/`
