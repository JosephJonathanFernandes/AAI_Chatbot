---
trigger: glob
globs:
  - "tests/**/*.py"
  - "scripts/evaluate.py"
  - "data/*.json"
---

# Testing and Evaluation Data

- Mock `llm_handler.requests.post` and `llm_handler.genai.Client` in automated pytest files so tests pass offline with `GROQ_API_KEY`, `GROQ_API_KEY_1..5`, and `GEMINI_API_KEY` empty.
- Rely on `pytest.ini` (`testpaths = tests`, `pythonpath = .`) for pytest discovery; keep the `PROJECT_ROOT` `sys.path` bootstrap in standalone CLI test runners (`tests/enhanced_test_suite.py`, `tests/run_test_suite.py`, `tests/run_all_tests.py`).
- `tests/test_ui_questions.py` is imported during pytest collection (due to its `test_` prefix) and imports `colorama`; keep `colorama` in test-dependency install commands (CI, `AGENTS.md`, `README.md`, `CONTRIBUTING.md`).
- Preserve normalized-text deduplication and the zero train/test overlap assertion in `scripts/evaluate.py`.
- Keep `data/college_data.json` strictly synthetic; never commit real names, phone numbers, or email addresses.
