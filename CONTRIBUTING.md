# Contributing to AAI_Chatbot

Contributions are welcome! Please keep changes focused, well-tested, and free of secrets.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pytest pytest-cov pytest-timeout pytest-mock colorama
cp .env.example .env
```

## Running Tests & Evaluation

All automated tests must pass **without API keys**:

```bash
pytest --cov=. --cov-report=term-missing
python scripts/evaluate.py
```

## Pull Request Guidelines

1. Branch from `main` using a descriptive branch name.
2. Never commit `.env`, API keys, SQLite database files (`chatbot.db`), or personal data.
3. Add or update unit tests in `tests/` for any behavior change (mock external Groq/Gemini calls).
4. Keep README documentation and evaluation metrics grounded in commands you actually ran.
