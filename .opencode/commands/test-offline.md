---
description: Run pytest offline with empty API keys (defaults to full suite with coverage).
---

Run the test suite offline with all LLM API keys cleared.

If `$ARGUMENTS` is provided, run:
```bash
GROQ_API_KEY="" GROQ_API_KEY_1="" GROQ_API_KEY_2="" GROQ_API_KEY_3="" GROQ_API_KEY_4="" GROQ_API_KEY_5="" GEMINI_API_KEY="" pytest $ARGUMENTS
```

If `$ARGUMENTS` is empty, run:
```bash
GROQ_API_KEY="" GROQ_API_KEY_1="" GROQ_API_KEY_2="" GROQ_API_KEY_3="" GROQ_API_KEY_4="" GROQ_API_KEY_5="" GEMINI_API_KEY="" pytest --cov=. --cov-report=term-missing
```

Summarize exact passed/failed/error counts, execution duration, and coverage highlights (or failing tracebacks if any). Do not modify files.
