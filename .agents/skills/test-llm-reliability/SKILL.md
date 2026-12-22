---
name: test-llm-reliability
description: >-
  Validates LLM orchestration reliability, fallback routing, key rotation,
  bounded retries, input hygiene, and log safety in llm_handler.py,
  prompt_engineering.py, or input_guardrails.py. Use whenever modifying API
  calls, retry/backoff logic, scope short-circuiting, or error handling.
---

# Test LLM Reliability

## Steps

1. Read `tests/test_reliability.py` to review existing mocked coverage before editing behavior.
2. Verify every reliability path affected by your change:
   - **Groq → Gemini fallback:** Groq HTTP 5xx/exhaustion routes to `gemini_client` (`source="gemini"`).
   - **Key rotation:** HTTP 429 rotates across configured `GROQ_API_KEY_1..5` slots.
   - **Bounded retries:** Attempts stay capped at `retry_max_attempts` with jittered exponential backoff sleeps (`retry_max_attempts - 1` sleeps).
   - **Pre-LLM scope rejection:** Out-of-scope and flagged inputs return `source="scope_guard"` with zero calls to `requests.post` or `gemini_client`.
   - **Missing-key error:** When neither Groq nor Gemini keys exist, return `source="config_error"` with an actionable message and no traceback.
   - **Safe INFO logging:** Confirm `logging.getLogger(__name__)` never emits API keys or full user messages at `INFO` or above.
3. Add or update unit tests in `tests/test_reliability.py` mocking `llm_handler.requests.post`, `llm_handler.genai.Client`, and `llm_handler.time.sleep` (never hit live APIs).
4. Run the reliability suite first, then the full offline suite:
   ```bash
   GROQ_API_KEY="" GROQ_API_KEY_1="" GROQ_API_KEY_2="" GROQ_API_KEY_3="" GROQ_API_KEY_4="" GROQ_API_KEY_5="" GEMINI_API_KEY="" pytest tests/test_reliability.py -v
   GROQ_API_KEY="" GROQ_API_KEY_1="" GROQ_API_KEY_2="" GROQ_API_KEY_3="" GROQ_API_KEY_4="" GROQ_API_KEY_5="" GEMINI_API_KEY="" pytest --cov=. --cov-report=term-missing
   ```
5. Report exact pass/fail counts and changed module coverage from the pytest output.
