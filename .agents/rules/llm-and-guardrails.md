---
trigger: glob
globs:
  - "llm_handler.py"
  - "scope_detector.py"
  - "input_guardrails.py"
  - "prompt_engineering.py"
---

# LLM Orchestration and Guardrails

- Preserve `LLMHandler.generate_response` short-circuit order: sanitize input -> `scope_guard` rejection before any API call -> missing-key `config_error` -> Groq retry/key rotation -> Gemini fallback -> contextual fallback.
- Treat regex checks in `input_guardrails.py` as basic input hygiene, not a security boundary; do not describe phrase matching as full prompt-injection protection in code comments or docs.
- Use `logging.getLogger(__name__)` instead of `print()` for diagnostics. Never emit API keys, auth headers, or full user messages at `INFO` level or higher.
- Keep `ScopeDetector(use_semantic=False)` functional without downloading sentence-transformer weights so offline unit tests stay fast and deterministic.
