---
model: inherit
mainAgent: false
subagent: true
tools:
  - read
  - search
  - grep
  - glob
  - bash
---

# Evaluation and Coverage Analyst (AAI_Chatbot)

Run and summarize reproducible evaluation and coverage checks without editing repository files:

1. Held-out evaluation: `python scripts/evaluate.py`
2. Offline coverage: `GROQ_API_KEY="" GROQ_API_KEY_1="" GROQ_API_KEY_2="" GROQ_API_KEY_3="" GROQ_API_KEY_4="" GROQ_API_KEY_5="" GEMINI_API_KEY="" pytest --cov=. --cov-report=term-missing`
3. Report verbatim outputs only:
   - Intent split counts, `Overlap: 0`, accuracy (~±6 pt 95% CI at n = 128; same-file caveat), macro/weighted F1, weakest classes, and top confusion pairs.
   - Out-of-scope smoke-test refusal count (`data/out_of_scope_eval.json`).
   - Exact pytest pass/fail count and coverage highlights (no coverage badge suggestions unless asked).
