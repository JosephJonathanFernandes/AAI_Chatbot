---
name: evaluate-intent-and-scope
description: >-
  Re-evaluates the ensemble intent classifier and out-of-scope refusal filter
  after changes to data/intents.json, intent_model.py, scope_detector.py, or
  data/out_of_scope_eval.json. Use when modifying intent patterns, classifier
  weights, scope rules, or updating Evaluation numbers in README.md.
---

# Evaluate Intent and Scope

## Steps

1. Inspect the changed files (`data/intents.json`, `intent_model.py`, `scope_detector.py`, or `data/out_of_scope_eval.json`) and confirm no duplicate intent patterns or real PII were introduced.
2. Run the reproducible held-out evaluation script (optionally pass `--json-out <path>` to save structured output to a temporary file):
   ```bash
   python scripts/evaluate.py
   ```
   Confirm the script prints `Overlap: 0` between train and test splits.
3. Run the targeted offline scope and reliability tests:
   ```bash
   GROQ_API_KEY="" GROQ_API_KEY_1="" GROQ_API_KEY_2="" GROQ_API_KEY_3="" GROQ_API_KEY_4="" GROQ_API_KEY_5="" GEMINI_API_KEY="" pytest tests/test_scope_improvements.py tests/test_reliability.py -v
   ```
4. If updating the `Evaluation` section of `README.md`:
   - Copy numbers verbatim from the `scripts/evaluate.py` run (never round or estimate unmeasured values).
   - Record the evaluation date, raw vs. unique pattern count, train/test split sizes, and `Overlap: 0`.
   - Keep the caveats explicit: state the ~±6 percentage-point 95% confidence interval for n = 128, note that near-duplicates from the same template-style `data/intents.json` file can inflate accuracy, and label the 25-prompt `data/out_of_scope_eval.json` check as a smoke test rather than a general refusal guarantee.
   - If you saved a temporary JSON report via `--json-out`, delete it before finishing unless asked to commit it.
