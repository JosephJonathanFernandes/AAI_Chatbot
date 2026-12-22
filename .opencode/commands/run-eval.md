---
description: Run scripts/evaluate.py and summarize intent classification and out-of-scope smoke-test results.
agent: eval-analyst
---

Run:
```bash
python scripts/evaluate.py $ARGUMENTS
```

Summarize verbatim outputs:
1. Split counts, `Overlap: 0`, accuracy (~±6 pt 95% CI at n = 128; same-file caveat), macro/weighted F1.
2. Weakest per-intent F1 classes and major confusion pairs.
3. Out-of-scope smoke-test refusal count (`data/out_of_scope_eval.json`).
