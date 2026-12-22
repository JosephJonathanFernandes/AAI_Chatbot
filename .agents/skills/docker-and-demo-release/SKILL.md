---
name: docker-and-demo-release
description: >-
  Verifies dependency pins, CPU-only PyTorch installs, Docker builds, secret
  hygiene, and Streamlit Community Cloud readiness. Use when modifying
  requirements.txt, Dockerfile, .dockerignore, .github/workflows/ci.yml, or
  preparing a demo/release.
---

# Docker and Demo Release

## Steps

1. Confirm `requirements.txt` uses pinned versions compatible with Python 3.10, 3.11, and 3.12 (if `uv` is available, check resolution with `uv pip compile --python-version <3.10|3.11|3.12> requirements.txt -o /dev/null`).
2. Confirm both `.github/workflows/ci.yml` and `Dockerfile` install CPU-only PyTorch explicitly **before** `-r requirements.txt`:
   ```bash
   pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
   pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
   ```
   (Keep the `torch` version aligned with `requirements.txt`.)
3. Verify every third-party import in `tests/*.py` (including `colorama` for `tests/test_ui_questions.py`) is covered by `requirements.txt` plus the test-dependency install line in `.github/workflows/ci.yml`.
4. Build the container image and confirm a clean exit:
   ```bash
   docker build -t aai-chatbot .
   ```
5. Verify no secrets or runtime artifacts are tracked in git:
   ```bash
   git ls-files | grep -E '\.(db|sqlite|sqlite3|log|env|pkl|model|pth|h5|joblib)$' || echo "Clean"
   ```
   If `gitleaks` is installed, also run `gitleaks git --redact --no-banner`.
6. Before merging a PR, verify `gh pr checks` is green across Python 3.10, 3.11, and 3.12.
7. For Streamlit Community Cloud deployment readiness, verify in `app.py`:
   - `st.secrets` values are synced into `os.environ` only when not already set.
   - `DAILY_QUERY_LIMIT` and `SESSION_QUERY_LIMIT` defaults are configured; remind the user that these counters live in per-process memory (resetting on restart and per new session) and provider-side spending/usage limits must be set in the Groq and Gemini dashboards.
   - `README.md` only links a live demo URL after the user actually deploys it.
