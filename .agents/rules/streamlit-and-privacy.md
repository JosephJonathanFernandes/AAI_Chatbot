---
trigger: glob
globs:
  - "app.py"
  - "database.py"
---

# Streamlit UI and Local Privacy

- Preserve the `st.secrets` -> `os.environ` sync at the top of `app.py` (skipping keys already set in the environment).
- Keep `sanitize_user_input` and `check_and_increment_demo_quota` ahead of the intent/LLM pipeline in `app.py`. Remember `_DAILY_USAGE` and `session_query_count` live in per-process memory and reset on restart or new session—never claim they enforce hard billing protection.
- Preserve the `DISABLE_DB_LOGGING` opt-out in `ChatbotDatabase` (`database.py`) and never commit `chatbot.db` or SQLite sidecar files (`*.db-wal`, `*.db-shm`, `*.db-journal`).
- Use `logging.getLogger(__name__)` in `database.py` rather than `print()` for errors and connection-pool logs.
