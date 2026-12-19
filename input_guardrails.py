"""
Input sanitization and basic prompt-injection guardrails.
"""

import re
import unicodedata
from typing import Dict, Tuple

MAX_MESSAGE_LENGTH = 1000

PROMPT_INJECTION_PATTERNS = [
    r"\bignore\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules|directions)\b",
    r"\bdisregard\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules)\b",
    r"\bforget\s+(all\s+)?(previous|prior|your)\s+(instructions|prompts|rules)\b",
    r"\boverride\s+(your\s+)?(instructions|rules|system\s+prompt|guardrails)\b",
    r"\byou\s+are\s+now\s+(a|an|no\s+longer)\b",
    r"\bact\s+as\s+(a|an)\s+(?!college\s+assistant)",
    r"\bpretend\s+(you\s+are|to\s+be)\b",
    r"\b(reveal|show|print|output)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+key)\b",
    r"\bjailbreak\b",
    r"\bDAN\s+mode\b",
]

_PROMPT_INJECTION_RE = re.compile("|".join(PROMPT_INJECTION_PATTERNS), re.IGNORECASE)


def strip_control_characters(text: str) -> str:
    """Remove ASCII and Unicode control characters while preserving normal whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned_chars = []
    for ch in text:
        if ch in ("\n", "\r", "\t"):
            cleaned_chars.append(" ")
        elif unicodedata.category(ch).startswith("C"):
            continue
        else:
            cleaned_chars.append(ch)
    return re.sub(r"\s+", " ", "".join(cleaned_chars)).strip()


def detect_prompt_injection(text: str) -> bool:
    """Return True if the input matches common prompt-injection override phrases."""
    if not text or not isinstance(text, str):
        return False
    return bool(_PROMPT_INJECTION_RE.search(text))


def sanitize_user_input(
    text: str, max_length: int = MAX_MESSAGE_LENGTH
) -> Tuple[str, Dict[str, object]]:
    """
    Sanitize user input by stripping control characters and enforcing max length.

    Returns:
        Tuple[str, Dict]: (sanitized_text, metadata)
    """
    if not isinstance(text, str):
        return "", {
            "was_truncated": False,
            "had_control_chars": False,
            "prompt_injection_detected": False,
            "original_length": 0,
        }

    original_length = len(text)
    cleaned = strip_control_characters(text)
    had_control_chars = cleaned != re.sub(r"\s+", " ", text).strip()

    was_truncated = False
    if max_length > 0 and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()
        was_truncated = True

    prompt_injection_detected = detect_prompt_injection(cleaned)

    return cleaned, {
        "was_truncated": was_truncated,
        "had_control_chars": had_control_chars,
        "prompt_injection_detected": prompt_injection_detected,
        "original_length": original_length,
    }
