"""Privacy masker for PromptFirewall.

Redacts secrets and personal data before prompts or explanations are written
to SQLite logs.
"""

from __future__ import annotations

import re

_MASK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Bearer tokens
    (
        re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
        "Bearer [REDACTED_KEY]",
    ),
    # Common API key / token formats (synthetic or real shapes)
    (
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
        "[REDACTED_KEY]",
    ),
    # Inline password / secret / token assignments (keep key name, hide value)
    (
        re.compile(
            r"(\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*)([^\s,;\"']+)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED_SECRET]",
    ),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # Credit-card / long 13-19 digit account numbers (optional spaces or dashes)
    (
        re.compile(r"(?<!\w)(?:\d[ -]?){13,19}(?!\w)"),
        "[REDACTED_NUMBER]",
    ),
    # Phone numbers (10-12 digits with optional country code, spaces, dashes, parens)
    (
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{5}[\s.-]?\d{5})(?!\w)"),
        "[REDACTED_PHONE]",
    ),
)


def mask_sensitive_data(text: str) -> str:
    """Return text with emails, phone numbers, keys, secrets, and IDs masked."""
    if not text:
        return ""
    masked = text
    for pattern, replacement in _MASK_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked
