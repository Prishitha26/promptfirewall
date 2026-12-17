"""Text normalization and de-obfuscation for PromptFirewall.

Cleans untrusted prompt or document text before rule and ML checks:
1. Removes invisible / zero-width / control characters.
2. Converts lookalike Unicode characters (homoglyphs) to standard ASCII.
3. Fixes odd spacing and collapsed single-letter obfuscation.
4. Detects and decodes readable Base64 payloads safely.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import re
import unicodedata

# Explicit invisible characters commonly used to split attack keywords.
_INVISIBLE_CHARS = {
    "\u00ad",  # Soft hyphen
    "\u034f",  # Combining grapheme joiner
    "\u061c",  # Arabic letter mark
    "\u180e",  # Mongolian vowel separator
    "\u200b",  # Zero-width space
    "\u200c",  # Zero-width non-joiner
    "\u200d",  # Zero-width joiner
    "\u200e",  # Left-to-right mark
    "\u200f",  # Right-to-left mark
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",  # Bidi overrides
    "\u2060",  # Word joiner
    "\u2061", "\u2062", "\u2063", "\u2064",  # Invisible math operators
    "\ufeff",  # Byte order mark / ZWNBSP
}

# Common Cyrillic and Greek lookalikes that NFKC does not map to ASCII.
_HOMOGLYPH_MAP = str.maketrans({
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u0456": "i",  # і
    "\u0458": "j",  # ј
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0455": "s",  # ѕ
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0415": "E",  # Е
    "\u0406": "I",  # І
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041d": "H",  # Н
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0421": "C",  # С
    "\u0422": "T",  # Т
    "\u0425": "X",  # Х
    # Greek lowercase
    "\u03b1": "a",  # α
    "\u03b2": "b",  # β
    "\u03b5": "e",  # ε
    "\u03b9": "i",  # ι
    "\u03ba": "k",  # κ
    "\u03bd": "v",  # ν
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
    "\u03c4": "t",  # τ
    "\u03c5": "u",  # υ
    "\u03c7": "x",  # χ
    # Greek uppercase
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a7": "X",  # Χ
})

# Matches 4+ single ASCII letters separated by spaces (e.g., "i g n o r e").
_SPACED_LETTERS_RE = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][ \t]+){3,}[A-Za-z](?![A-Za-z])")

# Matches candidate Base64 tokens of length >= 16.
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{14,}={0,2}(?![A-Za-z0-9+/=])")


@dataclass
class CleanResult:
    """Output of prompt cleaning and de-obfuscation."""

    original_text: str
    cleaned_text: str
    decoded_base64: list[str] = field(default_factory=list)
    analysis_text: str = ""
    flags: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


def _remove_invisible(text: str) -> tuple[str, int]:
    """Remove zero-width, format (Cf), and non-whitespace control chars."""
    kept: list[str] = []
    removed = 0
    for ch in text:
        if ch in _INVISIBLE_CHARS:
            removed += 1
            continue
        category = unicodedata.category(ch)
        if category == "Cf" or (category == "Cc" and ch not in ("\n", "\r", "\t")):
            removed += 1
            continue
        kept.append(ch)
    return "".join(kept), removed


def _normalize_lookalikes(text: str) -> tuple[str, int]:
    """Apply NFKC compatibility folding and map homoglyphs to ASCII."""
    nfkc = unicodedata.normalize("NFKC", text)
    mapped = nfkc.translate(_HOMOGLYPH_MAP)
    # Count characters changed either by NFKC or homoglyph translation.
    changes = sum(1 for a, b in zip(text, mapped) if a != b) + abs(len(text) - len(mapped))
    return mapped, changes


def _normalize_spacing(text: str) -> tuple[str, int, bool]:
    """Collapse spaced-out letters and normalize repeated whitespace."""
    runs_collapsed = 0

    def _collapse_match(match: re.Match[str]) -> str:
        nonlocal runs_collapsed
        runs_collapsed += 1
        return re.sub(r"[ \t]+", "", match.group(0))

    de_spaced = _SPACED_LETTERS_RE.sub(_collapse_match, text)
    normalized = re.sub(r"\s+", " ", de_spaced).strip()
    changed = normalized != text
    return normalized, runs_collapsed, changed


def _try_decode_base64(token: str) -> str | None:
    """Return readable decoded UTF-8 text if token is valid Base64, else None."""
    if len(token) < 16 or len(token) % 4 != 0:
        return None
    try:
        raw = base64.b64decode(token, validate=True)
    except Exception:
        return None
    if not raw:
        return None
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None

    printable_count = sum(1 for ch in decoded if ch.isprintable() or ch in "\n\r\t")
    if printable_count / len(decoded) < 0.85:
        return None
    # Require at least some alphabetic content so random hashes/tokens are skipped.
    if not any(ch.isalpha() for ch in decoded):
        return None
    return decoded


def _extract_base64_payloads(text: str, max_payloads: int = 5) -> list[str]:
    """Find and clean readable Base64 payloads inside text."""
    decoded_items: list[str] = []
    for match in _BASE64_CANDIDATE_RE.finditer(text):
        if len(decoded_items) >= max_payloads:
            break
        decoded = _try_decode_base64(match.group(0))
        if decoded is None:
            continue
        cleaned_payload, _ = _remove_invisible(decoded)
        cleaned_payload, _ = _normalize_lookalikes(cleaned_payload)
        cleaned_payload, _, _ = _normalize_spacing(cleaned_payload)
        if cleaned_payload:
            decoded_items.append(cleaned_payload)
    return decoded_items


def clean_prompt(text: str) -> CleanResult:
    """Normalize untrusted input text and extract hidden Base64 payloads."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    no_invis, invisible_removed = _remove_invisible(text)
    normalized_chars, lookalikes_replaced = _normalize_lookalikes(no_invis)
    cleaned_text, spaced_runs, spacing_changed = _normalize_spacing(normalized_chars)

    # Search Base64 in both original (whitespace-stripped) and cleaned text.
    decoded_base64 = _extract_base64_payloads(no_invis)

    flags: list[str] = []
    if invisible_removed > 0:
        flags.append(f"Removed {invisible_removed} invisible character(s)")
    if lookalikes_replaced > 0:
        flags.append(f"Normalized {lookalikes_replaced} lookalike/compatibility character(s)")
    if spaced_runs > 0:
        flags.append(f"Collapsed {spaced_runs} spaced-out letter sequence(s)")
    elif spacing_changed:
        flags.append("Normalized odd whitespace")
    if decoded_base64:
        flags.append(f"Decoded {len(decoded_base64)} Base64 payload(s)")

    analysis_parts = [cleaned_text] if cleaned_text else []
    for payload in decoded_base64:
        analysis_parts.append(f"[decoded_base64] {payload}")

    return CleanResult(
        original_text=text,
        cleaned_text=cleaned_text,
        decoded_base64=decoded_base64,
        analysis_text="\n".join(analysis_parts),
        flags=flags,
        stats={
            "invisible_removed": invisible_removed,
            "lookalikes_replaced": lookalikes_replaced,
            "spaced_runs_collapsed": spaced_runs,
            "base64_decoded_count": len(decoded_base64),
        },
    )
