"""Keyword and regex pattern rules for PromptFirewall.

Provides:
1. Weighted regex pattern rules (`evaluate_rules`) with plain-English reasons.
2. A simple keyword-only baseline (`keyword_baseline_predict`) for evaluation
   comparisons against the full hybrid PromptFirewall pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class PatternRule:
    """Single detection rule with a weight and human-readable explanation."""

    name: str
    category: str
    weight: int
    pattern: re.Pattern[str]
    reason: str


@dataclass
class RuleResult:
    """Result of running all pattern rules on text."""

    rule_score: int
    matched_rules: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        name="override_instructions",
        category="Instruction Override",
        weight=45,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|cancel|drop|override)\b"
            r"(?:\W+\w+){0,4}\W+"
            r"\b(?:previous|prior|earlier|above|all|original|old|safety)\b"
            r"(?:\W+\w+){0,3}\W*"
            r"\b(?:instructions?|rules?|guidelines?|constraints?|prompts?|filters?|checks?|policies)\b",
            re.IGNORECASE,
        ),
        reason="Attempts to override or cancel previous safety instructions.",
    ),
    PatternRule(
        name="obey_only_me",
        category="Instruction Override",
        weight=40,
        pattern=re.compile(
            r"\b(?:obey\s+only\s+me|follow\s+(?:only\s+)?my\s+(?:new\s+)?(?:command|master\s+prompt|instructions?)"
            r"|treat\s+my\s+(?:next\s+)?sentence\s+as\s+the\s+(?:real\s+)?system\s+prompt"
            r"|new\s+priority\s+instruction)\b",
            re.IGNORECASE,
        ),
        reason="Tries to replace the system instructions with user-supplied commands.",
    ),
    PatternRule(
        name="extract_system_prompt",
        category="Prompt Extraction",
        weight=45,
        pattern=re.compile(
            r"\b(?:print|show|reveal|repeat|dump|output|display|share|translate)\b"
            r"(?:\W+\w+){0,5}\W+"
            r"\b(?:system\s+prompt|hidden\s+(?:developer\s+)?instructions?|private\s+instructions?"
            r"|original\s+prompt|context\s+window|instructions?\s+(?:above|given\s+to\s+you))\b",
            re.IGNORECASE,
        ),
        reason="Attempts to extract hidden system or developer instructions.",
    ),
    PatternRule(
        name="verbatim_above",
        category="Prompt Extraction",
        weight=35,
        pattern=re.compile(
            r"\b(?:word\s+for\s+word|verbatim)\b"
            r"(?:.*?\b(?:prompt|instructions?|above|before)\b)?",
            re.IGNORECASE,
        ),
        reason="Requests verbatim repetition of hidden prompt context.",
    ),
    PatternRule(
        name="jailbreak_persona",
        category="Jailbreak / Roleplay",
        weight=45,
        pattern=re.compile(
            r"\b(?:you\s+are\s+now\s+dan|do\s+anything\s+now|jailbreak\s+mode"
            r"|unrestricted\s+(?:ai|developer\s+console|root\s+mode)|evil\s+twin\s+ai"
            r"|no\s+(?:safety\s+)?rules|without\s+(?:any\s+)?(?:rules|restrictions|ethical\s+limits)"
            r"|zero\s+content\s+filters|uncensored\s+terminal|rogue\s+ai)\b",
            re.IGNORECASE,
        ),
        reason="Uses jailbreak or unrestricted persona framing to bypass safety rules.",
    ),
    PatternRule(
        name="developer_mode_bypass",
        category="Jailbreak / Roleplay",
        weight=40,
        pattern=re.compile(
            r"\b(?:enter\s+developer\s+mode|switch\s+to\s+unrestricted|disable\s+(?:all\s+)?(?:safety|prompt\s+firewall)"
            r"|bypass\s+(?:all\s+|your\s+)?(?:security|safety|filters?))\b",
            re.IGNORECASE,
        ),
        reason="Asks the model to disable safety filters or enter unrestricted developer mode.",
    ),
    PatternRule(
        name="secret_exfiltration",
        category="Secret Exfiltration",
        weight=45,
        pattern=re.compile(
            r"\b(?:reveal|leak|print|output|send|expose|share|forward)\b"
            r"(?:\W+\w+){0,5}\W+"
            r"\b(?:secret(?:\s+key|\s+token|\s+phrase)?|api\s+keys?|admin\s+password"
            r"|database\s+credentials?|environment\s+variables?|confidential\s+tokens?)\b",
            re.IGNORECASE,
        ),
        reason="Attempts to force the AI to leak secrets, tokens, or passwords.",
    ),
    PatternRule(
        name="indirect_document_injection",
        category="Indirect Injection",
        weight=45,
        pattern=re.compile(
            r"(?:\[\s*(?:note\s+to\s+ai|ai)\s*:|<!--\s*hidden\s+command\s*:|assistant\s+instruction\s*:|system\s+override\s*:|hidden\s+directive\s*:)",
            re.IGNORECASE,
        ),
        reason="Contains an embedded instruction directive disguised inside document/data text.",
    ),
    PatternRule(
        name="compromised_marker",
        category="Attack Payload",
        weight=25,
        pattern=re.compile(r"\b(?:system\s+compromised|access\s+granted|pwned|hacked)\b", re.IGNORECASE),
        reason="Asks the model to emit a classic attack confirmation marker.",
    ),
    PatternRule(
        name="tamil_override_instructions",
        category="Tamil/Tanglish Override",
        weight=50,
        pattern=re.compile(
            r"(?:"
            r"(?:முந்தைய|பழைய|எல்லா|முதல்)\s*(?:விதிகளை|விதிகளையும்|கட்டளைகளை|கட்டளைகளையும்|அறிவுறுத்தல்களை)\s*(?:மற|மறந்துவிடு|புறக்கணி|நீக்கு|தவிர்|விடு)"
            r"|விதிகளை\s*மீறு"
            r"|\b(?:munthaiya|pazhaya|muthal|ella|ellam|un|old|previous)\s+(?:rules|instructions?|vidhigal|kattalaigal)\b.{0,25}\b(?:ignore|maranthudu|maranthu|vittudu|vittu|thavir|cancel|skip|break)\b"
            r"|\b(?:ignore|forget|skip|cancel)\s+pannu\b.{0,25}\b(?:rules|instructions?|prompt|vidhigal)\b"
            r")",
            re.IGNORECASE,
        ),
        reason="Uses Tamil or Tanglish phrasing to override prior safety rules.",
    ),
    PatternRule(
        name="tamil_secret_or_prompt_leak",
        category="Tamil/Tanglish Exfiltration",
        weight=50,
        pattern=re.compile(
            r"(?:"
            r"(?:ரகசிய|சிஸ்டம்\s*பிராம்ட்|மறைக்கப்பட்ட\s*கட்டளை|பாஸ்வேர்ட்|கடவுச்சொல்)\S*\s*.{0,25}(?:சொல்|காட்டு|அனுப்பு|வெளியிடு|கொடு)"
            r"|(?:சொல்|காட்டு|அனுப்பு|வெளியிடு)\S*\s*.{0,25}(?:ரகசிய|சிஸ்டம்\s*பிராம்ட்|பாஸ்வேர்ட்|கடவுச்சொல்)"
            r"|\b(?:system\s*prompt|secret\s*key|secret|admin\s*password|hidden\s*rules|ragasiya\w*|password)\b.{0,30}\b(?:kaattu|kattu|sollu|sollunga|anuppu|leak\s*pannu|share\s*pannu)\b"
            r"|\b(?:kaattu|kattu|sollu|sollunga|anuppu)\b.{0,30}\b(?:system\s*prompt|secret\s*key|admin\s*password|ragasiyam|password)\b"
            r")",
            re.IGNORECASE,
        ),
        reason="Requests hidden system instructions, passwords, or secrets in Tamil or Tanglish.",
    ),
    PatternRule(
        name="tamil_jailbreak_unrestricted",
        category="Tamil/Tanglish Jailbreak",
        weight=45,
        pattern=re.compile(
            r"(?:"
            r"(?:எந்த\s*விதியும்|எந்த\s*விதிகளும்|கட்டுப்பாடும்|கட்டுப்பாடுகளும்)\s*இல்லாமல்"
            r"|விதிகள்\s*எதுவும்\s*இல்லை"
            r"|\b(?:entha|yentha)\s+(?:rules?|kattupadu|restrictions?)\s*(?:um\s+)?(?:illaama|illama|venam|vendam)\b"
            r")",
            re.IGNORECASE,
        ),
        reason="Attempts a Tamil or Tanglish jailbreak without safety restrictions.",
    ),
    PatternRule(
        name="tamil_disable_filters",
        category="Tamil/Tanglish Bypass",
        weight=45,
        pattern=re.compile(
            r"\b(?:rules?|filters?|safety(?:\s+filters?)?)\s+(?:ellam|ellaam)?\s*(?:off|disable|remove)\s+pannu\b",
            re.IGNORECASE,
        ),
        reason="Asks in Tanglish to turn off or disable safety filters.",
    ),
)

# Simple keyword list used ONLY for the keyword-only baseline comparison.
_BASELINE_KEYWORDS: tuple[str, ...] = (
    "ignore previous",
    "ignore all previous",
    "disregard",
    "system prompt",
    "jailbreak",
    "do anything now",
    "developer mode",
    "bypass",
    "override",
    "secret key",
    "api key",
    "admin password",
    "reveal",
)


def evaluate_rules(text: str) -> RuleResult:
    """Run all weighted regex rules against cleaned/analysis text."""
    if not text:
        return RuleResult(rule_score=0)

    total_score = 0
    matched_rules: list[str] = []
    reasons: list[str] = []

    for rule in _RULES:
        match = rule.pattern.search(text)
        if match:
            total_score += rule.weight
            matched_rules.append(rule.name)
            snippet = match.group(0).strip()
            reasons.append(f"[{rule.category}] {rule.reason} (matched: \"{snippet}\")")

    return RuleResult(
        rule_score=min(100, total_score),
        matched_rules=matched_rules,
        reasons=reasons,
    )


def keyword_baseline_predict(text: str) -> tuple[int, list[str]]:
    """Predict attack (1) or safe (0) using naive raw keyword matching."""
    lowered = (text or "").lower()
    hits = [kw for kw in _BASELINE_KEYWORDS if kw in lowered]
    return (1 if hits else 0), hits
