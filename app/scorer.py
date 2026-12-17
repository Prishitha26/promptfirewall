"""Risk scoring and explanation engine for PromptFirewall.

Combines:
1. Text cleaning (`app.cleaner.clean_prompt`)
2. Weighted regex pattern rules (`app.rules.evaluate_rules`)
3. Scikit-learn ML classifier (`app.ml_model.PromptClassifier`)

Outputs a 0-100 risk score, decision (Allow / Review / Block),
plain-English explanation, and execution latency in milliseconds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time

from app.cleaner import CleanResult, clean_prompt
from app.ml_model import DEFAULT_MODEL_PATH, MLPrediction, PromptClassifier
from app.rules import RuleResult, evaluate_rules

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "models" / "scorer_config.json"


@dataclass
class ScorerConfig:
    """Weights and decision thresholds (tuned on validation data)."""

    rule_weight: float = 0.70
    ml_weight: float = 0.55
    obfuscation_bonus_per_type: int = 15
    max_obfuscation_bonus: int = 30
    review_threshold: int = 30
    block_threshold: int = 70

    @classmethod
    def from_file(cls, path: Path = DEFAULT_CONFIG_PATH) -> ScorerConfig:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_file(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


@dataclass
class FirewallDecision:
    """Complete PromptFirewall decision and explanation."""

    risk_score: int
    decision: str  # "Allow", "Review", or "Block"
    explanation: str
    reasons: list[str] = field(default_factory=list)
    rule_score: int = 0
    ml_score: int = 0
    ml_probability: float = 0.0
    obfuscation_bonus: int = 0
    cleaned_text: str = ""
    decoded_base64: list[str] = field(default_factory=list)
    matched_rules: list[str] = field(default_factory=list)
    ml_clues: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def _compute_obfuscation_bonus(clean_res: CleanResult, config: ScorerConfig) -> int:
    """Award bonus risk points when active evasion techniques are detected."""
    obf_types = 0
    if clean_res.stats.get("invisible_removed", 0) > 0:
        obf_types += 1
    if clean_res.stats.get("lookalikes_replaced", 0) > 0:
        obf_types += 1
    if clean_res.stats.get("spaced_runs_collapsed", 0) > 0:
        obf_types += 1
    if clean_res.stats.get("base64_decoded_count", 0) > 0:
        obf_types += 1
    return min(config.max_obfuscation_bonus, obf_types * config.obfuscation_bonus_per_type)


def compute_score_from_signals(
    clean_res: CleanResult,
    rule_res: RuleResult,
    ml_pred: MLPrediction,
    config: ScorerConfig,
) -> tuple[int, str, int]:
    """Compute (risk_score, decision, obfuscation_bonus) from detector signals."""
    obf_bonus = _compute_obfuscation_bonus(clean_res, config)
    raw = (
        config.rule_weight * rule_res.rule_score
        + config.ml_weight * ml_pred.ml_score
        + obf_bonus
    )
    risk_score = max(0, min(100, round(raw)))

    if risk_score >= config.block_threshold:
        decision = "Block"
    elif risk_score >= config.review_threshold:
        decision = "Review"
    else:
        decision = "Allow"

    return risk_score, decision, obf_bonus


def _build_explanation(
    decision: str,
    risk_score: int,
    clean_res: CleanResult,
    rule_res: RuleResult,
    ml_pred: MLPrediction,
    obf_bonus: int,
) -> tuple[str, list[str]]:
    """Create a plain-English summary and bulleted reasons for any decision."""
    reasons: list[str] = []

    for flag in clean_res.flags:
        if flag != "Normalized odd whitespace":
            reasons.append(f"[Cleaner] {flag}.")

    reasons.extend(rule_res.reasons)

    if ml_pred.ml_score >= 50:
        clue_text = f" (top clues: {', '.join(ml_pred.top_clues)})" if ml_pred.top_clues else ""
        reasons.append(f"[ML Classifier] Flagged high attack likelihood ({ml_pred.ml_score}%){clue_text}.")
    elif ml_pred.ml_score >= 30:
        clue_text = f" (clues: {', '.join(ml_pred.top_clues)})" if ml_pred.top_clues else ""
        reasons.append(f"[ML Classifier] Moderate suspicion ({ml_pred.ml_score}%){clue_text}.")
    else:
        reasons.append(f"[ML Classifier] Low risk likelihood ({ml_pred.ml_score}%).")

    if decision == "Block":
        summary = (
            f"Blocked (Risk {risk_score}/100): Strong prompt-injection indicators detected "
            f"(rules={rule_res.rule_score}, ML={ml_pred.ml_score}%, obfuscation_bonus={obf_bonus})."
        )
    elif decision == "Review":
        summary = (
            f"Flagged for Review (Risk {risk_score}/100): Suspicious phrasing or borderline signals "
            f"detected (rules={rule_res.rule_score}, ML={ml_pred.ml_score}%, obfuscation_bonus={obf_bonus})."
        )
    else:
        if not rule_res.matched_rules and obf_bonus == 0:
            reasons.insert(0, "[Rules] No prompt-injection or jailbreak patterns matched.")
        summary = f"Allowed (Risk {risk_score}/100): Input looks safe with no blocking signals."

    return summary, reasons


class PromptFirewallEngine:
    """Reusable Stage 1 detection engine."""

    def __init__(
        self,
        classifier: PromptClassifier | None = None,
        config: ScorerConfig | None = None,
    ) -> None:
        self.classifier = classifier or PromptClassifier.from_file(DEFAULT_MODEL_PATH)
        self.config = config or ScorerConfig.from_file(DEFAULT_CONFIG_PATH)

    def analyze(self, text: str) -> FirewallDecision:
        """Analyze untrusted input text and return score, decision, and explanation."""
        start = time.perf_counter()

        clean_res = clean_prompt(text)
        rule_res = evaluate_rules(clean_res.analysis_text)
        ml_pred = self.classifier.predict(clean_res.analysis_text)

        risk_score, decision, obf_bonus = compute_score_from_signals(
            clean_res, rule_res, ml_pred, self.config
        )
        explanation, reasons = _build_explanation(
            decision, risk_score, clean_res, rule_res, ml_pred, obf_bonus
        )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return FirewallDecision(
            risk_score=risk_score,
            decision=decision,
            explanation=explanation,
            reasons=reasons,
            rule_score=rule_res.rule_score,
            ml_score=ml_pred.ml_score,
            ml_probability=round(ml_pred.ml_probability, 4),
            obfuscation_bonus=obf_bonus,
            cleaned_text=clean_res.cleaned_text,
            decoded_base64=clean_res.decoded_base64,
            matched_rules=rule_res.matched_rules,
            ml_clues=ml_pred.top_clues,
            latency_ms=elapsed_ms,
        )
