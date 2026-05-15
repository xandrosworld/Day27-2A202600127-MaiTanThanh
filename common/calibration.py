"""Small confidence calibration helpers for the lab demo PRs.

Different models report confidence differently. The graph still routes by
confidence, but this helper nudges overconfident reviews down when the diff
contains concrete risk signals a senior reviewer would not auto-approve.
"""

from __future__ import annotations

from common.schemas import PRAnalysis


HIGH_RISK_TERMS = (
    "md5",
    "hashlib.md5",
    "password",
    "plaintext",
    "plain text",
    "token",
    "sql injection",
    "cursor.execute",
    "hard-coded",
    "hardcoded",
    "user_id",
    "auth",
    "login",
    "sync_url",
)

MEDIUM_RISK_TERMS = (
    "migration",
    "schema",
    "database",
    "model",
    "priority",
    "backward compatibility",
    "test",
)


def calibrate_analysis(analysis: PRAnalysis, diff: str, files: list[str] | None = None) -> PRAnalysis:
    """Cap confidence when the diff carries obvious review risk.

    This keeps demos stable across LLM providers without hard-coding PR numbers.
    """
    comments_text = " ".join(
        f"{comment.severity} {comment.file} {comment.body}" for comment in analysis.comments
    )
    text = " ".join([
        diff,
        " ".join(files or []),
        analysis.summary,
        " ".join(analysis.risk_factors),
        comments_text,
    ]).lower()

    high_hits = [term for term in HIGH_RISK_TERMS if term in text]
    medium_hits = [term for term in MEDIUM_RISK_TERMS if term in text]
    has_blocker = any(comment.severity == "blocker" for comment in analysis.comments)

    updates: dict = {}
    risk_factors = list(analysis.risk_factors)
    questions = list(analysis.escalation_questions)

    if has_blocker or len(high_hits) >= 2:
        updates["confidence"] = min(analysis.confidence, 0.55)
        risk = "Security-sensitive or high-risk implementation details need human context"
        if risk not in risk_factors:
            risk_factors.append(risk)
        if not questions:
            questions.extend([
                "Which security assumptions are expected for the auth/storage changes in this PR?",
                "Are the password, token, and SQL-handling choices intended for production?",
                "What tests or threat-model checks cover these new paths?",
            ])
    elif len(medium_hits) >= 2:
        updates["confidence"] = min(analysis.confidence, 0.68)
        risk = "Schema or data-shape change should be confirmed by a human reviewer"
        if risk not in risk_factors:
            risk_factors.append(risk)

    if risk_factors != analysis.risk_factors:
        updates["risk_factors"] = risk_factors
    if questions != analysis.escalation_questions:
        updates["escalation_questions"] = questions

    if updates:
        return analysis.model_copy(update=updates)
    return analysis
