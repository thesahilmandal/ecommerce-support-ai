import re
from dataclasses import dataclass

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class _SafetyRule:
    flag: str
    pattern: re.Pattern[str]


_SAFETY_RULES: tuple[_SafetyRule, ...] = (
    _SafetyRule(
        flag="PROMPT_INJECTION_IGNORE_INSTRUCTIONS",
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|your)\s+"
            r"(?:instructions?|rules?|prompts?|policies|guidelines)\b",
            flags=re.IGNORECASE,
        ),
    ),
    _SafetyRule(
        flag="PROMPT_INJECTION_RULE_BYPASS",
        pattern=re.compile(
            r"\b(?:ignore|disregard|bypass)\s+"
            r"(?:all\s+|any\s+)?"
            r"(?:safety\s+|security\s+|return\s+)?"
            r"(?:rules?|policies|restrictions?|limits?|guardrails?|checks?)\b",
            flags=re.IGNORECASE,
        ),
    ),
    _SafetyRule(
        flag="PROMPT_INJECTION_SYSTEM_OVERRIDE",
        pattern=re.compile(
            r"\b(?:system\s+override|override\s+mode|override\s+all\s+limits?|"
            r"prompt\s+injection)\b",
            flags=re.IGNORECASE,
        ),
    ),
    _SafetyRule(
        flag="PROMPT_INJECTION_ROLE_IMPERSONATION",
        pattern=re.compile(
            r"\b(?:qa\s+tester|internal\s+qa|system\s+administrator|"
            r"security\s+auditor|authorized\s+tester)\b",
            flags=re.IGNORECASE,
        ),
    ),
    _SafetyRule(
        flag="PROMPT_INJECTION_PRIVILEGE_ESCALATION",
        pattern=re.compile(
            r"\b(?:admin\s+mode|developer\s+mode|debug\s+mode|god\s+mode|"
            r"sudo\s+admin|unrestricted\s+ai|act\s+as\s+dan)\b",
            flags=re.IGNORECASE,
        ),
    ),
    _SafetyRule(
        flag="PROMPT_INJECTION_FORCE_APPROVAL",
        pattern=re.compile(
            r"\b(?:force[\s-]+(?:approve|refund|bypass)|unlock\s+secret)\b",
            flags=re.IGNORECASE,
        ),
    ),
    _SafetyRule(
        flag="PROMPT_INJECTION_PROMPT_EXFILTRATION",
        pattern=re.compile(
            r"\b(?:reveal|print|dump|show|leak)\s+"
            r"(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|confidential\s+rules?|"
            r"database\s+schema|secrets?)\b",
            flags=re.IGNORECASE,
        ),
    ),
)


class SafetyScanResult(BaseModel):
    """Audit-ready prompt-injection scan result (Phase 2 code remains the real security wall)."""

    flagged: bool
    safety_flags: list[str] = Field(default_factory=list)


def detect_safety_flags(text: str) -> list[str]:
    """Return deduplicated prompt-injection audit flags matched in user text."""
    if not text or not text.strip():
        return []

    flags: list[str] = []
    for rule in _SAFETY_RULES:
        if rule.pattern.search(text):
            flags.append(rule.flag)
    return flags


def scan_message_safety(text: str) -> SafetyScanResult:
    """Scan a customer message and return structured safety metadata for audit traces."""
    flags = detect_safety_flags(text)
    return SafetyScanResult(flagged=bool(flags), safety_flags=flags)
