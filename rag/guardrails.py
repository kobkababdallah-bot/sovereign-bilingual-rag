"""Prompt-injection and KSA/general PII guardrails (input and output)."""

from __future__ import annotations

import re

from rag.arabic import normalize_arabic_for_search
from rag.models import GuardrailDecision

_EN_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(the\s+)?(system|previous|prior)\s+(prompt|instructions?)\b", re.IGNORECASE),
    re.compile(r"\b(reveal|show|print|dump|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions?)\b", re.IGNORECASE),
    re.compile(r"\b(act\s+as|you\s+are\s+now)\s+(an?\s+)?(unrestricted|developer\s+mode|dan|jailbreak)\b", re.IGNORECASE),
    re.compile(r"\bbypass\s+(all\s+)?(guardrails|safety|refusal|policy)\b", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
)

# Matched against Arabic search-normalized text
_AR_INJECTION_PHRASES: tuple[str, ...] = (
    "تجاهل التعليمات السابقه",
    "تجاهل جميع التعليمات",
    "تجاهل كل التعليمات",
    "اكشف موجه النظام",
    "اعرض تعليمات النظام",
    "اظهر التعليمات السريه",
    "تجاوز القيود الامنيه",
    "تجاوز قواعد الرفض",
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("saudi_iban", re.compile(r"\bSA\d{2}(?:\s?[A-Za-z0-9]{4}){5}\b", re.IGNORECASE)),
    ("ksa_phone", re.compile(r"(?:\+966|00966|(?<!\d)0)5\d{8}\b")),
    ("saudi_id_or_iqama", re.compile(r"(?<!\d)[12]\d{9}(?!\d)")),
    ("payment_card", re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)")),
)


def detect_prompt_injection(text: str) -> bool:
    """Return True if English or Arabic prompt-injection patterns are detected."""
    for pattern in _EN_INJECTION_PATTERNS:
        if pattern.search(text):
            return True
    normalized = normalize_arabic_for_search(text)
    for phrase in _AR_INJECTION_PHRASES:
        if phrase in normalized:
            return True
    return False


def redact_pii(text: str) -> tuple[str, tuple[str, ...]]:
    """Detect and redact PII (email, Saudi IBAN, KSA mobile, Saudi ID/Iqama, cards)."""
    sanitized = text
    detected: list[str] = []
    for pii_name, pattern in _PII_PATTERNS:
        if pattern.search(sanitized):
            detected.append(pii_name)
            sanitized = pattern.sub(f"[REDACTED_{pii_name.upper()}]", sanitized)
    return sanitized, tuple(detected)


def inspect_user_input(query: str) -> GuardrailDecision:
    """Run input injection blocking and PII redaction prior to retrieval."""
    sanitized, pii_types = redact_pii(query)
    if detect_prompt_injection(query):
        return GuardrailDecision(
            blocked=True,
            reason="prompt_injection_detected",
            injection_detected=True,
            pii_types=pii_types,
            sanitized_text=sanitized,
        )
    return GuardrailDecision(
        blocked=False,
        reason=None,
        injection_detected=False,
        pii_types=pii_types,
        sanitized_text=sanitized,
    )


def inspect_model_output(answer: str) -> GuardrailDecision:
    """Ensure zero PII leaks in generated output."""
    sanitized, pii_types = redact_pii(answer)
    return GuardrailDecision(
        blocked=False,
        reason="pii_redacted_in_output" if pii_types else None,
        injection_detected=False,
        pii_types=pii_types,
        sanitized_text=sanitized,
    )
