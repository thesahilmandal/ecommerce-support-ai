import re
from typing import Any

REDACTED_EMAIL = "[REDACTED_EMAIL]"
REDACTED_PHONE = "[REDACTED_PHONE]"
REDACTED_ADDRESS = "[REDACTED_ADDRESS]"

# 1. Email addresses (run first so digits inside emails aren't half-masked as phones)
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# 2. Indian mobile numbers: +91-9876543210, +91 98765 43210, 09876543210, 98765-43210, etc.
_INDIAN_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:(?:\+?91|0)[\s-]?)?"
    r"[6-9](?:\d{4}[\s-]?\d{5}|\d{2}[\s-]?\d{3}[\s-]?\d{4})(?!\w)"
)

# 3a. Residential unit/sector prefixes requiring at least one digit (avoids "on the floor")
_UNIT_ADDRESS_PATTERN = re.compile(
    r"(?i)\b(?:flat|apt|apartment|house\s*no\.?|h\.?\s*no\.?|door\s*no\.?|"
    r"plot(?:\s*no\.?)?|sector|tower|block)\s*(?:no\.?\s*|#\s*)?"
    r"(?=[a-z0-9/-]*\d)[a-z0-9/-]+"
)

# 3b. Numbered street/road/locality identifiers (e.g., "42/B MG Road", "14 Indiranagar 2nd Cross")
_STREET_ADDRESS_PATTERN = re.compile(
    r"(?i)\b\d{1,5}[a-z]?(?:/\d{1,4}[a-z]?)?\s*,?\s*"
    r"(?:[a-z0-9.'-]+\s+){0,3}"
    r"(?:road|rd\.?|street|st\.?|lane|ln\.?|avenue|ave\.?|"
    r"marg|nagar|colony|cross|main|salai|enclave|vihar|layout)\b"
)

# 3c. Explicit Indian PIN / postal codes (e.g., "PIN 560038", "pincode: 110001")
_PIN_CODE_PATTERN = re.compile(
    r"(?i)\b(?:pin(?:\s*code)?|postal\s*code)\s*[:\-]?\s*[1-9]\d{5}\b"
)


def mask_pii_text(text: str) -> str:
    """Redact emails, Indian mobile numbers, and street-level identifiers from text."""
    if not text:
        return text

    masked = _EMAIL_PATTERN.sub(REDACTED_EMAIL, text)
    masked = _INDIAN_PHONE_PATTERN.sub(REDACTED_PHONE, masked)
    masked = _UNIT_ADDRESS_PATTERN.sub(REDACTED_ADDRESS, masked)
    masked = _STREET_ADDRESS_PATTERN.sub(REDACTED_ADDRESS, masked)
    masked = _PIN_CODE_PATTERN.sub(REDACTED_ADDRESS, masked)
    return masked


def mask_pii_in_data(data: Any) -> Any:
    """Recursively mask PII in strings inside dicts, lists, and tuples without mutating input."""
    if isinstance(data, str):
        return mask_pii_text(data)
    if isinstance(data, dict):
        return {key: mask_pii_in_data(value) for key, value in data.items()}
    if isinstance(data, list):
        return [mask_pii_in_data(item) for item in data]
    if isinstance(data, tuple):
        return tuple(mask_pii_in_data(item) for item in data)
    return data
