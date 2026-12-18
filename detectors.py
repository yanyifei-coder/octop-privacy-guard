"""L1 rule-based sensitive data detector for the Privacy Guard plugin.

Detects high-risk secrets and PII locally with zero external dependencies:
- ``private_key``: PEM private key blocks
- ``api_key``: OpenAI, Anthropic, AWS, GitHub, Google, HuggingFace, Slack,
  Stripe, and explicit secret/token/password assignments
- ``dsn``: Database connection URLs containing credentials
- ``jwt``: Three-segment JSON Web Tokens
- ``email``: Email addresses
- ``cn_phone``: Mainland China mobile phone numbers (+86 / 0086 optional)
- ``cn_id_card``: 18-digit Chinese resident IDs (province + date + MOD 11-2)
- ``credit_card``: 13-19 digit payment card numbers (Luhn validated)
- ``private_ip``: RFC1918 private IPv4 addresses
- User-defined custom regex rules from config
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

try:
    from .config import PolicyAction, PrivacyGuardConfig
except ImportError:  # pragma: no cover - direct import in standalone tests
    from config import PolicyAction, PrivacyGuardConfig  # type: ignore[no-redef]

PLACEHOLDER_PATTERN = re.compile(r"\[\[PRIV:[A-Z0-9_]+_\d+\]\]")

_CN_ID_PROVINCES = frozenset(
    {
        "11",
        "12",
        "13",
        "14",
        "15",
        "21",
        "22",
        "23",
        "31",
        "32",
        "33",
        "34",
        "35",
        "36",
        "37",
        "41",
        "42",
        "43",
        "44",
        "45",
        "46",
        "50",
        "51",
        "52",
        "53",
        "54",
        "61",
        "62",
        "63",
        "64",
        "65",
        "71",
        "81",
        "82",
    }
)
_ID_CHECK = "10X98765432"
_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)


@dataclass(frozen=True)
class DetectionMatch:
    """Single detected sensitive span inside a text string."""

    category: str
    value: str
    start: int
    end: int
    rule_name: str
    source: Literal["rule", "local_model"] = "rule"
    rule_policy: PolicyAction | None = None
    priority: int = 50


@dataclass(frozen=True)
class _BuiltinRule:
    name: str
    category: str
    pattern: re.Pattern[str]
    priority: int
    validator: str | None = None


_BUILTIN_RULES: tuple[_BuiltinRule, ...] = (
    # ── Highest priority: multi-line private keys & credentialed DSNs ────────
    _BuiltinRule(
        name="pem_private_key",
        category="private_key",
        pattern=re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        priority=10,
    ),
    _BuiltinRule(
        name="database_dsn",
        category="dsn",
        pattern=re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps)"
            r"://[^/\s:@]+:[^/\s@]+@[^\s'\"`<>]+"
        ),
        priority=15,
    ),
    # ── Cloud / LLM / VCS API keys & tokens ──────────────────────────────────
    _BuiltinRule(
        name="openai_project_key",
        category="api_key",
        pattern=re.compile(r"sk-proj-[A-Za-z0-9_-]{20,}"),
        priority=20,
    ),
    _BuiltinRule(
        name="anthropic_api_key",
        category="api_key",
        pattern=re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
        priority=20,
    ),
    _BuiltinRule(
        name="openai_api_key",
        category="api_key",
        pattern=re.compile(r"sk-(?!proj-|ant-)[A-Za-z0-9_-]{20,}"),
        priority=22,
    ),
    _BuiltinRule(
        name="aws_access_key_id",
        category="api_key",
        pattern=re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        priority=20,
    ),
    _BuiltinRule(
        name="github_token",
        category="api_key",
        pattern=re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b"
        ),
        priority=20,
    ),
    _BuiltinRule(
        name="google_api_key",
        category="api_key",
        pattern=re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        priority=20,
    ),
    _BuiltinRule(
        name="huggingface_token",
        category="api_key",
        pattern=re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
        priority=20,
    ),
    _BuiltinRule(
        name="slack_token",
        category="api_key",
        pattern=re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
        priority=20,
    ),
    _BuiltinRule(
        name="stripe_secret_key",
        category="api_key",
        pattern=re.compile(r"\b(?:sk|rk)_live_[0-9a-zA-Z]{24,}\b"),
        priority=20,
    ),
    _BuiltinRule(
        name="jwt_token",
        category="jwt",
        pattern=re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        priority=25,
    ),
    _BuiltinRule(
        name="generic_secret_assignment",
        category="api_key",
        pattern=re.compile(
            r"""
            (?:api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|auth[_\s-]?token|client[_\s-]?secret|password|passwd)
            \s*[=:]\s*
            ['"]?
            (?P<value>[A-Za-z0-9_\-+/=.]{16,})
            ['"]?
            """,
            re.IGNORECASE | re.VERBOSE,
        ),
        priority=30,
    ),
    # ── Structured PII ───────────────────────────────────────────────────────
    _BuiltinRule(
        name="email_address",
        category="email",
        pattern=re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
        ),
        priority=40,
    ),
    _BuiltinRule(
        name="cn_resident_id",
        category="cn_id_card",
        pattern=re.compile(r"(?<![A-Za-z\d_])[1-9]\d{5}(?:19|20)\d{9}[\dXx](?![A-Za-z\d_])"),
        priority=45,
        validator="cn_id_card",
    ),
    _BuiltinRule(
        name="cn_mobile_phone",
        category="cn_phone",
        pattern=re.compile(
            r"(?<![A-Za-z\d_])(?:(?:\+86|0086)[ -]?)?"
            r"1(?:3\d|4[5-9]|5[0-35-9]|6\d|7\d|8\d|9\d)\d{8}"
            r"(?![A-Za-z\d_])"
        ),
        priority=50,
    ),
    _BuiltinRule(
        name="credit_card_number",
        category="credit_card",
        pattern=re.compile(r"(?<![A-Za-z\d_])(?:\d[ -]?){13,18}\d(?![A-Za-z\d_])"),
        priority=55,
        validator="luhn",
    ),
    _BuiltinRule(
        name="private_ipv4",
        category="private_ip",
        pattern=re.compile(
            r"(?<![.\d])"
            r"(?:10\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"|172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"|192\.168\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d))"
            r"(?![.\d])"
        ),
        priority=60,
    ),
)


def is_valid_cn_id_card(value: str) -> bool:
    """Validate 18-char Chinese resident ID (province, birth date, MOD 11-2)."""
    if len(value) != 18 or value[:2] not in _CN_ID_PROVINCES:
        return False
    if not value[:17].isdigit():
        return False
    try:
        date(int(value[6:10]), int(value[10:12]), int(value[12:14]))
    except ValueError:
        return False
    if value[14:17] == "000":
        return False
    checksum = sum(int(d) * w for d, w in zip(value[:17], _ID_WEIGHTS, strict=True))
    return value[-1].upper() == _ID_CHECK[checksum % 11]


def is_valid_luhn(value: str) -> bool:
    """Validate payment card number using the Luhn checksum."""
    digits = [int(ch) for ch in value if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    # Reject trivial repeated-digit strings like 0000000000000000.
    if len(set(digits)) == 1:
        return False
    total = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _validate(validator: str | None, value: str) -> bool:
    if validator is None:
        return True
    if validator == "cn_id_card":
        return is_valid_cn_id_card(value)
    if validator == "luhn":
        return is_valid_luhn(value)
    return True


def _overlaps_any(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < prev_end and end > prev_start for prev_start, prev_end in spans)


def resolve_overlaps(matches: list[DetectionMatch]) -> list[DetectionMatch]:
    """Resolve overlapping spans by priority (lower wins), then longer span, then left-most."""
    if not matches:
        return []
    ordered = sorted(matches, key=lambda m: (m.priority, -(m.end - m.start), m.start))
    accepted: list[DetectionMatch] = []
    occupied: list[tuple[int, int]] = []
    for match in ordered:
        if _overlaps_any(match.start, match.end, occupied):
            continue
        accepted.append(match)
        occupied.append((match.start, match.end))
    accepted.sort(key=lambda m: m.start)
    return accepted


def detect_rules(text: str, config: PrivacyGuardConfig) -> list[DetectionMatch]:
    """Run all enabled built-in and custom regex rules against ``text``."""
    if not text:
        return []

    placeholder_spans = [(m.start(), m.end()) for m in PLACEHOLDER_PATTERN.finditer(text)]
    candidates: list[DetectionMatch] = []

    for rule in _BUILTIN_RULES:
        if config.policy_for(rule.category) == "ignore":
            continue
        for m in rule.pattern.finditer(text):
            if "value" in m.groupdict() and m.group("value") is not None:
                start, end = m.span("value")
                value = m.group("value")
            else:
                start, end = m.span()
                value = m.group(0)
            if not value:
                continue
            if _overlaps_any(start, end, placeholder_spans):
                continue
            if not _validate(rule.validator, value):
                continue
            if config.is_allowlisted(value):
                continue
            candidates.append(
                DetectionMatch(
                    category=rule.category,
                    value=value,
                    start=start,
                    end=end,
                    rule_name=rule.name,
                    source="rule",
                    rule_policy=None,
                    priority=rule.priority,
                )
            )

    for custom in config.custom_rules:
        if not custom.enabled:
            continue
        if config.policy_for(custom.category, rule_policy=custom.policy) == "ignore":
            continue
        for m in custom.pattern.finditer(text):
            if "value" in m.groupdict() and m.group("value") is not None:
                start, end = m.span("value")
                value = m.group("value")
            else:
                start, end = m.span()
                value = m.group(0)
            if not value:
                continue
            if _overlaps_any(start, end, placeholder_spans):
                continue
            if config.is_allowlisted(value):
                continue
            candidates.append(
                DetectionMatch(
                    category=custom.category,
                    value=value,
                    start=start,
                    end=end,
                    rule_name=custom.name,
                    source="rule",
                    rule_policy=custom.policy,
                    priority=18,  # Custom rules take precedence over generic built-in rules
                )
            )

    return resolve_overlaps(candidates)
