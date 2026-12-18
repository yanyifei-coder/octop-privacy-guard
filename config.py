"""Configuration loader for the Privacy Guard Octop hook plugin.

Supports a YAML config file (default ``~/.octop/privacy-guard.yaml``, overrideable
via ``OCTOP_PRIVACY_CONFIG``) with automatic mtime-based hot reload, plus
environment variable overrides for container / K8s deployments.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

logger = logging.getLogger("octop.plugins.privacy_guard")

PolicyAction = Literal["redact", "block", "warn", "ignore"]
VALID_POLICIES: frozenset[str] = frozenset({"redact", "block", "warn", "ignore"})
DEFAULT_CONFIG_PATH = Path.home() / ".octop" / "privacy-guard.yaml"

DEFAULT_LOCAL_MODEL_CATEGORIES: tuple[str, ...] = (
    "person_name",
    "address",
    "org_name",
)

# By default exclude generic `url` from AstrLink Guard to avoid masking benign docs links;
# users can enable `url` explicitly in YAML if desired.
DEFAULT_ASTRLINK_GUARD_ENTITIES: tuple[str, ...] = (
    "email",
    "phone",
    "account",
    "payment_card",
    "ip_address",
    "common_secret",
    "private_address",
    "private_date",
    "private_person",
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int = 1, maximum: int = 100_000) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _env_float(name: str, default: float, *, minimum: float = 0.2, maximum: float = 120.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _normalize_policy(raw: Any, fallback: PolicyAction) -> PolicyAction:
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in VALID_POLICIES:
            return val  # type: ignore[return-value]
    return fallback


def _as_bool(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in {"1", "true", "yes", "on"}:
            return True
        if val in {"0", "false", "no", "off"}:
            return False
    return default


def _as_int(raw: Any, default: int, *, minimum: int = 1, maximum: int = 100_000) -> int:
    if isinstance(raw, bool):
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, val))


def _as_float(raw: Any, default: float, *, minimum: float = 0.2, maximum: float = 120.0) -> float:
    if isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, val))


@dataclass(frozen=True)
class CustomRuleConfig:
    """User-defined regex rule."""

    name: str
    category: str
    pattern: re.Pattern[str]
    policy: PolicyAction | None = None
    enabled: bool = True


@dataclass(frozen=True)
class AstrLinkGuardConfig:
    """Optional native AstrLink Guard ONNX detector (``QuantumNous/astrlink-guard``)."""

    enabled: bool = False
    model_dir: str | None = None
    repo_id: str = "QuantumNous/astrlink-guard"
    variant: str = "int8"
    local_files_only: bool = False
    min_confidence: float = 0.65
    entities: tuple[str, ...] = DEFAULT_ASTRLINK_GUARD_ENTITIES
    fail_open: bool = True
    window: int = 512
    stride: int = 128


@dataclass(frozen=True)
class LocalModelConfig:
    """Optional L2 local privacy model settings (AstrLink Guard style)."""

    enabled: bool = False
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen2.5:1.5b"
    api_key: str = "ollama"
    timeout_seconds: float = 2.0
    categories: tuple[str, ...] = DEFAULT_LOCAL_MODEL_CATEGORIES
    fail_open: bool = True
    max_chars: int = 4000


@dataclass(frozen=True)
class PrivacyGuardConfig:
    """Runtime configuration for Privacy Guard."""

    enabled: bool = True
    default_policy: PolicyAction = "redact"
    category_policies: dict[str, PolicyAction] = field(default_factory=dict)
    disabled_categories: frozenset[str] = field(default_factory=frozenset)
    allowlist_exact: frozenset[str] = field(default_factory=frozenset)
    allowlist_patterns: tuple[re.Pattern[str], ...] = ()
    custom_rules: tuple[CustomRuleConfig, ...] = ()
    restore_in_response: bool = True
    restore_in_tool_calls: bool = True
    scan_system_message: bool = False
    inject_placeholder_hint: bool = True
    max_sessions: int = 512
    max_entries_per_session: int = 500
    audit_log_path: str | None = None
    astrlink_guard: AstrLinkGuardConfig = field(default_factory=AstrLinkGuardConfig)
    local_model: LocalModelConfig = field(default_factory=LocalModelConfig)

    def policy_for(
        self,
        category: str,
        *,
        rule_policy: PolicyAction | None = None,
    ) -> PolicyAction:
        """Resolve effective policy for a detected category."""
        cat = category.strip().lower()
        if cat in self.disabled_categories:
            return "ignore"
        if rule_policy is not None:
            return rule_policy
        if cat in self.category_policies:
            return self.category_policies[cat]
        return self.default_policy

    def is_allowlisted(self, value: str) -> bool:
        """Return True if ``value`` matches exact or regex allowlist."""
        if value in self.allowlist_exact:
            return True
        return any(pat.search(value) is not None for pat in self.allowlist_patterns)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PrivacyGuardConfig:
        """Parse a YAML dictionary into a validated config object."""
        raw = data if isinstance(data, dict) else {}

        default_policy = _normalize_policy(raw.get("default_policy"), "redact")

        raw_cat_policies = raw.get("category_policies") or {}
        cat_policies: dict[str, PolicyAction] = {}
        if isinstance(raw_cat_policies, dict):
            for k, v in raw_cat_policies.items():
                key = str(k).strip().lower()
                if key:
                    cat_policies[key] = _normalize_policy(v, default_policy)

        raw_disabled = raw.get("disabled_categories") or []
        disabled_categories: frozenset[str] = frozenset(
            str(item).strip().lower()
            for item in (raw_disabled if isinstance(raw_disabled, list) else [])
            if str(item).strip()
        )

        raw_allowlist = raw.get("allowlist") or {}
        exact_items: set[str] = set()
        pattern_items: list[re.Pattern[str]] = []
        if isinstance(raw_allowlist, dict):
            for item in raw_allowlist.get("exact") or []:
                s = str(item)
                if s:
                    exact_items.add(s)
            for item in raw_allowlist.get("patterns") or []:
                pat_str = str(item).strip()
                if not pat_str:
                    continue
                try:
                    pattern_items.append(re.compile(pat_str))
                except re.error as exc:
                    logger.warning("privacy-guard invalid allowlist regex %r: %s", pat_str, exc)
        elif isinstance(raw_allowlist, list):
            for item in raw_allowlist:
                s = str(item)
                if s:
                    exact_items.add(s)

        custom_rules: list[CustomRuleConfig] = []
        raw_rules = raw.get("custom_rules") or []
        if isinstance(raw_rules, list):
            for idx, entry in enumerate(raw_rules):
                if not isinstance(entry, dict):
                    continue
                pat_str = str(entry.get("pattern") or "").strip()
                if not pat_str:
                    continue
                name = str(entry.get("name") or f"custom_rule_{idx + 1}").strip()
                category = str(entry.get("category") or "custom").strip().lower()
                enabled = _as_bool(entry.get("enabled"), True)
                raw_pol = entry.get("policy")
                rule_pol = (
                    _normalize_policy(raw_pol, default_policy) if raw_pol is not None else None
                )
                try:
                    compiled = re.compile(pat_str)
                except re.error as exc:
                    logger.warning(
                        "privacy-guard invalid custom rule %r regex %r: %s", name, pat_str, exc
                    )
                    continue
                custom_rules.append(
                    CustomRuleConfig(
                        name=name,
                        category=category,
                        pattern=compiled,
                        policy=rule_pol,
                        enabled=enabled,
                    )
                )

        raw_lm = raw.get("local_model") or {}
        if not isinstance(raw_lm, dict):
            raw_lm = {}
        raw_lm_cats = raw_lm.get("categories")
        if isinstance(raw_lm_cats, list) and raw_lm_cats:
            lm_cats = tuple(str(c).strip().lower() for c in raw_lm_cats if str(c).strip())
        else:
            lm_cats = DEFAULT_LOCAL_MODEL_CATEGORIES
        local_model = LocalModelConfig(
            enabled=_as_bool(raw_lm.get("enabled"), False),
            base_url=str(raw_lm.get("base_url") or "http://127.0.0.1:11434/v1").strip().rstrip("/"),
            model=str(raw_lm.get("model") or "qwen2.5:1.5b").strip(),
            api_key=str(raw_lm.get("api_key") or "ollama").strip(),
            timeout_seconds=_as_float(raw_lm.get("timeout_seconds"), 2.0),
            categories=lm_cats or DEFAULT_LOCAL_MODEL_CATEGORIES,
            fail_open=_as_bool(raw_lm.get("fail_open"), True),
            max_chars=_as_int(raw_lm.get("max_chars"), 4000, minimum=256, maximum=64_000),
        )

        raw_ag = raw.get("astrlink_guard") or {}
        if not isinstance(raw_ag, dict):
            raw_ag = {}
        raw_ag_entities = raw_ag.get("entities")
        if isinstance(raw_ag_entities, list) and raw_ag_entities:
            ag_entities = tuple(str(e).strip().lower() for e in raw_ag_entities if str(e).strip())
        else:
            ag_entities = DEFAULT_ASTRLINK_GUARD_ENTITIES
        raw_ag_dir = raw_ag.get("model_dir")
        astrlink_guard = AstrLinkGuardConfig(
            enabled=_as_bool(raw_ag.get("enabled"), False),
            model_dir=str(raw_ag_dir).strip() if raw_ag_dir not in (None, "") else None,
            repo_id=str(raw_ag.get("repo_id") or "QuantumNous/astrlink-guard").strip(),
            variant=str(raw_ag.get("variant") or "int8").strip(),
            local_files_only=_as_bool(raw_ag.get("local_files_only"), False),
            min_confidence=_as_float(
                raw_ag.get("min_confidence"), 0.65, minimum=0.05, maximum=0.99
            ),
            entities=ag_entities or DEFAULT_ASTRLINK_GUARD_ENTITIES,
            fail_open=_as_bool(raw_ag.get("fail_open"), True),
            window=_as_int(raw_ag.get("window"), 512, minimum=64, maximum=512),
            stride=_as_int(raw_ag.get("stride"), 128, minimum=0, maximum=256),
        )

        raw_audit = raw.get("audit_log_path")
        audit_log_path = str(raw_audit).strip() if raw_audit not in (None, "") else None

        return cls(
            enabled=_as_bool(raw.get("enabled"), True),
            default_policy=default_policy,
            category_policies=cat_policies,
            disabled_categories=disabled_categories,
            allowlist_exact=frozenset(exact_items),
            allowlist_patterns=tuple(pattern_items),
            custom_rules=tuple(custom_rules),
            restore_in_response=_as_bool(raw.get("restore_in_response"), True),
            restore_in_tool_calls=_as_bool(raw.get("restore_in_tool_calls"), True),
            scan_system_message=_as_bool(raw.get("scan_system_message"), False),
            inject_placeholder_hint=_as_bool(raw.get("inject_placeholder_hint"), True),
            max_sessions=_as_int(raw.get("max_sessions"), 512, minimum=8, maximum=10_000),
            max_entries_per_session=_as_int(
                raw.get("max_entries_per_session"), 500, minimum=10, maximum=10_000
            ),
            audit_log_path=audit_log_path,
            astrlink_guard=astrlink_guard,
            local_model=local_model,
        )

    def with_env_overrides(self) -> PrivacyGuardConfig:
        """Apply environment variable overrides on top of YAML config."""
        enabled = _env_bool("OCTOP_PRIVACY_ENABLED", self.enabled)
        default_policy = _normalize_policy(
            os.environ.get("OCTOP_PRIVACY_DEFAULT_POLICY"), self.default_policy
        )
        restore_in_response = _env_bool("OCTOP_PRIVACY_RESTORE_RESPONSE", self.restore_in_response)
        restore_in_tool_calls = _env_bool(
            "OCTOP_PRIVACY_RESTORE_TOOL_CALLS", self.restore_in_tool_calls
        )
        scan_system_message = _env_bool(
            "OCTOP_PRIVACY_SCAN_SYSTEM_MESSAGE", self.scan_system_message
        )
        inject_placeholder_hint = _env_bool(
            "OCTOP_PRIVACY_INJECT_HINT", self.inject_placeholder_hint
        )

        env_audit = os.environ.get("OCTOP_PRIVACY_AUDIT_LOG")
        audit_log_path = env_audit.strip() or None if env_audit is not None else self.audit_log_path

        lm = self.local_model
        env_lm_url = os.environ.get("OCTOP_PRIVACY_LOCAL_MODEL_URL")
        env_lm_model = os.environ.get("OCTOP_PRIVACY_LOCAL_MODEL_NAME")
        env_lm_key = os.environ.get("OCTOP_PRIVACY_LOCAL_MODEL_API_KEY")
        local_model = LocalModelConfig(
            enabled=_env_bool("OCTOP_PRIVACY_LOCAL_MODEL_ENABLED", lm.enabled),
            base_url=(
                env_lm_url.strip().rstrip("/") if env_lm_url and env_lm_url.strip() else lm.base_url
            ),
            model=(env_lm_model.strip() if env_lm_model and env_lm_model.strip() else lm.model),
            api_key=(env_lm_key.strip() if env_lm_key and env_lm_key.strip() else lm.api_key),
            timeout_seconds=_env_float("OCTOP_PRIVACY_LOCAL_MODEL_TIMEOUT", lm.timeout_seconds),
            categories=lm.categories,
            fail_open=_env_bool("OCTOP_PRIVACY_LOCAL_MODEL_FAIL_OPEN", lm.fail_open),
            max_chars=_env_int(
                "OCTOP_PRIVACY_LOCAL_MODEL_MAX_CHARS",
                lm.max_chars,
                minimum=256,
                maximum=64_000,
            ),
        )

        ag = self.astrlink_guard
        env_ag_dir = os.environ.get("OCTOP_PRIVACY_ASTRLINK_GUARD_DIR")
        env_ag_variant = os.environ.get("OCTOP_PRIVACY_ASTRLINK_GUARD_VARIANT")
        astrlink_guard = AstrLinkGuardConfig(
            enabled=_env_bool("OCTOP_PRIVACY_ASTRLINK_GUARD_ENABLED", ag.enabled),
            model_dir=(env_ag_dir.strip() or None if env_ag_dir is not None else ag.model_dir),
            repo_id=ag.repo_id,
            variant=(
                env_ag_variant.strip() if env_ag_variant and env_ag_variant.strip() else ag.variant
            ),
            local_files_only=_env_bool("OCTOP_PRIVACY_ASTRLINK_GUARD_OFFLINE", ag.local_files_only),
            min_confidence=_env_float(
                "OCTOP_PRIVACY_ASTRLINK_GUARD_MIN_CONFIDENCE",
                ag.min_confidence,
                minimum=0.05,
                maximum=0.99,
            ),
            entities=ag.entities,
            fail_open=_env_bool("OCTOP_PRIVACY_ASTRLINK_GUARD_FAIL_OPEN", ag.fail_open),
            window=ag.window,
            stride=ag.stride,
        )

        return PrivacyGuardConfig(
            enabled=enabled,
            default_policy=default_policy,
            category_policies=dict(self.category_policies),
            disabled_categories=self.disabled_categories,
            allowlist_exact=self.allowlist_exact,
            allowlist_patterns=self.allowlist_patterns,
            custom_rules=self.custom_rules,
            restore_in_response=restore_in_response,
            restore_in_tool_calls=restore_in_tool_calls,
            scan_system_message=scan_system_message,
            inject_placeholder_hint=inject_placeholder_hint,
            max_sessions=self.max_sessions,
            max_entries_per_session=self.max_entries_per_session,
            audit_log_path=audit_log_path,
            astrlink_guard=astrlink_guard,
            local_model=local_model,
        )


class ConfigLoader:
    """Loads ``PrivacyGuardConfig`` from YAML + env with mtime-based hot reload."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        *,
        static_config: PrivacyGuardConfig | None = None,
    ) -> None:
        self._explicit_path = Path(config_path).expanduser() if config_path is not None else None
        self._static_config = static_config
        self._cached_path: Path | None = None
        self._cached_mtime: float | None = None
        self._cached_yaml_config: PrivacyGuardConfig | None = None

    def resolve_path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        env_path = os.environ.get("OCTOP_PRIVACY_CONFIG", "").strip()
        if env_path:
            return Path(env_path).expanduser()
        return DEFAULT_CONFIG_PATH

    def load(self) -> PrivacyGuardConfig:
        """Return current config, reloading YAML when file mtime changes."""
        if self._static_config is not None:
            return self._static_config

        path = self.resolve_path()
        try:
            mtime: float | None = path.stat().st_mtime if path.is_file() else None
        except OSError:
            mtime = None

        if (
            self._cached_yaml_config is None
            or self._cached_path != path
            or self._cached_mtime != mtime
        ):
            data: dict[str, Any] = {}
            if mtime is not None:
                try:
                    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except Exception as exc:
                    logger.warning("privacy-guard failed to load %s: %s", path, exc)
            self._cached_path = path
            self._cached_mtime = mtime
            self._cached_yaml_config = PrivacyGuardConfig.from_dict(data)

        return self._cached_yaml_config.with_env_overrides()
