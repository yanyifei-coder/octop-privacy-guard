"""Zero-plaintext JSONL audit logger for the Privacy Guard plugin.

Records detection and policy enforcement events to a local JSONL file.
Raw sensitive values are NEVER written — only a 12-char SHA-256 hash prefix
and the assigned placeholder token (if redacted).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("octop.plugins.privacy_guard")


@dataclass(frozen=True)
class AuditEvent:
    """Single privacy policy event (strictly metadata, no raw secret)."""

    thread_id: str
    direction: str
    action: str
    category: str
    rule_name: str
    source: str
    value_sha256_prefix: str
    placeholder: str | None = None

    @classmethod
    def from_secret(
        cls,
        *,
        thread_id: str,
        direction: str,
        action: str,
        category: str,
        rule_name: str,
        source: str,
        raw_value: str,
        placeholder: str | None = None,
    ) -> AuditEvent:
        digest = hashlib.sha256(raw_value.encode("utf-8", errors="replace")).hexdigest()[:12]
        return cls(
            thread_id=thread_id,
            direction=direction,
            action=action,
            category=category,
            rule_name=rule_name,
            source=source,
            value_sha256_prefix=digest,
            placeholder=placeholder,
        )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "thread_id": self.thread_id,
            "direction": self.direction,
            "action": self.action,
            "category": self.category,
            "rule_name": self.rule_name,
            "source": self.source,
            "value_sha256_prefix": self.value_sha256_prefix,
        }
        if self.placeholder is not None:
            payload["placeholder"] = self.placeholder
        return payload


def write_audit_events(log_path: str | None, events: list[AuditEvent]) -> None:
    """Append ``events`` as JSONL lines to ``log_path`` if configured."""
    if not log_path or not events:
        return
    try:
        path = Path(log_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning("privacy-guard failed to write audit log %s: %s", log_path, exc)
