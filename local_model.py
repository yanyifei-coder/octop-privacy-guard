"""Optional L2 local privacy model detector (AstrLink Guard style).

Calls a local OpenAI-compatible ``/v1/chat/completions`` endpoint (such as
Ollama, vLLM, or LM Studio) to detect unstructured semantic PII like person
names, street addresses, and organization names that regex rules cannot
reliably catch.

Features:
- Disabled by default (``local_model.enabled = False``).
- Text-hash LRU cache so repeated history messages across turns are not
  re-scanned by the local model.
- Strict timeout + ``fail_open`` fallback to L1 rule-only detection.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import OrderedDict
from typing import Any

import httpx

try:
    from .config import LocalModelConfig, PrivacyGuardConfig
    from .detectors import PLACEHOLDER_PATTERN, DetectionMatch
except ImportError:  # pragma: no cover - direct import in standalone tests
    from config import LocalModelConfig, PrivacyGuardConfig  # type: ignore[no-redef]
    from detectors import PLACEHOLDER_PATTERN, DetectionMatch  # type: ignore[no-redef]

logger = logging.getLogger("octop.plugins.privacy_guard")

_MAX_CACHE_ENTRIES = 512
_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


class LocalModelDetectionError(RuntimeError):
    """Raised when local privacy model fails and ``fail_open`` is False."""


def _build_system_prompt(categories: tuple[str, ...]) -> str:
    cats = ", ".join(categories)
    return (
        "You are a local privacy PII extractor. "
        f"Extract ONLY sensitive entities belonging to these categories: {cats}. "
        "Return strict JSON with the shape: "
        '{"entities": [{"category": "<category>", "value": "<exact substring from text>"}]}. '
        "Rules: "
        "1. Every value MUST be an exact verbatim substring of the input text. "
        "2. Do NOT extract placeholders like [[PRIV:...]]. "
        '3. If nothing matches, return {"entities": []}. '
        "4. Output JSON only, no markdown or explanation."
    )


def _parse_entities(raw_content: str, allowed_categories: set[str]) -> list[tuple[str, str]]:
    text = raw_content.strip()
    if not text:
        return []
    match = _JSON_BLOCK_RE.search(text)
    if match is None:
        return []
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    raw_entities = payload.get("entities") if isinstance(payload, dict) else None
    if not isinstance(raw_entities, list):
        return []

    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw_entities:
        if not isinstance(item, dict):
            continue
        cat = str(item.get("category") or "").strip().lower()
        val = str(item.get("value") or "").strip()
        if not cat or not val or len(val) < 2:
            continue
        if allowed_categories and cat not in allowed_categories:
            continue
        if PLACEHOLDER_PATTERN.fullmatch(val):
            continue
        key = (cat, val)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _locate_spans(
    text: str,
    entities: list[tuple[str, str]],
    config: PrivacyGuardConfig,
) -> list[DetectionMatch]:
    placeholder_spans = [(m.start(), m.end()) for m in PLACEHOLDER_PATTERN.finditer(text)]
    matches: list[DetectionMatch] = []
    for category, value in entities:
        if config.policy_for(category) == "ignore":
            continue
        if config.is_allowlisted(value):
            continue
        start = 0
        while True:
            idx = text.find(value, start)
            if idx < 0:
                break
            end = idx + len(value)
            start = end
            if any(idx < pe and end > ps for ps, pe in placeholder_spans):
                continue
            matches.append(
                DetectionMatch(
                    category=category,
                    value=value,
                    start=idx,
                    end=end,
                    rule_name=f"local_model:{category}",
                    source="local_model",
                    rule_policy=None,
                    priority=70,  # Lower precedence than deterministic L1 rules
                )
            )
    return matches


class LocalPrivacyModelDetector:
    """Async client for local OpenAI-compatible semantic PII extraction."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._injected_client = client
        self._cache: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()

    def _cache_key(self, text: str, lm: LocalModelConfig) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cats = ",".join(lm.categories)
        return f"{lm.base_url}|{lm.model}|{cats}|{digest}"

    def _cache_get(self, key: str) -> list[tuple[str, str]] | None:
        val = self._cache.get(key)
        if val is not None:
            self._cache.move_to_end(key)
        return val

    def _cache_put(self, key: str, value: list[tuple[str, str]]) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > _MAX_CACHE_ENTRIES:
            self._cache.popitem(last=False)

    async def detect(self, text: str, config: PrivacyGuardConfig) -> list[DetectionMatch]:
        """Run semantic PII extraction on ``text`` if local_model is enabled."""
        lm = config.local_model
        if not lm.enabled or not text or not text.strip():
            return []

        active_categories = tuple(
            cat for cat in lm.categories if config.policy_for(cat) != "ignore"
        )
        if not active_categories:
            return []

        snippet = text[: lm.max_chars]
        cache_key = self._cache_key(snippet, lm)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return _locate_spans(text, cached, config)

        url = f"{lm.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if lm.api_key:
            headers["Authorization"] = f"Bearer {lm.api_key}"

        body: dict[str, Any] = {
            "model": lm.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": _build_system_prompt(active_categories)},
                {"role": "user", "content": snippet},
            ],
        }

        try:
            if self._injected_client is not None:
                resp = await self._injected_client.post(
                    url,
                    json=body,
                    headers=headers,
                    timeout=lm.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=lm.timeout_seconds) as client:
                    resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            raw_content = ""
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    raw_content = msg["content"]
            entities = _parse_entities(raw_content, set(active_categories))
            self._cache_put(cache_key, entities)
            return _locate_spans(text, entities, config)
        except Exception as exc:
            logger.warning("privacy-guard local model detection error: %s", exc)
            if not lm.fail_open:
                raise LocalModelDetectionError(f"local privacy model unavailable: {exc}") from exc
            return []
