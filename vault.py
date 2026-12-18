"""Session-scoped reversible placeholder vault and streaming restorer.

Each ``thread_id`` owns a ``SessionVault`` that maps sensitive values to stable
placeholders of the form ``[[PRIV:<CATEGORY>_<N>]]`` (e.g. ``[[PRIV:API_KEY_1]]``).

Keeping the mapping stable across turns in a session:
1. Preserves multi-turn semantic consistency for the upstream LLM.
2. Preserves upstream prompt prefix caching.
3. Allows transparent restoration in streaming chunks, final responses, and
   tool call arguments without ever mutating persisted conversation checkpoints.
"""

from __future__ import annotations

import copy
import re
from collections import OrderedDict
from typing import Any

PLACEHOLDER_PREFIX = "[[PRIV:"
PLACEHOLDER_SUFFIX = "]]"
MAX_PLACEHOLDER_LEN = 64
PLACEHOLDER_RE = re.compile(r"\[\[PRIV:[A-Z0-9_]+_\d+\]\]")
_CATEGORY_SANITIZE_RE = re.compile(r"[^A-Z0-9]+")


def _normalize_category_tag(category: str) -> str:
    tag = _CATEGORY_SANITIZE_RE.sub("_", category.strip().upper()).strip("_")
    return tag[:24] or "SECRET"


class SessionVault:
    """Bidirectional placeholder mapping for one conversation thread."""

    def __init__(self, *, max_entries: int = 500) -> None:
        self._max_entries = max(10, max_entries)
        self._val_to_ph: dict[str, str] = {}
        self._ph_to_val: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    @property
    def is_empty(self) -> bool:
        return not self._ph_to_val

    def __len__(self) -> int:
        return len(self._ph_to_val)

    def get_or_create(self, category: str, value: str) -> str:
        """Return existing placeholder for ``value`` or allocate a new one."""
        existing = self._val_to_ph.get(value)
        if existing is not None:
            return existing
        if len(self._val_to_ph) >= self._max_entries:
            # Avoid unbounded memory growth; return a deterministic non-stored mask.
            tag = _normalize_category_tag(category)
            return f"[[PRIV:{tag}_OVERFLOW]]"
        tag = _normalize_category_tag(category)
        next_idx = self._counters.get(tag, 0) + 1
        self._counters[tag] = next_idx
        placeholder = f"{PLACEHOLDER_PREFIX}{tag}_{next_idx}{PLACEHOLDER_SUFFIX}"
        self._val_to_ph[value] = placeholder
        self._ph_to_val[placeholder] = value
        return placeholder

    def lookup(self, placeholder: str) -> str | None:
        return self._ph_to_val.get(placeholder)

    def restore_text(self, text: str) -> str:
        """Replace all known placeholders in ``text`` with their original values."""
        if not text or not self._ph_to_val or PLACEHOLDER_PREFIX not in text:
            return text
        return PLACEHOLDER_RE.sub(
            lambda m: self._ph_to_val.get(m.group(0), m.group(0)),
            text,
        )

    def restore_value(self, obj: Any) -> Any:
        """Recursively restore placeholders inside strings, lists, and dicts."""
        if not self._ph_to_val:
            return obj
        if isinstance(obj, str):
            return self.restore_text(obj)
        if isinstance(obj, list):
            return [self.restore_value(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(self.restore_value(item) for item in obj)
        if isinstance(obj, dict):
            return {k: self.restore_value(v) for k, v in obj.items()}
        return obj


class VaultStore:
    """LRU-bounded store of ``SessionVault`` instances keyed by ``thread_id``."""

    def __init__(self, *, max_sessions: int = 512, max_entries_per_session: int = 500) -> None:
        self._max_sessions = max(8, max_sessions)
        self._max_entries = max(10, max_entries_per_session)
        self._vaults: OrderedDict[str, SessionVault] = OrderedDict()

    def get(self, thread_id: str) -> SessionVault | None:
        vault = self._vaults.get(thread_id)
        if vault is not None:
            self._vaults.move_to_end(thread_id)
        return vault

    def get_or_create(
        self,
        thread_id: str,
        *,
        max_sessions: int | None = None,
        max_entries_per_session: int | None = None,
    ) -> SessionVault:
        if max_sessions is not None:
            self._max_sessions = max(8, max_sessions)
        if max_entries_per_session is not None:
            self._max_entries = max(10, max_entries_per_session)

        vault = self._vaults.get(thread_id)
        if vault is not None:
            self._vaults.move_to_end(thread_id)
            return vault

        vault = SessionVault(max_entries=self._max_entries)
        self._vaults[thread_id] = vault
        self._vaults.move_to_end(thread_id)
        while len(self._vaults) > self._max_sessions:
            self._vaults.popitem(last=False)
        return vault


def _longest_prefix_tail(text: str, prefix: str) -> int:
    """Return length of the longest suffix of ``text`` that is a non-empty prefix of ``prefix``."""
    max_check = min(len(text), len(prefix) - 1)
    for length in range(max_check, 0, -1):
        if text.endswith(prefix[:length]):
            return length
    return 0


class StreamRestorer:
    """Incremental placeholder restorer for token-by-token LLM streaming.

    Buffers only the minimal trailing suffix that could still complete a
    ``[[PRIV:...]]`` placeholder, emitting all safe text immediately.
    """

    def __init__(self, vault: SessionVault) -> None:
        self._vault = vault
        self._buffer = ""

    def feed(self, chunk: str) -> str:
        """Consume one streamed text delta and return the immediately safe restored output."""
        if not chunk:
            return ""
        if self._vault.is_empty and not self._buffer:
            return chunk

        data = self._buffer + chunk
        self._buffer = ""
        out_parts: list[str] = []
        pos = 0
        n = len(data)

        while pos < n:
            idx = data.find(PLACEHOLDER_PREFIX, pos)
            if idx == -1:
                tail = data[pos:]
                hold = _longest_prefix_tail(tail, PLACEHOLDER_PREFIX)
                if hold > 0:
                    out_parts.append(tail[:-hold])
                    self._buffer = tail[-hold:]
                else:
                    out_parts.append(tail)
                break

            if idx > pos:
                out_parts.append(data[pos:idx])

            close_idx = data.find(PLACEHOLDER_SUFFIX, idx + len(PLACEHOLDER_PREFIX))
            if close_idx != -1:
                candidate = data[idx : close_idx + len(PLACEHOLDER_SUFFIX)]
                if PLACEHOLDER_RE.fullmatch(candidate):
                    restored = self._vault.lookup(candidate)
                    out_parts.append(restored if restored is not None else candidate)
                    pos = close_idx + len(PLACEHOLDER_SUFFIX)
                else:
                    # Not a valid placeholder (e.g. "[[PRIV:invalid space]]"), emit prefix and continue.
                    out_parts.append(PLACEHOLDER_PREFIX)
                    pos = idx + len(PLACEHOLDER_PREFIX)
            else:
                remaining = data[idx:]
                # Still potentially inside an incomplete placeholder?
                if len(remaining) <= MAX_PLACEHOLDER_LEN and "\n" not in remaining:
                    self._buffer = remaining
                    break
                # Exceeded plausible placeholder bounds — flush prefix and keep scanning.
                out_parts.append(PLACEHOLDER_PREFIX)
                pos = idx + len(PLACEHOLDER_PREFIX)

        return "".join(out_parts)

    def flush(self) -> str:
        """Flush any remaining buffered characters at end-of-stream."""
        if not self._buffer:
            return ""
        remaining = self._vault.restore_text(self._buffer)
        self._buffer = ""
        return remaining


def restore_content(content: Any, vault: SessionVault) -> Any:
    """Restore placeholders in LangChain message ``content`` (str or block list)."""
    if vault.is_empty:
        return content
    if isinstance(content, str):
        return vault.restore_text(content)
    if isinstance(content, list):
        updated: list[Any] = []
        changed = False
        for block in content:
            if isinstance(block, str):
                new_block = vault.restore_text(block)
                changed = changed or (new_block != block)
                updated.append(new_block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    new_text = vault.restore_text(block["text"])
                    if new_text != block["text"]:
                        changed = True
                        block_copy = dict(block)
                        block_copy["text"] = new_text
                        updated.append(block_copy)
                    else:
                        updated.append(block)
                else:
                    updated.append(block)
            else:
                updated.append(block)
        return updated if changed else content
    return content


def restore_message(
    msg: Any,
    vault: SessionVault,
    *,
    restore_text_content: bool = True,
    restore_tool_calls: bool = True,
) -> Any:
    """Return a copy of ``msg`` with placeholders restored in content and/or tool_calls."""
    if vault.is_empty or msg is None:
        return msg

    updates: dict[str, Any] = {}
    if restore_text_content and hasattr(msg, "content"):
        old_content = msg.content
        new_content = restore_content(old_content, vault)
        if new_content != old_content:
            updates["content"] = new_content

    if restore_tool_calls:
        tool_calls = getattr(msg, "tool_calls", None)
        if isinstance(tool_calls, list) and tool_calls:
            new_tool_calls = []
            tc_changed = False
            for tc in tool_calls:
                if isinstance(tc, dict):
                    tc_copy = copy.deepcopy(tc)
                    if "args" in tc_copy:
                        restored_args = vault.restore_value(tc_copy["args"])
                        if restored_args != tc_copy["args"]:
                            tc_changed = True
                            tc_copy["args"] = restored_args
                    new_tool_calls.append(tc_copy)
                else:
                    new_tool_calls.append(tc)
            if tc_changed:
                updates["tool_calls"] = new_tool_calls

    if not updates:
        return msg

    model_copy = getattr(msg, "model_copy", None)
    if callable(model_copy):
        return model_copy(update=updates)

    cloned = copy.deepcopy(msg)
    for k, v in updates.items():
        setattr(cloned, k, v)
    return cloned
