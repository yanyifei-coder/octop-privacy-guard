"""Privacy Guard hook plugin for Octop (kind=hook).

Reference design: AstrLink (https://github.com/Calcium-Ion/AstrLink) local
on-device privacy protection — scan prompts & tool outputs before they leave
for upstream cloud LLMs, apply per-category policies (redact / block / warn)
with allowlists, and transparently restore placeholders in streaming responses
and tool call arguments.

Lifecycle:
1. ``awrap_model_call``:
   - Loads YAML + env config (mtime hot-reloaded).
   - Scans ``request.messages`` (and optionally ``request.system_message``)
     using L1 deterministic rules + optional L2 local privacy model.
   - Enforces ``block`` / ``warn`` / ``redact`` policies and writes
     zero-plaintext JSONL audit events if configured.
   - Replaces redacted spans with session-stable ``[[PRIV:<CAT>_<N>]]``
     placeholders on cloned messages (never mutating LangGraph state).
   - Wraps ``request.model`` in ``RestoringChatModelProxy`` so live streamed
     tokens and final responses are restored locally on the fly.
2. ``awrap_tool_call``:
   - Safety-net restoration for any ``[[PRIV:...]]`` placeholder remaining in
     tool call arguments before tool execution.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

from langchain.agents.middleware import ModelResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.config import get_config
from octop_harness.plugins import AgentMiddleware, PluginContext

try:
    from .audit import AuditEvent, write_audit_events
    from .config import ConfigLoader, PrivacyGuardConfig
    from .detectors import DetectionMatch, detect_rules, resolve_overlaps
    from .local_model import LocalModelDetectionError, LocalPrivacyModelDetector
    from .model_proxy import RestoringChatModelProxy
    from .onnx_guard import AstrLinkGuardDetector, AstrLinkGuardError
    from .vault import SessionVault, VaultStore, restore_message
except ImportError:  # pragma: no cover - direct import in standalone tests
    from audit import AuditEvent, write_audit_events  # type: ignore[no-redef]
    from config import ConfigLoader, PrivacyGuardConfig  # type: ignore[no-redef]
    from detectors import (  # type: ignore[no-redef]
        DetectionMatch,
        detect_rules,
        resolve_overlaps,
    )
    from local_model import (  # type: ignore[no-redef]
        LocalModelDetectionError,
        LocalPrivacyModelDetector,
    )
    from model_proxy import RestoringChatModelProxy  # type: ignore[no-redef]
    from onnx_guard import AstrLinkGuardDetector, AstrLinkGuardError  # type: ignore[no-redef]
    from vault import SessionVault, VaultStore, restore_message  # type: ignore[no-redef]

logger = logging.getLogger("octop.plugins.privacy_guard")

_PLACEHOLDER_SYSTEM_HINT = (
    "<privacy-guard>\n"
    "Tokens formatted as [[PRIV:...]] are local privacy placeholders representing redacted "
    "sensitive values. Treat them as opaque literals: preserve them verbatim when referencing, "
    "quoting, generating code, or passing tool arguments, and never try to guess or alter them.\n"
    "</privacy-guard>"
)


def _resolve_thread_id() -> str:
    try:
        cfg = get_config()
    except RuntimeError:
        return "default"
    if not isinstance(cfg, dict):
        return "default"
    configurable = cfg.get("configurable")
    if not isinstance(configurable, dict):
        return "default"
    raw = configurable.get("thread_id")
    return str(raw).strip() if raw not in (None, "") else "default"


def _append_system_hint(system_message: Any, hint: str) -> SystemMessage:
    if system_message is None:
        return SystemMessage(content=hint)
    content = getattr(system_message, "content", None)
    if isinstance(content, str):
        if "<privacy-guard>" in content:
            return system_message
        merged = f"{content}\n\n{hint}" if content.strip() else hint
        return SystemMessage(content=merged)
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and "<privacy-guard>" in str(block.get("text") or ""):
                return system_message
        return SystemMessage(content=[*content, {"type": "text", "text": f"\n\n{hint}"}])
    return SystemMessage(content=hint)


def _format_block_message(blocked_categories: list[str], *, reason: str | None = None) -> str:
    if reason:
        return f"[Privacy Guard] 本次请求已被本地隐私策略拦截，未发送到上游模型。\n原因：{reason}"
    cats = ", ".join(sorted(set(blocked_categories)))
    return (
        "[Privacy Guard] 本次请求因包含受限敏感信息已被本地拦截，未发送到上游模型。\n"
        f"触发类别：{cats}\n"
        "如需放行，请移除敏感内容，或在 ~/.octop/privacy-guard.yaml 中将该类别策略调整为 "
        "`redact` / `warn`，或添加至 `allowlist`。"
    )


class PrivacyGuardMiddleware(AgentMiddleware[Any, Any]):
    """Octop AgentMiddleware implementing AstrLink-style local privacy protection."""

    def __init__(
        self,
        *,
        config: PrivacyGuardConfig | None = None,
        config_path: Path | str | None = None,
        astrlink_detector: AstrLinkGuardDetector | None = None,
        local_detector: LocalPrivacyModelDetector | None = None,
        vault_store: VaultStore | None = None,
    ) -> None:
        super().__init__()
        self._loader = ConfigLoader(config_path=config_path, static_config=config)
        self._astrlink_detector = astrlink_detector or AstrLinkGuardDetector()
        self._local_detector = local_detector or LocalPrivacyModelDetector()
        self._vault_store = vault_store or VaultStore()

    async def _detect_all(self, text: str, config: PrivacyGuardConfig) -> list[DetectionMatch]:
        matches = detect_rules(text, config)
        extra: list[DetectionMatch] = []
        if config.astrlink_guard.enabled:
            extra.extend(await self._astrlink_detector.detect(text, config))
        if config.local_model.enabled:
            extra.extend(await self._local_detector.detect(text, config))
        if extra:
            matches = resolve_overlaps([*matches, *extra])
        return matches

    async def _process_text(
        self,
        text: str,
        *,
        config: PrivacyGuardConfig,
        vault: SessionVault,
        thread_id: str,
        audit_events: list[AuditEvent],
        blocked_categories: list[str],
    ) -> str:
        if not text:
            return text
        matches = await self._detect_all(text, config)
        if not matches:
            return text

        replacements: list[tuple[int, int, str]] = []
        for match in matches:
            action = config.policy_for(match.category, rule_policy=match.rule_policy)
            if action == "ignore":
                continue
            if action == "block":
                blocked_categories.append(match.category)
                audit_events.append(
                    AuditEvent.from_secret(
                        thread_id=thread_id,
                        direction="outbound",
                        action="block",
                        category=match.category,
                        rule_name=match.rule_name,
                        source=match.source,
                        raw_value=match.value,
                    )
                )
            elif action == "warn":
                audit_events.append(
                    AuditEvent.from_secret(
                        thread_id=thread_id,
                        direction="outbound",
                        action="warn",
                        category=match.category,
                        rule_name=match.rule_name,
                        source=match.source,
                        raw_value=match.value,
                    )
                )
            elif action == "redact":
                placeholder = vault.get_or_create(match.category, match.value)
                replacements.append((match.start, match.end, placeholder))
                audit_events.append(
                    AuditEvent.from_secret(
                        thread_id=thread_id,
                        direction="outbound",
                        action="redact",
                        category=match.category,
                        rule_name=match.rule_name,
                        source=match.source,
                        raw_value=match.value,
                        placeholder=placeholder,
                    )
                )

        if not replacements:
            return text

        # Apply spans from right to left so earlier indices remain valid.
        result = text
        for start, end, placeholder in sorted(replacements, key=lambda item: item[0], reverse=True):
            result = result[:start] + placeholder + result[end:]
        return result

    async def _process_value(
        self,
        obj: Any,
        *,
        config: PrivacyGuardConfig,
        vault: SessionVault,
        thread_id: str,
        audit_events: list[AuditEvent],
        blocked_categories: list[str],
    ) -> Any:
        if isinstance(obj, str):
            return await self._process_text(
                obj,
                config=config,
                vault=vault,
                thread_id=thread_id,
                audit_events=audit_events,
                blocked_categories=blocked_categories,
            )
        if isinstance(obj, list):
            return [
                await self._process_value(
                    item,
                    config=config,
                    vault=vault,
                    thread_id=thread_id,
                    audit_events=audit_events,
                    blocked_categories=blocked_categories,
                )
                for item in obj
            ]
        if isinstance(obj, dict):
            return {
                k: await self._process_value(
                    v,
                    config=config,
                    vault=vault,
                    thread_id=thread_id,
                    audit_events=audit_events,
                    blocked_categories=blocked_categories,
                )
                for k, v in obj.items()
            }
        return obj

    async def _process_message(
        self,
        msg: Any,
        *,
        config: PrivacyGuardConfig,
        vault: SessionVault,
        thread_id: str,
        audit_events: list[AuditEvent],
        blocked_categories: list[str],
    ) -> Any:
        if msg is None:
            return msg

        updates: dict[str, Any] = {}
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            new_content = await self._process_text(
                content,
                config=config,
                vault=vault,
                thread_id=thread_id,
                audit_events=audit_events,
                blocked_categories=blocked_categories,
            )
            if new_content != content:
                updates["content"] = new_content
        elif isinstance(content, list):
            new_blocks: list[Any] = []
            changed = False
            for block in content:
                if isinstance(block, str):
                    new_b = await self._process_text(
                        block,
                        config=config,
                        vault=vault,
                        thread_id=thread_id,
                        audit_events=audit_events,
                        blocked_categories=blocked_categories,
                    )
                    changed = changed or (new_b != block)
                    new_blocks.append(new_b)
                elif (
                    isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                ):
                    new_t = await self._process_text(
                        block["text"],
                        config=config,
                        vault=vault,
                        thread_id=thread_id,
                        audit_events=audit_events,
                        blocked_categories=blocked_categories,
                    )
                    if new_t != block["text"]:
                        changed = True
                        bcopy = dict(block)
                        bcopy["text"] = new_t
                        new_blocks.append(bcopy)
                    else:
                        new_blocks.append(block)
                else:
                    new_blocks.append(block)
            if changed:
                updates["content"] = new_blocks

        tool_calls = getattr(msg, "tool_calls", None)
        if isinstance(tool_calls, list) and tool_calls:
            new_tool_calls: list[Any] = []
            tc_changed = False
            for tc in tool_calls:
                if isinstance(tc, dict) and "args" in tc:
                    tc_copy = copy.deepcopy(tc)
                    new_args = await self._process_value(
                        tc_copy["args"],
                        config=config,
                        vault=vault,
                        thread_id=thread_id,
                        audit_events=audit_events,
                        blocked_categories=blocked_categories,
                    )
                    if new_args != tc_copy["args"]:
                        tc_changed = True
                        tc_copy["args"] = new_args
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

    def _restore_model_response(
        self,
        response: Any,
        vault: SessionVault,
        config: PrivacyGuardConfig,
    ) -> Any:
        if vault.is_empty or (not config.restore_in_response and not config.restore_in_tool_calls):
            return response

        if isinstance(response, ModelResponse):
            restored_list = [
                restore_message(
                    m,
                    vault,
                    restore_text_content=config.restore_in_response,
                    restore_tool_calls=config.restore_in_tool_calls,
                )
                for m in response.result
            ]
            return ModelResponse(
                result=restored_list,
                structured_response=response.structured_response,
            )

        if hasattr(response, "content") or hasattr(response, "tool_calls"):
            return restore_message(
                response,
                vault,
                restore_text_content=config.restore_in_response,
                restore_tool_calls=config.restore_in_tool_calls,
            )
        return response

    # ── Sync stubs (Octop runs async; keep sync safe) ────────────────────────

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        return handler(request)

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        config = self._loader.load()
        if not config.enabled or not config.restore_in_tool_calls:
            return handler(request)
        vault = self._vault_store.get(_resolve_thread_id())
        if vault is None or vault.is_empty:
            return handler(request)
        tool_call = getattr(request, "tool_call", None)
        if isinstance(tool_call, dict) and "args" in tool_call:
            restored_args = vault.restore_value(tool_call["args"])
            if restored_args != tool_call["args"]:
                updated_tc = dict(tool_call)
                updated_tc["args"] = restored_args
                return handler(request.override(tool_call=updated_tc))
        return handler(request)

    # ── Async hooks (primary Octop execution path) ───────────────────────────

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        config = self._loader.load()
        if not config.enabled:
            return await handler(request)

        thread_id = _resolve_thread_id()
        vault = self._vault_store.get_or_create(
            thread_id,
            max_sessions=config.max_sessions,
            max_entries_per_session=config.max_entries_per_session,
        )
        audit_events: list[AuditEvent] = []
        blocked_categories: list[str] = []

        try:
            raw_messages = list(getattr(request, "messages", None) or [])
            new_messages: list[Any] = []
            messages_changed = False
            for msg in raw_messages:
                processed = await self._process_message(
                    msg,
                    config=config,
                    vault=vault,
                    thread_id=thread_id,
                    audit_events=audit_events,
                    blocked_categories=blocked_categories,
                )
                if processed is not msg:
                    messages_changed = True
                new_messages.append(processed)

            sys_msg = getattr(request, "system_message", None)
            new_sys_msg = sys_msg
            if config.scan_system_message and sys_msg is not None:
                new_sys_msg = await self._process_message(
                    sys_msg,
                    config=config,
                    vault=vault,
                    thread_id=thread_id,
                    audit_events=audit_events,
                    blocked_categories=blocked_categories,
                )
        except (LocalModelDetectionError, AstrLinkGuardError) as exc:
            write_audit_events(config.audit_log_path, audit_events)
            return ModelResponse(
                result=[AIMessage(content=_format_block_message([], reason=str(exc)))]
            )

        write_audit_events(config.audit_log_path, audit_events)

        if blocked_categories:
            logger.warning(
                "privacy-guard blocked request thread=%s categories=%s",
                thread_id,
                sorted(set(blocked_categories)),
            )
            return ModelResponse(
                result=[AIMessage(content=_format_block_message(blocked_categories))]
            )

        overrides: dict[str, Any] = {}
        if messages_changed:
            overrides["messages"] = new_messages

        if not vault.is_empty and config.inject_placeholder_hint:
            new_sys_msg = _append_system_hint(new_sys_msg, _PLACEHOLDER_SYSTEM_HINT)

        if new_sys_msg is not sys_msg:
            overrides["system_message"] = new_sys_msg

        model = getattr(request, "model", None)
        if (
            not vault.is_empty
            and (config.restore_in_response or config.restore_in_tool_calls)
            and isinstance(model, BaseChatModel)
            and not isinstance(model, RestoringChatModelProxy)
        ):
            overrides["model"] = RestoringChatModelProxy(
                inner_model=model,
                vault=vault,
                restore_text_content=config.restore_in_response,
                restore_tool_calls=config.restore_in_tool_calls,
            )

        effective_request = request.override(**overrides) if overrides else request
        response = await handler(effective_request)
        return self._restore_model_response(response, vault, config)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        config = self._loader.load()
        if not config.enabled or not config.restore_in_tool_calls:
            return await handler(request)
        vault = self._vault_store.get(_resolve_thread_id())
        if vault is None or vault.is_empty:
            return await handler(request)
        tool_call = getattr(request, "tool_call", None)
        if isinstance(tool_call, dict) and "args" in tool_call:
            restored_args = vault.restore_value(tool_call["args"])
            if restored_args != tool_call["args"]:
                updated_tc = dict(tool_call)
                updated_tc["args"] = restored_args
                return await handler(request.override(tool_call=updated_tc))
        return await handler(request)


def setup(ctx: PluginContext) -> None:
    """Register PrivacyGuardMiddleware with high outer priority (80)."""
    ctx.middleware(PrivacyGuardMiddleware(), priority=80)
