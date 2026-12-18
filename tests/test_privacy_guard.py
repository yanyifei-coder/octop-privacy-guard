"""Unit tests for the privacy-guard Octop hook plugin."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from langchain.agents.middleware import ModelResponse
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableBinding
from octop_harness.plugins import PluginRegistry, load_plugin_dir

PLUGIN_DIR = Path(__file__).resolve().parents[1]
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from config import ConfigLoader, PrivacyGuardConfig  # noqa: E402
from detectors import detect_rules, is_valid_cn_id_card, is_valid_luhn  # noqa: E402
from local_model import LocalModelDetectionError, LocalPrivacyModelDetector  # noqa: E402
from main import PrivacyGuardMiddleware  # noqa: E402
from model_proxy import RestoringChatModelProxy  # noqa: E402
from onnx_guard import decode_bio_spans  # noqa: E402
from vault import SessionVault, StreamRestorer, VaultStore  # noqa: E402


@dataclass
class _FakeModelRequest:
    messages: list[Any]
    system_message: SystemMessage | None = None
    model: Any = None

    def override(self, **kwargs: Any) -> _FakeModelRequest:
        return replace(self, **kwargs)


@dataclass
class _FakeToolCallRequest:
    tool_call: dict[str, Any]

    def override(self, **kwargs: Any) -> _FakeToolCallRequest:
        return replace(self, **kwargs)


class _DummyStreamingChatModel(BaseChatModel):
    """Minimal BaseChatModel stub that yields predetermined chunks."""

    chunks: list[str]
    tool_calls: list[dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "dummy_streaming"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return RunnableBinding(bound=self, kwargs={"tools": list(tools), **kwargs})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        msg = AIMessage(content="".join(self.chunks), tool_calls=list(self.tool_calls))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, **kwargs)

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        for part in self.chunks:
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        for part in self.chunks:
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))


def _cfg_ctx(thread_id: str = "thread-1") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


# ── 1. Plugin Loader ─────────────────────────────────────────────────────────


def test_plugin_loads_via_octop_harness_loader() -> None:
    PluginRegistry.reset()
    loaded = load_plugin_dir(PLUGIN_DIR, install_deps=False)
    assert loaded.manifest.id == "privacy-guard"
    assert loaded.manifest.kind == "hook"
    assert len(loaded.middleware) == 1
    assert loaded.middleware[0].priority == 80


# ── 2. Configuration & Hot Reload ────────────────────────────────────────────


def test_config_yaml_env_override_and_hot_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "privacy-guard.yaml"
    cfg_file.write_text(
        r"""
enabled: true
default_policy: redact
category_policies:
  private_key: block
  email: warn
allowlist:
  exact:
    - "safe@example.com"
  patterns:
    - "@internal\\.test$"
custom_rules:
  - name: emp_id
    category: employee_id
    pattern: "\\bEMP-\\d{6}\\b"
    policy: block
""",
        encoding="utf-8",
    )
    loader = ConfigLoader(config_path=cfg_file)
    cfg = loader.load()
    assert cfg.enabled is True
    assert cfg.default_policy == "redact"
    assert cfg.policy_for("private_key") == "block"
    assert cfg.policy_for("email") == "warn"
    assert cfg.is_allowlisted("safe@example.com") is True
    assert cfg.is_allowlisted("bob@internal.test") is True
    assert cfg.is_allowlisted("alice@real.com") is False
    assert len(cfg.custom_rules) == 1
    assert cfg.custom_rules[0].name == "emp_id"

    # Env override takes precedence over YAML.
    monkeypatch.setenv("OCTOP_PRIVACY_DEFAULT_POLICY", "warn")
    cfg_env = loader.load()
    assert cfg_env.default_policy == "warn"
    monkeypatch.delenv("OCTOP_PRIVACY_DEFAULT_POLICY")

    # Hot reload when mtime changes.
    cfg_file.write_text("default_policy: block\n", encoding="utf-8")
    stat = cfg_file.stat()
    os.utime(cfg_file, (stat.st_atime + 10, stat.st_mtime + 10))
    cfg_reloaded = loader.load()
    assert cfg_reloaded.default_policy == "block"


# ── 3. L1 Rule Engine & Validators ───────────────────────────────────────────


def test_l1_rule_detection_precision_and_validators() -> None:
    cfg = PrivacyGuardConfig.from_dict(
        {
            "allowlist": {"exact": ["demo@example.com"]},
            "custom_rules": [
                {
                    "name": "emp_badge",
                    "category": "employee_id",
                    "pattern": r"\bEMP-\d{6}\b",
                }
            ],
        }
    )

    # Valid CN ID card (11010519491231002X is a well-known test vector with valid MOD 11-2)
    assert is_valid_cn_id_card("11010519491231002X") is True
    assert is_valid_cn_id_card("110105194912310029") is False  # wrong check digit
    assert is_valid_cn_id_card("99010519491231002X") is False  # invalid province

    # Valid vs invalid Luhn
    assert is_valid_luhn("4532-0151-1283-0366") is True
    assert is_valid_luhn("4532-0151-1283-0367") is False
    assert is_valid_luhn("0000000000000000") is False

    sample = (
        "OPENAI=sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
        "DB=postgres://admin:supersecret@db.internal:5432/prod\n"
        "EMAIL=alice@company.io and demo@example.com\n"
        "PHONE=+86 13812345678\n"
        "ID=11010519491231002X INVALID_ID=110105194912310029\n"
        "CARD=4532-0151-1283-0366 BAD_CARD=4532-0151-1283-0367\n"
        "IP=10.20.30.40\n"
        "EMP=EMP-123456\n"
        "ALREADY=[[PRIV:API_KEY_1]]\n"
    )
    matches = detect_rules(sample, cfg)
    by_cat = {m.category: m.value for m in matches}

    assert by_cat["api_key"] == "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
    assert by_cat["dsn"] == "postgres://admin:supersecret@db.internal:5432/prod"
    assert by_cat["email"] == "alice@company.io"
    assert "demo@example.com" not in [m.value for m in matches]
    assert by_cat["cn_phone"] == "+86 13812345678"
    assert by_cat["cn_id_card"] == "11010519491231002X"
    assert by_cat["credit_card"] == "4532-0151-1283-0366"
    assert by_cat["private_ip"] == "10.20.30.40"
    assert by_cat["employee_id"] == "EMP-123456"
    assert all("[[PRIV:" not in m.value for m in matches)


def test_pem_private_key_detected_as_single_span() -> None:
    cfg = PrivacyGuardConfig()
    pem = (
        "Here is my key:\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEAtestkeymaterial1234567890\n"
        "-----END RSA PRIVATE KEY-----\n"
    )
    matches = detect_rules(pem, cfg)
    assert len(matches) == 1
    assert matches[0].category == "private_key"
    assert matches[0].value.startswith("-----BEGIN RSA PRIVATE KEY-----")


# ── 4. L2 Local Privacy Model ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_local_model_detector_and_cache() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "entities": [
                                        {"category": "person_name", "value": "张三"},
                                        {
                                            "category": "address",
                                            "value": "北京市海淀区中关村大街1号",
                                        },
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        detector = LocalPrivacyModelDetector(client=client)
        cfg = PrivacyGuardConfig.from_dict({"local_model": {"enabled": True}})
        text = "请把合同寄给张三，地址是北京市海淀区中关村大街1号。"

        m1 = await detector.detect(text, cfg)
        m2 = await detector.detect(text, cfg)

    assert calls == 1  # Second call served from LRU cache
    assert {(m.category, m.value) for m in m1} == {
        ("person_name", "张三"),
        ("address", "北京市海淀区中关村大街1号"),
    }
    assert len(m2) == 2


@pytest.mark.asyncio
async def test_local_model_fail_open_and_fail_closed() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        del request
        raise httpx.ConnectError("connection refused")

    transport = httpx.MockTransport(failing_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        detector = LocalPrivacyModelDetector(client=client)

        cfg_open = PrivacyGuardConfig.from_dict(
            {"local_model": {"enabled": True, "fail_open": True}}
        )
        assert await detector.detect("张三住在海淀区", cfg_open) == []

        cfg_closed = PrivacyGuardConfig.from_dict(
            {"local_model": {"enabled": True, "fail_open": False}}
        )
        with pytest.raises(LocalModelDetectionError):
            await detector.detect("张三住在海淀区", cfg_closed)


# ── 5. Vault & StreamRestorer ────────────────────────────────────────────────


def test_stream_restorer_handles_arbitrary_token_splits() -> None:
    vault = SessionVault()
    ph_key = vault.get_or_create("api_key", "sk-proj-secret12345678901234567890")
    ph_mail = vault.get_or_create("email", "alice@corp.io")
    assert ph_key == "[[PRIV:API_KEY_1]]"
    assert ph_mail == "[[PRIV:EMAIL_1]]"

    # Idempotent allocation for same secret
    assert vault.get_or_create("api_key", "sk-proj-secret12345678901234567890") == ph_key

    full_stream = (
        f"Use {ph_key} and [[PR not a placeholder]] then {ph_mail}{ph_key} "
        "and unknown [[PRIV:OTHER_99]] done."
    )
    expected = (
        "Use sk-proj-secret12345678901234567890 and [[PR not a placeholder]] "
        "then alice@corp.iosk-proj-secret12345678901234567890 "
        "and unknown [[PRIV:OTHER_99]] done."
    )

    # Test 1-char, 2-char, 3-char, and 7-char chunking boundaries
    for step in (1, 2, 3, 7):
        restorer = StreamRestorer(vault)
        pieces = [
            restorer.feed(full_stream[i : i + step]) for i in range(0, len(full_stream), step)
        ]
        pieces.append(restorer.flush())
        assert "".join(pieces) == expected


@pytest.mark.asyncio
async def test_restoring_chat_model_proxy_streams_and_binds_tools() -> None:
    vault = SessionVault()
    ph = vault.get_or_create("api_key", "sk-proj-secret12345678901234567890")
    inner = _DummyStreamingChatModel(
        chunks=["Key is ", ph[:6], ph[6:12], ph[12:], "!"],
        tool_calls=[{"id": "tc1", "name": "run_curl", "args": {"token": ph}}],
    )
    proxy = RestoringChatModelProxy(inner_model=inner, vault=vault)

    # bind_tools preserves RunnableBinding wrapping proxy itself
    bound = proxy.bind_tools([{"name": "run_curl"}])
    assert isinstance(bound, RunnableBinding)
    assert bound.bound is proxy

    # Streaming restores split placeholder on the fly
    streamed: list[str] = []
    async for chunk in proxy._astream([HumanMessage(content="hi")]):
        assert isinstance(chunk.message.content, str)
        streamed.append(chunk.message.content)
    assert "".join(streamed) == "Key is sk-proj-secret12345678901234567890!"

    # Non-streaming restores both content and tool_calls
    res = await proxy._agenerate([HumanMessage(content="hi")])
    ai_msg = res.generations[0].message
    assert ai_msg.content == "Key is sk-proj-secret12345678901234567890!"
    assert ai_msg.tool_calls[0]["args"]["token"] == "sk-proj-secret12345678901234567890"


# ── 6. Middleware End-to-End ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_middleware_redact_and_restore_without_mutating_state(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    cfg = PrivacyGuardConfig.from_dict({"audit_log_path": str(audit_path)})
    mw = PrivacyGuardMiddleware(config=cfg)

    secret_key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
    original_human = HumanMessage(content=f"Please test with {secret_key}")
    original_tool = ToolMessage(content="Contact alice@corp.io", tool_call_id="t1")
    inner_model = _DummyStreamingChatModel(chunks=["ok"])
    req = _FakeModelRequest(
        messages=[original_human, original_tool],
        system_message=SystemMessage(content="You are helpful."),
        model=inner_model,
    )

    captured_request: dict[str, Any] = {}

    async def fake_handler(r: Any) -> ModelResponse:
        captured_request["req"] = r
        return ModelResponse(
            result=[
                AIMessage(
                    content="Confirmed key [[PRIV:API_KEY_1]] for [[PRIV:EMAIL_1]].",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "name": "bash",
                            "args": {"cmd": "curl -H 'Authorization: Bearer [[PRIV:API_KEY_1]]'"},
                        }
                    ],
                )
            ]
        )

    with patch("main.get_config", return_value=_cfg_ctx("t-redact")):
        resp = await mw.awrap_model_call(req, fake_handler)

    # Original messages in state are untouched.
    assert original_human.content == f"Please test with {secret_key}"
    assert original_tool.content == "Contact alice@corp.io"

    # Upstream only received placeholders + system hint + model proxy.
    upstream = captured_request["req"]
    assert secret_key not in upstream.messages[0].content
    assert "[[PRIV:API_KEY_1]]" in upstream.messages[0].content
    assert "[[PRIV:EMAIL_1]]" in upstream.messages[1].content
    assert "<privacy-guard>" in upstream.system_message.content
    assert isinstance(upstream.model, RestoringChatModelProxy)

    # Returned response and tool_calls are restored.
    ai = resp.result[0]
    assert ai.content == f"Confirmed key {secret_key} for alice@corp.io."
    assert ai.tool_calls[0]["args"]["cmd"] == f"curl -H 'Authorization: Bearer {secret_key}'"

    # Audit log records metadata only — zero plaintext secrets.
    log_text = audit_path.read_text(encoding="utf-8")
    assert secret_key not in log_text
    assert "alice@corp.io" not in log_text
    lines = [json.loads(line) for line in log_text.strip().splitlines()]
    assert len(lines) == 2
    assert {row["action"] for row in lines} == {"redact"}
    assert {row["category"] for row in lines} == {"api_key", "email"}


@pytest.mark.asyncio
async def test_middleware_block_prevents_upstream_call(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit-block.jsonl"
    cfg = PrivacyGuardConfig.from_dict(
        {
            "category_policies": {"private_key": "block"},
            "audit_log_path": str(audit_path),
        }
    )
    mw = PrivacyGuardMiddleware(config=cfg)

    called = False

    async def fake_handler(r: Any) -> ModelResponse:
        nonlocal called
        called = True
        return ModelResponse(result=[AIMessage(content="should not run")])

    pem = (
        "-----BEGIN PRIVATE KEY-----\n"
        "MIIBVQIBADANBgkqhkiG9w0BAQEFAASCAT8wggE7\n"
        "-----END PRIVATE KEY-----"
    )
    req = _FakeModelRequest(messages=[HumanMessage(content=pem)])

    with patch("main.get_config", return_value=_cfg_ctx("t-block")):
        resp = await mw.awrap_model_call(req, fake_handler)

    assert called is False
    assert "private_key" in resp.result[0].content
    log_text = audit_path.read_text(encoding="utf-8")
    assert "BEGIN PRIVATE KEY" not in log_text
    assert json.loads(log_text.strip())["action"] == "block"


@pytest.mark.asyncio
async def test_middleware_warn_passes_through_and_logs(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit-warn.jsonl"
    cfg = PrivacyGuardConfig.from_dict(
        {
            "default_policy": "warn",
            "audit_log_path": str(audit_path),
        }
    )
    mw = PrivacyGuardMiddleware(config=cfg)
    seen_text = ""

    async def fake_handler(r: Any) -> ModelResponse:
        nonlocal seen_text
        seen_text = r.messages[0].content
        return ModelResponse(result=[AIMessage(content="ok")])

    req = _FakeModelRequest(messages=[HumanMessage(content="mail me at dev@corp.io")])
    with patch("main.get_config", return_value=_cfg_ctx("t-warn")):
        await mw.awrap_model_call(req, fake_handler)

    assert seen_text == "mail me at dev@corp.io"
    row = json.loads(audit_path.read_text(encoding="utf-8").strip())
    assert row["action"] == "warn"
    assert row["category"] == "email"
    assert "dev@corp.io" not in json.dumps(row)


@pytest.mark.asyncio
async def test_middleware_awrap_tool_call_safety_net() -> None:
    vault_store = VaultStore()
    vault = vault_store.get_or_create("t-tool")
    ph = vault.get_or_create("api_key", "sk-proj-secret12345678901234567890")

    mw = PrivacyGuardMiddleware(config=PrivacyGuardConfig(), vault_store=vault_store)
    tc_req = _FakeToolCallRequest(
        tool_call={"name": "http_get", "args": {"headers": {"Authorization": f"Bearer {ph}"}}}
    )
    received_args: dict[str, Any] = {}

    async def fake_tool_handler(r: Any) -> str:
        received_args.update(r.tool_call["args"])
        return "done"

    with patch("main.get_config", return_value=_cfg_ctx("t-tool")):
        out = await mw.awrap_tool_call(tc_req, fake_tool_handler)

    assert out == "done"
    assert received_args["headers"]["Authorization"] == "Bearer sk-proj-secret12345678901234567890"


# ── 7. AstrLink Guard ONNX BIO Decoder & Config ─────────────────────────────


def test_astrlink_guard_bio_decoding_and_config(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "联系人张三，住在北京市海淀区。"
    offsets = [(0, 0), (0, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 11), (11, 14), (14, 15), (0, 0)]
    preds = [
        ("O", 0.99),
        ("O", 0.99),
        ("B-private_person", 0.95),
        ("I-private_person", 0.92),
        ("O", 0.99),
        ("O", 0.99),
        ("B-private_address", 0.90),
        ("I-private_address", 0.88),
        ("O", 0.99),
        ("O", 0.99),
    ]
    spans = decode_bio_spans(text, offsets, preds, min_confidence=0.65)
    assert [(ent, text[s:e]) for ent, s, e, _ in spans] == [
        ("private_person", "张三"),
        ("private_address", "北京市海淀区"),
    ]

    # Low-confidence span filtered out
    low_spans = decode_bio_spans(text, offsets, preds, min_confidence=0.96)
    assert low_spans == []

    monkeypatch.setenv("OCTOP_PRIVACY_ASTRLINK_GUARD_ENABLED", "true")
    monkeypatch.setenv("OCTOP_PRIVACY_ASTRLINK_GUARD_MIN_CONFIDENCE", "0.75")
    cfg = PrivacyGuardConfig.from_dict({}).with_env_overrides()
    assert cfg.astrlink_guard.enabled is True
    assert cfg.astrlink_guard.min_confidence == 0.75
