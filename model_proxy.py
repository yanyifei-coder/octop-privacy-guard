"""Transparent BaseChatModel proxy for real-time streaming placeholder restoration.

LangGraph streams ``AIMessageChunk`` tokens directly from the underlying chat
model during ``stream_mode="messages"`` before ``awrap_model_call`` returns.
Wrapping ``request.model`` with ``RestoringChatModelProxy`` ensures that
placeholders like ``[[PRIV:API_KEY_1]]`` are restored on the fly as chunks
stream out, even when a placeholder is split across multiple tokens.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from langchain_core.tools import BaseTool
from pydantic import ConfigDict

try:
    from .vault import SessionVault, StreamRestorer, restore_message
except ImportError:  # pragma: no cover - direct import in standalone tests
    from vault import SessionVault, StreamRestorer, restore_message  # type: ignore[no-redef]


def _restore_chunk_content(content: Any, restorer: StreamRestorer) -> Any:
    if isinstance(content, str):
        return restorer.feed(content)
    if isinstance(content, list):
        out: list[Any] = []
        for block in content:
            if isinstance(block, str):
                out.append(restorer.feed(block))
            elif (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                updated = dict(block)
                updated["text"] = restorer.feed(block["text"])
                out.append(updated)
            else:
                out.append(block)
        return out
    return content


def _copy_chunk_with_content(chunk: ChatGenerationChunk, new_content: Any) -> ChatGenerationChunk:
    msg = chunk.message
    model_copy = getattr(msg, "model_copy", None)
    new_msg = model_copy(update={"content": new_content}) if callable(model_copy) else msg
    return ChatGenerationChunk(
        message=new_msg,
        generation_info=chunk.generation_info,
    )


def _restore_chat_result(
    result: ChatResult,
    vault: SessionVault,
    *,
    restore_text_content: bool,
    restore_tool_calls: bool,
) -> ChatResult:
    new_generations: list[ChatGeneration] = []
    for gen in result.generations:
        restored_msg = restore_message(
            gen.message,
            vault,
            restore_text_content=restore_text_content,
            restore_tool_calls=restore_tool_calls,
        )
        new_generations.append(
            ChatGeneration(message=restored_msg, generation_info=gen.generation_info)
        )
    return ChatResult(generations=new_generations, llm_output=result.llm_output)


class RestoringChatModelProxy(BaseChatModel):
    """Thin proxy around a ``BaseChatModel`` that restores session placeholders."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner_model: Any
    vault: SessionVault
    restore_text_content: bool = True
    restore_tool_calls: bool = True

    @property
    def _llm_type(self) -> str:
        inner_type = getattr(self.inner_model, "_llm_type", "chat_model")
        return f"privacy_guard_proxy:{inner_type}"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        inner_params = getattr(self.inner_model, "_identifying_params", None)
        return dict(inner_params) if isinstance(inner_params, dict) else {}

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessageChunk]:
        inner_bind = getattr(self.inner_model, "bind_tools", None)
        if callable(inner_bind):
            bind_kwargs = dict(kwargs)
            if tool_choice is not None:
                bind_kwargs["tool_choice"] = tool_choice
            bound = inner_bind(tools, **bind_kwargs)
            if isinstance(bound, RunnableBinding):
                return RunnableBinding(
                    bound=self,
                    kwargs=dict(bound.kwargs),
                    config=bound.config,
                    config_factories=list(bound.config_factories),
                )
        return super().bind_tools(tools, tool_choice=tool_choice, **kwargs)  # type: ignore[return-value]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = self.inner_model._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        return _restore_chat_result(
            result,
            self.vault,
            restore_text_content=self.restore_text_content,
            restore_tool_calls=self.restore_tool_calls,
        )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = await self.inner_model._agenerate(
            messages, stop=stop, run_manager=run_manager, **kwargs
        )
        return _restore_chat_result(
            result,
            self.vault,
            restore_text_content=self.restore_text_content,
            restore_tool_calls=self.restore_tool_calls,
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        restorer = StreamRestorer(self.vault)
        for chunk in self.inner_model._stream(messages, stop=stop, run_manager=None, **kwargs):
            if self.restore_text_content:
                new_content = _restore_chunk_content(chunk.message.content, restorer)
                chunk = _copy_chunk_with_content(chunk, new_content)
            if run_manager is not None:
                text = chunk.message.content if isinstance(chunk.message.content, str) else ""
                run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk

        if self.restore_text_content:
            tail = restorer.flush()
            if tail:
                tail_chunk = ChatGenerationChunk(message=AIMessageChunk(content=tail))
                if run_manager is not None:
                    run_manager.on_llm_new_token(tail, chunk=tail_chunk)
                yield tail_chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        restorer = StreamRestorer(self.vault)
        async for chunk in self.inner_model._astream(
            messages, stop=stop, run_manager=None, **kwargs
        ):
            if self.restore_text_content:
                new_content = _restore_chunk_content(chunk.message.content, restorer)
                chunk = _copy_chunk_with_content(chunk, new_content)
            if run_manager is not None:
                text = chunk.message.content if isinstance(chunk.message.content, str) else ""
                await run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk

        if self.restore_text_content:
            tail = restorer.flush()
            if tail:
                tail_chunk = ChatGenerationChunk(message=AIMessageChunk(content=tail))
                if run_manager is not None:
                    await run_manager.on_llm_new_token(tail, chunk=tail_chunk)
                yield tail_chunk
