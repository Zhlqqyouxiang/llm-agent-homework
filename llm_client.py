"""DeepSeek（OpenAI 兼容）对话客户端，支持流式输出与函数调用。

配置从环境变量 / .env 读取，密钥不硬编码。
- ``chat``：非流式获取完整消息（兼容旧调用）；
- ``astream``：SSE 流式产出文本分片，同时累积工具调用参数，
  可通过 ``on_delta`` 回调实时回传回复片段，降低等待感。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

import httpx


class LLMError(RuntimeError):
    """模型调用失败时抛出的可读错误。"""


_DSML_TAG = r"[｜|]{1,2}DSML[｜|]{1,2}"
_DSML_INVOKE_RE = re.compile(
    rf"<{_DSML_TAG} invoke name=\"([^\"]+)\">(.*?)</{_DSML_TAG} invoke>", re.S)
_DSML_PARAM_RE = re.compile(
    rf"<{_DSML_TAG} parameter name=\"([^\"]+)\" string=\"(true|false)\">(.*?)</{_DSML_TAG} parameter>",
    re.S)
_PLAIN_CALL_RE = re.compile(
    r"<tool_call>\s*([A-Za-z0-9_]+)\s*(\{.*?\})\s*</tool_call>", re.S)


def _parse_dsml_calls(text: str) -> tuple[List[Dict[str, Any]], str]:
    """从 DeepSeek 私有 DSML 文本解析工具调用，返回标准 tool_calls 与剥离后的旁白。"""
    calls: List[Dict[str, Any]] = []
    for m in _DSML_INVOKE_RE.finditer(text):
        name, body = m.group(1), m.group(2)
        args: Dict[str, Any] = {}
        for pm in _DSML_PARAM_RE.finditer(body):
            pname, is_str, val = pm.group(1), pm.group(2) == "true", pm.group(3)
            if is_str:
                args[pname] = val
            else:
                try:
                    args[pname] = json.loads(val)
                except json.JSONDecodeError:
                    args[pname] = val
        calls.append({"id": "", "type": "function",
                      "function": {"name": name,
                                   "arguments": json.dumps(args, ensure_ascii=False)}})
    clean = _DSML_INVOKE_RE.sub("", text)
    clean = re.sub(rf"</?{_DSML_TAG}[^>]*>", "", clean)
    return calls, clean.strip()


def _debug_log(msg: str) -> None:
    try:
        path = os.path.join(os.path.expanduser("~"), ".harness_debug.log")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    except OSError:
        pass


OnDelta = Optional[Callable[[str], Awaitable[None]]]


class DeepSeekClient:
    def __init__(self, api_key: str, base_url: str, model: str):
        if not api_key:
            raise LLMError("未配置 DEEPSEEK_API_KEY")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    @classmethod
    def from_env(cls) -> "DeepSeekClient":
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        base_url = os.getenv("DEEPSEEK_BASE_URL",
                              "https://api.deepseek.com/v1").strip()
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4.1-flash").strip()
        return cls(api_key, base_url, model)

    async def chat(self, messages: List[Dict[str, Any]],
                   tools: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """非流式返回完整消息（保留旧接口）。"""
        return await self.astream(messages, tools=tools)

    async def astream(self, messages: List[Dict[str, Any]],
                      tools: Optional[List[Dict[str, Any]]] = None,
                      on_delta: OnDelta = None) -> Dict[str, Any]:
        """带连接重试的流式请求，累积回复文本与工具调用。"""
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                return await self._astream_once(messages, tools, on_delta)
            except LLMError:
                raise
            except httpx.HTTPError as exc:
                last_exc = exc
                _debug_log(f"模型连接失败(第{attempt + 1}次): {exc}")
                if attempt < 1:
                    await asyncio.sleep(1)
        raise LLMError(f"模型连接失败：{last_exc}") from last_exc

    async def _astream_once(self, messages: List[Dict[str, Any]],
                            tools: Optional[List[Dict[str, Any]]] = None,
                            on_delta: OnDelta = None) -> Dict[str, Any]:
        """单次流式请求，累积回复文本与工具调用，返回组装后的 assistant 消息。

        ``on_delta`` 每收到一段回复文本就被调用一次（异步回调）。
        """
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        calls: Dict[int, Dict[str, str]] = {}

        endpoint = f"{self.base_url}/chat/completions"
        _debug_log(f"POST {endpoint} model={self.model}")

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=10.0, read=65.0,
                                      write=10.0, pool=10.0)) as client:
                async with client.stream(
                    "POST",
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                ) as resp:
                    if resp.status_code != 200:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        _debug_log(f"HTTP {resp.status_code} {body[:300]}")
                        raise LLMError(f"模型返回 {resp.status_code}: {body[:300]}")

                    chunks: List[Dict[str, Any]] = []
                    saw_sse = False
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        saw_sse = True
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunks.append(json.loads(data))
                        except json.JSONDecodeError:
                            continue
                    if not saw_sse:
                        raw = (await resp.aread()).decode("utf-8", errors="replace")
                        try:
                            chunks.append(json.loads(raw))
                        except json.JSONDecodeError:
                            _debug_log("响应既非 SSE 也非整包 JSON")
                            raise LLMError("模型返回无法解析的响应")

                    for chunk in chunks:
                        if chunk.get("error"):
                            err = chunk["error"]
                            msg = err.get("message", err) if isinstance(err, dict) else err
                            _debug_log(f"模型错误: {msg}")
                            raise LLMError(f"模型错误: {msg}")

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or choices[0].get("message") or {}

                        reasoning = (delta.get("reasoning_content")
                                     or delta.get("reasoning"))
                        if reasoning:
                            reasoning_parts.append(str(reasoning))

                        if delta.get("content"):
                            content_parts.append(delta["content"])
                            if on_delta is not None:
                                ret = on_delta(delta["content"])
                                if inspect.isawaitable(ret):
                                    await ret

                        for tc in (delta.get("tool_calls") or []):
                            idx = tc.get("index", 0)
                            slot = calls.setdefault(
                                idx, {"id": tc.get("id") or "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] = fn["name"]
                            fa = fn.get("arguments")
                            if isinstance(fa, dict):
                                slot["arguments"] = fa
                            elif fa:
                                slot["arguments"] = (slot["arguments"] or "") + fa
        except LLMError:
            raise

        tool_calls = [
            {"id": v["id"], "type": "function",
             "function": {"name": v["name"], "arguments": v["arguments"]}}
            for v in calls.values()
        ]
        if not tool_calls and content_parts:
            joined = "".join(content_parts)
            dsml_calls, clean = _parse_dsml_calls(joined)
            if dsml_calls:
                tool_calls = dsml_calls
                content_parts = [clean]
            plain_calls: List[Dict[str, Any]] = []
            for m in _PLAIN_CALL_RE.finditer(joined):
                plain_calls.append({"id": "", "type": "function",
                                    "function": {"name": m.group(1),
                                                 "arguments": m.group(2)}})
            if plain_calls:
                tool_calls = plain_calls
                content_parts = [_PLAIN_CALL_RE.sub("", joined).strip()]
        reasoning_text = "".join(reasoning_parts).strip()
        if not content_parts and not tool_calls and not reasoning_text:
            _debug_log("模型返回空内容：无文本、无工具调用、无思考内容")
            raise LLMError("模型返回空内容（无文本、无工具调用）")
        _debug_log(f"resp: content_chars={len(''.join(content_parts))} "
                   f"reasoning_chars={len(reasoning_text)} tool_calls={len(tool_calls)}")
        message: Dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts),
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        if reasoning_text:
            message["reasoning_content"] = reasoning_text
        return message
