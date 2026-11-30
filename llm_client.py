"""DeepSeek（OpenAI 兼容）对话客户端。

通过 httpx 直连 ``/chat/completions``，支持函数调用（tools）。
配置从环境变量 / .env 读取，密钥不硬编码。
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx


class LLMError(RuntimeError):
    """模型调用失败时抛出的可读错误。"""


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
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()
        return cls(api_key, base_url, model)

    async def chat(self, messages: List[Dict[str, Any]],
                   tools: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if resp.status_code != 200:
                raise LLMError(f"模型返回 {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
        return data["choices"][0]["message"]
