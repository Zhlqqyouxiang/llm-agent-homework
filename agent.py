"""Agent 组装：加载插件 -> 注册工具 -> 模型工具调用循环。"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from llm_client import DeepSeekClient, LLMError
from plugins import PluginRegistry
from tools import ToolManager
import websearch


class WebSearchAgent:
    """挂载 websearch 插件、能根据模型决策调用工具的对话 Agent。"""

    MAX_ROUNDS = 5

    def __init__(self, llm: DeepSeekClient, tool_manager: ToolManager,
                 registry: PluginRegistry):
        self.llm = llm
        self.tool_manager = tool_manager
        self.registry = registry

    @classmethod
    def build(cls) -> "WebSearchAgent":
        """从环境变量与本地插件目录构建一个就绪 Agent。"""
        llm = DeepSeekClient.from_env()
        tool_manager = ToolManager(config=None)
        registry = PluginRegistry()

        manifest = registry.discover(websearch.PLUGIN_DIR)
        for tool_cls in registry.load_tool_classes(manifest):
            tool_manager.register_tool(tool_cls(config=None))
        return cls(llm, tool_manager, registry)

    async def prepare(self) -> None:
        """连接全部工具并建立索引。"""
        await self.tool_manager.connect_all()

    async def run(self, query: str) -> Dict[str, Any]:
        """跑一轮对话，返回最终回复与工具调用轨迹。"""
        messages: List[Dict[str, Any]] = [{"role": "user", "content": query}]
        trace: List[Dict[str, Any]] = []
        final_content = ""

        for _ in range(self.MAX_ROUNDS):
            tools_schema = await self.tool_manager.openai_tools()
            message = await self.llm.chat(messages, tools=tools_schema)
            messages.append(message)

            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                final_content = message.get("content") or ""
                break

            for call in tool_calls:
                fn = call["function"]
                name = fn["name"]
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result = await self.tool_manager.call_tool(name, arguments)
                trace.append({"tool": name, "arguments": arguments,
                              "result": result})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": result,
                })
        else:
            final_content = "已达到最大工具调用轮数，仍未得到最终回复。"

        return {"reply": final_content, "trace": trace}
