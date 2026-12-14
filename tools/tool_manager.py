"""工具管理器：注册工具集、索引函数 schema、分发模型调用。

对齐 ms_agent.tools.tool_manager 的精简流程：
    register_tool -> connect -> 索引工具清单 -> call_tool 分发到具体 ToolBase。

对外暴露给模型的函数名使用 ``server_tool`` 形式（下划线拼接），
满足 OpenAI / DeepSeek 对 function name 的字符约束（仅字母、数字、下划线、连字符）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .base import ToolBase


class ToolManager:
    def __init__(self, config: Any = None):
        self.config = config
        self._tools: List[ToolBase] = []
        self._index: Dict[str, Tuple[ToolBase, str, str, dict]] = {}

    @staticmethod
    def _legal_name(server: str, tool_name: str) -> str:
        return f"{server}_{tool_name}"

    def register_tool(self, tool: ToolBase) -> None:
        """追加一个工具集实例。"""
        self._tools.append(tool)

    async def connect_all(self) -> None:
        """连接全部已注册工具，并建立函数索引。"""
        for tool in self._tools:
            await tool.connect()
        await self._index_tools()

    async def _index_tools(self) -> None:
        self._index.clear()
        for tool in self._tools:
            for server_name, tool_list in (await tool.get_tools()).items():
                for schema in tool_list:
                    legal = self._legal_name(server_name, schema["tool_name"])
                    self._index[legal] = (
                        tool, server_name, schema["tool_name"], dict(schema))

    async def openai_tools(self) -> List[Dict[str, Any]]:
        """把索引中的函数转成 OpenAI function-calling 工具描述。"""
        result: List[Dict[str, Any]] = []
        for legal, (_tool, _server, _name, schema) in self._index.items():
            result.append({
                "type": "function",
                "function": {
                    "name": legal,
                    "description": schema["description"],
                    "parameters": schema["parameters"],
                },
            })
        return result

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """按函数名分发调用，返回工具文本结果。兼容短名与 ``server:tool`` 写法。"""
        if ":" in name:
            server, tool_name = name.split(":", 1)
            name = self._legal_name(server, tool_name)
        key = name
        if key not in self._index:
            short = name.split("_")[-1]
            for legal in self._index:
                if legal == short or legal.endswith("_" + short):
                    key = legal
                    break
        if key not in self._index:
            return f"错误：未知工具 {name}"
        tool, server_name, tool_name, _schema = self._index[key]
        return await tool.call_tool(server_name, tool_name=tool_name,
                                    tool_args=arguments or {})
