"""工具基类与工具描述定义，对齐 ms_agent.tools.base 的精简实现。

- ``Tool``：描述一个模型可调用的函数（名称、描述、参数 schema）；
- ``ToolBase``：所有工具集的抽象基类，声明 connect / 工具清单 / 分发调用三个契约。
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, List, Optional


class Tool(dict):
    """工具描述，字段与 ms_agent.llm.utils.Tool 对齐。

    字段：server_name、tool_name、description、parameters。
    """

    def __init__(self, server_name: Optional[str], tool_name: str,
                 description: str, parameters: Optional[Dict[str, Any]] = None):
        super().__init__(
            server_name=server_name,
            tool_name=tool_name,
            description=description,
            parameters=parameters or {"type": "object", "properties": {}, "required": []},
        )


class ToolBase:
    """所有工具集的基类，一个子类可管理多个函数。"""

    def __init__(self, config: Any = None):
        self.config = config

    async def connect(self) -> None:
        """连接或初始化工具资源，无需资源的工具留空即可。"""

    async def cleanup(self) -> None:
        """释放工具资源。"""

    async def get_tools(self) -> Dict[str, List[Tool]]:
        """返回 ``{server_name: [Tool, ...]}``，供工具管理器索引。"""
        return await self._get_tools_inner()

    @abstractmethod
    async def _get_tools_inner(self) -> Dict[str, List[Tool]]:
        """子类返回自身暴露的工具清单。"""

    @abstractmethod
    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        """按 server_name / tool_name 分发到具体函数并返回文本结果。"""
