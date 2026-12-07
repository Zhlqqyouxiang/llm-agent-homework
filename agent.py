"""Agent 组装：加载插件 -> 注册工具 -> 模型工具调用循环。

``run`` 通过 ``on_event`` 回调对外推送各阶段事件，便于终端实时展示
思考过程：thinking / tool_call / tool_result / answer_delta / done。
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable, Dict, List, Optional

from llm_client import DeepSeekClient, LLMError
from plugins import PluginRegistry
from tools import ToolManager
import websearch

OnEvent = Optional[Callable[..., Awaitable[None]]]

SYSTEM_PROMPT = (
    "你是一个挂载了网页检索工具的中文对话助手，用简体中文回答。规则：\n"
    "1. 只有问题需要最新事实、外部资料、具体数据，或训练截止后才出现的信息时，"
    "才调用 web_search。\n"
    "2. 概念解释、常识、历史事件、流行文化与网络梗等，优先结合你自身已有知识"
    "回答，不要为了“找来源”反复搜索。\n"
    "3. 若检索返回“未检索到相关结果”，不要再换同义词、换语种重复搜索；"
    "直接作答，并注明该结论基于已有知识、未检索到公开来源。\n"
    "4. 解释网络梗时，先给出通行含义（指向具体出处、人物、事件或作品内对象），"
    "再讲常见用法；不要靠字面拆词、谐音联想去推测一个并不存在的含义。"
    "若问题已点名某个游戏、圈层，且该梗在这个语境下有固定指向（如某英雄、"
    "某选手），应落到该具体对象上；只有梗本身与该语境无关时，才不要被平台名"
    "强行带偏。\n"
    "5. 如果你对某个小众、抽象梗的通行含义没有把握，必须明确说明“不确定，"
    "可能有多种说法”，不得把推测写成确定定义，更不要把字面联想当作梗的本义。\n"
    "6. 回答简洁有条理。"
)


class WebSearchAgent:
    """挂载 websearch 插件、能根据模型决策调用工具的对话 Agent。"""

    MAX_ROUNDS = 5

    def __init__(self, llm: DeepSeekClient, tool_manager: ToolManager,
                 registry: PluginRegistry):
        self.llm = llm
        self.tool_manager = tool_manager
        self.registry = registry
        self._tools_schema: List[Dict[str, Any]] = []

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
        """连接全部工具、建立索引并缓存工具 schema。"""
        await self.tool_manager.connect_all()
        self._tools_schema = await self.tool_manager.openai_tools()

    async def run(self, query: str, on_event: OnEvent = None) -> Dict[str, Any]:
        """跑一轮对话，返回最终回复与工具调用轨迹。

        ``on_event`` 为异步回调，接收事件名与关键字段：
        ``thinking`` / ``tool_call`` / ``tool_result`` /
        ``answer_delta`` / ``done``。
        """

        async def emit(kind: str, **payload: Any) -> None:
            if on_event is not None:
                await on_event(kind, **payload)

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        trace: List[Dict[str, Any]] = []
        final_content = ""
        empty_searches = 0

        for round_no in range(1, self.MAX_ROUNDS + 1):
            await emit("thinking", round=round_no)

            # 连续两次检索为空后，本轮不再提供工具，强制模型用已有知识作答
            tools = None if empty_searches >= 2 else self._tools_schema
            round_parts: List[str] = []
            message = await self.llm.astream(
                messages,
                tools=tools,
                on_delta=lambda text: round_parts.append(text),
            )
            messages.append(message)
            content = message.get("content") or ""
            tool_calls = message.get("tool_calls") or []

            if not tool_calls:
                final_content = content
                await emit("answer_delta", text=content)
                break

            # 工具轮里模型先说的过渡/判断文字，归类为决策旁白（思考过程）披露
            if content.strip():
                await emit("thought", round=round_no, text=content)

            for call in tool_calls:
                fn = call["function"]
                name = fn["name"]
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}

                await emit("tool_call", round=round_no, name=name,
                           arguments=arguments)
                result = await self.tool_manager.call_tool(name, arguments)
                trace.append({"round": round_no, "tool": name,
                              "arguments": arguments, "result": result})
                await emit("tool_result", round=round_no, name=name,
                           result=result)

                if result.startswith("未检索到"):
                    empty_searches += 1
                else:
                    empty_searches = 0

                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": result,
                })
        else:
            final_content = "已达到最大工具调用轮数，仍未得到最终回复。"

        await emit("done", reply=final_content, trace=trace)
        return {"reply": final_content, "trace": trace}
