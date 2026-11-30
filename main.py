"""实验四 TUI：终端交互对话，展示模型决策并调用 websearch 工具的全过程。

运行：
    python main.py

命令：
    直接输入问题 -> Agent 决定是否调用工具并回复；
    /search <关键词> -> 不经模型，直接调用 websearch 工具演示；
    /quit -> 退出。
"""

from __future__ import annotations

import asyncio
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent import WebSearchAgent
from llm_client import LLMError

console = Console()


def _print_trace(trace: list[dict]) -> None:
    if not trace:
        return
    table = Table(title="工具调用轨迹", show_lines=True)
    table.add_column("工具", style="cyan")
    table.add_column("参数", style="magenta")
    table.add_column("返回结果", style="green")
    for step in trace:
        table.add_row(step["tool"], str(step["arguments"]),
                      step["result"][:500])
    console.print(table)


async def _handle(agent: WebSearchAgent, text: str) -> None:
    if text.startswith("/search "):
        keyword = text[len("/search "):].strip()
        result = await agent.tool_manager.call_tool(
            "websearch_web_search", {"query": keyword})
        console.print(Panel(result, title=f"直接检索：{keyword}", border_style="green"))
        return

    result = await agent.run(text)
    _print_trace(result["trace"])
    console.print(Panel(result["reply"], title="Agent 回复", border_style="cyan"))


async def main() -> int:
    load_dotenv()
    try:
        agent = WebSearchAgent.build()
        await agent.prepare()
    except LLMError as exc:
        console.print(f"[red]初始化失败：{exc}[/red]")
        return 1

    plugins = [p.plugin_id for p in agent.registry.list_plugins()]
    console.print(Panel(
        f"已加载插件：{', '.join(plugins)}\n输入问题开始对话，/search 直接检索，/quit 退出。",
        title="WebSearch Agent TUI", border_style="blue"))

    while True:
        try:
            text = console.input("[bold yellow]你：[/bold yellow]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        try:
            await _handle(agent, text)
        except LLMError as exc:
            console.print(f"[red]调用失败：{exc}[/red]")
        except Exception as exc:  # noqa: BLE001 终端兜底，保证会话不中断
            console.print(f"[red]出错：{exc}[/red]")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
