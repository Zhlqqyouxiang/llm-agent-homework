"""实验四 TUI：像素风终端交互，实时展示思考过程与工具调用全过程。

运行：
    python main.py

命令：
    直接输入问题 -> Agent 思考、决策是否调用工具并流式回复；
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

# 像素风机器人头像（块字符绘制）
PIXEL_LOGO = r"""
  ▄████████▄
  █ ▄▄  ▄▄ █
  █  ████  █
  █ ▀▀▀▀▀▀ █
  █  █  █  █
  ▀████████▀
"""


def _print_trace(trace: list[dict]) -> None:
    if not trace:
        return
    table = Table(title="▪ 工具调用轨迹", show_lines=True,
                  header_style="bold cyan")
    table.add_column("轮次", style="blue")
    table.add_column("工具", style="cyan")
    table.add_column("参数", style="magenta")
    table.add_column("返回结果", style="green", overflow="fold")
    for step in trace:
        table.add_row(str(step.get("round", "-")), step["tool"],
                      str(step["arguments"]), step["result"][:500])
    console.print(table)


async def _on_event(kind: str, **payload) -> None:
    """Agent 阶段事件 -> 终端实时渲染思考过程与工具调用。"""
    if kind == "thinking":
        console.print(f"\n[bold blue]▸ 第 {payload['round']} 轮思考中…[/]")
    elif kind == "thought":
        console.print(
            f"[dim italic]💭 模型思考：{payload['text']}[/]")
    elif kind == "tool_call":
        console.print(
            f"[magenta]◆ 第 {payload['round']} 轮 · 调用工具 "
            f"[bold]{payload['name']}[/bold]  参数 {payload['arguments']}[/]")
    elif kind == "tool_result":
        snippet = payload["result"].replace("\n", " ").strip()
        tail = "…" if len(snippet) > 120 else ""
        console.print(
            f"[green]✔ 第 {payload['round']} 轮 · 工具返回："
            f"{snippet[:120]}{tail}[/]")
    elif kind == "answer_delta":
        # 最终回复逐段打印，不再等整段生成完
        console.print(payload["text"], end="")
    elif kind == "done":
        console.print()
        if payload.get("disclosure"):
            console.print(f"[dim cyan]🔧 {payload['disclosure']}[/]")


async def _handle(agent: WebSearchAgent, text: str) -> None:
    if text.startswith("/search "):
        keyword = text[len("/search "):].strip()
        result = await agent.tool_manager.call_tool(
            "websearch_web_search", {"query": keyword})
        console.print(Panel(result, title=f"▸ 直接检索：{keyword}",
                             border_style="green"))
        return

    result = await agent.run(text, on_event=_on_event)
    _print_trace(result["trace"])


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
        f"{PIXEL_LOGO}\n已加载插件：[bold cyan]{', '.join(plugins)}[/]\n"
        "输入问题开始对话 · `/search 关键词` 直接检索 · `/quit` 退出",
        title="[bold cyan]WebSearch Agent TUI[/]",
        border_style="blue", padding=(1, 2)))

    while True:
        try:
            text = console.input("\n[bold yellow]你 ▸ [/bold yellow]").strip()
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
    try:
        sys.exit(asyncio.run(main()))
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit(0)
