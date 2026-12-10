"""Headless 跑分入口：供 harness-bench 在非交互模式下调用。

用法（Runner 在 `--` 后接入本程序）：
    python3 headless.py "题目"
    echo "题目" | python3 headless.py

题目优先取命令行参数；无参数时从 stdin 读取一行。
默认把最终答案输出到 stdout；设置环境变量 ``HARNESS_JSON=1`` 时
输出 ``{"reply", "trace", "disclosure"}`` JSON。轨迹同时写入当前目录
``harness_trace.json`` 作为产物留存。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime

from dotenv import load_dotenv

from agent import WebSearchAgent
from llm_client import LLMError


def _read_query() -> str:
    if len(sys.argv) > 1:
        return " ".join(sys.argv[1:]).strip()
    return sys.stdin.read().strip()


async def main() -> int:
    load_dotenv()
    query = _read_query()
    if not query:
        print("错误：未收到题目（可用命令行参数或 stdin 传入）", file=sys.stderr)
        return 1

    agent = WebSearchAgent.build()
    await agent.prepare()
    result = await agent.run(query)

    trace_path = os.path.join(os.getcwd(), "harness_trace.json")
    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(
            {"time": datetime.now().isoformat(timespec="seconds"),
             "query": query, "result": result},
            f, ensure_ascii=False, indent=2)

    if os.getenv("HARNESS_JSON") == "1":
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result["reply"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except LLMError as exc:
        print(f"模型调用失败：{exc}", file=sys.stderr)
        sys.exit(1)
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit(0)
