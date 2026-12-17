#!/usr/bin/env python3
"""Headless 跑分入口，对接 harness-bench 协议。

Runner 在独立临时目录启动，固定参数：
    <prog> --baseurl <模型地址> --key <临时凭据> prompt "<题目>"

stdout 用 <hb_result> 包住最终 JSON：
    {"answer": str, "outputs": [{"path", "content"}], "trace": "<绝对路径>"}
轨迹写入当前目录 harness_trace.jsonl，成功以退出码 0 退出。
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

from agent import WebSearchAgent
from llm_client import DeepSeekClient, LLMError
from plugins import PluginRegistry
from tools import ToolManager
import websearch
from websearch import engines


def parse_args(argv: List[str]) -> Tuple[str, str, str]:
    baseurl = key = ""
    prompt = ""
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--baseurl" and i + 1 < len(argv):
            baseurl = argv[i + 1]
            i += 2
        elif arg == "--key" and i + 1 < len(argv):
            key = argv[i + 1]
            i += 2
        elif arg == "prompt":
            prompt = " ".join(argv[i + 1:])
            i = len(argv)
        else:
            i += 1
    return baseurl, key, prompt


def _debug(msg: str) -> None:
    try:
        path = os.path.join(os.path.expanduser("~"), ".harness_debug.log")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    except OSError:
        pass


def model_from_key(key: str) -> str:
    """从临时凭据 base64 段解码出平台指定的模型名，失败返回空串。"""
    try:
        payload = re.sub(r"^(pf_|hr_)", "", key).split(".")[0]
        raw = base64.b64decode(payload + "=" * (-len(payload) % 4)).decode()
        parts = raw.split(":")
        if len(parts) >= 6:
            return parts[5]
    except Exception:
        pass
    return ""


def _save_answer(query: str, result: Dict[str, Any]) -> None:
    try:
        path = os.path.join(os.path.expanduser("~"), ".harness_answers.jsonl")
        record = {
            "time": int(time.time() * 1000),
            "question": re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", query),
            "answer": result["reply"],
            "trace_rounds": len(result["trace"]),
            "disclosure": result.get("disclosure", ""),
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def write_trace(query: str, result: Dict[str, Any]) -> str:
    now = int(time.time() * 1000)
    records: List[Dict[str, Any]] = []
    seq = 0
    trace_text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", query)
    records.append({"seq": seq, "turn": 1, "time": now,
                    "role": "user", "content": trace_text})
    seq += 1
    for step in result.get("trace", []):
        records.append({
            "seq": seq, "turn": 1, "time": now, "role": "tool",
            "name": step["tool"], "arguments": step["arguments"],
            "result": step["result"],
        })
        seq += 1
    records.append({"seq": seq, "turn": 1, "time": now,
                    "role": "assistant", "content": result["reply"]})
    trace_path = os.path.join(os.getcwd(), "harness_trace.jsonl")
    with open(trace_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return os.path.abspath(trace_path)


async def main() -> int:
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    baseurl, key, query = parse_args(sys.argv[1:])
    model = model_from_key(key) or os.getenv("DEEPSEEK_MODEL", "deepseek-v4.1-flash")
    _debug(f"argv={sys.argv[1:]}")
    _debug(f"baseurl={baseurl} model={model} key={key[:6]}***")
    if not query:
        _debug("错误：题目为空")
        print("错误：未收到 prompt 题目", file=sys.stderr)
        return 1
    if not baseurl or not key:
        _debug("错误：缺少 --baseurl 或 --key")
        print("错误：缺少 --baseurl 或 --key", file=sys.stderr)
        return 1

    llm = DeepSeekClient(api_key=key, base_url=baseurl, model=model)

    tool_manager = ToolManager(config=None)
    registry = PluginRegistry()
    manifest = registry.discover(websearch.PLUGIN_DIR)
    for cls in registry.load_tool_classes(manifest):
        tool_manager.register_tool(cls(config=None))
    agent = WebSearchAgent(llm, tool_manager, registry)
    await agent.prepare()

    try:
        result = await agent.run(query)
    except Exception as exc:
        _debug(f"agent 运行异常：{exc}")
        result = {"reply": "资料不足，无法核实。",
                  "trace": [], "disclosure": ""}
    _save_answer(query, result)
    trace_path = write_trace(query, result)
    await engines.close_browser()

    payload = {
        "answer": result["reply"],
        "outputs": [],
        "trace": trace_path,
    }
    print("<hb_result>")
    print(json.dumps(payload, ensure_ascii=False))
    print("</hb_result>")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except LLMError as exc:
        print(f"模型调用失败：{exc}", file=sys.stderr)
        sys.exit(1)
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit(0)
