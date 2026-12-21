"""WebSearch 工具集：网页检索 + 网页正文抓取，注册为 ms-agent 风格插件。"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from tools.base import Tool, ToolBase

from . import engines


class WebSearchTool(ToolBase):
    """免 Key 网页检索与抓取工具，暴露 web_search / fetch_page / list_count。"""

    SERVER_NAME = "websearch"

    def __init__(self, config: Any = None):
        super().__init__(config)
        self._seen_urls: set[str] = set()

    async def connect(self) -> None:
        """无需建立长连接，占位以满足 ToolBase 生命周期契约。"""

    async def _get_tools_inner(self) -> Dict[str, Any]:
        return {
            self.SERVER_NAME: [
                Tool(
                    tool_name="web_search",
                    server_name=self.SERVER_NAME,
                    description=(
                        "Search the web for up-to-date external facts, data "
                        "or references. Common knowledge, historical events "
                        "and internet memes may have no results; do not retry "
                        "with synonyms when the result is empty."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search keyword or question.",
                            },
                            "num_results": {
                                "type": "integer",
                                "description": "Number of results (default 5).",
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                ),
                Tool(
                    tool_name="fetch_page",
                    server_name=self.SERVER_NAME,
                    description=(
                        "Fetch the readable main text of a given web page URL, "
                        "stripped of HTML tags and truncated."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "The page URL to fetch.",
                            },
                        },
                        "required": ["url"],
                        "additionalProperties": False,
                    },
                ),
                Tool(
                    tool_name="list_count",
                    server_name=self.SERVER_NAME,
                    description=(
                        "统计网站栏目列表页在某个日期区间内发布的条目数"
                        "（自动翻页）。传入 url（列表页第一页）、start_date、"
                        "end_date（YYYY-MM-DD），返回区间内精确条数与命中条目。"
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "栏目列表页第一页地址。",
                            },
                            "start_date": {
                                "type": "string",
                                "description": "起始日期 YYYY-MM-DD（含）。",
                            },
                            "end_date": {
                                "type": "string",
                                "description": "结束日期 YYYY-MM-DD（含）。",
                            },
                            "max_pages": {
                                "type": "integer",
                                "description": "最多翻页数，默认 40。",
                                "default": 40,
                            },
                        },
                        "required": ["url", "start_date", "end_date"],
                        "additionalProperties": False,
                    },
                ),
                Tool(
                    tool_name="douyin_profile",
                    server_name=self.SERVER_NAME,
                    description=(
                        "读取抖音博主个人主页公开标注的昵称、年龄、所在地、"
                        "IP 属地与简介。传入博主昵称或主页 URL；昵称先经头条"
                        "提及反查 sec_uid，再渲染主页解析资料。"
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "博主昵称或抖音主页 URL。",
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                ),
            ]
        }

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        args = dict(tool_args or {})
        inner = args.get("arguments")
        if isinstance(inner, dict):
            merged = dict(inner)
            for k, v in args.items():
                if k != "arguments":
                    merged.setdefault(k, v)
            args = merged
        elif isinstance(inner, str) and inner.strip():
            try:
                parsed = json.loads(inner)
                if isinstance(parsed, dict):
                    args = parsed
            except Exception:
                pass
        return await getattr(self, tool_name)(**args)

    async def web_search(self, query: Optional[str] = None,
                         keyword: Optional[str] = None,
                         num_results: Optional[int] = 5, **_kw: Any) -> str:
        query = (query or keyword or "").strip()
        if not query:
            return "工具调用缺少检索关键词 query，请补充搜索词后再试。"
        results: List[Dict[str, str]] = await engines.search_web(
            query, num_results=int(num_results or 5))
        if not results:
            return ("未检索到相关结果。请更换关键词或换信息来源方向"
                    "（官方公告、权威媒体、百科）再次检索；仍无结果时，"
                    "结合已有资料与自身知识给出推断，不要直接放弃作答。")
        lines = [f"检索关键词：{query}（共 {len(results)} 条）"]
        for i, item in enumerate(results, 1):
            summary = (item["summary"] or "").strip()
            if len(summary) > 230:
                summary = summary[:230] + "…"
            lines.append(
                f"{i}. {item['title']}\n   链接：{item['url']}\n   摘要：{summary}"
            )
        return "\n".join(lines)

    async def fetch_page(self, url: Optional[str] = None,
                         link: Optional[str] = None, **_kw: Any) -> str:
        url = (url or link or "").strip()
        if not url:
            return "工具调用缺少页面 URL，请补充链接后再试。"
        if url in self._seen_urls:
            return "提示：该 URL 本轮已抓取过，内容见上文；请直接利用已有信息作答，或换一个来源。"
        page = await engines.fetch_page(url)
        content = page.get("content") or ""
        if not content.startswith("提示："):
            self._seen_urls.add(url)
        parts = [
            f"URL：{page['url']}",
            f"状态码：{page['status']}",
            f"正文字符数：{page['length']}",
            f"正文：\n{content}",
        ]
        imgs = page.get("images") or []
        if imgs:
            parts.append("页面图片：" + " ; ".join(imgs))
        return "\n".join(parts)

    async def list_count(self, url: Optional[str] = None,
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None,
                         max_pages: Optional[int] = 40, **_kw: Any) -> str:
        url = (url or "").strip()
        if not url:
            return "工具调用缺少列表页 URL，请补充链接后再试。"
        return await engines.count_list(
            url, start_date or "", end_date or "", int(max_pages or 40))

    async def douyin_profile(self, query: Optional[str] = None,
                             **_kw: Any) -> str:
        query = (query or "").strip()
        if not query:
            return "工具调用缺少博主昵称或主页 URL，请补充后再试。"
        page = await engines.fetch_douyin_profile(query)
        parts = [f"URL：{page['url']}", f"正文：\n{page.get('content') or ''}"]
        imgs = page.get("images") or []
        if imgs:
            parts.append("页面图片：" + " ; ".join(imgs))
        return "\n".join(parts)
