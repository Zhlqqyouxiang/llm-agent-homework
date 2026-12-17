"""WebSearch 工具集：网页检索 + 网页正文抓取，注册为 ms-agent 风格插件。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from tools.base import Tool, ToolBase

from . import engines


class WebSearchTool(ToolBase):
    """免 Key 网页检索与抓取工具，暴露 web_search 与 fetch_page 两个函数。"""

    SERVER_NAME = "websearch"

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
            ]
        }

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        return await getattr(self, tool_name)(**(tool_args or {}))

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
            lines.append(
                f"{i}. {item['title']}\n   链接：{item['url']}\n   摘要：{item['summary']}"
            )
        return "\n".join(lines)

    async def fetch_page(self, url: Optional[str] = None,
                         link: Optional[str] = None, **_kw: Any) -> str:
        url = (url or link or "").strip()
        if not url:
            return "工具调用缺少页面 URL，请补充链接后再试。"
        page = await engines.fetch_page(url)
        parts = [
            f"URL：{page['url']}",
            f"状态码：{page['status']}",
            f"正文字符数：{page['length']}",
            f"正文：\n{page['content']}",
        ]
        imgs = page.get("images") or []
        if imgs:
            parts.append("页面图片：" + " ; ".join(imgs))
        return "\n".join(parts)
