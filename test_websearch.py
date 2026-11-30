"""websearch 插件与工具的离线测试，无需真实网络与模型 Key。

运行：
    pytest test_websearch.py -v
"""

import asyncio

import pytest

from plugins import PluginRegistry
from websearch import PLUGIN_DIR
from websearch.websearch_tool import WebSearchTool


def test_manifest_parse():
    registry = PluginRegistry()
    manifest = registry.discover(PLUGIN_DIR)
    assert manifest.plugin_id == "websearch"
    assert "websearch.websearch_tool.WebSearchTool" in manifest.components["tools"]
    assert manifest.enabled is True


def test_registry_loads_tool_class():
    registry = PluginRegistry()
    manifest = registry.discover(PLUGIN_DIR)
    classes = registry.load_tool_classes(manifest)
    assert classes == [WebSearchTool]


def test_tool_schema():
    tool = WebSearchTool(config=None)
    schema = asyncio.run(tool.get_tools())
    server = schema["websearch"]
    names = {t["tool_name"] for t in server}
    assert names == {"web_search", "fetch_page"}
    for item in server:
        assert item["description"]
        assert item["parameters"]["type"] == "object"


def test_web_search_dispatch(monkeypatch):
    async def fake_search(query, num_results=5):
        return [{"title": "示例标题", "url": "https://example.com", "summary": "示例摘要"}]

    monkeypatch.setattr("websearch.engines.search_web", fake_search)
    tool = WebSearchTool(config=None)
    result = asyncio.run(tool.call_tool("websearch", tool_name="web_search",
                                        tool_args={"query": "agent"}))
    assert "示例标题" in result
    assert "https://example.com" in result
