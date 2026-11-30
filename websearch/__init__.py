"""websearch 插件包：清单所在目录与工具类导出。"""

from pathlib import Path

from .websearch_tool import WebSearchTool

PLUGIN_DIR = Path(__file__).resolve().parent

__all__ = ["WebSearchTool", "PLUGIN_DIR"]
