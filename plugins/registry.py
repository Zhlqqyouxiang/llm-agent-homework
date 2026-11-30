"""插件注册表：维护已安装插件清单，并按清单反射加载组件。

对齐 ms_agent.plugins.registry 的精简职责：
    磁盘清单 -> 内存 manifest 缓存 -> 按 components 反射加载工具类。
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, List

from .manifest import PluginManifest, PluginError


def _resolve(dotted: str) -> Any:
    module_path, _, class_name = dotted.rpartition(".")
    if not module_path or not class_name:
        raise PluginError(f"非法组件路径: {dotted}")
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


class PluginRegistry:
    def __init__(self) -> None:
        self._manifests: Dict[str, PluginManifest] = {}

    def register(self, manifest: PluginManifest) -> None:
        self._manifests[manifest.plugin_id] = manifest

    def discover(self, plugin_dir: str | Path) -> PluginManifest:
        """解析指定目录下的 plugin.json 并注册，返回清单。"""
        manifest = PluginManifest.parse(plugin_dir)
        self.register(manifest)
        return manifest

    def list_plugins(self) -> List[PluginManifest]:
        return list(self._manifests.values())

    def get(self, plugin_id: str) -> PluginManifest:
        return self._manifests[plugin_id]

    def load_tool_classes(self, manifest: PluginManifest) -> List[Any]:
        """按清单 components.tools 反射加载工具类（不实例化）。"""
        classes: List[Any] = []
        for dotted in manifest.components.get("tools", []):
            classes.append(_resolve(dotted))
        return classes
