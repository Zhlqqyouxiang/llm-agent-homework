"""插件清单（manifest）解析与校验。

对齐 ms_agent.plugins.manifest 的思路：每个插件目录下放一份 ``plugin.json``，
声明插件 id、版本、能力与可加载组件；解析后得到不可变的 ``PluginManifest``。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


class PluginError(ValueError):
    """插件清单缺失或非法时抛出。"""


@dataclass(frozen=True)
class PluginManifest:
    plugin_id: str
    name: str
    version: str
    description: str
    capabilities: List[str]
    components: Dict[str, List[str]]
    enabled: bool = True
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, root: str | Path) -> "PluginManifest":
        root_path = Path(root).expanduser().resolve()
        manifest_file = root_path / "plugin.json"
        if not manifest_file.exists():
            raise PluginError(f"插件目录缺少 plugin.json: {root_path}")
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))

        plugin_id = str(raw.get("plugin_id", "")).strip()
        if not plugin_id:
            raise PluginError("plugin.json 缺少必填字段 plugin_id")

        return cls(
            plugin_id=plugin_id,
            name=str(raw.get("name", plugin_id)),
            version=str(raw.get("version", "0.0.0")),
            description=str(raw.get("description", "")),
            capabilities=list(raw.get("capabilities", [])),
            components=dict(raw.get("components", {})),
            enabled=bool(raw.get("enabled", True)),
            raw=raw,
        )
