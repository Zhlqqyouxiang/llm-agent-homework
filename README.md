# 实验四：WebSearch Tool 接入插件管理与终端 TUI

在自实现的精简 Agent 框架中，参照 ModelScope-Agent（ms-agent）的工具与插件管理原理，
落地一个免 Key 的网页检索 / 正文抓取工具集，注册为插件，并用终端 TUI 跑通一次
由模型决策调用 websearch 工具并返回结果的对话。

## 目录结构

```
llm-agent-homework/
├── main.py                # TUI 入口：交互对话，展示工具调用轨迹与最终回复
├── agent.py               # Agent：加载插件、注册工具、模型工具调用循环
├── llm_client.py          # DeepSeek（OpenAI 兼容）对话客户端
├── requirements.txt       # 运行依赖
├── .env.example           # 配置模板（复制为 .env 后填写，.env 不提交 git）
├── test_websearch.py      # 离线单测（无需 Key 与网络）
├── screenshots/           # 跑通截图
│   ├── search_direct.png      # /search 直接检索结果
│   └── agent_tool_call.png    # 模型调用工具并生成回复的完整过程
├── tools/
│   ├── base.py            # Tool 描述 + ToolBase 抽象基类
│   └── tool_manager.py     # 注册 / 索引 / 分发调用
├── plugins/
│   ├── manifest.py        # plugin.json 清单解析与校验
│   └── registry.py        # 插件注册表 + 按清单反射加载组件
└── websearch/
    ├── plugin.json         # websearch 插件清单
    ├── engines.py          # DeepSeek 检索/抓取 + 裸 HTTP 兜底 + Playwright headless 渲染
    └── websearch_tool.py   # WebSearchTool(ToolBase)：web_search / fetch_page
```

## 检查点对照

| 课程要求 | 对应实现 |
| --- | --- |
| 命令行聊天形式 | `main.py`：rich 终端 TUI，对话触发工具、展示轨迹表与回复面板 |
| web-search（网页检索） | `websearch/engines.py` 的 `search_web` |
| web-fetch（正文抓取） | `websearch/engines.py` 的 `fetch_page` |
| 多 search backend 融合 | `search_web` 走 DeepSeek 官方 search；`fetch_page` 融合 DeepSeek fetch、裸 HTTP、headless 渲染兜底 |
| 插件管理（参照 ms-agent） | `plugin.json` 清单 + `PluginRegistry` 反射加载工具类 + `ToolManager` 注册分发 |

## 环境准备

依赖 httpx、rich、python-dotenv、playwright：

```bash
pip install -r requirements.txt
# headless 渲染所需浏览器二进制（轻量 headless-shell）
python3 -m playwright install chromium-headless-shell
```

复制配置模板并填写（`.env` 已被 `.gitignore` 忽略，不会提交）：

```bash
cp .env.example .env
```

`.env` 内容：

```
DEEPSEEK_API_KEY=sk-你的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-v4.1-flash
```

> 使用 agent2api 等反代服务时，把 `DEEPSEEK_BASE_URL` 改成反代地址，
> `DEEPSEEK_API_KEY` 填反代 token 即可，代码无需改动。

## 运行

在项目根目录执行：

```bash
python3 main.py
```

- **直接输入问题**：Agent 先做一次确定性预检索并入上下文，再由模型决策是否补充调用 websearch 工具，结束后披露本轮检索 / 抓取调用次数；
- **`/search <关键词>`**：不经模型，直接调用检索工具演示；
- **`/quit`**（或 `/exit`）：退出。

示例对话：输入「请调用 websearch_web_search 工具搜索 function calling」，
模型决策调用 `websearch_web_search`（参数 `query`、`num_results`），
工具返回结果后模型甄别相关性并归纳要点。

## Headless 跑分（harness-bench）

`headless.py` 是非交互入口，对接 Runner 协议。Runner 在独立临时目录启动，固定传参：

```
<prog> --baseurl <模型地址> --key <临时凭据> prompt "<题目>"
```

- `--baseurl` / `--key`：平台本题的模型服务地址与临时凭据（Bearer），优先于本地 `.env`；
- `prompt`：固定子命令，其后一个字符串即题目；
- 成功后 stdout 用 `<hb_result>` 包住 JSON：`{"answer", "outputs", "trace"}`，
  其中 `trace` 为轨迹文件 `harness_trace.jsonl` 的绝对路径；退出码 0。

Runner 侧命令形如：

```bash
harness-bench run --data-id websearch-bench@v1 -- /home/zzz/Desktop/LLM/llm-agent-homework/headless.py
```

## 离线测试（无需 Key、无需联网）

```bash
pytest test_websearch.py -v
```

覆盖：清单解析、反射加载工具类、工具 schema、工具名分发。

## 与 ms-agent 原理对照

| ms-agent 源码 | 本项目对应 | 职责 |
| --- | --- | --- |
| `tools/base.py` `ToolBase` | `tools/base.py` `ToolBase` | 工具生命周期：connect、工具清单、call_tool 分发 |
| `llm/utils.py` `Tool` | `tools/base.py` `Tool` | 工具描述：名称、描述、参数 schema |
| `tools/tool_manager.py` | `tools/tool_manager.py` | 注册工具集、索引函数、按名分发调用 |
| `plugins/manifest.py` | `plugins/manifest.py` | 解析校验 plugin.json 清单 |
| `plugins/registry.py` | `plugins/registry.py` | 插件注册表、清单缓存、反射加载组件 |
| `tui/` | `main.py` | 终端交互界面，展示工具调用与回复 |

### 插件加载流程

1. `plugins/registry.py` 读取 `websearch/plugin.json`，解析为 `PluginManifest`；
2. 按 `components.tools` 中的类路径反射加载 `WebSearchTool`；
3. 实例化后交给 `ToolManager.register_tool` 注册；
4. `connect_all` 连接工具并建立函数索引，转换为模型可见的 function-calling schema；
5. 模型返回工具调用时，`ToolManager.call_tool` 按全名分发到具体函数，结果回填对话。

## 备注

- 检索走 DeepSeek 官方 search 端点；抓取依次为 DeepSeek fetch、裸 HTTP（桌面/移动 UA）、Playwright headless 渲染兜底；裸 HTTP 正文过短或命中登录墙/JS 空壳时才触发 headless，单页限时 8s；
- 对外工具名为 `websearch_web_search`（`server_tool` 下划线拼接），
  function.name 仅允许 `[a-zA-Z0-9_-]`，不能含冒号。
