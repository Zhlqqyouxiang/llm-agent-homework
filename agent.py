"""Agent 组装：加载插件 -> 注册工具 -> 模型工具调用循环。

``run`` 通过 ``on_event`` 回调对外推送各阶段事件，便于终端实时展示
思考过程：thinking / tool_call / tool_result / answer_delta / done。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

from llm_client import DeepSeekClient, LLMError, _debug_log
from plugins import PluginRegistry
from tools import ToolManager
import websearch
from websearch import engines

OnEvent = Optional[Callable[..., Awaitable[None]]]

_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_ARGS_OBJ_RE = re.compile(r"\{[^{}]*\}")
_WEB_IMG_RE = re.compile(
    r"https?://[^\s;）)\"'<>]+?\.(?:jpg|jpeg|png|webp|gif)(?:\?[^\s;）)\"'<>]*)?"
    r"|https?://[^\s;）)\"'<>]*(?:sinaimg\.cn|douyinpic\.com|zhimg\.com|"
    r"hdslb\.com|xhscdn\.com|kwimgs\.com)[^\s;）)\"'<>]*", re.I)
_MARKUP_RE = re.compile(
    r"(<\|{1,2}[^>]*>|＜｜[^＞]*＞|<｜[^>]*>|｜DSML｜｜)")
_TOOL_BLOCK_RE = re.compile(
    r"<[｜|]{1,2}DSML[｜|]{1,2}\s*calls>.*?</[｜|]{1,2}DSML[｜|]{1,2}\s*calls>"
    r"|<[｜|]{1,2}DSML[｜|]{1,2}\s*invoke\b[^>]*>.*?</[｜|]{1,2}DSML[｜|]{1,2}\s*invoke>"
    r"|<tool_call>.*?</tool_call>", re.S | re.I)

SYSTEM_PROMPT = (
    "你是联网研究助手，使用简体中文作答。任务是查证事实、读取公开网页和平台数据，"
    "给出可靠、可核对的结论。\n"
    "工作方法：\n"
    "1. 涉及具体网站、账号、最新数据、统计、榜单、图片或不确定事实时，先检索并打开"
    "原始页面，不要只凭记忆作答；纯常识才直接回答。\n"
    "2. 先 web_search 找官方入口，再用 fetch_page 读正文、图片和页面链接。读完后先看"
    "“页面链接”中的栏目导航、更多/下一页/详情入口，再决定下一步；页面只显示摘要时，"
    "打开完整列表或详情页。官方页面因网络/风控打不开时，可尝试可访问的第三方统计页、"
    "缓存或搜索索引内容，注明来源与更新时间，不把第三方估算当作官方字段。\n"
    "3. 目标是博主主页、作品/博文列表、视频列表时，优先 platform_data（platform 可填"
    " douyin、weibo、zhihu、bilibili、xiaohongshu、kuaishou、toutiao，query 传昵称或"
    "主页 URL）。需要定位某条作品/博文时，用 keyword 传标题或主题词在近期列表中筛选。\n"
    "4. 公告、通知、论文或条目数量统计：先找到现行列表页，再用 list_count(url, "
    "start_date, end_date) 自动翻页计数；旧链接失效或页面为空时，通过首页导航、"
    "“更多/查看更多”、站点搜索或相邻栏目找到现行列表，不要把单个失效地址当成"
    "“没有数据”。\n"
    "5. 主页、榜单、图表等信息可能在图片中：读取并核对图片中的昵称、数值、日期、"
    "名次；折线图先看图例和坐标轴，再按题目要求的整数点或区间逐点比较，两线相等或"
    "无法分辨时不要算作“高于”；忽略头像、logo、按钮、水印等非正文图。\n"
    "6. 区分发布日期与事件日期、统计周期与发布时间；数字、昵称、标题、日期以原始"
    "页面正文或图片为准，不臆造形近字或近似值。\n"
    "7. 表格按行列读取，注意同一行的编号、名称、数值对应关系，不要跨行混读；页面上"
    "只显示近期/摘要时，查找“全部/更多/历史/详情”或“full log/full public log/更新日志”"
    "入口。\n"
    "8. 页面未提供排序或全局数据时，不要声称“最高/第一”；只能报告已读取范围内可"
    "确认的事实，并说明范围或存疑。\n"
    "9. 平台账号字段以官方主页/公开接口为准；主页未公开的字段不要用第三方推算冒充"
    "官方字段；若必须引用第三方，明确标注来源与不确定性。\n"
    "10. 昵称有前后缀、改名或同名账号差异时，用账号 ID、认证、简介、作品等核对身份；"
    "无法确认时说明同名/近似账号风险。\n"
    "11. 资料不足时继续换来源检索；确实找不到时，简洁说明缺少什么，并给出有依据的"
    "有限结论，不要把猜测写成事实。\n"
    "12. 最终只写结论与必要的依据/来源 URL；不输出工具调用标记、抓取过程或无关内容。\n"
    "13. 工具调用预算有限，优先高效路径；同一页面不要反复抓取，信息足够后直接作答。\n"
    "14. 内部思考要简短，围绕关键事实快速判断，不要长篇推演、反复自我推翻；"
    "资料不足时直接给出有依据的有限结论并标注存疑。\n"
)

MAX_WEB_IMAGES = 2
TOOL_HISTORY_CHARS = 2000
TOOL_HEAD_CHARS = 1500
TOOL_TAIL_CHARS = 500
# 单轮内部思考超过该长度视为陷入长推演，提前收口，避免 Token 用量异常。
REASONING_ROUND_LIMIT = 6000
# 兜底答案所保留的思考摘要长度，避免把超长 reasoning 全量带回请求。
REASONING_FALLBACK_CHARS = 1500


def _truncate_history_result(text: str) -> str:
    text = str(text or "")
    if len(text) <= TOOL_HISTORY_CHARS:
        return text
    head = text[:TOOL_HEAD_CHARS]
    tail = text[-TOOL_TAIL_CHARS:]
    return (f"{head}\n…（中间省略 "
            f"{len(text) - TOOL_HEAD_CHARS - TOOL_TAIL_CHARS} 字）…\n{tail}")


def _strip_tool_markup(text: str) -> str:
    """剔除工具调用标记，但保留换行，供需要按行/分段处理的兜底逻辑使用。"""
    text = _TOOL_BLOCK_RE.sub(" ", text or "")
    return _MARKUP_RE.sub(" ", text).strip()


def _clean_markup(text: str) -> str:
    """剔除答案正文里残留的工具调用标记，避免污染最终答案。"""
    return re.sub(r"\s{2,}", " ", _strip_tool_markup(text)).strip()


_REASONING_LINE_RE = re.compile(
    r"^\s*(?:final\s+answer|final\s+conclusion|answer|最终答案|最终结论|结论|答案)"
    r"\s*[:：]\s*(.+?)\s*$", re.I)


def _reasoning_answer(text: str) -> str:
    """从只有 reasoning_content 的响应里提取一个尽量简短的结论。

    只作为最终作答失败后的兜底；正常有 content 的路径不会用到。
    优先取 reasoning 末尾带“Answer/最终答案/结论”的段落，否则取最后一段。
    """
    cleaned = _strip_tool_markup(text)
    if not cleaned:
        return ""
    for line in reversed(cleaned.splitlines()):
        match = _REASONING_LINE_RE.match(line)
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return candidate[:2000]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    if paragraphs:
        return paragraphs[-1][-2000:]
    return cleaned[-2000:]


def _unwrap(obj: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        return obj
    inner = obj.get("arguments")
    if isinstance(inner, dict):
        merged: Dict[str, Any] = dict(inner)
        for key, value in obj.items():
            if key != "arguments":
                merged.setdefault(key, value)
        if isinstance(merged.get("arguments"), (dict, str)):
            merged = _unwrap(merged)
        return merged
    if isinstance(inner, str) and inner.strip():
        try:
            parsed = json.loads(inner)
            if isinstance(parsed, dict):
                merged = dict(parsed)
                for key, value in obj.items():
                    if key != "arguments":
                        merged.setdefault(key, value)
                if isinstance(merged.get("arguments"), (dict, str)):
                    merged = _unwrap(merged)
                return merged
        except json.JSONDecodeError:
            pass
    return obj


def _parse_arguments(raw_args: Any) -> Dict[str, Any]:
    value = raw_args
    for _ in range(4):
        if isinstance(value, str):
            if not value.strip():
                return {}
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                break
            continue
        if (isinstance(value, dict) and "arguments" in value
                and isinstance(value.get("arguments"), (dict, str))):
            value = _unwrap(value)
            continue
        break
    if isinstance(value, dict):
        return _unwrap(value)
    if isinstance(raw_args, str):
        merged: Dict[str, Any] = {}
        for match in _ARGS_OBJ_RE.finditer(raw_args):
            try:
                merged.update(_unwrap(json.loads(match.group(0))))
            except json.JSONDecodeError:
                continue
        return merged
    return {}


def split_prompt_images(query: str) -> tuple[str, List[str]]:
    """拆出题面文本与 Markdown 图片链接。"""
    urls = _IMG_RE.findall(query)
    text = _IMG_RE.sub("", query).strip()
    return text, urls


def _extract_image_refs(result: str) -> List[tuple[str, str]]:
    """提取工具结果中的图片 URL 及其所在行，供多模态核对。"""
    refs: List[tuple[str, str]] = []
    for match in _WEB_IMG_RE.finditer(result or ""):
        url = match.group(0).rstrip(".,)")
        line_start = result.rfind("\n", 0, match.start()) + 1
        line_end = result.find("\n", match.end())
        context = result[line_start:line_end if line_end != -1 else len(result)]
        refs.append((url, re.sub(r"\s+", " ", context).strip()[:220]))
    return refs


async def _download_ref(item: tuple[str, str],
                        referer: Optional[str]) -> tuple[tuple[str, str], Optional[str]]:
    url, _context = item
    return item, await engines.download_image(url, referer=referer)


def _image_user_content(labels: List[str], image_data: List[str]) -> Dict[str, Any]:
    lines = ["以下是工具返回页面中的配图，按顺序编号："]
    for index, label in enumerate(labels, 1):
        lines.append(f"图{index}：{label}")
    lines.append("请识别并核对图片中的文字、昵称、数值、日期、图表或榜单信息。")
    return {
        "role": "user",
        "content": [{"type": "text", "text": "\n".join(lines)}] + [
            {"type": "image_url", "image_url": {"url": data}}
            for data in image_data
        ],
    }


class WebSearchAgent:
    """挂载 websearch 插件、能根据模型决策调用工具的对话 Agent。"""

    MAX_ROUNDS = 6
    SOFT_DEADLINE = 120.0
    HARD_DEADLINE = 170.0
    FINALIZE_RESERVE = 10.0

    def __init__(self, llm: DeepSeekClient, tool_manager: ToolManager,
                 registry: PluginRegistry):
        self.llm = llm
        self.tool_manager = tool_manager
        self.registry = registry
        self._tools_schema: List[Dict[str, Any]] = []

    @classmethod
    def build(cls) -> "WebSearchAgent":
        """从环境变量与本地插件目录构建一个就绪 Agent。"""
        llm = DeepSeekClient.from_env()
        tool_manager = ToolManager(config=None)
        registry = PluginRegistry()

        manifest = registry.discover(websearch.PLUGIN_DIR)
        for tool_cls in registry.load_tool_classes(manifest):
            tool_manager.register_tool(tool_cls(config=None))
        return cls(llm, tool_manager, registry)

    async def prepare(self) -> None:
        """连接全部工具、建立索引并缓存工具 schema。"""
        await self.tool_manager.connect_all()
        self._tools_schema = await self.tool_manager.openai_tools()

    async def run(self, query: str, on_event: OnEvent = None) -> Dict[str, Any]:
        """跑一轮对话，返回最终回复与工具调用轨迹。

        ``on_event`` 为异步回调，接收事件名与关键字段：
        ``thinking`` / ``tool_call`` / ``tool_result`` /
        ``answer_delta`` / ``done``。
        """

        async def emit(kind: str, **payload: Any) -> None:
            if on_event is not None:
                await on_event(kind, **payload)

        trace: List[Dict[str, Any]] = []
        started = time.time()

        text, img_urls = split_prompt_images(query)
        image_data: List[str] = []
        for url in img_urls:
            data = await engines.download_image(url)
            if data:
                image_data.append(data)
            else:
                _debug_log(f"image download failed: {url[:80]}")
        web_images: List[str] = []
        web_image_labels: List[str] = []
        seen_web_images: set[str] = set()
        _debug_log(f"attachments: images={len(image_data)} urls={len(img_urls)}")

        if image_data:
            user_content: Any = [{"type": "text", "text": text}]
            user_content += [
                {"type": "image_url", "image_url": {"url": data}}
                for data in image_data
            ]
        else:
            user_content = text
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        final_content = ""
        reasoning_fallback = ""
        reasoning_retry_done = False
        empty_searches = 0
        tool_call_total = 0
        max_tool_calls = 5
        revised_once = False

        for round_no in range(1, self.MAX_ROUNDS + 1):
            await emit("thinking", round=round_no)

            elapsed = time.time() - started
            if elapsed >= self.HARD_DEADLINE - self.FINALIZE_RESERVE:
                break
            if elapsed >= self.SOFT_DEADLINE:
                tools = None
                messages.append({"role": "system",
                    "content": "时间有限，不要再调用工具，直接给出最简短的最终答案。"})
            elif tool_call_total >= max_tool_calls and not revised_once:
                revised_once = True
                messages.append({"role": "system",
                    "content": "现有资料尚未定位到答案，请换一组关键词或换来源方向"
                               "（如官方公告、原始页面）再检索一次；"
                               "检索后必须直接给出最终结论。"})
                tools = self._tools_schema
            else:
                tools = None if tool_call_total >= max_tool_calls else self._tools_schema
            round_parts: List[str] = []
            req_messages = list(messages)
            if web_images:
                req_messages.append(_image_user_content(
                    web_image_labels[:len(web_images)], web_images))
            llm_remaining = self.HARD_DEADLINE - (time.time() - started) - self.FINALIZE_RESERVE
            if llm_remaining <= 1.0:
                break
            try:
                message = await asyncio.wait_for(
                    self.llm.astream(
                        req_messages,
                        tools=tools,
                        on_delta=lambda text: round_parts.append(text),
                    ),
                    timeout=llm_remaining,
                )
            except asyncio.TimeoutError:
                _debug_log(f"round {round_no} 模型调用超过时限，收口作答")
                break
            except LLMError as exc:
                _debug_log(f"round {round_no} 模型调用异常：{exc}")
                empty_searches += 1
                continue
            reasoning = str(message.get("reasoning_content") or "").strip()
            if reasoning:
                reasoning_fallback = reasoning[:REASONING_FALLBACK_CHARS]
            # 不要把模型私有的 reasoning_content 放回下一轮请求；只保留标准字段。
            history_message = {
                key: value for key, value in message.items()
                if key in ("role", "content", "tool_calls")
            }
            if history_message.get("content") or history_message.get("tool_calls"):
                messages.append(history_message)
            content = message.get("content") or ""
            tool_calls = message.get("tool_calls") or []

            if not tool_calls:
                if round_no == 1 and tool_call_total == 0:
                    messages.append({"role": "system",
                        "content": "该问题需要联网核实，请先调用 web_search 检索相关资料，再据此作答。"})
                    continue
                cleaned = _clean_markup(content)
                if cleaned.strip():
                    final_content = cleaned
                    await emit("answer_delta", text=final_content)
                    break
                if reasoning and not reasoning_retry_done and len(reasoning) <= REASONING_ROUND_LIMIT:
                    reasoning_retry_done = True
                    hint = _reasoning_answer(reasoning)
                    retry_note = ("你刚才只输出了思考过程，没有输出最终答案。"
                                  "请直接给出最终答案，不要只输出思考过程。")
                    if hint:
                        retry_note += f"你刚才的思考摘要是：{hint}"
                    messages.append({"role": "system", "content": retry_note})
                    continue
                final_content = cleaned
                await emit("answer_delta", text=final_content)
                break

            # 工具已耗尽，模型仍要求调用：不再执行，留待循环后纯作答
            if tools is None:
                if content.strip():
                    final_content = _clean_markup(content)
                    await emit("answer_delta", text=final_content)
                break

            if content.strip():
                await emit("thought", round=round_no, text=content)

            for call in tool_calls:
                tool_call_total += 1
                fn = call["function"]
                name = fn["name"]
                arguments = _parse_arguments(fn.get("arguments"))

                await emit("tool_call", round=round_no, name=name,
                           arguments=arguments)
                remaining = self.HARD_DEADLINE - (time.time() - started)
                tool_timeout = max(1.0, min(45.0, remaining))
                tool_started = time.time()
                try:
                    result = await asyncio.wait_for(
                        self.tool_manager.call_tool(name, arguments),
                        timeout=tool_timeout)
                except asyncio.TimeoutError:
                    _debug_log(f"工具 {name} 超时 {tool_timeout:.0f}s")
                    result = (f"工具调用超过 {int(tool_timeout)} 秒，已中止；"
                              "请基于已有信息作答或换更快的来源。")
                except Exception as exc:
                    _debug_log(f"工具 {name} 调用异常：{exc}")
                    result = f"工具调用失败：{exc}，请结合已有信息直接作答。"
                trace.append({"round": round_no, "tool": name,
                              "arguments": arguments, "result": result})
                _debug_log(f"tool[round {round_no}] {name} args="
                           f"{str(arguments)[:120]} result={str(result)[:200]!r} "
                           f"elapsed={time.time() - tool_started:.1f}s")
                pending: List[tuple[str, str]] = []
                pending_urls: set[str] = set()
                for img_url, context in _extract_image_refs(result):
                    if (img_url in seen_web_images or img_url in pending_urls
                            or len(web_images) + len(pending) >= MAX_WEB_IMAGES):
                        continue
                    pending.append((img_url, context))
                    pending_urls.add(img_url)
                if pending:
                    ref_url = arguments.get("url") or arguments.get("query")
                    referer = ref_url if isinstance(ref_url, str) else None
                    remaining = max(1.0, self.HARD_DEADLINE - (time.time() - started))
                    downloaded: List[tuple[tuple[str, str], Optional[str]]] = []
                    try:
                        downloaded = await asyncio.wait_for(
                            asyncio.gather(*[
                                _download_ref(item, referer) for item in pending
                            ]), timeout=min(15.0, remaining))
                    except asyncio.TimeoutError:
                        _debug_log(f"图片下载超时，跳过 {len(pending)} 张")
                    except Exception as exc:
                        _debug_log(f"图片下载异常：{exc}")
                    for (img_url, context), data in downloaded:
                        if data and img_url not in seen_web_images:
                            seen_web_images.add(img_url)
                            web_images.append(data)
                            web_image_labels.append(context)
                if web_images:
                    _debug_log(f"page images loaded: {len(web_images)}")
                await emit("tool_result", round=round_no, name=name,
                           result=result)

                if result.startswith("未检索到"):
                    empty_searches += 1
                else:
                    empty_searches = 0

                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": _truncate_history_result(result),
                })
        else:
            pass

        if not final_content:
            ref = "\n".join(str(step.get("result", ""))[:500]
                            for step in trace if step.get("result"))
            closing: List[Dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            if ref:
                closing.append({"role": "system",
                    "content": f"已有检索资料：\n{ref}\n"
                               "基于以上资料直接给出最终结论；资料不完整时结合已有"
                               "片段给最可能结论并标注存疑，不要写依据过程，不要再调用工具。"})
            if web_images:
                closing.append(_image_user_content(
                    web_image_labels[:len(web_images)], web_images))
            for attempt in range(2):
                remaining = (self.HARD_DEADLINE - (time.time() - started)
                             - self.FINALIZE_RESERVE)
                if remaining <= 2.0:
                    break
                try:
                    msg = await asyncio.wait_for(
                        self.llm.astream(
                            closing, tools=None, on_delta=lambda t: None),
                        timeout=remaining)
                    msg_reasoning = str(msg.get("reasoning_content") or "").strip()
                    if msg_reasoning:
                        reasoning_fallback = msg_reasoning
                    final_content = _clean_markup(msg.get("content") or "")
                    if final_content.strip():
                        break
                    if attempt == 0:
                        hint = _reasoning_answer(msg_reasoning) if msg_reasoning else ""
                        note = ("你刚才没有输出最终答案。请直接给出最终答案，"
                                "不要只输出思考过程，也不要调用工具。")
                        if hint:
                            note += f"你刚才的思考摘要是：{hint}"
                        closing.append({"role": "system", "content": note})
                except asyncio.TimeoutError:
                    _debug_log(f"收尾作答超过时限（第{attempt + 1}次）")
                    break
                except LLMError as exc:
                    _debug_log(f"收尾作答异常（第{attempt + 1}次）：{exc}")
                    if attempt == 0:
                        closing.append({"role": "system",
                            "content": "你刚才没有输出最终答案。请直接给出最终答案，"
                                       "不要只输出思考过程，也不要调用工具。"})
            if not final_content and reasoning_fallback:
                final_content = _reasoning_answer(reasoning_fallback)
            if not final_content:
                draft = ""
                for message in reversed(messages):
                    if message.get("role") != "assistant":
                        continue
                    candidate = _clean_markup(str(message.get("content") or ""))
                    if candidate.strip():
                        draft = candidate
                        break
                if draft:
                    final_content = draft
                else:
                    tool_frags = [str(step.get("result", "")) for step in trace
                                  if str(step.get("result", "")).strip()]
                    if tool_frags:
                        final_content = tool_frags[-1][:800]
                    elif ref.strip():
                        final_content = ref[:800]
                    else:
                        final_content = "资料不足，无法核实。"
            await emit("answer_delta", text=final_content)

        final_content = _clean_markup(final_content)
        if not final_content:
            final_content = "资料不足，无法核实。"

        n_search = sum(1 for step in trace if step["tool"] == "websearch_web_search")
        n_fetch = sum(1 for step in trace if step["tool"] == "websearch_fetch_page")
        n_platform = sum(1 for step in trace
                         if step["tool"] == "websearch_platform_data")
        disclosure = f"本轮共调用联网检索工具 {n_search} 次"
        if n_fetch:
            disclosure += f"，抓取网页 {n_fetch} 次"
        if n_platform:
            disclosure += f"，读取平台数据 {n_platform} 次"
        await emit("done", reply=final_content, trace=trace,
                   disclosure=disclosure)
        return {"reply": final_content, "trace": trace, "disclosure": disclosure}
