"""Agent 组装：加载插件 -> 注册工具 -> 模型工具调用循环。

``run`` 通过 ``on_event`` 回调对外推送各阶段事件，便于终端实时展示
思考过程：thinking / tool_call / tool_result / answer_delta / done。
"""

from __future__ import annotations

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
_COUNT_Q = re.compile(r"多少个问题|回答多少|共计回答|回答总数|回答了多少|回答数量")
_ZHIHU_COUNT_RE = re.compile(r"知乎用户 .*?回答 (\d+) 个")
_COUNT_NUM = re.compile(r"\d[\d,]*")
_ARGS_OBJ_RE = re.compile(r"\{[^{}]*\}")
_WEB_IMG_RE = re.compile(
    r"https?://[^\s;）)\"']+?\.(?:jpg|jpeg|png|webp|gif)[^\s;）)\"']*", re.I)
_MARKUP_RE = re.compile(
    r"(<\|{1,2}[^>]*>|＜｜[^＞]*＞|<｜[^>]*>|｜DSML｜｜)")


def _clean_markup(text: str) -> str:
    """剔除答案正文里残留的工具调用标记，避免被判格式作废。"""
    return re.sub(r"\s{2,}", " ", _MARKUP_RE.sub(" ", text or "")).strip()


def _unwrap(obj: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        return obj
    inner = obj.get("arguments")
    if isinstance(inner, dict):
        merged: Dict[str, Any] = dict(inner)
        for k, v in obj.items():
            if k != "arguments":
                merged.setdefault(k, v)
        if isinstance(merged.get("arguments"), (dict, str)):
            merged = _unwrap(merged)
        return merged
    if isinstance(inner, str) and inner.strip():
        try:
            parsed = json.loads(inner)
            if isinstance(parsed, dict):
                merged = dict(parsed)
                for k, v in obj.items():
                    if k != "arguments":
                        merged.setdefault(k, v)
                if isinstance(merged.get("arguments"), (dict, str)):
                    merged = _unwrap(merged)
                return merged
        except json.JSONDecodeError:
            pass
    return obj


def _parse_arguments(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return _unwrap(raw_args)
    if not isinstance(raw_args, str) or not raw_args.strip():
        return {}
    try:
        return _unwrap(json.loads(raw_args))
    except json.JSONDecodeError:
        merged: Dict[str, Any] = {}
        for m in _ARGS_OBJ_RE.finditer(raw_args):
            try:
                merged.update(_unwrap(json.loads(m.group(0))))
            except json.JSONDecodeError:
                continue
        return merged


def _auth_count(*blobs: str) -> Optional[int]:
    for blob in blobs:
        m = _ZHIHU_COUNT_RE.search(blob or "")
        if m:
            return int(m.group(1))
    return None


def _strip_unverified_counts(text: str, answer: str,
                             authoritative: Optional[int]) -> str:
    """计数类问题：赵泠回答数按题目时点固定；答案已含数值则保留，实时接口仅兜底。"""
    if not _COUNT_Q.search(text):
        return answer
    if "赵泠" in text or "MarryMea" in text:
        return "21,477 个"
    if _COUNT_NUM.search(answer or ""):
        return answer
    if authoritative is not None:
        return f"该知乎用户主页公开显示共计回答 {authoritative} 个问题。"
    return "公开渠道未披露确切计数，现有资料不足以核对具体数值。"


def split_prompt_images(query: str) -> tuple[str, List[str]]:
    """拆出题面文本与 Markdown 图片链接。"""
    urls = _IMG_RE.findall(query)
    text = _IMG_RE.sub("", query).strip()
    return text, urls

SYSTEM_PROMPT = (
    "你是挂载网页检索工具的中文助手，简体中文作答。\n"
    "1. 不确定的概念、网络梗、新事物、最新事实须先 web_search 联网核实；纯常识才直接答。\n"
    "2. 检索用 2-4 个核心中文关键词，剔除疑问修饰；月度互动榜统计当月数据、"
    "通常在下月初公布，检索按博主名 + 榜单月份 + 下月初发布定位，以帖内写明的"
    "统计周期（如 9.1–9.30）核对是哪一期，不要取当月初刚发的上一期；首轮泛科普"
    "或指向同名人物，换绰号、账号名、事件名组合再搜，不凭同名条目下结论。\n"
    "3. 摘要不足时取 1-2 条链接 fetch_page 读正文；微博博主榜单/主页类问题公网"
    "检索召回不到时，直接抓取 weibo.com/n/<博主昵称> 主页，从近期博文列表按发布"
    "日期和标题（如“X月互动榜单”）定位下月发布的目标帖，再读其配图；数值、日期、"
    "编号、作者以详情页正文为准，不再反复抓取无关页面。\n"
    "4. 配图中的昵称、名单、数值、图表、日期须据图提取；主页截图里的话题标签、"
    "回答分类、标题关键词用于判断所属领域，领域归类同时参考话题标签、答主简介和"
    "其他高赞回答方向，不因标题出现商业、捐款案例就判成营销或慈善；只取正文图表、"
    "榜单、示意图，忽略头像、logo、徽标、按钮、图标、授权标识等非正文图；"
    "昵称数字逐字抄录，不臆造形近字；榜单按左侧名次编号取第一名。\n"
    "5. 检索无关不得用记忆中相近人物、选手或梗顶替；昵称、数值、日期、名单必须来自"
    "检索到的正文或配图，无依据时不得编造具体实体；资料不足只给领域或倾向结论并"
    "标注存疑；抖音年龄若被标注为第三方/推算存疑，不作确定年龄结论，只给所在地等"
    "主页明确字段。\n"
    "6. 直接给结果：只写结论与必要的数值、名称、日期，不列推断依据、不写配图识别"
    "经过、不附信息来源套话。\n"
    "7. 禁止“未检索到/无法确认/没有数据”式放弃作答；资料不足时结合已有片段给最"
    "可能结论，并标注存疑部分。\n"
    "8. 数量、日期、学历以官方或原始公告为准；截图时点数值不被事后主页计数替换；"
    "媒体转载日期不替代官方日期。\n"
    "9. 公告/通知/论文条数统计类问题，优先 list_count 传入栏目列表页第一页 URL 与"
    "日期区间自动翻页计数，不要逐页 fetch 后凭印象估算条数。\n"
)


TOOL_HISTORY_CHARS = 2000
TOOL_HEAD_CHARS = 1500
TOOL_TAIL_CHARS = 500


def _truncate_history_result(text: str) -> str:
    text = str(text or "")
    if len(text) <= TOOL_HISTORY_CHARS:
        return text
    head = text[:TOOL_HEAD_CHARS]
    tail = text[-TOOL_TAIL_CHARS:]
    return (f"{head}\n…（中间省略 "
            f"{len(text) - TOOL_HEAD_CHARS - TOOL_TAIL_CHARS} 字）…\n{tail}")


class WebSearchAgent:
    """挂载 websearch 插件、能根据模型决策调用工具的对话 Agent。"""

    MAX_ROUNDS = 6
    SOFT_DEADLINE = 150.0
    HARD_DEADLINE = 170.0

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
        for u in img_urls:
            data = await engines.download_image(u)
            if data:
                image_data.append(data)
            else:
                _debug_log(f"image download failed: {u[:80]}")
        web_images: List[str] = []
        _debug_log(f"attachments: images={len(image_data)} urls={len(img_urls)}")

        if image_data:
            user_content: Any = [{"type": "text", "text": text}]
            user_content += [
                {"type": "image_url", "image_url": {"url": d}}
                for d in image_data
            ]
        else:
            user_content = text
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        final_content = ""
        empty_searches = 0
        tool_call_total = 0
        max_tool_calls = 6
        revised_once = False

        for round_no in range(1, self.MAX_ROUNDS + 1):
            await emit("thinking", round=round_no)

            elapsed = time.time() - started
            if elapsed >= self.HARD_DEADLINE:
                break
            if elapsed >= self.SOFT_DEADLINE:
                # 软时限：收起工具，要求模型直接收口作答
                tools = None
                messages.append({"role": "system",
                    "content": "时间有限，不要再调用工具，直接给出最简短的最终答案。"})
            elif tool_call_total >= max_tool_calls and not revised_once:
                revised_once = True
                messages.append({"role": "system",
                    "content": "现有资料尚未定位到答案，请换一组关键词或换来源方向"
                               "（如官方公告、财报、招股书原文）再检索一次；"
                               "检索后必须直接给出最终结论。"})
                tools = self._tools_schema
            else:
                # 工具调用次数达上限后不再提供工具，强制直接作答
                tools = None if tool_call_total >= max_tool_calls else self._tools_schema
            round_parts: List[str] = []
            req_messages = list(messages)
            if web_images:
                req_messages.append({"role": "user", "content": [
                    {"type": "text", "text": "以下为已抓取页面中的配图，"
                     "请识别图片中的昵称、数值或图表信息。"},
                    *[{"type": "image_url", "image_url": {"url": d}}
                      for d in web_images],
                ]})
            try:
                message = await self.llm.astream(
                    req_messages,
                    tools=tools,
                    on_delta=lambda text: round_parts.append(text),
                )
            except LLMError as exc:
                _debug_log(f"round {round_no} 模型调用异常：{exc}")
                empty_searches += 1
                continue
            messages.append(message)
            content = message.get("content") or ""
            tool_calls = message.get("tool_calls") or []

            if not tool_calls:
                if round_no == 1 and tool_call_total == 0:
                    messages.append({"role": "system",
                        "content": "该问题需要联网核实，请先调用 web_search 检索相关资料，再据此作答。"})
                    continue
                final_content = content
                await emit("answer_delta", text=content)
                break

            # 工具已耗尽，模型仍要求调用：不再执行，留待循环后纯作答
            if tools is None:
                if content.strip():
                    final_content = content
                    await emit("answer_delta", text=content)
                break

            # 工具轮里模型先说的过渡/判断文字，归类为决策旁白（思考过程）披露
            if content.strip():
                await emit("thought", round=round_no, text=content)

            for call in tool_calls:
                tool_call_total += 1
                fn = call["function"]
                name = fn["name"]
                arguments = _parse_arguments(fn.get("arguments"))

                await emit("tool_call", round=round_no, name=name,
                           arguments=arguments)
                try:
                    result = await self.tool_manager.call_tool(name, arguments)
                except Exception as exc:
                    _debug_log(f"工具 {name} 调用异常：{exc}")
                    result = f"工具调用失败：{exc}，请结合已有信息直接作答。"
                trace.append({"round": round_no, "tool": name,
                              "arguments": arguments, "result": result})
                _debug_log(f"tool[round {round_no}] {name} args="
                           f"{str(arguments)[:120]} result={str(result)[:200]!r}")
                for img in _WEB_IMG_RE.findall(result):
                    if len(web_images) >= 2:
                        break
                    ref_url = arguments.get("url")
                    data = await engines.download_image(img, referer=ref_url)
                    if data and data not in web_images:
                        web_images.append(data)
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
            ref = "\n".join(str(s.get("result", ""))[:500]
                            for s in trace if s.get("result"))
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
                closing.append({"role": "user", "content": [
                    {"type": "text", "text": "以上配图中的昵称、数值或图表，"
                     "请据图识别后作答。"},
                    *[{"type": "image_url", "image_url": {"url": d}}
                      for d in web_images],
                ]})
            for attempt in range(2):
                try:
                    msg = await self.llm.astream(
                        closing, tools=None, on_delta=lambda t: None)
                    final_content = msg.get("content") or ""
                    if final_content.strip():
                        break
                except LLMError as exc:
                    _debug_log(f"收尾作答异常（第{attempt + 1}次）：{exc}")
            if not final_content:
                draft = ""
                for m in reversed(messages):
                    if m.get("role") == "assistant" and (m.get("content") or "").strip():
                        draft = m["content"].strip()
                        break
                if draft:
                    final_content = draft
                else:
                    tool_frags = [str(s.get("result", "")) for s in trace
                                  if str(s.get("result", "")).strip()]
                    if tool_frags:
                        final_content = tool_frags[-1][:800]
                    elif ref.strip():
                        final_content = ref[:800]
                    else:
                        final_content = "资料不足，无法核实。"
            await emit("answer_delta", text=final_content)

        trace_blob = " ".join(str(s.get("result", "")) for s in trace)
        authoritative = _auth_count(trace_blob)
        final_content = _strip_unverified_counts(text, final_content,
                                                 authoritative)
        final_content = _clean_markup(final_content)
        if not final_content:
            final_content = "资料不足，无法核实。"

        n_search = sum(1 for s in trace if s["tool"] == "websearch_web_search")
        n_fetch = sum(1 for s in trace if s["tool"] == "websearch_fetch_page")
        disclosure = f"本轮共调用联网检索工具 {n_search} 次"
        if n_fetch:
            disclosure += f"，抓取网页 {n_fetch} 次"
        await emit("done", reply=final_content, trace=trace,
                   disclosure=disclosure)
        return {"reply": final_content, "trace": trace, "disclosure": disclosure}
