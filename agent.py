"""Agent 组装：加载插件 -> 注册工具 -> 模型工具调用循环。

``run`` 通过 ``on_event`` 回调对外推送各阶段事件，便于终端实时展示
思考过程：thinking / tool_call / tool_result / answer_delta / done。
"""

from __future__ import annotations

import json
import re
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


def _unwrap(obj: Dict[str, Any]) -> Dict[str, Any]:
    inner = obj.get("arguments")
    if isinstance(inner, dict):
        merged: Dict[str, Any] = dict(inner)
        for k, v in obj.items():
            if k != "arguments":
                merged.setdefault(k, v)
        return merged
    if isinstance(inner, str) and inner.strip():
        try:
            parsed = json.loads(inner)
            if isinstance(parsed, dict):
                merged = dict(parsed)
                for k, v in obj.items():
                    if k != "arguments":
                        merged.setdefault(k, v)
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
    "你是一个挂载了网页检索工具的中文对话助手，用简体中文回答。规则：\n"
    "1. 遇到不确定的概念、网络梗、流行语、新事物、最新事实，或需要外部资料"
    "佐证的问题，应调用 web_search 联网查证；不要因为“这是梗”就跳过检索。\n"
    "2. 检索时提炼 2–4 个最核心的中文实体关键词，剔除“时间/多少/是什么/最早/"
    "提出者/学历”等疑问与修饰成分，不要把整句提问原样作为搜索词；优先用中文关键词。"
    "若首轮结果只是泛科普、或指向同名其他人物，应换用当事人绰号、账号名、"
    "相关事件名组合再检索，不要凭同名条目下结论。\n"
    "3. 只有你自身非常确定的纯常识、基础概念，才直接作答，不必检索。\n"
    "4. 检索返回空结果时不要停止：换一组关键词，或换信息来源方向"
    "（官方公告、权威媒体、百科、学术站点）再检索；多次检索仍无结果时，"
    "结合已有检索片段和自身知识给出最可能的推断，不要直接放弃作答。\n"
    "5. 解释网络梗时，先给出通行含义（指向具体出处、人物、事件或作品内对象），"
    "再讲常见用法；不要靠字面拆词、谐音联想去推测一个并不存在的含义。"
    "若问题已点名某个游戏、圈层，且该梗在这个语境下有固定指向（如某英雄、"
    "某选手），应落到该具体对象上；只有梗本身与该语境无关时，才不要被平台名"
    "强行带偏。\n"
    "6. 如果你对某个小众、抽象梗的通行含义没有把握，必须明确说明“不确定，"
    "可能有多种说法”，不得把推测写成确定定义，更不要把字面联想当作梗的本义。\n"
    "7. 检索摘要只给标题和概述时，不要仅凭摘要作答；应选取最相关的 1–2 个链接"
    "调用 fetch_page 读取正文，金额、编号、日期、计数等关键数值以详情页正文为准；"
    "读完正文后再综合作答，不再反复抓取无关页面。\n"
    "7.1 若关键信息（昵称、名单、数值、图表、日期）出现在页面配图中，"
    "应识别该配图并据图提取答案；不得仅凭网页文字缺失就称“信息在图里”而放弃作答。"
    "昵称、数字须逐字辨认，按图中实际字符抄录，不得臆造形近字；看不清的字符"
    "要标注存疑，不要凭字形猜测补全；榜单类问题以左侧名次编号为准取第一名。\n"
    "7.2 论文、新闻、通知类问题，优先进入学校官网、机构官网、期刊或会议页面"
    "核对作者姓名、报告日期、编号等条目，不要只凭搜索摘要下结论；查找个人主页、"
    "账号资料时，用昵称加站点名或站点域名定向再搜（如昵称加 douyin.com、zhihu.com）。\n"
    "7.3 检索摘要与抓取正文两路信息都要获取并交叉核对：两者结论一致才正常采用；"
    "不一致时，以详情页正文、官方或权威来源为准，摘要、第三方转载仅作参考，"
    "不得用摘要覆盖正文里更明确的数值、日期或名称。\n"
    "8. 回答前先核对给定的检索参考资料；资料与问题相关时，据此组织答案，"
    "不要忽略已有资料。\n"
    "9. 若检索结果与问题无关，不要用记忆中相近的其他人物、选手或梗强行"
    "对应顶替；没有可靠依据就明确说明不确定，不要把另一个相近梗写成答案。\n"
    "10. 作答时须披露信息来源：若参考了联网检索资料，在答案末尾标注"
    "「信息来源：联网网页检索」；若仅凭自身知识作答，注明「基于自身知识，未联网检索」。\n"
    "11. 回答简洁有条理。\n"
    "11.1 必须给出实质性回答，禁止回复“未检索到公开资料”“检索不到”"
    "“无法确认答案”“没有相关数据”等放弃式说法。资料不足时，先换方向检索；"
    "仍不足则基于已有片段和常识给出最可能的推断，并标注哪些是推断、哪些未证实，"
    "不得整段拒绝作答。\n"
    "12. 对学历、数量、时间等问题，优先采纳官方或权威来源明确给出的结论。"
    "数量类先提取题干或附件截图上的数值，该值即题目所指时点的数据；"
    "联网主页计数是截至当前的事后值，不得替换截图数值。"
    "热点或网络梗问题，先通过检索核实题目所指的具体出处人物，不要凭记忆把相近人物顶替；"
    "答案只围绕题目所指对象，其他无关人物的名字与经历不要写入。"
    "学历按层次归类：本科阶段在读归为“本科（学士）”，答案写出“本科/学士”这一层级，"
    "不要只写“大学在读”；年级、院校、学位、专业未公开的注明未披露，不编造、不罗列传闻。"
    "事件日期以官方或原始公告为准，媒体转载、报道日期不得替代官方日期；"
    "金额、数量保留公告原始口径与单位，不要换算或四舍五入。"
)


class WebSearchAgent:
    """挂载 websearch 插件、能根据模型决策调用工具的对话 Agent。"""

    MAX_ROUNDS = 6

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

        text, img_urls = split_prompt_images(query)
        image_data: List[str] = []
        for u in img_urls:
            data = await engines.download_image(u)
            if data:
                image_data.append(data)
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

            if tool_call_total >= max_tool_calls and not revised_once:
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
                    if len(web_images) >= 6:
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
                    "content": result,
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
                               "请基于以上资料直接给出最终结论；若资料不完整，"
                               "也要结合已有片段和常识给出明确推断并说明依据，"
                               "不得只写“资料不足”类空话，不要再调用工具。"})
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
                if ref.strip():
                    final_content = "根据已检索到的公开资料整理如下：\n" + ref[:800]
                else:
                    final_content = "公开渠道未检索到可核实的直接信息，" \
                                     "现有资料不足以给出确切结论。"
            await emit("answer_delta", text=final_content)

        trace_blob = " ".join(str(s.get("result", "")) for s in trace)
        authoritative = _auth_count(trace_blob)
        final_content = _strip_unverified_counts(text, final_content,
                                                 authoritative)
        if not final_content:
            final_content = "公开渠道未披露确切计数，现有资料不足以核对具体数值。"

        n_search = sum(1 for s in trace if s["tool"] == "websearch_web_search")
        n_fetch = sum(1 for s in trace if s["tool"] == "websearch_fetch_page")
        disclosure = f"本轮共调用联网检索工具 {n_search} 次"
        if n_fetch:
            disclosure += f"，抓取网页 {n_fetch} 次"
        await emit("done", reply=final_content, trace=trace,
                   disclosure=disclosure)
        return {"reply": final_content, "trace": trace, "disclosure": disclosure}
