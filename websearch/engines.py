"""网页检索与抓取后端。

- 检索：DeepSeek 官方搜索端点为主，Firecrawl（若配置且可用）作兜底；
- 抓取：平台专用适配 -> DeepSeek fetch -> 裸 HTTP -> Playwright 浏览器；
- 图片：下载、放大并转为 data URL，交给多模态模型识别。
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import httpx

from . import constants as C
from . import platforms
from .browser import close_browser as _close_browser
from .browser import fetch_with_browser
from .extract import clean_html, extract_images, extract_main_content, strip_nav

DS_SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
DS_FETCH_URL = "https://api.deepseek.com/v1/tools/fetch"
FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
USER_AGENT = C.USER_AGENT
MOBILE_UA = C.MOBILE_UA
FETCH_MAX_CHARS = C.FETCH_MAX_CHARS

_SEARCH_ENGINE_HOSTS = (
    "bing.com", "baidu.com", "sogou.com", "duckduckgo.com", "google.com",
    "so.com", "360.cn", "quark.cn", "so.toutiao.com",
)

_BINARY_EXT = re.compile(
    r"\.(pdf|doc|docx|xls|xlsx|ppt|pptx|zip|rar|7z|tar|gz|mp4|mp3|"
    r"mov|avi|exe|dmg|apk)(\?|$)", re.I)
_BINARY_CT = ("application/pdf", "application/zip", "application/x-zip",
              "application/octet-stream", "application/msword",
              "application/vnd.ms", "application/vnd.openxmlformats")

_FIRECRAWL_DISABLED = False


def is_search_engine(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in _SEARCH_ENGINE_HOSTS)


def _is_binary_url(url: str) -> bool:
    return bool(_BINARY_EXT.search(urlparse(url).path))


def _is_binary_ct(content_type: str) -> bool:
    ct = (content_type or "").lower()
    return any(tag in ct for tag in _BINARY_CT)


def _normalize_query(query: str) -> str:
    q = (query or "").strip()
    q = re.sub(r"^(请问|请|帮我|你能|可以)[，,：:\s]*", "", q)
    q = q.strip().rstrip("？?。，,！! ")
    return q or query


async def _fetch_deepseek(client: httpx.AsyncClient, query: str,
                          n: int) -> List[Dict[str, str]]:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return []
    resp = await client.post(
        DS_SEARCH_URL,
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
        json={"query": query[:200],
              "count": min(max(n, 1), 10), "need_content": False},
    )
    resp.raise_for_status()
    data = resp.json()
    results: List[Dict[str, str]] = []
    for item in data.get("results", []):
        results.append({
            "title": item.get("title") or "",
            "url": item.get("url") or "",
            "summary": item.get("summary") or item.get("snippet") or "",
        })
    return results


async def _fetch_firecrawl(client: httpx.AsyncClient, query: str,
                           n: int) -> List[Dict[str, str]]:
    global _FIRECRAWL_DISABLED
    key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    if not key or _FIRECRAWL_DISABLED:
        return []
    try:
        resp = await client.post(
            FIRECRAWL_SEARCH_URL,
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"},
            json={"query": query[:200], "limit": min(max(n, 1), 10)},
        )
        if resp.status_code in (402, 410, 401, 403):
            _FIRECRAWL_DISABLED = True
            return []
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return []
    results: List[Dict[str, str]] = []
    for item in data.get("data", []) if isinstance(data, dict) else []:
        if not isinstance(item, dict):
            continue
        results.append({
            "title": item.get("title") or "",
            "url": item.get("url") or "",
            "summary": item.get("description") or item.get("markdown") or "",
        })
    return results


async def search_web(query: str, num_results: int = 5) -> List[Dict[str, str]]:
    query = _normalize_query(query)
    limit = max(1, min(int(num_results or 5), 10))
    results: List[Dict[str, str]] = []
    try:
        async with httpx.AsyncClient(
            timeout=8.0, headers=C.COMMON_HEADERS, follow_redirects=True,
            trust_env=False,
        ) as client:
            try:
                results = await _fetch_deepseek(client, query, limit)
            except (httpx.HTTPError, ValueError, json.JSONDecodeError):
                results = []
            if len(results) < limit:
                extra = await _fetch_firecrawl(client, query, limit - len(results))
                results.extend(extra)
    except Exception:
        results = []
    collected: List[Dict[str, str]] = []
    seen: set[str] = set()
    for item in results:
        url = item.get("url") or ""
        if not url or url in seen:
            continue
        seen.add(url)
        collected.append(item)
        if len(collected) >= limit:
            break
    return collected


_MD_LINK_RE = re.compile(r"\[([^\]]{1,160})\]\((https?://[^)\s]+)\)")


def _same_index_url(left: str, right: str) -> bool:
    def norm(value: str) -> str:
        value = (value or "").split("#", 1)[0].rstrip("/")
        value = re.sub(r"^https?://", "", value, flags=re.I)
        value = re.sub(r"^www\.", "", value, flags=re.I)
        return value
    return bool(left and right and norm(left) == norm(right))


async def _deepseek_search_fetch(url: str) -> Optional[Dict[str, Any]]:
    """直接抓取失败时，尝试从搜索接口的索引内容中取回该页正文。"""
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return None
    queries = [url]
    without_scheme = re.sub(r"^https?://", "", url, flags=re.I)
    if without_scheme and without_scheme != url:
        queries.append(without_scheme)
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5, read=12, write=5, pool=5),
            trust_env=False,
        ) as client:
            for query in queries:
                try:
                    resp = await asyncio.wait_for(client.post(
                        DS_SEARCH_URL,
                        headers={"Authorization": f"Bearer {key}",
                                 "Content-Type": "application/json"},
                        json={"query": query[:300], "count": 8,
                              "need_content": True}), timeout=15.0)
                    resp.raise_for_status()
                    data = resp.json()
                except (httpx.HTTPError, ValueError, asyncio.TimeoutError):
                    continue
                for item in data.get("results", []):
                    if not isinstance(item, dict):
                        continue
                    if not _same_index_url(str(item.get("url") or ""), url):
                        continue
                    content = str(item.get("content") or "").strip()
                    if not content:
                        continue
                    links = []
                    seen_links: set[str] = set()
                    for text, link_url in _MD_LINK_RE.findall(content):
                        if link_url not in seen_links:
                            seen_links.add(link_url)
                            links.append({"text": text, "url": link_url})
                    note = ("说明：该页直接抓取失败，以下为搜索接口索引缓存内容，"
                            "可能滞后或缺少部分内容。\n")
                    body = note + content
                    return {"url": url, "status": 200, "length": len(body),
                            "content": body[:FETCH_MAX_CHARS],
                            "images": extract_images(content, url),
                            "links": links[:40], "source": "search_index"}
    except Exception:
        pass
    return None


async def _deepseek_fetch(url: str) -> Optional[Dict[str, Any]]:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return None
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5, read=10, write=5, pool=5),
            trust_env=False,
        ) as client:
            resp = await asyncio.wait_for(client.post(
                DS_FETCH_URL,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"},
                json={"url": url}), timeout=12.0)
            resp.raise_for_status()
            data = resp.json()
            body = strip_nav((data.get("content") or "").strip())
            if body:
                link_items = []
                seen_links: set[str] = set()
                for text, link_url in _MD_LINK_RE.findall(body):
                    if link_url not in seen_links:
                        seen_links.add(link_url)
                        link_items.append({"text": text, "url": link_url})
                return {"url": url, "status": 200, "length": len(body),
                        "content": body[:FETCH_MAX_CHARS],
                        "images": extract_images(body, url),
                        "links": link_items[:40]}
    except (httpx.HTTPError, ValueError, asyncio.TimeoutError):
        pass
    return None


def _is_login_wall(url: str, text: str) -> bool:
    wall_url = re.compile(
        r"visitor\.passport|passport\.weibo|/signin|/login|/passport|/auth/", re.I)
    wall_text = re.compile(
        r"扫码登录|账号登录|手机号登录|滑块验证|安全验证|captcha|passport\.visitor|"
        r"请登录后查看|登录即可查看|Sina Visitor System|window\.use_fp|"
        r"verify-?wall|登录墙|var glb|请求存在异常|暂时限制本次访问|限制本次访问|"
        r"小管家反馈|访问异常", re.I)
    return bool(wall_url.search(url or "") or wall_text.search((text or "")[:1200]))


async def _http_fetch(url: str, query: str = "") -> Dict[str, Any]:
    text = ""
    final_url = url
    status = 0
    last_exc: Optional[Exception] = None
    for base_headers in (C.COMMON_HEADERS, C.MOBILE_HEADERS):
        headers = C.header_with_cookie(url, base_headers)
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=5, read=8, write=5, pool=5),
                headers=headers, follow_redirects=True, trust_env=False,
            ) as client:
                resp = await asyncio.wait_for(client.get(url), timeout=12.0)
                resp.raise_for_status()
                if _is_binary_ct(resp.headers.get("content-type", "")):
                    last_exc = ValueError("响应为二进制文件，已跳过")
                    continue
                charset = resp.encoding or "utf-8"
                text = resp.content.decode(charset, errors="replace")
                final_url = str(resp.url)
                status = resp.status_code
                if not _is_login_wall(final_url, text):
                    break
        except (httpx.HTTPError, ValueError, asyncio.TimeoutError) as exc:
            last_exc = exc
            continue
    if not text:
        return {"url": url, "status": 0, "length": 0,
                "content": f"抓取失败：{last_exc or '无响应'}", "images": [], "links": []}
    if _is_login_wall(final_url, text):
        return {"url": final_url, "status": status, "length": 0,
                "content": "登录墙/风控拦截，未取到正文。", "images": [], "links": []}
    extracted = extract_main_content(text, final_url, max_chars=FETCH_MAX_CHARS,
                                     query=query)
    return {"url": final_url, "status": status, "length": extracted["length"],
            "content": extracted["text"], "images": extracted["images"],
            "links": extracted["links"]}


async def _headless_fetch(url: str) -> Optional[Dict[str, Any]]:
    """兼容旧调用名：使用统一浏览器封装抓取动态页面。"""
    result = await fetch_with_browser(url, wait_ms=2000, scroll=1)
    if not result:
        return None
    return {"url": result.get("url") or url,
            "status": result.get("status") or 0,
            "length": len(result.get("text") or ""),
            "content": result.get("text") or "",
            "images": result.get("images") or [],
            "links": result.get("links") or [],
            "raw_html": result.get("html") or ""}


def _page_result(url: str, data: Dict[str, Any]) -> Dict[str, Any]:
    content = str(data.get("content") or "").strip()
    images = list(data.get("images") or [])
    links = list(data.get("links") or [])
    return {"url": data.get("url") or url,
            "status": data.get("status") or 200,
            "length": len(content),
            "content": content[:FETCH_MAX_CHARS],
            "images": images, "links": links,
            "data": data.get("data") or {}}


async def fetch_page(url: str, query: Optional[str] = None) -> Dict[str, Any]:
    """抓取页面正文；已知平台优先走平台专用读取，再逐级降级。"""
    url = _norm_url(url)
    if is_search_engine(url):
        return {"url": url, "status": 200, "length": 0,
                "content": "提示：不要抓取搜索引擎结果页，请直接 web_search 换关键词检索，"
                           "或打开具体条目链接。", "images": [], "links": []}
    if _is_binary_url(url):
        return {"url": url, "status": 200, "length": 0,
                "content": "该链接为 PDF/压缩包等二进制文件，已跳过；请改用网页摘要"
                           "或其他 HTML 页面来源。", "images": [], "links": []}

    # 当前网络对 YouTube/Google 直连超时；快速失败，把预算留给可访问的
    # 第三方统计页或搜索索引，避免每次长等待拖垮总时限。
    host = (urlparse(url).hostname or "").lower()
    if host in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be",
                "google.com", "www.google.com") or host.endswith(".youtube.com"):
        indexed = await _deepseek_search_fetch(url)
        if indexed:
            return indexed
        return {"url": url, "status": 0, "length": 0,
                "content": "当前网络无法直连 YouTube/Google（连接超时）。请改用可访问的"
                           "第三方统计/媒体页面（注明来源与更新时间），或提供可用的"
                           "代理/API 后再试。", "images": [], "links": []}

    platform = platforms.detect_platform(url)
    if platform:
        try:
            data = await platforms.fetch_url(
                url, query=query or "", target="auto", keyword=query or "",
                limit=10, sort="latest")
        except Exception:
            data = None
        if data and data.get("status", 0) not in (0,) and str(data.get("content") or "").strip():
            result = _page_result(url, data)
            if result["content"] and not result["content"].startswith("抓取失败"):
                return result

    # 平台适配失败时并行尝试 DeepSeek fetch 与裸 HTTP：
    # DeepSeek 正文通常更干净，裸 HTML 则能补回导航链接、正文图片与完整表格。
    fetched, raw = await asyncio.gather(
        _deepseek_fetch(url), _http_fetch(url, query or ""),
        return_exceptions=True)
    if isinstance(fetched, Exception):
        fetched = None
    if isinstance(raw, Exception):
        raw = None
    raw_ok = bool(
        raw and str(raw.get("content") or "").strip()
        and not str(raw.get("content")).startswith("抓取失败")
        and not _is_login_wall(raw.get("url") or url, raw.get("content") or ""))

    if fetched and raw_ok:
        # 两种正文都可用时取更完整的一份；图片与链接取并集。
        use_raw = len(raw.get("content") or "") > len(fetched.get("content") or "") + 200
        content = raw["content"] if use_raw else fetched["content"]
        images: List[str] = []
        for image in list(fetched.get("images") or []) + list(raw.get("images") or []):
            if image not in images:
                images.append(image)
        links: List[Dict[str, str]] = []
        seen_links: set[str] = set()
        for link in list(fetched.get("links") or []) + list(raw.get("links") or []):
            link_url = str(link.get("url") or "")
            if link_url and link_url not in seen_links:
                seen_links.add(link_url)
                links.append(link)
        return {"url": (raw.get("url") if use_raw else fetched.get("url")) or url,
                "status": (raw.get("status") if use_raw else fetched.get("status")) or 200,
                "length": len(content), "content": content[:FETCH_MAX_CHARS],
                "images": images, "links": links[:40]}
    if fetched:
        return fetched
    if raw_ok and raw.get("length", 0) >= 400:
        return raw
    # 网络不可达/风控页面：搜索索引里可能有该页正文，作为只读兜底。
    indexed = await _deepseek_search_fetch(url)
    if indexed:
        return indexed

    browser = await fetch_with_browser(url, wait_ms=2000, scroll=1)
    if browser:
        extracted = extract_main_content(
            browser.get("html") or "", browser.get("url") or url,
            max_chars=FETCH_MAX_CHARS, query=query or "")
        visible = (browser.get("text") or "").strip()
        content = extracted["text"] if extracted["length"] >= 200 else visible
        if _is_login_wall(browser.get("url") or url, content):
            return {"url": browser.get("url") or url,
                    "status": browser.get("status") or 200, "length": 0,
                    "content": "登录墙/风控拦截，未取到正文。",
                    "images": [], "links": []}
        return {"url": browser.get("url") or url,
                "status": browser.get("status") or 200,
                "length": len(content), "content": content[:FETCH_MAX_CHARS],
                "images": browser.get("images") or extracted["images"],
                "links": extracted["links"] or browser.get("links") or []}
    return raw or {"url": url, "status": 0, "length": 0,
                   "content": "抓取失败：所有抓取通道均未返回内容。",
                   "images": [], "links": []}


def _upscale_image(data: bytes) -> tuple[bytes, str]:
    """小图放大后再送视觉模型，降低读图误判；失败回退原图。"""
    try:
        import io
        from PIL import Image

        im = Image.open(io.BytesIO(data)).convert("RGB")
        if im.width >= 1000:
            return data, "image/jpeg"
        scale = min(3.0, 1600.0 / im.width)
        im = im.resize((int(im.width * scale), int(im.height * scale)),
                       Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue(), "image/png"
    except Exception:  # noqa: BLE001
        return data, "image/jpeg"


def _too_small(data: bytes) -> bool:
    try:
        import io
        from PIL import Image

        im = Image.open(io.BytesIO(data))
        return im.width < 120 or im.height < 120
    except Exception:
        return False


async def download_image(url: str, max_bytes: int = 2_000_000,
                         referer: Optional[str] = None) -> Optional[str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "image/*,*/*"}
    if referer:
        headers["Referer"] = referer
    elif "sinaimg.cn" in url:
        headers["Referer"] = "https://weibo.com/"
    elif "zhimg.com" in url:
        headers["Referer"] = "https://www.zhihu.com/"
    elif "douyinpic.com" in url or "douyinstatic.com" in url:
        headers["Referer"] = "https://www.douyin.com/"
    candidates = [url]
    if "sinaimg.cn" in url:
        hi = re.sub(r"/(?:orj360|bmiddle|thumb150|mw2000|square|middle|wap180|wap360)/",
                    "/large/", url)
        if hi != url:
            candidates.insert(0, hi)
    for img_url in candidates:
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=5, read=8, write=5, pool=5),
                headers=headers, follow_redirects=True, trust_env=False,
            ) as client:
                resp = await asyncio.wait_for(client.get(img_url), timeout=12.0)
                resp.raise_for_status()
                data = resp.content
                if not data or len(data) > max_bytes:
                    continue
                ctype = (resp.headers.get("content-type") or "").split(";")[0].strip()
                if ctype and not ctype.startswith("image/"):
                    continue
                if _too_small(data):
                    continue
                up_data, up_mime = _upscale_image(data)
                if len(up_data) <= max_bytes:
                    data, ctype = up_data, up_mime
                elif not ctype:
                    ctype = "image/jpeg"
                b64 = base64.b64encode(data).decode()
                return f"data:{ctype};base64,{b64}"
        except (httpx.HTTPError, ValueError, asyncio.TimeoutError):
            continue
    return None


def _list_page_url(base: str, n: int) -> str:
    if n == 1:
        return base
    match = re.search(r"list(\d*)\.htm", base)
    if match:
        return base[: match.start()] + f"list{n}.htm" + base[match.end():]
    if base.endswith("/"):
        return base + f"list{n}.htm"
    return base.rstrip("/") + f"/list{n}.htm"


def _parse_list_items(html: str) -> List[tuple[str, str, str]]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    rows: List[tuple[str, str, str]] = []
    main = soup.select(
        "li.news_ul_li, li.list_item, ul.news-list li, div.news-list li, "
        "ul.news_ul li, .news_list li, .list-item, .article-list li, "
        "#news_list li, ul.list li, .entry-list li, article.entry"
    )
    fallback = False
    if not main:
        fallback = True
        main = [li for li in soup.select("li")
                if re.search(r"20\d{2}[-/年.]\d{1,2}", li.get_text(" ", strip=True))]
    for li in main:
        anchor = li.find("a", href=True)
        if not anchor:
            continue
        title = (anchor.get("title") or anchor.get_text(" ", strip=True) or "").strip()
        href = anchor.get("href") or ""
        if not title or not href:
            continue
        text = li.get_text(" ", strip=True)
        date = ""
        match = re.search(r"(20\d{2})[-/年.](\d{1,2})[-/月.](\d{1,2})", text)
        if not match and not fallback:
            match = re.search(r"/(20\d{2})/(\d{2})(\d{2})/", href)
        if match:
            date = f"{match.group(1)}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"
        if date:
            rows.append((date, title, href))
    return rows


async def count_list(url: str, start_date: str, end_date: str,
                     max_pages: int = 40) -> str:
    """统计栏目列表页在日期区间内的条目数（自动翻页）。"""
    if not (re.fullmatch(r"\d{4}-\d{2}-\d{2}", start_date)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", end_date)):
        return "错误：start_date / end_date 必须是 YYYY-MM-DD 格式。"
    rows: List[tuple[str, str, str]] = []
    seen: set[str] = set()
    pages_read = 0
    try:
        async with httpx.AsyncClient(
            timeout=20.0, follow_redirects=True, trust_env=False,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9"},
        ) as client:
            for n in range(1, min(int(max_pages or 40), 80) + 1):
                page_url = _list_page_url(url, n)
                resp = await client.get(page_url)
                if resp.status_code != 200 or not resp.text:
                    break
                pages_read += 1
                page_rows = _parse_list_items(resp.text)
                if not page_rows:
                    headless = await _headless_fetch(page_url)
                    if headless and headless.get("raw_html"):
                        page_rows = _parse_list_items(headless["raw_html"])
                new_rows = [row for row in page_rows if row[2] not in seen]
                if not new_rows:
                    break
                for row in new_rows:
                    seen.add(row[2])
                rows.extend(new_rows)
                if max(row[0] for row in new_rows) < start_date:
                    break
    except Exception as exc:  # noqa: BLE001
        return f"错误：列表翻页抓取异常：{type(exc).__name__}: {str(exc)[:140]}"

    matched = sorted((row for row in rows if start_date <= row[0] <= end_date),
                     key=lambda row: row[0])
    lines = [
        f"统计结果：{start_date} 至 {end_date} 共 {len(matched)} 条"
        f"（读取 {pages_read} 页、{len(rows)} 条记录）。"
    ]
    for date, title, href in matched[:90]:
        lines.append(f"- {date} | {title[:70]} | {href}")
    if len(matched) > 90:
        lines.append(f"...（其余 {len(matched) - 90} 条省略）")
    if not matched and rows:
        lines.append("最近几条日期样例：" + "; ".join(
            f"{row[0]} {row[1][:20]}" for row in rows[:5]))
    return "\n".join(lines)[:6000]


_WEIBO_ID_RE = re.compile(r"(?:m\.weibo\.cn|weibo\.com/\d+)/(?:status|detail)/(\d+)")


def _norm_url(url: str) -> str:
    match = _WEIBO_ID_RE.search(url)
    if match:
        return f"https://weibo.com/detail/{match.group(1)}"
    return url


async def close_browser() -> None:
    await _close_browser()


# 兼容旧的内部函数名
_extract_images = extract_images
_clean = clean_html
_clean_text = clean_html


async def fetch_douyin_profile(query: str) -> Dict[str, Any]:
    """兼容旧的抖音主页入口。"""
    data = await platforms.douyin_profile(query)
    return {"url": data.get("url") or "", "status": data.get("status") or 0,
            "length": len(data.get("content") or ""),
            "content": data.get("content") or "",
            "images": data.get("images") or []}
