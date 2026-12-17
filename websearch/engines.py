"""免 Key 的网页检索与抓取后端。

检索优先级：
    1. DuckDuckGo HTML 端点（通用网页搜索，免 Key）；
    2. 失败或无结果时降级到 Bing 中文搜索（免 Key，中文覆盖较好）；
    3. 仍无结果时降级到 arXiv REST Feed（学术论文检索，免 Key）。

抓取后端：直接请求给定 URL，去除 HTML 标签后返回截断正文。
"""

from __future__ import annotations

import asyncio
import base64
import html
import os
import re
import xml.etree.ElementTree as ET
from typing import Any, Optional

import httpx

DDG_HTML_URL = "https://html.duckduckgo.com/html/"
DS_SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
DS_FETCH_URL = "https://api.deepseek.com/v1/tools/fetch"
FC_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
FC_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
BAIDU_SEARCH_URL = "https://www.baidu.com/s"
BING_SEARCH_URL = "https://cn.bing.com/search"
SOGOU_SEARCH_URL = "https://www.sogou.com/web"
SO360_SEARCH_URL = "https://www.so.com/s"
ARXIV_FEED_URL = "http://export.arxiv.org/api/query"
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
MOBILE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
              "AppleWebKit/605.1.15 Mobile/15E148")
FETCH_MAX_CHARS = 6000

_ZHIHU_PEOPLE_RE = re.compile(
    r"zhihu\.com/people/([A-Za-z0-9_.-]+)")

_COMMON_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "https://cn.bing.com/",
}

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

_PAGE_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_PAGE_SRC_RE = re.compile(r'src=["\']([^"\']+)["\']')
_IMG_NOISE = re.compile(
    r"avatar|logo|icon|emoji|crop\.0\.0\.\d+\.\d+|default|placeholder|"
    r"loading|spacer|blank|/images/|close|weizhi|nybanner|/xx\.|en\.png|"
    r"menu|banner|phone|search", re.I)

_NOISE_TITLE = re.compile(
    r"汉语汉字|汉典|字典|汉语国学|部首|拼音|汉字的意思|汉语词语|拼音组词"
    r"|汉语词典|国学|字的拼音|维基词典|漢典|笔画|笔顺|字怎么写"
    r"|汉语文字|在线词典|词语解释|组词|词典网"
)


def _is_noise(item: dict[str, str]) -> bool:
    t = item.get("title") or ""
    return bool(_NOISE_TITLE.search(t))


def _clean(text: str) -> str:
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", text))).strip()


_NAV_LINK_RE = re.compile(
    r"^\s*-?\s*\[[^\]]+\]\(https?://[^)]+\)\s*$")


def _strip_nav(body: str) -> str:
    """剔除整行纯链接的导航菜单行，压缩菜单对正文窗口的挤占。"""
    kept: list[str] = []
    for ln in body.splitlines():
        if _NAV_LINK_RE.match(ln):
            continue
        kept.append(ln)
    return "\n".join(kept)


def _extract_images(body: str) -> list[str]:
    """提取正文里的内容图片，剔除头像、logo、图标与占位图。"""
    urls = _PAGE_IMG_RE.findall(body) + _PAGE_SRC_RE.findall(body)
    out: list[str] = []
    for u in dict.fromkeys(urls):
        u = u.strip()
        if not u.startswith("http") or _IMG_NOISE.search(u):
            continue
        out.append(u)
    return out[:6]


_QUERY_TAIL_STOPS = [
    "下一句是什么", "是什么梗", "怎么回事", "是什么意思", "什么意思",
    "下一句", "是什么", "是谁", "啥意思", "出处", "什么梗",
]


def _normalize_query(query: str) -> str:
    """去掉句尾疑问虚词，避免长问句干扰关键词检索；英文查询原样保留。"""
    q = query.strip().rstrip("？?。，,！! ")
    if re.search(r"[\u4e00-\u9fff]", q):
        for stop in _QUERY_TAIL_STOPS:
            if q.endswith(stop):
                q = q[: -len(stop)].strip()
                break
    return q or query


def _parse_ddg(payload: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    blocks = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                        payload, re.S)
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', payload, re.S)
    for i, (url, title) in enumerate(blocks):
        snippet = _clean(snippets[i]) if i < len(snippets) else ""
        results.append({"title": _clean(title), "url": url, "summary": snippet})
    return results


def _parse_baidu(payload: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for block in payload.split('result c-container'):
        am = re.search(r'<h3[^>]*>.*?<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                       block, re.S)
        if not am:
            continue
        mu = re.search(r'mu="([^"]+)"', block)
        url = mu.group(1) if mu else am.group(1)
        sm = re.search(r'class="summary-text_[^"]*"[^>]*>(.*?)</span>',
                       block, re.S)
        snippet = _clean(sm.group(1)) if sm else ""
        results.append({"title": _clean(am.group(2)),
                        "url": url, "summary": snippet})
    return results


def _parse_bing(payload: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for block in re.findall(r'<li class="b_algo".*?</li>', payload, re.S):
        m = re.search(r"<h2>.*?<a[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>",
                       block, re.S)
        if not m:
            continue
        sm = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
        snippet = _clean(sm.group(1)) if sm else ""
        results.append({"title": _clean(m.group(2)),
                        "url": m.group(1), "summary": snippet})
    return results


def _parse_sogou(payload: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    titles = re.findall(
        r'<h3 class="vr-title[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        payload, re.S)
    sums = re.findall(
        r'<div class="fz-mid space-txt"[^>]*>(.*?)</div>', payload, re.S)
    for i, (href, title) in enumerate(titles):
        url = href if href.startswith("http") else "https://www.sogou.com" + href
        summary = _clean(sums[i]) if i < len(sums) else ""
        results.append({"title": _clean(title), "url": url, "summary": summary})
    return results


def _parse_so360(payload: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    blocks = re.findall(r'<li class="res-list"[^>]*>(.*?)</li>', payload, re.S)
    for block in blocks:
        m = re.search(
            r'<h3\s+class="res-title"><a[^>]*href="([^"]+)"'
            r'(?:[^>]*data-mdurl="([^"]*)")?[^>]*>(.*?)</a>',
            block, re.S)
        if not m:
            continue
        href, mdurl, title = m.group(1), m.group(2), m.group(3)
        sm = re.search(r'<span class="res-list-summary"[^>]*>(.*?)</span>',
                       block, re.S)
        summary = _clean(sm.group(1)) if sm else ""
        results.append({"title": _clean(title), "url": mdurl or href,
                        "summary": summary})
    return results


def _parse_arxiv(payload: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(payload)
    for entry in root.findall("a:entry", ns):
        title = _clean(entry.findtext("a:title", "", ns))
        link = ""
        for ln in entry.findall("a:link", ns):
            if ln.get("rel") == "alternate":
                link = ln.get("href", "")
        summary = _clean(entry.findtext("a:summary", "", ns))
        results.append({"title": title, "url": link, "summary": summary[:300]})
    return results


async def _fetch_firecrawl_search(client: httpx.AsyncClient, query: str,
                                  n: int) -> list[dict[str, str]]:
    """Firecrawl 托管检索，走代理规避 IP 风控；无 Key 或失败时返回空。"""
    key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    if not key:
        return []
    resp = await client.post(
        FC_SEARCH_URL,
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
        json={"query": query, "limit": min(max(n, 1), 10)},
    )
    resp.raise_for_status()
    data = resp.json()
    web = (data.get("data") or {}).get("web") or []
    results: list[dict[str, str]] = []
    for it in web:
        results.append({
            "title": it.get("title") or "",
            "url": it.get("url") or "",
            "summary": it.get("description") or it.get("snippet") or "",
        })
    return results


async def _fetch_deepseek(client: httpx.AsyncClient, query: str,
                           n: int) -> list[dict[str, str]]:
    """DeepSeek 官方网页搜索端点，复用 DEEPSEEK_API_KEY；无 Key 或失败时返回空。"""
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return []
    q = query[:128]
    resp = await client.post(
        DS_SEARCH_URL,
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
        json={"query": q, "count": min(max(n, 1), 10), "need_content": False},
    )
    resp.raise_for_status()
    data = resp.json()
    results: list[dict[str, str]] = []
    for it in data.get("results", []):
        results.append({
            "title": it.get("title") or "",
            "url": it.get("url") or "",
            "summary": it.get("summary") or it.get("snippet") or "",
        })
    return results


async def _fetch_baidu(client: httpx.AsyncClient, query: str,
                       _n: int) -> list[dict[str, str]]:
    resp = await client.get(BAIDU_SEARCH_URL, params={"wd": query})
    resp.raise_for_status()
    return _parse_baidu(resp.text)


async def _fetch_bing(client: httpx.AsyncClient, query: str,
                      _n: int) -> list[dict[str, str]]:
    resp = await client.get(BING_SEARCH_URL, params={"q": query})
    resp.raise_for_status()
    return _parse_bing(resp.text)


async def _fetch_sogou(client: httpx.AsyncClient, query: str,
                       _n: int) -> list[dict[str, str]]:
    resp = await client.get(SOGOU_SEARCH_URL, params={"query": query})
    resp.raise_for_status()
    return _parse_sogou(resp.text)


async def _fetch_so360(client: httpx.AsyncClient, query: str,
                       _n: int) -> list[dict[str, str]]:
    resp = await client.get(SO360_SEARCH_URL, params={"q": query})
    resp.raise_for_status()
    return _parse_so360(resp.text)


async def _fetch_ddg(client: httpx.AsyncClient, query: str,
                     _n: int) -> list[dict[str, str]]:
    resp = await client.get(DDG_HTML_URL, params={"q": query})
    resp.raise_for_status()
    return _parse_ddg(resp.text)


async def _fetch_arxiv(client: httpx.AsyncClient, query: str,
                       n: int) -> list[dict[str, str]]:
    resp = await client.get(
        ARXIV_FEED_URL,
        params={"search_query": f"all:{query}", "max_results": n})
    resp.raise_for_status()
    return _parse_arxiv(resp.text)


async def search_web(query: str, num_results: int = 5) -> list[dict[str, str]]:
    """多源并行聚合检索：DeepSeek -> Firecrawl -> 国内源 -> DDG -> arXiv，跨源去重。"""
    query = _normalize_query(query)
    sources = [_fetch_deepseek, _fetch_firecrawl_search, _fetch_baidu,
               _fetch_so360, _fetch_bing, _fetch_sogou, _fetch_ddg,
               _fetch_arxiv]
    per_source = min(3, num_results)

    async def _run(fetch, client: httpx.AsyncClient) -> list[dict[str, str]]:
        try:
            return await fetch(client, query, per_source)
        except (httpx.HTTPError, ValueError, ET.ParseError):
            return []

    async with httpx.AsyncClient(
        timeout=5.0, headers=_COMMON_HEADERS, follow_redirects=True
    ) as client:
        results_list = await asyncio.gather(
            *(_run(f, client) for f in sources))

    collected: list[dict[str, str]] = []
    seen: set[str] = set()
    for results in results_list:
        for item in results:
            url = item.get("url") or ""
            if not url or url in seen or _is_noise(item):
                continue
            seen.add(url)
            collected.append(item)
    return collected[:num_results]


async def _fetch_zhihu_member(url: str) -> Optional[dict[str, Any]]:
    """走知乎 v4 成员接口取公开计数；桌面 UA 会 403，需移动 UA。"""
    m = _ZHIHU_PEOPLE_RE.search(url)
    if not m:
        return None
    token = m.group(1)
    api = (f"https://www.zhihu.com/api/v4/members/{token}"
           "?include=answer_count,articles_count,follower_count,headline")
    headers = {"User-Agent": MOBILE_UA,
               "Accept": "application/json",
               "Accept-Language": "zh-CN,zh;q=0.9",
               "Referer": f"https://www.zhihu.com/people/{token}"}
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=headers) as client:
            r = await client.get(api)
            r.raise_for_status()
            d = r.json()
        if not d.get("answer_count") and not d.get("name"):
            return None
        name = d.get("name") or ""
        parts = [f"知乎用户 {name}（{token}）公开主页数据："]
        if d.get("answer_count") is not None:
            parts.append(f"回答 {d['answer_count']} 个")
        if d.get("articles_count") is not None:
            parts.append(f"文章 {d['articles_count']} 篇")
        if d.get("follower_count") is not None:
            parts.append(f"关注者 {d['follower_count']} 人")
        headline = (d.get("headline") or "").strip()
        if headline:
            parts.append(f"简介：{headline}")
        return {"url": url, "status": 200,
                "length": len(" ".join(parts)),
                "content": "，".join(parts)}
    except (httpx.HTTPError, ValueError):
        return None


async def fetch_page(url: str) -> dict[str, Any]:
    """抓取给定 URL 正文；优先 Firecrawl 服务端解析，失败依次回退 DeepSeek、裸 HTTP。"""
    zh = await _fetch_zhihu_member(url)
    if zh is not None:
        return zh
    fc_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    if fc_key:
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                r = await client.post(
                    FC_SCRAPE_URL,
                    headers={"Authorization": f"Bearer {fc_key}",
                             "Content-Type": "application/json"},
                    json={"url": url, "formats": ["markdown"],
                          "onlyMainContent": True, "blockAds": True})
                r.raise_for_status()
                data = r.json()
                body = ((data.get("data") or {}).get("markdown") or "").strip()
                body = _strip_nav(body)
                if body:
                    return {"url": url, "status": 200, "length": len(body),
                            "content": body[:FETCH_MAX_CHARS],
                            "images": _extract_images(body)}
        except (httpx.HTTPError, ValueError):
            pass
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if key:
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                r = await client.post(
                    DS_FETCH_URL,
                    headers={"Authorization": f"Bearer {key}",
                             "Content-Type": "application/json"},
                    json={"url": url})
                r.raise_for_status()
                data = r.json()
                body = (data.get("content") or "").strip()
                body = _strip_nav(body)
                if body:
                    return {"url": url, "status": 200, "length": len(body),
                            "content": body[:FETCH_MAX_CHARS],
                            "images": _extract_images(body)}
        except (httpx.HTTPError, ValueError):
            pass
    try:
        async with httpx.AsyncClient(
            timeout=8.0, headers=_COMMON_HEADERS, follow_redirects=True
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            charset = resp.encoding or "utf-8"
            text = resp.content.decode(charset, errors="replace")
            body = _clean(text)
            return {
                "url": str(resp.url),
                "status": resp.status_code,
                "length": len(body),
                "content": body[:FETCH_MAX_CHARS],
                "images": _extract_images(text),
            }
    except (httpx.HTTPError, ValueError) as exc:
        return {"url": url, "status": 0, "length": 0, "content": f"抓取失败：{exc}"}


async def download_image(url: str, max_bytes: int = 1_000_000,
                         referer: Optional[str] = None) -> Optional[str]:
    """下载图片，返回 base64 data URL；失败、过大或非图片返回 None。"""
    headers = {"User-Agent": USER_AGENT, "Accept": "image/*,*/*"}
    if referer:
        headers["Referer"] = referer
    elif "sinaimg.cn" in url:
        headers["Referer"] = "https://www.sina.cn/"
    candidates = [url]
    if "sinaimg.cn" in url and "/middle/" in url:
        candidates.insert(0, url.replace("/middle/", "/large/"))
    for img_url in candidates:
        try:
            async with httpx.AsyncClient(
                timeout=6.0, headers=headers, follow_redirects=True
            ) as client:
                resp = await client.get(img_url)
                resp.raise_for_status()
                data = resp.content
                if not data or len(data) > max_bytes:
                    continue
                ctype = (resp.headers.get("content-type") or "").split(";")[0].strip()
                if not ctype.startswith("image/"):
                    continue
                b64 = base64.b64encode(data).decode()
                return f"data:{ctype};base64,{b64}"
        except (httpx.HTTPError, ValueError):
            continue
    return None
