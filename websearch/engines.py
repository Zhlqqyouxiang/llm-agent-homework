"""网页检索与抓取后端，仅走 DeepSeek 官方端点，裸 HTTP 作兜底。"""

from __future__ import annotations

import base64
import html
import os
import re
from typing import Any, Optional

import httpx

DS_SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
DS_FETCH_URL = "https://api.deepseek.com/v1/tools/fetch"
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
MOBILE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
             "AppleWebKit/605.1.15 Mobile/15E148")
FETCH_MAX_CHARS = 6000

_ZHIHU_PEOPLE_RE = re.compile(r"zhihu\.com/people/([A-Za-z0-9_.-]+)")

_COMMON_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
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
    return bool(_NOISE_TITLE.search(item.get("title") or ""))


def _clean(text: str) -> str:
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", text))).strip()


_NAV_LINK_RE = re.compile(r"^\s*-?\s*\[[^\]]+\]\(https?://[^)]+\)\s*$")


def _strip_nav(body: str) -> str:
    kept = [ln for ln in body.splitlines() if not _NAV_LINK_RE.match(ln)]
    return "\n".join(kept)


def _extract_images(body: str) -> list[str]:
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
    q = query.strip().rstrip("？?。，,！! ")
    if re.search(r"[\u4e00-\u9fff]", q):
        for stop in _QUERY_TAIL_STOPS:
            if q.endswith(stop):
                q = q[: -len(stop)].strip()
                break
    return q or query


async def _fetch_deepseek(client: httpx.AsyncClient, query: str,
                          n: int) -> list[dict[str, str]]:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return []
    resp = await client.post(
        DS_SEARCH_URL,
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
        json={"query": query[:128],
              "count": min(max(n, 1), 10), "need_content": False},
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


async def search_web(query: str, num_results: int = 5) -> list[dict[str, str]]:
    query = _normalize_query(query)
    per_source = min(3, num_results)
    try:
        async with httpx.AsyncClient(
            timeout=5.0, headers=_COMMON_HEADERS, follow_redirects=True
        ) as client:
            results = await _fetch_deepseek(client, query, per_source)
    except (httpx.HTTPError, ValueError):
        results = []
    collected: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in results:
        url = item.get("url") or ""
        if not url or url in seen or _is_noise(item):
            continue
        seen.add(url)
        collected.append(item)
    return collected[:num_results]


async def _fetch_zhihu_member(url: str) -> Optional[dict[str, Any]]:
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
    zh = await _fetch_zhihu_member(url)
    if zh is not None:
        return zh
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
                body = _strip_nav((data.get("content") or "").strip())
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
            return {"url": str(resp.url), "status": resp.status_code,
                    "length": len(body),
                    "content": body[:FETCH_MAX_CHARS],
                    "images": _extract_images(text)}
    except (httpx.HTTPError, ValueError) as exc:
        return {"url": url, "status": 0, "length": 0,
                "content": f"抓取失败：{exc}"}


async def download_image(url: str, max_bytes: int = 1_000_000,
                         referer: Optional[str] = None) -> Optional[str]:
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
