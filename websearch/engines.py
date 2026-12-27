"""网页检索与抓取后端，仅走 DeepSeek 官方端点，裸 HTTP 作兜底。"""

from __future__ import annotations

import asyncio
import base64
import html
import json
import os
import re
from typing import Any, Optional

import httpx
from urllib.parse import urlparse, urljoin, quote, unquote

DS_SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
DS_FETCH_URL = "https://api.deepseek.com/v1/tools/fetch"
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
MOBILE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
             "AppleWebKit/605.1.15 Mobile/15E148")
FETCH_MAX_CHARS = 9000

_SEARCH_ENGINE_HOSTS = (
    "bing.com", "baidu.com", "sogou.com", "duckduckgo.com", "google.com",
    "so.com", "360.cn", "quark.cn", "so.toutiao.com",
)

_ZHIHU_PEOPLE_RE = re.compile(r"zhihu\.com/people/([A-Za-z0-9_.-]+)")

_BINARY_EXT = re.compile(
    r"\.(pdf|doc|docx|xls|xlsx|ppt|pptx|zip|rar|7z|tar|gz|mp4|mp3|"
    r"mov|avi|exe|dmg|apk)(\?|$)", re.I)
_BINARY_CT = ("application/pdf", "application/zip", "application/x-zip",
              "application/octet-stream", "application/msword",
              "application/vnd.ms", "application/vnd.openxmlformats")


def _is_binary_url(url: str) -> bool:
    return bool(_BINARY_EXT.search(urlparse(url).path))


def _is_binary_ct(content_type: str) -> bool:
    ct = (content_type or "").lower()
    return any(tag in ct for tag in _BINARY_CT)


def is_search_engine(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in _SEARCH_ENGINE_HOSTS)

_COMMON_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
}

_MOBILE_HEADERS = {
    "User-Agent": MOBILE_UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Upgrade-Insecure-Requests": "1",
}

_WALL_URL_RE = re.compile(
    r"visitor\.passport|passport\.weibo|/signin|/login|/passport|/auth/", re.I)
_WALL_TEXT_RE = re.compile(
    r"扫码登录|账号登录|手机号登录|滑块验证|安全验证|captcha|passport\.visitor|"
    r"请登录后查看|登录即可查看|Sina Visitor System|window\.use_fp|"
    r"verify-?wall|登录墙|var glb|请求存在异常|暂时限制本次访问|限制本次访问|"
    r"小管家反馈|访问异常", re.I)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

_PAGE_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_PAGE_SRC_RE = re.compile(r'src=["\']([^"\']+)["\']')
_PAGE_ATTR_RE = re.compile(
    r'(?:data-src|data-original|data-lazy-src|data-lazy|data-href|'
    r'data-srcset)=["\']([^"\']+)["\']')
_STATIC_EXT = re.compile(
    r"\.(js|css|woff2?|ttf|svg|eot|mp4|mp3|webm)(\?|$)", re.I)
_IMG_NOISE = re.compile(
    r"avatar|logo|icon|emoji|crop\.|/prd/|face\.t\.sinajs\.cn|expression|"
    r"h5\.sinaimg\.cn/upload|mintra|tvax|vip|svip|/moter/flags/|simg\.s\.weibo\.com|default|placeholder|"
    r"loading|spacer|blank|/images/|close|weizhi|nybanner|/xx\.|en\.png|"
    r"menu|banner|phone|search|badge|cc-|by-nc|by-sa|license|copyright|legal|"
    r"footer|credit|button|qr|qrcode|caai|avatar-frame|share-icon|follow-icon", re.I)

_NOISE_TITLE = re.compile(
    r"汉语汉字|汉典|字典|汉语国学|部首|拼音|汉字的意思|汉语词语|拼音组词"
    r"|汉语词典|国学|字的拼音|维基词典|漢典|笔画|笔顺|字怎么写"
    r"|汉语文字|在线词典|词语解释|组词|词典网"
)


def _is_noise(item: dict[str, str]) -> bool:
    return bool(_NOISE_TITLE.search(item.get("title") or ""))


def _clean(text: str) -> str:
    # 先剔除脚本/样式块，避免其文本混入正文
    text = re.sub(r"<script\b.*?</script\s*>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<style\b.*?</style\s*>", " ", text, flags=re.I | re.S)
    # 保留表格行/列结构：</tr> 换行，</td>/</th> 用分隔符，其余标签去标签留文本
    text = re.sub(r"</tr\s*>", "\n", text, flags=re.I)
    text = re.sub(r"</t[dh]\s*>", " | ", text, flags=re.I)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


_NAV_LINK_RE = re.compile(r"^\s*-?\s*\[[^\]]+\]\(https?://[^)]+\)\s*$")


def _strip_nav(body: str) -> str:
    kept = [ln for ln in body.splitlines() if not _NAV_LINK_RE.match(ln)]
    return "\n".join(kept)


def _is_login_wall(url: str, text: str) -> bool:
    if _WALL_URL_RE.search(url or ""):
        return True
    return bool(_WALL_TEXT_RE.search(text[:800]))


def _extract_images(body: str, base: str = "") -> list[str]:
    urls = (_PAGE_IMG_RE.findall(body) + _PAGE_SRC_RE.findall(body)
            + _PAGE_ATTR_RE.findall(body))
    out: list[str] = []
    for u in dict.fromkeys(urls):
        u = u.strip().split(" ")[0].strip()
        if u.startswith("//"):
            u = "https:" + u
        elif base and not re.match(r"^https?://", u):
            u = urljoin(base, u)
        if (not u.startswith("http") or _IMG_NOISE.search(u)
                or _STATIC_EXT.search(urlparse(u).path)):
            continue
        out.append(u)
    return out[:3]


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


_ZHIHU_ANSWER_INCLUDE = "voteup_count,excerpt,question.title,question.topics"


def _zhihu_votes(a: dict[str, Any]) -> int:
    try:
        return a.get("reaction", {}).get("statistics", {}).get("like_count") or 0
    except AttributeError:
        return a.get("voteup_count") or 0


async def _zhihu_question_topics(qid: str, headers: dict[str, str]) -> list[str]:
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=headers,
                                     trust_env=False) as client:
            r = await client.get(
                f"https://www.zhihu.com/api/v4/questions/{qid}?include=topics")
            r.raise_for_status()
            qj = r.json()
        return [t.get("name") for t in (qj.get("topics") or []) if t.get("name")]
    except (httpx.HTTPError, ValueError):
        return []


async def _zhihu_top_answer(token: str, headers: dict[str, str]) -> Optional[dict[str, Any]]:
    api = (f"https://www.zhihu.com/api/v4/members/{token}/answers"
           f"?include={_ZHIHU_ANSWER_INCLUDE}&offset=0&limit=20&sort_by=voteups")
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=headers,
                                     trust_env=False) as client:
            r = await client.get(api)
            r.raise_for_status()
            j = r.json()
        items = j.get("data") or []
        if not items:
            return None
        items.sort(key=_zhihu_votes, reverse=True)
        a = items[0]
        q = a.get("question") or {}
        topics = [t.get("name") for t in (q.get("topics") or []) if t.get("name")]
        if not topics and q.get("id"):
            topics = await _zhihu_question_topics(str(q["id"]), headers)
        excerpt = re.sub(r"<[^>]+>", "", a.get("excerpt") or "")[:300]
        recent = [t for t in
                  ((it.get("question") or {}).get("title") or "")
                  for it in items[1:6]]
        return {"votes": _zhihu_votes(a), "title": q.get("title") or "",
                "topics": topics, "excerpt": excerpt, "recent_titles": recent}
    except (httpx.HTTPError, ValueError):
        return None


async def _fetch_zhihu_member(url: str) -> Optional[dict[str, Any]]:
    m = _ZHIHU_PEOPLE_RE.search(url)
    if not m:
        return None
    token = m.group(1)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": f"https://www.zhihu.com/people/{token}",
        "x-requested-with": "fetch",
    }
    ck = _zhihu_cookie_header(url)
    if ck:
        headers["Cookie"] = ck
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=headers,
                                     trust_env=False) as client:
            r = await client.get(
                f"https://www.zhihu.com/api/v4/members/{token}"
                "?include=answer_count,articles_count,follower_count,headline")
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
        top = await _zhihu_top_answer(token, headers)
        if top:
            parts.append(
                "最高赞回答：《{}》，话题：{}，赞同 {}".format(
                    top["title"], "/".join(top["topics"]) or "无", top["votes"]))
            if top["recent_titles"]:
                parts.append("其他高赞回答：" + "；".join(top["recent_titles"][:5]))
            if top["excerpt"]:
                parts.append(f"摘要：{top['excerpt']}")
        return {"url": url, "status": 200,
                "length": len(" ".join(parts)),
                "content": "，".join(parts)}
    except (httpx.HTTPError, ValueError):
        return None


_PW = None
_PW_BROWSER = None


async def _get_browser():
    global _PW, _PW_BROWSER
    if _PW_BROWSER is None:
        from playwright.async_api import async_playwright
        _PW = await async_playwright().start()
        _PW_BROWSER = await _PW.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"])
    return _PW_BROWSER


def _load_cookie_pairs(env_name: str) -> dict[str, str]:
    raw = os.getenv(env_name, "").strip()
    pairs: dict[str, str] = {}
    if not raw:
        return pairs
    for part in raw.split(";"):
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            pairs[k.strip()] = v.strip()
    return pairs


def _is_weibo(url: str) -> bool:
    return "weibo.com" in url or "weibo.cn" in url


def _is_zhihu(url: str) -> bool:
    return "zhihu.com" in url


def _cookie_header(url: str) -> Optional[str]:
    if not _is_weibo(url):
        return None
    pairs = _load_cookie_pairs("WEIBO_COOKIE")
    if not pairs:
        return None
    return "; ".join(f"{k}={v}" for k, v in pairs.items())


def _zhihu_cookie_header(url: str) -> Optional[str]:
    if not _is_zhihu(url):
        return None
    pairs = _load_cookie_pairs("ZHIHU_COOKIE")
    if not pairs:
        return None
    return "; ".join(f"{k}={v}" for k, v in pairs.items())


async def _inject_cookies(ctx, url: str) -> None:
    cookies = []
    if _is_weibo(url):
        pairs = _load_cookie_pairs("WEIBO_COOKIE")
        for k, v in pairs.items():
            for domain in (".weibo.com", ".weibo.cn"):
                cookies.append({"name": k, "value": v, "domain": domain,
                                "path": "/", "httpOnly": False, "secure": True})
    if _is_zhihu(url):
        pairs = _load_cookie_pairs("ZHIHU_COOKIE")
        for k, v in pairs.items():
            cookies.append({"name": k, "value": v, "domain": ".zhihu.com",
                            "path": "/", "httpOnly": False, "secure": True})
    if not cookies:
        return
    try:
        await ctx.add_cookies(cookies)
    except Exception:
        pass


async def close_browser():
    global _PW, _PW_BROWSER
    if _PW_BROWSER is not None:
        try:
            await _PW_BROWSER.close()
        except Exception:
            pass
        _PW_BROWSER = None
    if _PW is not None:
        try:
            await _PW.stop()
        except Exception:
            pass
        _PW = None


async def _headless_fetch(url: str) -> Optional[dict[str, Any]]:
    try:
        browser = await _get_browser()
    except Exception:
        return None
    ctx = await browser.new_context(
        user_agent=USER_AGENT, locale="zh-CN",
        viewport={"width": 1280, "height": 900})
    await _inject_cookies(ctx, url)
    page = await ctx.new_page()
    try:
        await page.route(
            r"**/*.{png,jpg,jpeg,gif,webp,svg,woff,woff2,ttf,mp4,css}",
            lambda route: route.abort())
        resp = await page.goto(url, wait_until="domcontentloaded", timeout=8000)
        try:
            await page.wait_for_load_state("networkidle", timeout=3000)
        except Exception:
            pass
        try:
            body_text = await page.evaluate(
                "() => document.body ? document.body.innerText : ''")
        except Exception:
            body_text = ""
        if "validate-loader" in (await page.content()) or len((body_text or "").strip()) < 50:
            try:
                await page.reload(wait_until="domcontentloaded", timeout=8000)
                try:
                    await page.wait_for_load_state("networkidle", timeout=3000)
                except Exception:
                    pass
            except Exception:
                pass
        for _ in range(5):
            try:
                await page.evaluate(
                    "() => { window.scrollBy(0, document.body.scrollHeight); "
                    "const sc=document.querySelector('.wb-scroller, .main-scroller, "
                    "[class*=scroller]'); if(sc) sc.scrollTop=sc.scrollHeight; }")
                await page.wait_for_load_state("networkidle", timeout=1200)
            except Exception:
                pass
        await page.evaluate(
            "() => document.querySelectorAll("
            "'script,style,noscript,svg,iframe,template').forEach(e=>e.remove())")
        html = await page.content()
        final_url = page.url
        status = resp.status if resp else 200
        if _is_login_wall(final_url, html):
            return {"url": final_url, "status": status, "length": 0,
                    "content": "登录墙/风控拦截，未取到正文。", "images": []}
        body = _clean(html)
        return {"url": final_url, "status": status, "length": len(body),
                "content": body[:FETCH_MAX_CHARS],
                "images": _extract_images(html, final_url),
                "raw_html": html}
    except Exception:
        return None
    finally:
        await ctx.close()


_WEIBO_ID_RE = re.compile(r"(?:m\.weibo\.cn|weibo\.com/\d+)/(?:status|detail)/(\d+)")


def _norm_url(url: str) -> str:
    m = _WEIBO_ID_RE.search(url)
    if m:
        return f"https://weibo.com/detail/{m.group(1)}"
    return url


async def fetch_page(url: str) -> dict[str, Any]:
    url = _norm_url(url)
    if is_search_engine(url):
        return {"url": url, "status": 200, "length": 0,
                "content": "提示：不要抓取搜索引擎结果页，请直接 web_search 换关键词检索，或打开具体条目链接。",
                "images": []}
    if _is_binary_url(url):
        return {"url": url, "status": 200, "length": 0,
                "content": "该链接为 PDF/压缩包等二进制文件，已跳过；请改用网页摘要或其他 HTML 页面来源。",
                "images": []}
    zh = await _fetch_zhihu_member(url)
    if zh is not None:
        return zh
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if key and not _is_weibo(url):
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=5, read=10, write=5, pool=5)
            ) as client:
                r = await asyncio.wait_for(
                    client.post(
                        DS_FETCH_URL,
                        headers={"Authorization": f"Bearer {key}",
                                 "Content-Type": "application/json"},
                        json={"url": url}),
                    timeout=15.0)
                r.raise_for_status()
                data = r.json()
                body = _strip_nav((data.get("content") or "").strip())
                if body:
                    return {"url": url, "status": 200, "length": len(body),
                            "content": body[:FETCH_MAX_CHARS],
                            "images": _extract_images(body, url)}
        except (httpx.HTTPError, ValueError, asyncio.TimeoutError):
            pass
    text = ""
    final_url = url
    status = 0
    last_exc: Optional[Exception] = None
    for hdrs in (_COMMON_HEADERS, _MOBILE_HEADERS):
        h = dict(hdrs)
        ck = _cookie_header(url) or _zhihu_cookie_header(url)
        if ck:
            h["Cookie"] = ck
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=5, read=8, write=5, pool=5),
                headers=h, follow_redirects=True,
            ) as client:
                resp = await asyncio.wait_for(client.get(url), timeout=15.0)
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
        bare: dict[str, Any] = {"url": url, "status": 0, "length": 0,
                                 "content": f"抓取失败：{last_exc}"}
    elif _is_login_wall(final_url, text):
        bare = {"url": final_url, "status": status, "length": 0,
                "content": "登录墙/风控拦截，未取到正文。", "images": []}
    else:
        body = _clean(text)
        bare = {"url": final_url, "status": status, "length": len(body),
                "content": body[:FETCH_MAX_CHARS],
                "images": _extract_images(text, final_url)}
    force_hl = _is_weibo(url)
    if bare["length"] < 300 or "登录墙" in bare["content"] or force_hl:
        hl = await _headless_fetch(url)
        if hl:
            if hl["length"] > bare["length"]:
                bare["content"] = hl["content"]
                bare["length"] = hl["length"]
            if hl.get("images"):
                bare["images"] = hl["images"]
    return bare


def _upscale_image(data: bytes) -> tuple[bytes, str]:
    """小图（宽 <1000）放大到 ≤1600 再送视觉模型，降低读点误判；失败回退原图。"""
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
        headers["Referer"] = "https://www.sina.cn/"
    elif "zhimg.com" in url:
        headers["Referer"] = "https://www.zhihu.com/"
    candidates = [url]
    if "sinaimg.cn" in url:
        hi = re.sub(r"/(?:orj360|bmiddle|thumb150|mw2000|square|middle)/",
                    "/large/", url)
        if hi != url:
            candidates.insert(0, hi)
    for img_url in candidates:
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=5, read=6, write=5, pool=5),
                headers=headers, follow_redirects=True,
            ) as client:
                resp = await asyncio.wait_for(client.get(img_url), timeout=10.0)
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
    m = re.search(r"list(\d*)\.htm", base)
    if m:
        return base[: m.start()] + f"list{n}.htm" + base[m.end():]
    if base.endswith("/"):
        return base + f"list{n}.htm"
    return base.rstrip("/") + f"/list{n}.htm"


def _parse_list_items(html: str) -> list[tuple[str, str, str]]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    rows: list[tuple[str, str, str]] = []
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
        m = re.search(r"(20\d{2})[-/年.](\d{1,2})[-/月.](\d{1,2})", text)
        if not m and not fallback:
            m = re.search(r"/(20\d{2})/(\d{2})(\d{2})/", href)
        if m:
            date = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        if date:
            rows.append((date, title, href))
    return rows


async def count_list(url: str, start_date: str, end_date: str,
                     max_pages: int = 40) -> str:
    """统计栏目列表页在日期区间内的条目数（自动翻页）。"""
    if not (re.fullmatch(r"\d{4}-\d{2}-\d{2}", start_date)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", end_date)):
        return "错误：start_date / end_date 必须是 YYYY-MM-DD 格式。"
    rows: list[tuple[str, str, str]] = []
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
                    hl = await _headless_fetch(page_url)
                    if hl and hl.get("raw_html"):
                        page_rows = _parse_list_items(hl["raw_html"])
                new_rows = [r for r in page_rows if r[2] not in seen]
                if not new_rows:
                    break
                for r in new_rows:
                    seen.add(r[2])
                rows.extend(new_rows)
                if max(r[0] for r in new_rows) < start_date:
                    break
    except Exception as exc:  # noqa: BLE001
        return f"错误：列表翻页抓取异常：{type(exc).__name__}: {str(exc)[:140]}"

    matched = sorted((r for r in rows if start_date <= r[0] <= end_date),
                     key=lambda r: r[0])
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
            f"{r[0]} {r[1][:20]}" for r in rows[:5]))
    return "\n".join(lines)[:6000]


# ---------- 抖音主页资料（不造 a_bogus：头条反查 + 分享页 SSR + 主页渲染） ----------

def _douyin_norm(name: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", name or "").lower()


def _name_matches(query: str, name: str) -> bool:
    qn, nn = _douyin_norm(query), _douyin_norm(name)
    return bool(qn and nn and (qn == nn or qn in nn or nn in qn))


def _toutiao_mention_url(query: str) -> str:
    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9 ]", "", query or "").strip() or query
    qn = _douyin_norm(query)
    if not qn:
        return ""
    try:
        r = httpx.get(
            "https://so.toutiao.com/search?keyword=" + quote(cleaned),
            headers={"User-Agent": USER_AGENT, "Referer": "https://so.toutiao.com/"},
            timeout=15, follow_redirects=True, trust_env=False)
        if r.status_code != 200:
            return ""
        text = unquote(r.text)
        vids = list(dict.fromkeys(
            re.findall(r"(?:share/video/|/video/)(\d{15,22})", text)))[:4]
        for vid in vids:
            try:
                st = httpx.get(
                    f"https://www.iesdouyin.com/share/video/{vid}/",
                    headers={"User-Agent": MOBILE_UA,
                             "Referer": "https://www.douyin.com/"},
                    timeout=15, follow_redirects=True, trust_env=False).text
                desc_m = re.search(r'"desc":"(.*?)","', st)
                extra_m = re.search(r'"text_extra":(\[.*?\])', st)
                if not desc_m or not extra_m:
                    continue
                desc = json.loads('"' + desc_m.group(1) + '"')
                extra = json.loads(extra_m.group(1))
                for entry in extra:
                    if entry.get("type") != 0 or not entry.get("user_id"):
                        continue
                    mention = desc[entry.get("start", 0):entry.get("end", 0)]
                    nn = _douyin_norm(mention)
                    if nn and (qn in nn or nn in qn):
                        return "https://www.douyin.com/user/" + str(entry["user_id"])
            except Exception:
                continue
    except Exception:
        pass
    return ""


def _douyin_profile_url_cloud(query: str) -> str:
    serper = os.getenv("SERPER_API_KEY", "").strip()
    if serper:
        try:
            r = httpx.post(
                "https://google.serper.dev/search",
                headers={"Content-Type": "application/json", "X-API-KEY": serper},
                json={"q": f'site:douyin.com/user "{query}"', "num": 8,
                      "gl": "cn", "hl": "zh-cn"},
                timeout=20, trust_env=False)
            if r.status_code == 200:
                links = re.findall(
                    r"https?://(?:www\.)?douyin\.com/user/"
                    r"(?:self\?from_nav=1|[A-Za-z0-9_\-]+)", r.text)
                links = [u for u in links if "self" not in u]
                if links:
                    return links[0]
        except Exception:
            pass
    token = os.getenv("APIFY_TOKEN", "").strip()
    if token:
        try:
            r = httpx.post(
                "https://api.apify.com/v2/acts/"
                "socialdatax~socialdatax-douyin-data-api/run-sync-get-dataset-items",
                params={"token": token, "timeout": "60", "memory": "512"},
                json={"operation": "search_users", "keyword": query,
                      "max_items": 5, "auto_paginate": False},
                timeout=75, trust_env=False)
            if r.status_code in (200, 201):
                items = r.json()
                nq = _douyin_norm(query)
                best, best_score = None, -1
                for it in items:
                    if not isinstance(it, dict) or not it.get("profile_url"):
                        continue
                    nn = _douyin_norm(str(it.get("name") or ""))
                    score = (100 if nn == nq else
                             80 if nq and (nq in nn or nn in nq) else 0)
                    if score > best_score:
                        best, best_score = it, score
                    if score == 100:
                        break
                if best:
                    return str(best["profile_url"])
        except Exception:
            pass
    return ""


def _parse_douyin_profile(html: str, text: str, url: str) -> dict[str, str]:
    name = ""
    m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
    if m:
        name = re.sub(r"<[^>]+>", "", m.group(1)).strip()[:60]
    if not name:
        mi = re.search(r"抖音号[：:]", text)
        if mi:
            before = [x.strip() for x in text[:mi.start()].split("\n") if x.strip()]
            if before:
                name = before[-1][:60]
    douyin_id = ""
    m = re.search(r"抖音号[：:]\s*([A-Za-z0-9_.\-]+)", text)
    if m:
        douyin_id = m.group(1)
    ip_location = ""
    m = re.search(r"IP属地[：:]\s*([^\n|]+)", text)
    if m:
        ip_location = m.group(1).strip()
    age = ""
    age_src = ""
    m = re.search(r"年龄[：:]\s*(\d{1,2})\s*岁", text)
    if m:
        age = m.group(1) + "岁"
        age_src = "home"
    if not age:
        m = re.search(r"(\d{1,2})\s*岁", text)
        if m:
            age = m.group(1) + "岁"
            age_src = "third"
    if not age:
        m = re.search(r'"age"\s*:\s*(-?\d+)', html)
        if m and int(m.group(1)) > 0:
            age = m.group(1) + "岁"
            age_src = "third"
    location = ""
    for pat in (r"所在地[：:]\s*([^\n|]+)", r"地区[：:]\s*([^\n|]+)",
                r"城市[：:]\s*([^\n|]+)"):
        m = re.search(pat, text)
        if m:
            location = m.group(1).strip()
            break
    if not location:
        province = city = ""
        m = re.search(r'"province"\s*:\s*"([^"]*)"', html)
        if m:
            province = m.group(1)
        m = re.search(r'"city"\s*:\s*"([^"]*)"', html)
        if m:
            city = m.group(1)
        if province or city:
            location = province + (("·" + city) if city and city != province else "")
    bio = ""
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    nav = {"分享主页", "私信", "关注", "已关注", "作品", "推荐", "喜欢",
           "合集", "短剧", "搜索 Ta 的作品", "日期筛选"}
    for idx, line in enumerate(lines):
        if line.startswith("IP属地"):
            buf: list[str] = []
            for nxt in lines[idx + 1: idx + 4]:
                if nxt in nav or nxt.startswith(("作品", "搜索")):
                    break
                buf.append(nxt)
            bio = " ".join(buf)[:200]
            break
    return {"name": name, "douyin_id": douyin_id, "ip_location": ip_location,
            "age": age, "age_src": age_src, "location": location, "bio": bio,
            "page_url": url.split("?")[0]}


async def fetch_douyin_profile(query: str) -> dict[str, Any]:
    query = (query or "").strip()
    url = ""
    if "douyin.com/user/" in query or "iesdouyin.com/share" in query \
            or query.startswith("http"):
        m = re.search(r"https?://[^\s]+", query)
        url = (m.group(0) if m else query).rstrip("/")
    else:
        url = _douyin_profile_url_cloud(query) or _toutiao_mention_url(query)
        if not url:
            return {"url": "", "status": 0, "length": 0,
                    "content": "未找到该抖音用户主页链接；可先 web_search 定位主页 URL 再传入。",
                    "images": []}
    hl = await _headless_fetch(url)
    raw_html = (hl or {}).get("raw_html") or ""
    text = (hl or {}).get("content") or ""
    if not text and not raw_html:
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True,
                                         trust_env=False,
                                         headers={"User-Agent": MOBILE_UA}) as client:
                r = await client.get(url)
                r.raise_for_status()
                raw_html = r.text
                text = _clean(raw_html)
        except (httpx.HTTPError, ValueError):
            pass
    info = _parse_douyin_profile(raw_html, text, url)
    parts = [f"URL：{info['page_url']}"]
    if info["name"]:
        parts.append(f"昵称：{info['name']}")
    if info["douyin_id"]:
        parts.append(f"抖音号：{info['douyin_id']}")
    if info["age"]:
        if info.get("age_src") == "third":
            parts.append(f"年龄：{info['age']}（第三方/推算，非主页公开标注，存疑）")
        else:
            parts.append(f"年龄：{info['age']}")
    if info["location"]:
        parts.append(f"所在地：{info['location']}")
    if info["ip_location"]:
        parts.append(f"IP属地：{info['ip_location']}")
    if info["bio"]:
        parts.append(f"简介：{info['bio']}")
    content = "\n".join(parts)
    return {"url": info["page_url"], "status": 200, "length": len(content),
            "content": content, "images": _extract_images(raw_html, url)}
