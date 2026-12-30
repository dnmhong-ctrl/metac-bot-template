"""Read the useful part of a web page with the standard library and httpx."""
import ipaddress
import logging
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger("ask_twice")
URL = re.compile(r"https?://[^\s<>\"'\])}]+")
SKIP_HOSTS = ("metaculus.com", "x.com", "twitter.com", "facebook.com", "youtube.com", "instagram.com")
MAX_BYTES = 2_000_000


def links_in(*texts: str | None) -> list[str]:
    found = [u.rstrip(".,;:*_") for t in texts if t for u in URL.findall(t)]
    return [u for u in dict.fromkeys(found) if readable(u)]


def readable(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or "." not in host or host.endswith((".local", ".internal")):
        return False
    try:
        ipaddress.ip_address(host)
        return False  # only named public sites
    except ValueError:
        pass
    return not any(host == h or host.endswith("." + h) for h in SKIP_HOSTS)


class _Text(HTMLParser):
    HIDE = {"script", "style", "noscript", "svg", "nav", "footer", "form", "template"}
    BREAK = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "section", "article", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.HIDE:
            self.hidden += 1
        elif tag in self.BREAK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" ; ")

    def handle_endtag(self, tag):
        if tag in self.HIDE:
            self.hidden = max(0, self.hidden - 1)
        elif tag in self.BREAK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.out.append(data)


def page_text(html: str) -> list[str]:
    parser = _Text()
    parser.feed(html)
    lines = (re.sub(r"\s+", " ", line).strip(" ;") for line in "".join(parser.out).split("\n"))
    return [line for line in dict.fromkeys(lines) if len(line) > 25 or re.search(r"\d", line)]


def best_parts(lines: list[str], question: str, limit: int = 2500) -> str:
    """Keep the lines that share most words with the question, in page order."""
    words = {w for w in re.findall(r"[a-z0-9]{4,}", question.lower())}
    scored = []
    for i, line in enumerate(lines):
        low = line.lower()
        score = sum(w in low for w in words) + 0.5 * bool(re.search(r"\d", line)) + (0.5 if i < 5 else 0)
        scored.append((-score, i))
    keep, used = [], 0
    for _, i in sorted(scored):
        text = lines[i][:600]
        if used + len(text) > limit:
            continue
        keep.append((i, text))
        used += len(text)
    return "\n".join(text for _, text in sorted(keep))


async def read_page(url: str, question: str, transport=None) -> str:
    """Return the relevant text of a page, or "" when it cannot be read."""
    try:
        async with httpx.AsyncClient(
            timeout=20, follow_redirects=True, max_redirects=5, transport=transport,
            headers={"User-Agent": "AskTwiceBot/1.0 (forecasting bot; github.com/dnmhong-ctrl/metac-bot-template)"},
        ) as client:
            async with client.stream("GET", url) as r:
                kind = r.headers.get("content-type", "")
                if r.status_code != 200 or not readable(str(r.url)) or not re.search(r"html|text|json|csv", kind):
                    logger.info("Page not read (HTTP %s): %s", r.status_code, urlsplit(url).hostname)
                    return ""
                body = b""
                async for chunk in r.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        break
                text = body.decode(r.encoding or "utf-8", "replace")
        lines = page_text(text) if "html" in kind else [x.strip() for x in text.splitlines() if x.strip()]
        return best_parts(lines, question)
    except Exception as e:  # a broken page must not stop a forecast
        logger.info("Page not read (%s): %s", type(e).__name__, urlsplit(url).hostname)
        return ""
