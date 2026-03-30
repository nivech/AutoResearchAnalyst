from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any, Dict, List, Optional, Tuple

import aiohttp


DEFAULT_PHRASE = "outdoor play myopia children eye health"


def _short(text: str, n: int = 240) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[: n - 3] + "..."


async def _fetch_json(
    session: aiohttp.ClientSession,
    url: str,
    params: dict,
    label: str,
    timeout_s: int = 15,
) -> Tuple[Optional[dict], Dict[str, Any]]:
    """
    Fetch JSON and return (data, debug_info).
    If JSON parsing fails, data is None and debug_info includes a text preview.
    """
    debug: Dict[str, Any] = {"label": label, "url": url, "params": params}
    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            debug["status"] = resp.status
            debug["content_type"] = resp.headers.get("content-type", "")

            try:
                data = await resp.json(content_type=None)
                debug["json_ok"] = True
                return data, debug
            except Exception as e:
                debug["json_ok"] = False
                debug["json_error"] = f"{type(e).__name__}: {e}"
                body = await resp.text()
                debug["body_preview"] = _short(body, 400)
                return None, debug
    except Exception as e:
        debug["request_error"] = f"{type(e).__name__}: {e}"
        return None, debug


async def wikipedia_search(phrase: str, n: int = 5) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": phrase,
        "srlimit": n,
        "format": "json",
        "srprop": "snippet|titlesnippet",
    }
    headers = {
        # Wikipedia recommends a descriptive UA with contact information.
        "User-Agent": "AutoResearchAnalyst-SmokeTest/0.1 (https://github.com/nivech/AutoResearchAnalyst; contact:nivech@gmail.com)",
        "Accept": "application/json,text/plain,*/*",
    }
    async with aiohttp.ClientSession(headers=headers) as session:
        data, debug = await _fetch_json(session, url, params, label="wikipedia_search")
        if not data:
            return [], debug

        results = data.get("query", {}).get("search", []) or []
        snippets: List[Dict[str, str]] = []
        for r in results:
            title = r.get("title") or ""
            snippet = r.get("snippet") or ""
            if not title or not snippet:
                continue
            snippets.append(
                {
                    "title": title,
                    "url": f'https://en.wikipedia.org/wiki/{title.replace(" ", "_")}',
                    "text": snippet,
                }
            )
        debug["parsed_snippets"] = len(snippets)
        return snippets, debug


async def duckduckgo_instant_answer(phrase: str) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    url = "https://api.duckduckgo.com/"
    params = {"q": phrase, "format": "json", "no_html": "1", "skip_disambig": "1"}
    headers = {
        "User-Agent": "AutoResearchAnalyst-SmokeTest/0.1 (https://github.com/nivech/AutoResearchAnalyst; contact:nivech@gmail.com)",
        "Accept": "application/json,*/*",
    }
    async with aiohttp.ClientSession(headers=headers) as session:
        data, debug = await _fetch_json(session, url, params, label="duckduckgo_instant_answer")
        if not data:
            return [], debug

        snippets: List[Dict[str, str]] = []
        if data.get("AbstractText"):
            snippets.append(
                {
                    "title": data.get("Heading", phrase) or phrase,
                    "url": data.get("AbstractURL", "") or "",
                    "text": data.get("AbstractText", "") or "",
                }
            )

        for topic in (data.get("RelatedTopics") or [])[:5]:
            if isinstance(topic, dict) and topic.get("Text"):
                snippets.append(
                    {
                        "title": (topic.get("Text", "") or "")[:80],
                        "url": topic.get("FirstURL", "") or "",
                        "text": topic.get("Text", "") or "",
                    }
                )
        debug["parsed_snippets"] = len(snippets)
        return snippets, debug


async def main_async(phrase: str) -> int:
    wiki_snips, wiki_dbg = await wikipedia_search(phrase)
    ddg_snips, ddg_dbg = await duckduckgo_instant_answer(phrase)

    print("\n== Wikipedia debug ==")
    print(json.dumps(wiki_dbg, indent=2))
    print(f"Wikipedia snippets: {len(wiki_snips)}")
    for s in wiki_snips[:2]:
        print(f"- {s['title']} | {s['url']} | {_short(s['text'], 160)}")

    print("\n== DuckDuckGo debug ==")
    print(json.dumps(ddg_dbg, indent=2))
    print(f"DuckDuckGo snippets: {len(ddg_snips)}")
    for s in ddg_snips[:2]:
        print(f"- {s['title']} | {s['url']} | {_short(s['text'], 160)}")

    total = len(wiki_snips) + len(ddg_snips)
    print(f"\nTotal snippets: {total}")
    return 0 if total > 0 else 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test: Wikipedia + DuckDuckGo web sources")
    parser.add_argument("--phrase", type=str, default=DEFAULT_PHRASE, help="Search phrase to test")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main_async(args.phrase)))


if __name__ == "__main__":
    main()

