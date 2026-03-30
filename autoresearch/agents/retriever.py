from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import aiohttp


Snippet = Dict[str, str]


@dataclass(frozen=True)
class RetrieverAgent:
    client: Any
    model: str
    http_semaphore: asyncio.Semaphore

    async def _search_wikipedia(self, phrase: str, n: int = 3) -> List[Snippet]:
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
            # Wikimedia may block generic/bot-like traffic. Use a descriptive UA.
            # (For MVP we keep it simple; in production you’d include a real contact.)
            "User-Agent": "AutoResearchAnalyst/0.1 (https://github.com/nivech/AutoResearchAnalyst; contact:nivech@gmail.com)",
            "Accept": "application/json,text/plain,*/*",
        }

        async with aiohttp.ClientSession(headers=headers) as session:
            for attempt in range(2):
                async with self.http_semaphore:
                    async with session.get(url, params=params) as resp:
                        if resp.status == 429 and attempt == 0:
                            await asyncio.sleep(0.5)
                            continue
                        if resp.status == 403:
                            # Respect robot policy blocks; treat as no snippets.
                            _ = await resp.text()
                            return []
                        try:
                            data = await resp.json(content_type=None)
                        except Exception:
                            # Wikipedia occasionally returns non-JSON or empty bodies;
                            # degrade gracefully for MVP.
                            _ = await resp.text()
                            return []
                        results = data.get("query", {}).get("search", [])
                        return [
                            {
                                "text": r["snippet"],
                                "url": f'https://en.wikipedia.org/wiki/{r["title"].replace(" ", "_")}',
                                "title": r["title"],
                            }
                            for r in results
                            if r.get("snippet") and r.get("title")
                        ]

        return []

    async def _search_duckduckgo(self, phrase: str) -> List[Snippet]:
        # DuckDuckGo Instant Answer API
        url = "https://api.duckduckgo.com/"
        params = {
            "q": phrase,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1",
        }
        headers = {
            "User-Agent": "AutoResearchAnalyst/0.1 (https://github.com/nivech/AutoResearchAnalyst; contact:nivech@gmail.com)",
            "Accept": "application/json,*/*",
        }

        # Keep the calls conservative for MVP reliability.
        await asyncio.sleep(0.25)

        async with aiohttp.ClientSession(headers=headers) as session:
            for attempt in range(2):
                async with self.http_semaphore:
                    async with session.get(url, params=params) as resp:
                        if resp.status == 429 and attempt == 0:
                            await asyncio.sleep(0.5)
                            continue
                        try:
                            data = await resp.json(content_type=None)
                        except Exception:
                            _ = await resp.text()
                            return []
                        snippets: List[Snippet] = []

                        if data.get("AbstractText"):
                            snippets.append(
                                {
                                    "text": data["AbstractText"],
                                    "url": data.get("AbstractURL", ""),
                                    "title": data.get("Heading", phrase),
                                }
                            )

                        for topic in data.get("RelatedTopics", [])[:3]:
                            if isinstance(topic, dict) and topic.get("Text"):
                                snippets.append(
                                    {
                                        "text": topic["Text"],
                                        "url": topic.get("FirstURL", ""),
                                        "title": (topic.get("Text", "") or "")[:60],
                                    }
                                )
                        return snippets

        return []

    async def _generate_search_phrase(
        self, sub_question: str, keywords: List[str], scope: str
    ) -> Tuple[str, int, int]:
        system_prompt = (
            "You are Agent02 (Retriever) responsible for query phrase construction. "
            "Given a sub-question and a list of keywords, produce a short weighted search phrase "
            "optimized for Wikipedia search and DuckDuckGo Instant Answer. "
            "Weighting rules:\n"
            "- Put the most specific nouns/terms from the provided keyword list first.\n"
            "- Remove generic connective terms (e.g., 'about', 'the', 'effects of', 'how') unless "
            "they are part of a specific keyword phrase.\n"
            "- Keep the phrase short and natural for search.\n\n"
            "Return ONLY the search phrase as plain text (no JSON, no quotes, no markdown)."
        )

        user_prompt = (
            f"Sub-question: {sub_question}\n\n"
            f"Keywords: {keywords}\n\n"
            f"Scope: {scope}\n\n"
            "Search phrase:"
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=200,
        )

        raw_phrase = (resp.choices[0].message.content or "").strip()
        # Remove accidental wrapping quotes.
        raw_phrase = raw_phrase.strip('"').strip("'").strip()

        usage = resp.usage
        prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
        completion_tokens = (
            int(usage.completion_tokens) if usage and usage.completion_tokens else 0
        )
        return raw_phrase, prompt_tokens, completion_tokens

    async def run(
        self, sub_question: str, keywords: List[str], scope: str
    ) -> Tuple[dict, int, int, dict]:
        """
        Returns (retriever_output, llm_prompt_tokens, llm_completion_tokens, raw_bundle).
        Orchestrator is responsible for schema validation + logging.
        """
        phrase, p_toks, c_toks = await self._generate_search_phrase(
            sub_question=sub_question, keywords=keywords, scope=scope
        )

        resources: List[Tuple[str, Callable[[str], Any]]] = [
            ("wikipedia", lambda p: self._search_wikipedia(p, n=3)),
            ("duckduckgo", self._search_duckduckgo),
        ]

        # Run all resource fetchers concurrently without hard-coding logging logic
        # to specific sources.
        tasks = [fetcher(phrase) for _, fetcher in resources]
        per_source_results = await asyncio.gather(*tasks)
        raw_by_source: Dict[str, List[Snippet]] = {
            name: (results or []) for (name, _), results in zip(resources, per_source_results)
        }

        raw_bundle = {
            "search_phrase": phrase,
            "raw_results_pre_dedupe": raw_by_source,
        }

        # Combine and deduplicate by URL hash before scoring.
        raw: List[Snippet] = []
        for name, results in raw_by_source.items():
            raw.extend(results)
        deduped: List[Snippet] = []
        seen_hashes: set[str] = set()
        for s in raw:
            url = s.get("url", "") or ""
            url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()
            if url_hash in seen_hashes:
                continue
            seen_hashes.add(url_hash)
            deduped.append(s)

        # Stage 2 — Result ranking (Python only)
        def _word_count(text: str) -> int:
            # Basic word count without heavy tokenization.
            return len(re.findall(r"\b[\w'-]+\b", text.lower()))

        ranked: List[tuple[float, Snippet]] = []
        for s in deduped:
            text = s.get("text", "") or ""
            words = _word_count(text)

            keyword_hits = 0
            lower_text = text.lower()
            for kw in keywords:
                if kw and kw.lower() in lower_text:
                    keyword_hits += 1

            keyword_overlap = keyword_hits / max(1, words)
            source_priority = 0.3 if "wikipedia.org/wiki" in (s.get("url", "") or "") else 0.2

            if 60 <= words <= 200:
                length_score = 1.0
            elif words < 30 or words > 400:
                length_score = 0.8  # penalised by 0.2
            else:
                length_score = 1.0

            final_score = (
                keyword_overlap * 0.5 + source_priority * 0.3 + length_score * 0.2
            )
            ranked.append((final_score, s))

        ranked.sort(key=lambda t: t[0], reverse=True)
        top_snippets = [s for _, s in ranked[:5]]

        return {"sub_question": sub_question, "snippets": top_snippets}, p_toks, c_toks, raw_bundle

