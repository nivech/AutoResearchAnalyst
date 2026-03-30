from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple


@dataclass(frozen=True)
class PlannerAgent:
    client: Any
    model: str

    async def run(self, query: str) -> Tuple[str, int, int]:
        """
        Returns raw LLM content (JSON string) + usage tokens for logging.
        Orchestrator is responsible for safe_parse + schema validation.
        """
        system_prompt = (
            "You are Agent01 (Planner) for the AutoResearch Multi-Agent Project MVP. "
            "Decompose the user's research query into 3-5 sub-questions. "
            "Extract 7-10 focused keywords (strings) from the query and sub-questions. "
            "Return exactly ONE JSON object with this exact schema:\n"
            "{\n"
            '  "sub_questions": [string, ...],\n'
            '  "keywords":      [string, ...],\n'
            '  "scope":         string\n'
            "}\n\n"
            "Rules:\n"
            "- Output JSON only. No markdown, no preamble, no explanation.\n"
            "- sub_questions must be 3 to 5 items, each a complete sub-question.\n"
            "- keywords should be high-signal phrases (nouns/terms), 7 to 10 items.\n"
            "- scope is a single sentence describing what the research will cover.\n\n"
            "One-shot example:\n"
            "Input query: 'Impact of sleep on memory consolidation'\n"
            "Output JSON: {\n"
            '  "sub_questions": [\n'
            "    'What is the role of sleep in memory consolidation?',\n"
            "    'Which sleep stages are most associated with consolidation of declarative memories?',\n"
            "    'How do short-term sleep deprivation effects manifest in working memory and attention?',\n"
            "    'Are there measurable biomarkers or experimental paradigms linking sleep to learning outcomes?'\n"
            "  ],\n"
            '  "keywords": [\n'
            "    'sleep', 'memory consolidation', 'sleep stages', 'declarative memory',\n"
            "    'working memory', 'sleep deprivation', 'biomarkers', 'experimental paradigms'\n"
            "  ],\n"
            '  "scope": "Explain how sleep supports memory consolidation, including sleep-stage mechanisms and effects of sleep deprivation, grounded in sourced evidence."\n'
            "}\n"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=600,
        )
        raw = resp.choices[0].message.content or ""
        usage = resp.usage
        prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
        completion_tokens = (
            int(usage.completion_tokens) if usage and usage.completion_tokens else 0
        )
        return raw, prompt_tokens, completion_tokens

