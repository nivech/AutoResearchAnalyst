from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class WriterAgent:
    client: Any
    model: str

    async def run(
        self,
        sub_questions: List[str],
        all_facts: List[Dict[str, Any]],
        scope: str,
        conflicts: List[str],
    ) -> Tuple[str, int, int]:
        system_prompt = (
            "You are a research writer. You must ONLY use the facts provided in the input. "
            "Do not infer, extrapolate, or add any information not present in the fact list. "
            "If a sub-question has insufficient coverage, state that explicitly in the report "
            "rather than filling in gaps yourself. "
            "Output Markdown only — no JSON, no preamble."
        )

        user_prompt = {
            "scope": scope,
            "sub_questions": sub_questions,
            "all_facts": all_facts,
            "conflicts": conflicts,
        }

        import json

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt)},
            ],
            temperature=0.2,
            max_tokens=2000,
        )

        markdown = resp.choices[0].message.content or ""
        usage = resp.usage
        prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
        completion_tokens = (
            int(usage.completion_tokens) if usage and usage.completion_tokens else 0
        )
        return markdown, prompt_tokens, completion_tokens

