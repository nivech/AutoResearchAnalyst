from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class CriticAgent:
    client: Any
    model: str

    async def run(
        self,
        sub_questions: List[str],
        summarizer_outputs: List[Dict[str, Any]],
        iteration_count: int,
    ) -> Tuple[str, int, int]:
        system_prompt = (
            "You are Agent04 (Critic) for the AutoResearch Multi-Agent Project MVP. "
            "After receiving ALL summarizer outputs for the current iteration, review them together.\n\n"
            "Detect:\n"
            "- Coverage gaps: for each original sub-question, it must have at least one fact with "
            "confidence 'high' or 'medium'. If it has zero facts or only 'low' confidence facts, "
            "add the sub-question to gaps.\n"
            "- Conflicts: identify any contradictory claims about the same entity. "
            "If you find contradictions, list them in conflicts.\n"
            "- Requery decision: set requery_needed=true if gaps is non-empty and iteration_count < 2. "
            "If iteration_count >= 2, requery_needed must be false.\n\n"
            "Output exactly ONE valid JSON object with this exact schema:\n"
            "{\n"
            '  "gaps":              [string, ...],\n'
            '  "conflicts":         [string, ...],\n'
            '  "requery_needed":    boolean,\n'
            '  "requery_questions": [string, ...]\n'
            "}\n\n"
            "Rules:\n"
            "- Output JSON only. No markdown, no preamble, no explanation.\n"
            "- Populate requery_questions only if requery_needed=true; otherwise return an empty list.\n"
        )

        user_prompt = {
            "sub_questions": sub_questions,
            "summarizer_outputs": summarizer_outputs,
            "iteration_count": iteration_count,
        }

        import json

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt)},
            ],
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

