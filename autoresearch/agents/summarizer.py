from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class SummarizerAgent:
    client: Any
    model: str

    async def run(self, sub_question: str, snippets: List[Dict[str, str]]) -> Tuple[str, int, int]:
        system_prompt = (
            "You are Agent03 (Summarizer) for the AutoResearch Multi-Agent Project MVP. "
            "Your task is to extract 3-5 concrete facts that directly answer the given sub_question "
            "using ONLY the provided snippets. Do not infer or extrapolate.\n\n"
            "Output exactly ONE valid JSON object with this exact schema:\n"
            "{\n"
            '  "sub_question": string,\n'
            '  "facts": [\n'
            "    {\n"
            '      "claim": string,\n'
            '      "source_url": string,\n'
            '      "confidence": "high" | "medium" | "low"\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            "Confidence labels:\n"
            "- high: directly stated, clear link to the source\n"
            "- medium: implied or clearly paraphrased within the snippet\n"
            "- low: vague, overly general, or based on limited/unclear evidence\n\n"
            "Rules:\n"
            "- Extract only facts present in the provided snippets.\n"
            "- Do not infer or extrapolate.\n"
            "- Output JSON only. No markdown, no preamble, no explanation."
        )

        snippets_text = "\n\n".join(
            f"Snippet {i+1}\nTitle: {s.get('title','')}\nURL: {s.get('url','')}\nText:\n{s.get('text','')}"
            for i, s in enumerate(snippets)
        )
        user_prompt = (
            f"Sub-question:\n{sub_question}\n\n"
            f"Snippets:\n{snippets_text}\n\n"
            "Extract the facts."
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=700,
        )
        raw = resp.choices[0].message.content or ""
        usage = resp.usage
        prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
        completion_tokens = (
            int(usage.completion_tokens) if usage and usage.completion_tokens else 0
        )
        return raw, prompt_tokens, completion_tokens

