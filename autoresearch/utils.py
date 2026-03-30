import datetime
import json
import logging
import re
from typing import Any, Callable


class JSONParseError(ValueError):
    pass


def safe_parse(raw: str, schema_cls: type, client: Any, model: str) -> dict:
    """
    Parse JSON response from agent LLM call.
    Retries once with repair prompt if initial parse fails.
    Raises JSONParseError after two failures.
    """

    def _strip_fences(text: str) -> str:
        text = text.strip()
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"```$", "", text)
        return text.strip()

    cleaned = _strip_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        logging.warning("JSON parse failed, retrying with repair prompt.")
        required_keys = list(schema_cls.__annotations__.keys())
        repair_prompt = (
            "Your last response was not valid JSON. "
            "Respond ONLY with a valid JSON object containing these keys: "
            f"{required_keys}. No markdown, no preamble, no explanation."
        )
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": repair_prompt}],
            max_tokens=800,
        )
        retry_raw = _strip_fences(response.choices[0].message.content)
        try:
            return json.loads(retry_raw)
        except json.JSONDecodeError as e:
            raise JSONParseError(f"JSONParseError after retry: {e}") from e


def estimate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    pricing = {
        "gpt-4.1-mini": {"input": 0.40, "output": 1.60},  # per 1M tokens
        "gpt-4o": {"input": 2.50, "output": 10.00},
    }
    p = pricing.get(model, pricing["gpt-4.1-mini"])
    return round((input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000, 6)


def log_step(
    log: list,
    agent_name: str,
    inp: Any,
    out: Any,
    input_tokens: int,
    output_tokens: int,
    model: str,
) -> None:
    log.append(
        {
            "agent_name": agent_name,
            "input": inp,
            "output": out,
            "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
            "cost_usd": estimate_cost(input_tokens, output_tokens, model),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model": model,
        }
    )


def save_log(log: list, scope: str) -> str:
    safe_scope = re.sub(r"[^a-z0-9]+", "_", scope.lower())[:40].strip("_")
    fname = f"run_trace_nchellam_{safe_scope}.json"
    with open(fname, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Trace saved: {fname}")
    return fname


def validate_schema(data: dict, schema_cls: type) -> bool:
    """
    Check all required top-level keys are present.
    Raises ValueError with field name on first missing key.
    """
    required = schema_cls.__annotations__.keys()
    for key in required:
        if key not in data:
            raise ValueError(f'Schema validation failed: missing field "{key}"')
    return True


def validate_summarizer_output(data: dict) -> bool:
    """
    Extra check: ensures sub_question is present in SummarizerOutput
    so Orchestrator can correlate facts to sub-questions correctly.
    """
    if "sub_question" not in data or not data["sub_question"]:
        raise ValueError("SummarizerOutput missing sub_question — cannot correlate")
    if "facts" not in data or not isinstance(data["facts"], list):
        raise ValueError("SummarizerOutput missing facts list")
    return True


def sanitize_scope_for_filename(scope: str, max_chars: int = 40) -> str:
    safe_scope = re.sub(r"[^a-z0-9]+", "_", scope.lower()).strip("_")
    return safe_scope[:max_chars] if len(safe_scope) > max_chars else safe_scope

