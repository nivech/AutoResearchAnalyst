# schemas.py
from typing import TypedDict, List, Literal

# ── Agent I/O Schemas ────────────────────────────────────────────


class QueryInput(TypedDict):
    query: str  # raw user query from CLI


class PlannerOutput(TypedDict):
    sub_questions: List[str]  # 3-5 items
    keywords: List[str]  # LLM extraction
    scope: str  # one-sentence scope statement


class RetrieverInput(TypedDict):
    sub_question: str  # one sub-question from Planner
    keywords: List[str]  # LLM keywords from Planner
    scope: str  # scope from Planner


class Snippet(TypedDict):
    text: str
    url: str
    title: str


class RetrieverOutput(TypedDict):
    sub_question: str  # echoed back for Orchestrator correlation
    snippets: List[Snippet]  # top-5 ranked, deduped by URL


class SummarizerInput(TypedDict):
    sub_question: str  # assembled by Orchestrator
    snippets: List[Snippet]  # from matching RetrieverOutput


class Fact(TypedDict):
    claim: str  # one concrete factual statement
    source_url: str  # URL of the snippet this fact came from
    confidence: Literal["high", "medium", "low"]  # "high" | "medium" | "low"
    sub_question: str  # added by Orchestrator after Summarizer returns


class SummarizerOutput(TypedDict):
    sub_question: str  # echoed back — Critic uses this for pairing
    facts: List[Fact]  # 3-5 facts


class CriticInput(TypedDict):
    sub_questions: List[str]
    summarizer_outputs: List[SummarizerOutput]  # ALL outputs, current iteration
    iteration_count: int  # for LLM prompt context only


class CriticOutput(TypedDict):
    gaps: List[str]
    conflicts: List[str]
    requery_needed: bool
    requery_questions: List[str]


class WriterInput(TypedDict):
    sub_questions: List[str]
    all_facts: List[Fact]
    scope: str
    conflicts: List[str]


# ── Orchestrator Internal State (never passed to agents) ─────────


class OrchestratorState(TypedDict):
    iteration_count: int
    query: str
    original_scope: str
    current_sub_questions: List[str]
    planner_output: PlannerOutput
    all_summarizer_outputs: List[SummarizerOutput]
    all_facts: List[Fact]
    critic_output: CriticOutput
    # log is a flat list of LogEntry dicts (structure defined in utils)
    log: list

