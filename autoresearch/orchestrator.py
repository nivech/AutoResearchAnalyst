from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from openai import OpenAI

from agents.critic import CriticAgent
from agents.planner import PlannerAgent
from agents.retriever import RetrieverAgent
from agents.summarizer import SummarizerAgent
from agents.writer import WriterAgent
from schemas import (
    CriticOutput,
    CriticInput,
    Fact,
    OrchestratorState,
    PlannerOutput,
    RetrieverOutput,
    SummarizerOutput,
)
from utils import (
    JSONParseError,
    log_step,
    save_log,
    safe_parse,
    validate_schema,
    validate_summarizer_output,
)


@dataclass
class OrchestratorAgent:
    writer_model: str = "gpt-4.1-mini"
    dry_run: bool = False

    async def run(self, query: str) -> None:
        non_writer_model = "gpt-4.1-mini"
        client = OpenAI()

        log: list[dict] = []
        http_semaphore = asyncio.Semaphore(5)

        planner = PlannerAgent(client=client, model=non_writer_model)
        retriever = RetrieverAgent(
            client=client, model=non_writer_model, http_semaphore=http_semaphore
        )
        summarizer = SummarizerAgent(client=client, model=non_writer_model)
        critic = CriticAgent(client=client, model=non_writer_model)
        writer = WriterAgent(client=client, model=self.writer_model)

        state: OrchestratorState = {
            "iteration_count": 0,
            "query": query,
            "original_scope": "",
            "current_sub_questions": [],
            "planner_output": {"sub_questions": [], "keywords": [], "scope": ""},
            "all_summarizer_outputs": [],
            "all_facts": [],
            "critic_output": {
                "gaps": [],
                "conflicts": [],
                "requery_needed": False,
                "requery_questions": [],
            },
            "log": log,
        }

        current_query_for_planner = query

        try:
            while True:
                # ── Agent01: Planner ────────────────────────────────────
                planner_raw, p_tok, c_tok = await planner.run(
                    current_query_for_planner
                )
                log_step(
                    log=log,
                    agent_name="Planner",
                    inp={"query": current_query_for_planner},
                    out=planner_raw,
                    input_tokens=p_tok,
                    output_tokens=c_tok,
                    model=non_writer_model,
                )

                planner_parsed = safe_parse(
                    planner_raw, PlannerOutput, client, non_writer_model
                )
                validate_schema(planner_parsed, PlannerOutput)

                state["planner_output"] = planner_parsed
                if state["iteration_count"] == 0:
                    state["original_scope"] = planner_parsed["scope"]

                keywords = planner_parsed["keywords"]
                current_sub_questions = planner_parsed["sub_questions"]
                planner_scope = planner_parsed["scope"]
                state["current_sub_questions"] = current_sub_questions

                # ── Fan-out: Retriever (x N, concurrent) ─────────────
                retriever_tasks = [
                    retriever.run(subq, keywords, planner_scope)
                    for subq in current_sub_questions
                ]
                retriever_results: List[Tuple[dict, int, int, dict]] = await asyncio.gather(
                    *retriever_tasks
                )

                validated_retriever_outputs: List[RetrieverOutput] = []
                for subq, (retr_out, rt_p_tok, rt_c_tok, retr_raw_bundle) in zip(
                    current_sub_questions, retriever_results
                ):
                    validate_schema(retr_out, RetrieverOutput)
                    validated_retriever_outputs.append(retr_out)
                    log_step(
                        log=log,
                        agent_name="Retriever",
                        inp={"sub_question": subq, "keywords": keywords, "scope": planner_scope},
                        out={
                            "retriever_output": retr_out,
                            "raw_pre_ranking": retr_raw_bundle,
                        },
                        input_tokens=rt_p_tok,
                        output_tokens=rt_c_tok,
                        model=non_writer_model,
                    )

                # If the web sources returned no snippets for all sub-questions,
                # exit gracefully rather than generating ungrounded content.
                total_snippet_count = sum(len(r["snippets"]) for r in validated_retriever_outputs)
                if total_snippet_count == 0:
                    msg = (
                        "No usable snippets were returned from the configured web sources "
                        "(Wikipedia + DuckDuckGo Instant Answer). "
                        "To keep the report fully grounded, the system will stop without generating a report."
                    )
                    print(msg)
                    save_log(log=log, scope=state["original_scope"] or planner_parsed["scope"])
                    return

                # ── Fan-out: Summarizer (x N, concurrent) ────────────
                wave_summarizer_outputs: List[SummarizerOutput] = []
                # If Retriever produced no snippets, skip Summarizer LLM call
                # to avoid fabricated facts and keep trace consistent.
                summarizer_tasks: List[Any] = []
                summarizer_task_meta: List[dict] = []
                for retr_out in validated_retriever_outputs:
                    if retr_out["snippets"]:
                        summarizer_tasks.append(
                            summarizer.run(
                                sub_question=retr_out["sub_question"],
                                snippets=retr_out["snippets"],
                            )
                        )
                        summarizer_task_meta.append({"retr_out": retr_out, "skipped": False})
                    else:
                        summarizer_task_meta.append({"retr_out": retr_out, "skipped": True})

                summarizer_results: List[Tuple[str, int, int]] = []
                if summarizer_tasks:
                    summarizer_results = await asyncio.gather(*summarizer_tasks)

                results_iter = iter(summarizer_results)
                for meta in summarizer_task_meta:
                    retr_out = meta["retr_out"]
                    if meta["skipped"]:
                        summ_parsed: SummarizerOutput = {
                            "sub_question": retr_out["sub_question"],
                            "facts": [],
                        }
                        log_step(
                            log=log,
                            agent_name="Summarizer",
                            inp={
                                "sub_question": retr_out["sub_question"],
                                "snippets": retr_out["snippets"],
                            },
                            out=summ_parsed,
                            input_tokens=0,
                            output_tokens=0,
                            model=non_writer_model,
                        )
                        wave_summarizer_outputs.append(summ_parsed)
                        continue

                    summ_raw, s_p_tok, s_c_tok = next(results_iter)
                    log_step(
                        log=log,
                        agent_name="Summarizer",
                        inp={
                            "sub_question": retr_out["sub_question"],
                            "snippets": retr_out["snippets"],
                        },
                        out=summ_raw,
                        input_tokens=s_p_tok,
                        output_tokens=s_c_tok,
                        model=non_writer_model,
                    )

                    summ_parsed = safe_parse(
                        summ_raw, SummarizerOutput, client, non_writer_model
                    )
                    validate_schema(summ_parsed, SummarizerOutput)
                    validate_summarizer_output(summ_parsed)

                    # Enforce grounding: a fact's source_url must match one of the
                    # retrieved snippet URLs for this sub-question; otherwise drop it.
                    allowed_urls = {s.get("url", "") for s in retr_out["snippets"] if s.get("url")}
                    grounded_facts = []
                    for f in summ_parsed.get("facts", []):
                        src = (f.get("source_url") or "").strip()
                        if src and src in allowed_urls:
                            grounded_facts.append(f)
                    summ_parsed["facts"] = grounded_facts

                    wave_summarizer_outputs.append(summ_parsed)

                # Accumulate facts across iterations.
                state["all_summarizer_outputs"].extend(wave_summarizer_outputs)
                for summ_out in wave_summarizer_outputs:
                    for fact in summ_out["facts"]:
                        # Summarizer does not have to return sub_question per fact;
                        # Orchestrator injects it before accumulating.
                        fact_injected: dict[str, Any] = dict(fact)
                        fact_injected["sub_question"] = summ_out["sub_question"]
                        state["all_facts"].append(fact_injected)  # type: ignore[arg-type]

                # ── Agent04: Critic (single call after all summarizers) ─
                critic_input: CriticInput = {
                    "sub_questions": current_sub_questions,
                    "summarizer_outputs": wave_summarizer_outputs,
                    "iteration_count": state["iteration_count"],
                }
                critic_raw, cr_p_tok, cr_c_tok = await critic.run(
                    sub_questions=critic_input["sub_questions"],
                    summarizer_outputs=critic_input["summarizer_outputs"],  # already dicts
                    iteration_count=critic_input["iteration_count"],
                )
                log_step(
                    log=log,
                    agent_name="Critic",
                    inp=critic_input,
                    out=critic_raw,
                    input_tokens=cr_p_tok,
                    output_tokens=cr_c_tok,
                    model=non_writer_model,
                )

                critic_parsed = safe_parse(
                    critic_raw, CriticOutput, client, non_writer_model
                )
                validate_schema(critic_parsed, CriticOutput)

                state["critic_output"] = critic_parsed

                # ── Enforce iteration cap: override any LLM requery output ─
                if state["iteration_count"] >= 2:
                    requery_needed = False
                    requery_questions: List[str] = []
                else:
                    # Strict rule: only read requery_needed if iteration_count < 2.
                    requery_needed = bool(critic_parsed["requery_needed"])
                    requery_questions = critic_parsed.get("requery_questions", [])

                if self.dry_run:
                    # Skip Writer cost; print Critic output only.
                    print(json.dumps(critic_parsed, indent=2))
                    save_log(log=log, scope=state["original_scope"] or planner_parsed["scope"])
                    return

                if requery_needed and state["iteration_count"] < 2:
                    state["iteration_count"] += 1
                    # Feed requery_questions back into Planner as the new query set.
                    if requery_questions:
                        numbered = "\n".join(f"- {q}" for q in requery_questions)
                        current_query_for_planner = (
                            "Requery: answer these missing/low-confidence sub-questions:\n"
                            f"{numbered}"
                        )
                    else:
                        # No requery questions provided; stop.
                        break
                    continue

                # ── Agent05: Writer ─────────────────────────────────────
                # Writer should be able to cover facts accumulated across all
                # iterations, so derive the report sub-question list from all_facts.
                writer_sub_questions: List[str] = []
                seen_sub_questions: set[str] = set()
                for fact in state["all_facts"]:
                    sq = fact.get("sub_question")
                    if sq and sq not in seen_sub_questions:
                        seen_sub_questions.add(sq)
                        writer_sub_questions.append(sq)

                report_md, w_p_tok, w_c_tok = await writer.run(
                    sub_questions=writer_sub_questions,
                    all_facts=state["all_facts"],
                    scope=state["original_scope"] or planner_parsed["scope"],
                    conflicts=critic_parsed["conflicts"],
                )
                log_step(
                    log=log,
                    agent_name="Writer",
                    inp={
                        "sub_questions": current_sub_questions,
                        "scope": state["original_scope"],
                        "conflicts": critic_parsed["conflicts"],
                        "facts_count": len(state["all_facts"]),
                    },
                    out=report_md,
                    input_tokens=w_p_tok,
                    output_tokens=w_c_tok,
                    model=self.writer_model,
                )

                # Write report to outputs/ (best-effort, MVP-friendly).
                base_dir = os.path.dirname(__file__)
                outputs_dir = os.path.join(base_dir, "outputs")
                os.makedirs(outputs_dir, exist_ok=True)

                safe_scope = (
                    (state["original_scope"] or planner_parsed["scope"]).lower()
                )
                safe_scope = "".join(
                    c if c.isalnum() else "_" for c in safe_scope
                ).strip("_")[:40]
                report_path = os.path.join(outputs_dir, f"report_{safe_scope}.md")
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(report_md)
                print(f"Report saved: {report_path}")

                save_log(log=log, scope=state["original_scope"] or planner_parsed["scope"])
                return

        except JSONParseError as e:
            # Fail gracefully with an actionable message.
            print(f"Error: JSONParseError: {e}")
            save_log(log=log, scope=state.get("original_scope") or "unknown_scope")
        except Exception as e:
            print(f"Error: {type(e).__name__}: {e}")
            save_log(log=log, scope=state.get("original_scope") or "unknown_scope")

