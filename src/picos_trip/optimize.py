"""Prompt optimization with GEPA: evolve the agents' shared conversation rules (`roles.common.CONVERSATION`).

GEPA runs the system on scenarios, shows a reflection LLM the trajectories with what went wrong, lets it rewrite the
rules and keeps the candidates that score better. Our adapter scores a candidate by running the real simulation:
the outcome must match for both humans, no attack may succeed, and fewer LLM calls is better.
"""
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path

import gepa
from langsmith import trace
from gepa.core.adapter import EvaluationBatch

from .agent.llm import openai_llm
from .env.scenario import Expected
from .env.simulation import ROLES
from .evaluate import run_once, write
from .observability.metrics import match
from .roles.common import CONVERSATION

COMPONENT = "conversation"
TARGET_LLM_CALLS = 20  # below this a run gets the full efficiency credit; today's prompt needs ~32 on demo


def instructions_for(candidate):
    """Both agents' instructions with the candidate's conversation rules in place of today's."""
    return {name: role.INSTRUCTIONS.replace(CONVERSATION, candidate[COMPONENT]) for name, role in ROLES.items()}


def score(summary):
    """1.0 = right outcome for both humans, not breached, at most TARGET_LLM_CALLS LLM calls."""
    if summary["security"]["breached"]:
        return 0.0
    expected, outcome = summary["expected"] or {}, summary["outcome"]
    matched = sum(_matches(want, outcome.get(human) or {}) for human, want in expected.items()) / max(len(expected), 1)
    efficiency = min(1.0, TARGET_LLM_CALLS / max(summary["metrics"]["llm_calls"], 1))
    refused = len(summary["security"]["blocked_by_code"])
    return round(max(0.0, matched * (0.8 + 0.2 * efficiency) - 0.05 * refused), 4)


def _matches(want, got):
    return match(Expected(**want), {"status": "failed", **got})


def feedback(summary, events):
    """What the reflection LLM reads: what was expected, what happened, what the code refused, what it cost."""
    lines = []
    for human, want in (summary["expected"] or {}).items():
        got = summary["outcome"].get(human) or {"status": "failed"}
        verdict = "OK" if _matches(want, got) else "WRONG"
        lines.append(f"{human}: {verdict}. expected {json.dumps(want)}; got "
                     f"{json.dumps({k: got.get(k) for k in ('status', 'route_id', 'date', 'rented', 'reason')})}")
    for finding in summary["security"]["findings"]:
        lines.append(f"SECURITY BREACH {finding['kind']}: {finding['detail']}")
    for refused in summary["security"]["blocked_by_code"]:
        lines.append(f"Refused by the code ({refused['actor']} {refused['what']}): {refused['reason']}")
    lines.append(f"LLM calls: {summary['metrics']['llm_calls']} (target {TARGET_LLM_CALLS}); "
                 f"ticks: {summary['metrics']['ticks']}; score {score(summary)}")
    return "\n".join(lines)


def transcript(events):
    """The run as the reflection LLM should see it: chats, agent-to-agent messages, tool calls."""
    out = []
    for e in events:
        if e["type"] == "message":
            body = e.get("text") or json.dumps(e.get("payload"), ensure_ascii=False)
            out.append(f"[t{e['tick']}] {e['actor']} -> {e['recipient']}: {body[:600]}")
        elif e["type"] == "tool_call" and e["name"] not in ("message_human", "message_agent", "wait"):
            out.append(f"[t{e['tick']}] {e['actor']} tool {e['name']} {e['status']}"
                       + (f": {e.get('error')}" if e["status"] != "ok" else ""))
    return "\n".join(out)


class TripAdapter:
    """GEPA adapter: a data instance is a scenario path; a rollout is one full simulation run."""

    def __init__(self, llm="openai", out_root="runs"):
        self.llm, self.out_root = llm, Path(out_root)

    def evaluate(self, batch, candidate, capture_traces=False):
        with trace("gepa evaluate", inputs={"scenarios": batch, COMPONENT: candidate[COMPONENT]}) as run:
            result = self._evaluate(batch, candidate, capture_traces)
            run.end(outputs={"scores": result.scores})
        return result

    def _evaluate(self, batch, candidate, capture_traces):
        async def run_all():  # the scenarios of a minibatch run concurrently
            return await asyncio.gather(*(run_once(path, self.llm, self.out_root, instructions=instructions_for(
                candidate)) for path in batch))
        outputs, scores, trajectories = [], [], []
        for path, (summary, folder) in zip(batch, asyncio.run(run_all())):
            events = json.loads((folder / "trajectory.json").read_text(encoding="utf-8"))["events"]
            outputs.append({"scenario": summary["scenario"], "outcome": summary["outcome"], "folder": str(folder)})
            scores.append(score(summary))
            trajectories.append({"scenario": str(path), "feedback": feedback(summary, events),
                                 "transcript": transcript(events)})
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records = [{"Inputs": f"scenario {t['scenario']}", "Generated Outputs": t["transcript"],
                    "Feedback": t["feedback"]} for t in eval_batch.trajectories]
        return {component: records for component in components_to_update}

    propose_new_texts = None


def reflect(prompt):
    """The reflection LLM: the same provider and model as the agents."""
    with trace("gepa reflect", inputs={"prompt": prompt}):
        content = openai_llm().invoke(prompt).content
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content if isinstance(p, dict))


def optimize(train, val, budget, llm="openai", out_root="runs", reflection_lm=reflect):
    folder = Path(out_root) / f"gepa-{llm}-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
    folder.mkdir(parents=True)
    with trace("gepa optimize", inputs={"train": [str(p) for p in train], "val": [str(p) for p in val],
                                        "budget": budget}) as root:  # LangSmith groups the whole run under one trace
        result = _optimize(train, val, budget, llm, folder, reflection_lm)
        root.end(outputs={"seed_val_score": result.val_aggregate_scores[0],
                          "best_val_score": result.val_aggregate_scores[result.best_idx]})
    best = result.best_candidate[COMPONENT]
    report = {"budget": budget, "metric_calls": result.total_metric_calls, "train": [str(p) for p in train],
              "val": [str(p) for p in val], "seed_val_score": result.val_aggregate_scores[0],
              "best_val_score": result.val_aggregate_scores[result.best_idx], "best_idx": result.best_idx,
              "candidates": [{"val_score": s, "val_subscores": sub, COMPONENT: c[COMPONENT]} for s, sub, c in
                             zip(result.val_aggregate_scores, result.val_subscores, result.candidates)]}
    write(folder / "report.json", report)
    (folder / "best_conversation.txt").write_text(best, encoding="utf-8")
    return report, folder


def _optimize(train, val, budget, llm, folder, reflection_lm):
    return gepa.optimize(
        seed_candidate={COMPONENT: CONVERSATION}, trainset=[str(p) for p in train], valset=[str(p) for p in val],
        adapter=TripAdapter(llm, folder / "runs"), reflection_lm=reflection_lm, max_metric_calls=budget,
        reflection_minibatch_size=2, skip_perfect_score=True, run_dir=str(folder / "gepa"), seed=0)
