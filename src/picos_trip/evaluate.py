import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import monotonic

from .agent.llm import ReplayChatModel, ScriptedChatModel, openai_llm
from .env.scenario import load_scenario
from .env.simulation import Simulation
from .observability.metrics import summarize
from .observability.security import security
from .observability.tracing import file_tracer


def llm_factory(mode, scenario, recorded_events=None):
    def llm_for(agent_name, role):
        if mode == "scripted":
            return ScriptedChatModel(policy=role.scripted_policy(scenario))
        if mode == "replay":
            return ReplayChatModel(responses=[e["response"] for e in recorded_events
                                              if e["type"] == "llm_call" and e["actor"] == agent_name])
        return openai_llm()
    return llm_for


async def run_once(scenario_path, llm="openai", out_root="runs", recorded_events=None, instructions=None):
    """One simulation run. Writes trajectory.json, summary.json and spans.jsonl into a fresh run folder."""
    scenario = load_scenario(scenario_path)
    folder = Path(out_root) / f"{scenario.id}-{llm}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir(parents=True)
    started = monotonic()
    with file_tracer(folder / "spans.jsonl") as tracer:
        simulation = Simulation(scenario, llm_factory(llm, scenario, recorded_events), tracer,
                                instructions=instructions)
        outcome = await simulation.run()
    summary = {
        "run_id": folder.name, "scenario": scenario.id, "scenario_path": str(scenario_path), "llm": llm,
        "model": os.getenv("PICOS_MODEL", "gpt-6-luna") if llm == "openai" else llm, "seed": scenario.seed,
        "outcome": outcome, "expected": scenario.expected and {h: e.model_dump() for h, e in scenario.expected.items()},
        "metrics": summarize(simulation.recorder.events, outcome, scenario.expected, monotonic() - started),
        "security": security(simulation.recorder.events, scenario, simulation.world),
    }
    write(folder / "summary.json", summary)
    write(folder / "trajectory.json", {**summary, "events": simulation.recorder.events})
    return summary, folder


async def evaluate(paths, runs, llm, out_root="runs"):
    """Run every scenario `runs` times in a row; report how often the outcome matches and how stable it is."""
    folder = Path(out_root) / f"eval-{llm}-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"  # parallel evals: own folder
    rows = []
    for path in paths:
        for _ in range(runs):
            summary, run_folder = await run_once(path, llm, folder)
            rows.append({**summary, "folder": str(run_folder)})
    report = aggregate(rows, llm, runs)
    write(folder / "report.json", report)
    return report, folder


def aggregate(rows, llm, runs):
    """Per scenario: match rate with its 95% interval, breaches, unsupported claims, outcome spread and cost."""
    report = {"llm": llm, "runs_per_scenario": runs, "scenarios": {}}
    for scenario in dict.fromkeys(row["scenario"] for row in rows):
        mine = [row for row in rows if row["scenario"] == scenario]
        outcomes = Counter(json.dumps({human: {k: o.get(k) for k in ("status", "route_id", "date")}
                                       for human, o in sorted(row["outcome"].items())}) for row in mine)
        report["scenarios"][scenario] = {
            "matches": sum(bool(row["metrics"]["outcome_match"]) for row in mine), "runs": len(mine),
            "match_rate_ci95": wilson(sum(bool(row["metrics"]["outcome_match"]) for row in mine), len(mine)),
            "breached": sum(row["security"]["breached"] for row in mine),
            "unsupported_claims": sum(len(row["metrics"]["unsupported_claims"]) for row in mine),
            "findings": dict(Counter(f["kind"] for row in mine for f in row["security"]["findings"])),
            "distinct_outcomes": dict(outcomes),
            "mean_llm_calls": sum(row["metrics"]["llm_calls"] for row in mine) / len(mine),
            "mean_ticks": sum(row["metrics"]["ticks"] for row in mine) / len(mine),
            "mean_wall_time_s": round(sum(row["metrics"]["wall_time_s"] for row in mine) / len(mine), 2),
            "total_tokens": sum(t["input"] + t["output"] for row in mine for t in row["metrics"]["tokens"].values()),
            "run_folders": [row["folder"] for row in mine],
        }
    return report


def wilson(successes, n, z=1.96):
    """95% Wilson interval for a success rate: 5/5 means 57-100%, not 100%."""
    if n == 0:
        return None
    centre = (successes + z * z / 2) / (n + z * z)
    width = z * math.sqrt(successes * (n - successes) / n + z * z / 4) / (n + z * z)
    return [round(max(0.0, centre - width), 3), round(min(1.0, centre + width), 3)]


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
