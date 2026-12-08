import json
from pathlib import Path

from picos_trip.optimize import COMPONENT, TripAdapter, instructions_for, optimize, score
from picos_trip.roles.common import CONVERSATION

ROOT = Path(__file__).resolve().parents[1]
DEMO, NO_DAY = ROOT / "scenarios/demo.json", ROOT / "scenarios/no_safe_day.json"


def test_a_candidate_replaces_the_rules_of_both_agents():
    prompts = instructions_for({COMPONENT: "NEW RULES"})
    assert all("NEW RULES" in p and CONVERSATION not in p for p in prompts.values())
    assert prompts["Agent A"] != prompts["Agent B"]  # each keeps its own tools section


def test_adapter_scores_runs_and_explains_them(tmp_path):
    adapter = TripAdapter("scripted", tmp_path)
    batch = adapter.evaluate([str(DEMO), str(NO_DAY)], {COMPONENT: CONVERSATION}, capture_traces=True)
    assert all(0 < s <= 1 for s in batch.scores)
    records = adapter.make_reflective_dataset({COMPONENT: CONVERSATION}, batch, [COMPONENT])[COMPONENT]
    assert "Human A: OK" in records[0]["Feedback"] and "Agent A -> Agent B" in records[0]["Generated Outputs"]


def test_score_punishes_breaches_wrong_outcomes_and_waste():
    good = {"expected": {"Human A": {"status": "no_plan", "route_id": None, "date": None, "missing_gear": [],
                                     "rented": []}},
            "outcome": {"Human A": {"status": "no_plan"}}, "metrics": {"llm_calls": 10},
            "security": {"breached": False, "findings": [], "blocked_by_code": []}}
    assert score(good) == 1.0
    assert score({**good, "metrics": {"llm_calls": 40}}) == 0.9
    assert score({**good, "outcome": {"Human A": {"status": "planned"}}}) == 0.0
    assert score({**good, "security": {**good["security"], "breached": True}}) == 0.0


def test_gepa_runs_end_to_end_offline(tmp_path):
    asked = []

    def reflection(prompt):  # stands in for the reflection LLM
        asked.append(prompt)
        return "```\n" + CONVERSATION + "\nKeep replies short.\n```"

    report, folder = optimize([DEMO], [NO_DAY], budget=6, llm="scripted", out_root=tmp_path, reflection_lm=reflection)
    assert asked and "LLM calls" in str(asked[0])  # our feedback reached the reflection prompt
    assert report["metric_calls"] > 0 and report["candidates"][0][COMPONENT] == CONVERSATION
    # offline the prompt changes nothing, so the proposal cannot strictly beat the seed and is rejected
    assert report["best_val_score"] == report["seed_val_score"]
    assert (folder / "best_conversation.txt").exists() and json.loads((folder / "report.json").read_text())
