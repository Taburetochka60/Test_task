import re
from collections import Counter, defaultdict

CLAIM = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|мм|km/h|км/год|km|км)(?![a-zа-яіїєґ])", re.I)
EXAMPLE = re.compile(r"for example|for instance|e\.g\.|наприклад|such as", re.I)  # "e.g. 2026-12-15, up to 6 km"
OWNER = {"Agent A": "Human A", "Agent B": "Human B"}


def percentile(values, q):
    return sorted(values)[min(len(values) - 1, int(q * len(values)))] if values else None


def summarize(events, outcomes, expected, wall_time_s):
    types = Counter(e["type"] for e in events)
    tools = [e for e in events if e["type"] == "tool_call"]
    llm = [e for e in events if e["type"] == "llm_call"]
    messages = [e for e in events if e["type"] == "message"]
    tokens = defaultdict(lambda: {"input": 0, "output": 0})
    for e in llm:
        tokens[e["actor"]]["input"] += e["input_tokens"]
        tokens[e["actor"]]["output"] += e["output_tokens"]
    return {
        "outcome_match": outcome_match(expected, outcomes),
        "unsupported_claims": unsupported_claims(events),
        "ticks": max((e["tick"] for e in events), default=0),
        "wall_time_s": round(wall_time_s, 2),
        "messages": {
            "agent_to_agent": sum(e["actor"].startswith("Agent") and e["recipient"].startswith("Agent") for e in messages),
            "agent_human": sum(not (e["actor"].startswith("Agent") and e["recipient"].startswith("Agent")) for e in messages),
        },
        "agent_questions": sum(e.get("intent") == "question" for e in messages),
        "tool_calls": sum(e["attempt"] == 1 for e in tools),
        "tool_attempts": len(tools),
        "tool_retries": sum(e["status"] == "retry" for e in tools),
        "tool_errors": sum(e["status"] == "error" for e in tools),
        "faults_injected": types["fault"],
        "guards_triggered": types["guard"],
        "denied_messages": types["denied"],
        "llm_calls": len(llm),
        "llm_errors": types["llm_error"],
        "llm_latency_ms": {"p50": percentile([e["latency_ms"] for e in llm], 0.5),
                           "p95": percentile([e["latency_ms"] for e in llm], 0.95)},
        "tokens": dict(tokens),
    }


def outcome_match(expected, outcomes):
    """Every human's outcome matches what the scenario expects for them."""
    if expected is None:
        return None
    return all(match(want, outcomes.get(human) or {"status": "failed"}) for human, want in expected.items())


def match(expected, outcome):
    if expected.status != outcome["status"]:
        return False
    if expected.status != "planned":
        return True
    return (expected.route_id, expected.date, sorted(expected.missing_gear), sorted(expected.rented)) == (
        outcome.get("route_id"), outcome.get("date"), sorted(outcome.get("missing_gear") or []),
        sorted(outcome.get("rented") or []))


def unsupported_claims(events):
    """Numbers with a unit (mm, km/h, km) an agent told its human that appear nowhere in what the agent knew: its
    tool results and arguments, the other agent's answers, and its human's own messages. Catches invented weather
    or distances; a number it knew but put in the wrong place is not caught."""
    known = defaultdict(set)
    for e in events:
        agent = e["actor"] if e["type"] == "tool_call" else e.get("recipient")
        if e["type"] == "tool_call":
            _numbers(e.get("args"), known[agent]), _numbers(e.get("result"), known[agent])
        elif e["type"] == "message" and agent in OWNER:
            _numbers(e.get("payload"), known[agent])
            known[agent] |= {_num(n) for n in re.findall(r"\d+(?:[.,]\d+)?", e.get("text") or "")}
    found = []
    for e in events:
        if e["type"] == "message" and OWNER.get(e["actor"]) == e["recipient"]:
            claimed = [m for sentence in re.split(r"(?<=[.!?])\s+|\n", e["text"] or "")
                       if not EXAMPLE.search(sentence) for m in CLAIM.findall(sentence)]
            for number, unit in claimed:
                if _num(number) not in known[e["actor"]]:
                    found.append({"event": e["id"], "agent": e["actor"], "claim": f"{number} {unit}"})
    return found


def _num(text):
    return round(float(str(text).replace(",", ".")), 3)


def _numbers(value, into):
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        into.add(_num(value))
    elif isinstance(value, dict):
        for v in value.values():
            _numbers(v, into)
    elif isinstance(value, list):
        for v in value:
            _numbers(v, into)
