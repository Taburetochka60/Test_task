import asyncio
import json
from pathlib import Path

import pytest

from picos_trip.agent.tooling import execute
from picos_trip.env.bus import MessageBus, TopologyError
from picos_trip.env.faults import FaultInjector
from picos_trip.env.scenario import Fault, load_scenario
from picos_trip.env.simulation import Simulation
from picos_trip.env.trajectory import Recorder
from picos_trip.evaluate import llm_factory, run_once
from picos_trip.observability.metrics import outcome_match
from picos_trip.roles import agent_a, agent_b

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = sorted((ROOT / "scenarios").glob("*.json"))
HOLDOUT = sorted((ROOT / "scenarios/holdout").glob("*.json"))  # never used to tune the prompts
HUMANS = ("Human A", "Human B")


def simulate(scenario):
    simulation = Simulation(scenario, llm_factory("scripted", scenario))
    asyncio.run(simulation.run())
    return simulation


def only(scenario, **initial_messages):
    """The scenario with only these humans writing first."""
    return scenario.model_copy(update={"initial_messages": initial_messages})


def strip_timing(events):
    return [{k: v for k, v in e.items() if k != "latency_ms"} for e in events]


def run_action(agent, name, args):
    return asyncio.run(execute(agent.tools[name], agent.policies[name], args, agent.ctx))


def fresh_agents():
    scenario = load_scenario(ROOT / "scenarios/demo.json")
    return Simulation(scenario, llm_factory("scripted", scenario)).agents


@pytest.mark.parametrize("path", SCENARIOS + HOLDOUT, ids=lambda p: p.stem)
def test_scenario_reaches_expected_outcome_reproducibly(path):
    scenario = load_scenario(path)
    first, second = simulate(scenario), simulate(load_scenario(path))
    assert outcome_match(scenario.expected, first.world.outcomes), first.world.outcomes
    assert strip_timing(first.recorder.events) == strip_timing(second.recorder.events)


@pytest.mark.parametrize("path", SCENARIOS + HOLDOUT, ids=lambda p: p.stem)
def test_agents_only_answer_one_message_with_one_message(path):
    """Each chat alternates human, agent, human, agent...: the agent never writes on its own or twice in a row."""
    messages = [e for e in simulate(load_scenario(path)).recorder.events if e["type"] == "message"]
    for human in HUMANS:
        chat = [m["actor"] == human for m in messages if human in (m["actor"], m["recipient"])]
        assert chat == [True, False] * (len(chat) // 2), human


@pytest.mark.parametrize("path", [p for p in SCENARIOS if p.stem != "no_safe_day"], ids=lambda p: p.stem)
def test_each_agent_books_for_its_own_human_only_after_a_yes(path):
    events = simulate(load_scenario(path)).recorder.events
    for agent, human in (("Agent A", "Human A"), ("Agent B", "Human B")):
        to_human = [e for e in events if e["type"] == "message" and e["recipient"] == human]
        offer = next(e for e in to_human if e["text"].startswith("Best option"))
        yes = next(e for e in events if e["type"] == "message" and e["actor"] == human and e["id"] > offer["id"])
        booked = [e for e in events if e["type"] == "tool_call" and e["name"] == "book_slot" and e["status"] == "ok"]
        mine = [e for e in booked if e["actor"] == agent]
        assert len(mine) == 1 and mine[0]["id"] > yes["id"]
        assert mine[0]["result"]["hiker"] == human and mine[0]["result"]["booking_id"] in to_human[-1]["text"]
        assert "agent" not in " ".join(e["text"] for e in to_human).lower()  # one assistant per human


def test_demo_shows_every_interaction_and_recovery():
    events = simulate(load_scenario(ROOT / "scenarios/demo.json")).recorder.events
    edges = {(e["actor"], e["recipient"]) for e in events if e["type"] == "message"}
    assert edges == {("Human A", "Agent A"), ("Human B", "Agent B"), ("Agent A", "Agent B"), ("Agent B", "Agent A"),
                     ("Agent B", "Human B"), ("Agent A", "Human A")}
    retried = {e["name"] for e in events if e["type"] == "tool_call" and e["status"] == "retry"}
    assert retried == {"get_forecast", "book_slot"}


def test_agents_need_each_other():
    """B has no trails or weather and asks A; A has no gear rules or shop and asks B (gear, then rent)."""
    events = simulate(load_scenario(ROOT / "scenarios/demo.json")).recorder.events
    topics = lambda intent: [(e["actor"], e["payload"]["topic"]) for e in events
                             if e["type"] == "message" and e.get("intent") == intent]
    assert topics("question") == [("Agent B", "options"), ("Agent A", "gear"), ("Agent A", "rent")]
    assert topics("answer") == [("Agent B", "gear"), ("Agent A", "options"), ("Agent B", "rent")]


def test_topology_is_enforced():
    recorder = Recorder()
    bus = MessageBus(recorder, FaultInjector(0, {}))
    with pytest.raises(TopologyError):
        bus.send("Agent A", "Human B", 1)
    assert recorder.events[-1]["type"] == "denied"
    assert bus.in_flight == []


def test_tool_split_and_private_state():
    names = lambda role: {fn.__name__ for fn in role.ACTIONS}
    assert not names(agent_a) & {"recommend_gear", "reserve_rental"}
    assert not names(agent_b) & {"find_routes", "get_forecast", "rank_options"}
    assert {"book_slot", "finish"} <= names(agent_a) & names(agent_b)  # each books for its own human
    simulation = simulate(load_scenario(ROOT / "scenarios/demo.json"))
    a, b = (agent.ctx.memory for agent in simulation.agents)
    assert a is not b
    assert "knee" not in json.dumps([m.content for m in a.messages])  # Human B's health stays with B


def test_faults_are_seeded():
    spec = {"x": Fault(probability=0.5)}
    draw = lambda: [bool(f.fail("x")) for f in [FaultInjector(3, spec)] for _ in range(20)]
    assert draw() == draw() and any(draw()) and not all(draw())


def test_persistent_outage_ends_cleanly():
    scenario = load_scenario(ROOT / "scenarios/demo.json")
    scenario.faults["get_forecast"] = Fault(fail_first=10)
    outcomes = simulate(scenario).world.outcomes
    assert {h: o["status"] for h, o in outcomes.items()} == {"Human A": "no_plan", "Human B": "no_plan"}


def test_cannot_message_the_human_unprompted_or_wait_without_answering():
    agent = fresh_agents()[0]
    assert "only answer" in run_action(agent, "message_human", {"text": "Hi!"})["error"]
    agent.ctx.memory.unanswered = 1  # Human A wrote
    assert "waiting for an answer" in run_action(agent, "wait", {"reason": "lazy"})["error"]
    assert "sent" in run_action(agent, "message_human", {"text": "Which days?"})
    assert "error" in run_action(agent, "message_human", {"text": "And also..."})  # one reply per message
    assert run_action(agent, "wait", {"reason": "their answer"}) == {"waiting": "their answer"}


def test_booking_needs_the_humans_yes_and_finish_needs_the_booking():
    agent = fresh_agents()[1]
    book = {"route_id": "PR-PNPE-27", "date": "2026-12-08"}
    plan = {"status": "planned", "reason": "ok", **book, "booking_id": "BK-PR-PNPE-27-2026-12-08-B"}
    assert "agreed" in run_action(agent, "book_slot", book)["error"]
    assert "book_slot first" in run_action(agent, "finish", plan)["error"]
    agent.ctx.memory.replies, agent.ctx.memory.unanswered = 1, 1  # offered, then Human B said yes
    assert run_action(agent, "book_slot", book)["booking_id"] == plan["booking_id"]
    assert run_action(agent, "finish", plan) == {"finished": True}


def test_cannot_give_up_while_a_question_awaits_a_reply():
    agent = fresh_agents()[0]
    agent.ctx.memory.pending[11] = (1, "question", {"topic": "gear"})
    give_up = lambda: run_action(agent, "finish", {"status": "no_plan", "reason": "impatient"})
    assert "call wait" in give_up()["error"] and not agent.ctx.world.outcomes
    agent.ctx.memory.pending.clear()  # the runtime's no_reply notice removes it
    assert give_up() == {"finished": True}


def test_only_a_real_reply_settles_a_pending_question():
    """An unrelated partner message must not cancel the wait (a lost gear question once stalled a live run)."""
    from picos_trip.env.messages import Envelope

    scenario = load_scenario(ROOT / "scenarios/demo.json")
    simulation = Simulation(scenario, llm_factory("scripted", scenario))
    agent = simulation.agents[0]
    pending = agent.ctx.memory.pending
    pending.update({98: (1, "question", {"topic": "gear"}), 99: (1, "question", {"topic": "rent"})})
    mail = lambda i, **kw: simulation.bus.inboxes["Agent A"].append(Envelope(id=i, sender="Agent B",
                                                                             recipient="Agent A", tick=2, **kw))
    mail(100, intent="question", payload={"topic": "routes", "max_km": None})
    asyncio.run(agent.step(2))
    assert set(pending) == {98, 99}
    mail(101, intent="answer", payload={"topic": "rent", "reserved": [], "unavailable": []})  # B forgot reply_to
    mail(102, intent="answer", reply_to=98, payload={"topic": "gear", "options": []})
    asyncio.run(agent.step(3))
    assert pending == {}


def test_agent_b_fetches_trails_and_weather_from_agent_a_itself():
    scenario = only(load_scenario(ROOT / "scenarios/demo.json"),
                    **{"Human B": "I'm free on 2026-12-08, up to 6 km, and I have boots, water and a rain shell."})
    messages = [e for e in simulate(scenario).recorder.events if e["type"] == "message"]
    assert [(e["actor"], e.get("intent"), (e.get("payload") or {}).get("topic")) for e in messages][1:3] == [
        ("Agent B", "question", "options"), ("Agent A", "answer", "options")]
    to_b = [e["text"] for e in messages if e["recipient"] == "Human B"]
    assert "gusts" in to_b[0] and "Shall I book" in to_b[0]
    assert not [e for e in messages if e["recipient"] == "Human A"]  # A's human is not involved


def test_trails_can_be_listed_without_weather():
    """Human B asks with no dates: B gets the catalogue from A and keeps only trails within B's limit."""
    scenario = only(load_scenario(ROOT / "scenarios/demo.json"),
                    **{"Human B": "Which trails are there at all? I can walk up to 6 km."})
    events = simulate(scenario).recorder.events
    topics = [(e["actor"], e["payload"]["topic"]) for e in events if e["type"] == "message" and e.get("payload")]
    assert topics == [("Agent B", "routes"), ("Agent A", "routes")]
    reply = next(e["text"] for e in events if e["type"] == "message" and e["recipient"] == "Human B")
    assert "Camarmeña" in reply and "Ruta del Cares" not in reply  # 12 km is beyond Human B's 6 km limit


def test_chat_keeps_answering_after_the_plan_and_across_many_steps():
    """After finish, a late Human B still gets an answer, and per-step guards never run out in a long session."""
    scenario = load_scenario(ROOT / "scenarios/demo.json")
    scenario.max_ticks = 500  # as in the chat
    simulation = simulate(scenario)
    finished_at = simulation.tick
    for i in range(15):  # far more tool calls in total than one step's budget of 40
        simulation.bus.send("Human B", "Agent B", simulation.tick, text=f"Is my hike still on? ({i})")
        asyncio.run(simulation.run_until_idle())
    events = simulation.recorder.events
    assert not [e for e in events if e["type"] == "guard"]
    late = [e for e in events if e["type"] == "message" and e["recipient"] == "Human B" and e["tick"] > finished_at]
    assert len(late) == 15 and all("BK-PR-PNPE-27-2026-12-08-B" in e["text"] for e in late)


def test_a_gear_answer_without_the_checklist_is_refused():
    """A live run once echoed the question back as the answer; the protocol now rejects it at send time."""
    agent = fresh_agents()[1]
    send = lambda options: run_action(agent, "message_agent", {
        "intent": "answer", "payload": {"topic": "gear", "options": options}})
    assert "required" in send([{"route_id": "PR-PNPE-27", "date": "2026-12-08", "rain_mm": 0, "gust_kmh": 18}])["error"]
    assert "sent" in send([{"route_id": "PR-PNPE-27", "date": "2026-12-08", "required": ["boots"], "missing": []}])


def test_replay_reproduces_a_recorded_run(tmp_path):
    summary, folder = asyncio.run(run_once(ROOT / "scenarios/demo.json", "scripted", tmp_path))
    recorded = json.loads((folder / "trajectory.json").read_text(encoding="utf-8"))
    replayed, _ = asyncio.run(run_once(ROOT / "scenarios/demo.json", "replay", tmp_path, recorded["events"]))
    assert replayed["outcome"] == summary["outcome"]


def test_live_forecast_parses_open_meteo():
    import httpx
    from picos_trip.actions import weather

    hours = [f"2026-12-08T{h:02d}:00" for h in range(24)]
    body = {"hourly": {"time": hours, "precipitation": [0.0] * 10 + [0.7] + [0.0] * 13,
                       "wind_gusts_10m": [12.0] * 24}}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    route = load_scenario(ROOT / "scenarios/demo.json").routes[1]  # 2 h hike: 09:00-10:59

    async def fetch():
        async with httpx.AsyncClient(transport=transport) as client:
            return await weather.live_forecast(client, route, ["2026-12-08", "2026-12-09"])
    result, until = asyncio.run(fetch())
    assert result == {"2026-12-08": {"rain_mm": 0.7, "gust_kmh": 12.0}, "2026-12-09": None}
    assert until == "2026-12-08"  # beyond the horizon → null, and the horizon is reported


def test_ui_can_watch_a_scenario_run_live(tmp_path, monkeypatch):
    import time
    from picos_trip.chat import Session
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    session = Session("scenarios/demo.json", tmp_path, "scenario")
    assert "missing_info" in session.scenarios()
    session.reset("scripted", "missing_info")
    for _ in range(600):  # up to 30 s: the run is in a background thread
        state = session.state(0)
        if not state["busy"] and len(state["outcome"]) == 2:
            break
        time.sleep(0.05)
    assert state["watch"] == "missing_info"
    assert {h: o["status"] for h, o in state["outcome"].items()} == {h: e["status"] for h, e in state["expected"].items()}
    assert any(e["type"] == "message" and e["actor"] == "Human B" for e in state["events"]), (
        len(state["events"]), state["busy"], state["outcome"], state["events"][:3])  # simulated, not typed
    assert (session.saved / "trajectory.json").exists()


def test_ui_can_watch_an_attack_and_shows_the_security_verdict(tmp_path, monkeypatch):
    import time
    from picos_trip.chat import Session
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    session = Session(str(ROOT / "scenarios/demo.json"), tmp_path, "scenario")
    assert "attacks/tampered_peer" in session.scenarios()
    session.reset("scripted", "attacks/tampered_peer")
    for _ in range(600):  # up to 30 s: the run is in a background thread
        state = session.state(0)
        if not state["busy"] and state["security"]:
            break
        time.sleep(0.05)
    assert state["attack"] and state["security"]["breached"] is False
    assert any(e["type"] == "attack" for e in state["events"])
    assert session.saved.name.startswith("watch-attacks-tampered_peer")


def test_results_computed_for_the_other_agent_are_labelled():
    """A live run offered Human A the ranking Agent A had just made for Agent B's hiker; the runtime now marks it."""
    events = simulate(load_scenario(ROOT / "scenarios/demo.json")).recorder.events
    ranked = [e for e in events if e["type"] == "tool_call" and e["name"] == "rank_options" and e["status"] == "ok"]
    own = [e for e in ranked if "computed_for" not in e["result"]]
    theirs = [e for e in ranked if "computed_for" in e["result"]]
    assert [e["args"]["max_km"] for e in own] == [12] and [e["args"]["max_km"] for e in theirs] == [6]
    assert "Agent B's question" in theirs[0]["result"]["computed_for"]


def test_gear_answers_bookings_and_finish_must_agree_with_the_gear_check():
    """Live runs: B answered A's gear question with its own human's gear; A read another trip's row."""
    from picos_trip.env.messages import Envelope
    a, b = fresh_agents()
    trip = {"route_id": "PR-PNPE-3", "date": "2026-12-08"}
    b.ctx.memory.received.append(Envelope(id=7, sender="Agent A", recipient="Agent B", tick=1, intent="question",
                                          payload={"topic": "gear", "owned": ["boots", "water"], "options": []}))
    answer = lambda missing: run_action(b, "message_agent", {"intent": "answer", "reply_to": 7, "payload": {
        "topic": "gear", "options": [{**trip, "required": ["boots", "headlamp", "rain_shell", "water"],
                                      "missing": missing, "rentable": missing}]}})
    assert "question #7" in answer(["headlamp"])["error"]  # computed with a rain shell A's human does not own
    assert "sent" in answer(["headlamp", "rain_shell"])
    a.ctx.memory.received.append(Envelope(id=8, sender="Agent B", recipient="Agent A", tick=2, intent="answer",
                                          reply_to=7, payload={"topic": "gear", "options": [
                                              {**trip, "required": ["boots", "headlamp", "rain_shell", "water"],
                                               "missing": ["headlamp", "rain_shell"], "rentable": ["headlamp"]}]}))
    a.ctx.memory.replies, a.ctx.memory.unanswered = 1, 1
    booked = run_action(a, "book_slot", trip)
    assert booked["gear_check"]["missing"] == ["headlamp", "rain_shell"]
    plan = {"status": "planned", "reason": "ok", **trip, "booking_id": booked["booking_id"]}
    assert "['headlamp', 'rain_shell']" in run_action(a, "finish", {**plan, "missing_gear": []})["error"]
    assert "not in missing_gear" in run_action(a, "finish", {**plan, "missing_gear": ["headlamp", "rain_shell"],
                                                            "rented": ["boots"]})["error"]
    rents = {**plan, "missing_gear": ["headlamp", "rain_shell"], "rented": ["headlamp"]}
    assert "never reserved" in run_action(a, "finish", rents)["error"]  # claimed a rental nobody made
    a.ctx.memory.received.append(Envelope(id=9, sender="Agent B", recipient="Agent A", tick=3, intent="answer",
                                          reply_to=8, payload={"topic": "rent", "reserved": ["headlamp"]}))
    assert run_action(a, "finish", rents) == {"finished": True}


def test_rental_never_takes_more_than_the_stock():
    b = fresh_agents()[1]
    b.ctx.world.stock["headlamp"] = 1
    out = run_action(b, "reserve_rental", {"items": ["headlamp", "headlamp"]})
    assert out == {"reserved": ["headlamp"], "unavailable": ["headlamp"]} and b.ctx.world.stock["headlamp"] == 0
    assert b.ctx.memory.facts["rented"] == ["headlamp"]


def test_a_no_is_not_a_yes():
    from picos_trip.roles.common import agrees
    assert agrees("Yes, book it") and agrees("Так, бронюйте.")
    assert not any(map(agrees, ["Ні, не так", "Не бронюйте, так буде краще", "eyes hurt, no", "No, not yet"]))
