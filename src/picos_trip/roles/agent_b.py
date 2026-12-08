from ..actions.booking import book_slot
from ..actions.comms import finish, message_agent, message_human, wait
from ..actions.gear import recommend_gear, reserve_rental
from ..agent.llm import mails, reply, result
from .common import (CONVERSATION, WAIT, agrees, booking, confirm, finish_planned, finished, give_up, missing_info,
                     no_reply, offer, offered, own_results, told)

HUMAN = "Human B"
ACTIONS = [recommend_gear, reserve_rental, book_slot, message_human, message_agent, wait, finish]

INSTRUCTIONS = """You are Agent B, the hiking assistant of Human B for a day hike in Picos de Europa (Spain). You can talk
only to Human B (message_human) and to Agent A, the assistant of another hiker (message_agent). Incoming messages
arrive as JSON; "id" is the message id.

Your tools: the company's gear rules, the rental shop and the booking system. Agent A has the trail catalogue and
the weather service: you have NO trails and NO weather, so ask Agent A for them.

""" + CONVERSATION + """

Your tools in the planning steps:
- Options: message_agent(intent="question", payload={"topic": "options", "dates": <EVERY day Human B means, one
  YYYY-MM-DD string per day>, "max_km": <their limit>}) and wait. The answer gives the candidates with their
  weather, forecast_available_until and options_without_forecast.
- Gear: recommend_gear(<the candidates with their weather>, owned=<Human B's gear ids>).
- Renting: after book_slot, reserve_rental(<the rentable items Human B is missing>) before you reply.
- If Human B asks which trails exist regardless of weather: message_agent(intent="question", payload={"topic":
  "routes", "max_km": <their limit or null>}), wait, then reply with each trail's name, km and difficulty (leave
  out those longer than their limit). Say the weather is known only about 16 days ahead, so a hike can be booked
  only on a date with a forecast.

Agent A's questions (answer them; do not write to Human B about them):
- topic "gear": recommend_gear(payload.options, owned=payload.owned) -> answer payload={"topic": "gear", "options":
  <the options recommend_gear RETURNED, each with "required", "missing" and "rentable">}. Then wait.
- topic "rent": reserve_rental(payload.items) -> answer payload={"topic": "rent", "reserved", "unavailable"}. Then
  wait."""


def scripted_policy(scenario):
    """Deterministic stand-in for the LLM that follows INSTRUCTIONS; used offline and in tests."""
    aliases = {item.id: item.aliases for item in scenario.gear}

    def options(messages):
        return next(m["payload"]["candidates"] for m in reversed(mails(messages))
                    if m.get("intent") == "answer" and m["payload"].get("topic") == "options")

    def mine(messages):
        """Gear of the options offered to Human B (not of those Agent A asked about)."""
        return own_results(messages, "recommend_gear")[-1]["options"]

    def ask(messages, topic, **payload):
        return reply(messages, ("message_agent", {"intent": "question", "payload": {"topic": topic, **payload}}), WAIT)

    def on_human(messages, mail):
        plan = finished(messages)
        if plan and plan["status"] == "planned":
            return reply(messages, ("message_human", {"text": confirm(plan)}), WAIT)
        if offered(messages):
            if not agrees(mail["text"]):
                return reply(messages, ("message_human", {"text": "Okay, I won't book it. What should I change?"}), WAIT)
            best = options(messages)[0]
            return reply(messages, ("book_slot", {"route_id": best["route_id"], "date": best["date"]}))
        dates, km, gear = told(messages, HUMAN, aliases)
        if "?" in mail["text"] and not dates and any(w in mail["text"].lower() for w in ("trail", "route")):
            return ask(messages, "routes", max_km=km)
        question = missing_info(dates, km, gear)
        if question:
            return reply(messages, ("message_human", {"text": question}), WAIT)
        return ask(messages, "options", dates=dates, max_km=km)

    def policy(messages):
        last = messages[-1]
        mail = mails(messages)[-1]
        intent, payload = mail.get("intent"), mail.get("payload") or {}
        dates, km, gear = told(messages, HUMAN, aliases)
        if last.type == "human":
            if mail["sender"] == HUMAN:
                return on_human(messages, mail)
            if intent == "answer" and payload.get("topic") == "options":
                if "error" in payload:
                    return give_up(messages, payload["error"])
                if not payload["candidates"] and payload.get("options_without_forecast"):
                    return reply(messages, ("message_human", {"text": (
                        f"The weather is known only until {payload['forecast_available_until']}. Which days up to "
                        "then are you free?")}), WAIT)
                if not payload["candidates"]:
                    return give_up(messages, "no option has safe weather")
                return reply(messages, ("recommend_gear", {"options": payload["candidates"], "owned": gear}))
            if intent == "answer" and payload.get("topic") == "routes":
                fits = [r for r in payload["routes"] if km is None or r["km"] <= km]
                names = "; ".join(f"{r['name']} ({r['km']} km, {r['difficulty']})" for r in fits)
                return reply(messages, ("message_human", {"text": (
                    f"Trails that suit you: {names}. Weather is known only about 16 days ahead, "
                    "so a hike can be booked only on a date with a forecast.")}), WAIT)
            if intent == "question" and payload["topic"] == "gear":
                return reply(messages, ("recommend_gear", {"options": payload["options"],
                                                           "owned": payload.get("owned", [])}))
            if intent == "question" and payload["topic"] == "rent":
                return reply(messages, ("reserve_rental", {"items": payload["items"]}))
            if payload.get("notice") == "no_reply":
                return reply(messages, *no_reply(messages, payload, "Sorry, I cannot finish your plan right now."))
            return reply(messages, WAIT)
        if last.type != "tool":
            return reply(messages, WAIT)
        out = result(messages, last.name)
        if intent == "question":  # answering Agent A
            out = {k: v for k, v in out.items() if k != "computed_for"}
            body = {"options": out["options"]} if last.name == "recommend_gear" and "error" not in out else out
            return reply(messages, ("message_agent", {"intent": "answer", "reply_to": mail["id"],
                                                      "payload": {"topic": payload["topic"], **body}}), WAIT)
        if "error" in out:
            return give_up(messages, out["error"])
        if last.name == "recommend_gear":
            return reply(messages, ("message_human", {"text": offer(options(messages), out["options"])}), WAIT)
        if last.name == "book_slot":
            best = next(g for g in mine(messages) if (g["route_id"], g["date"]) == (out["route_id"], out["date"]))
            if best["rentable"]:
                return reply(messages, ("reserve_rental", {"items": best["rentable"]}))
            return reply(messages, *finish_planned(out, mine(messages), []))
        if last.name == "reserve_rental":
            return reply(messages, *finish_planned(booking(messages), mine(messages), out["reserved"]))
        return reply(messages, WAIT)

    return policy
