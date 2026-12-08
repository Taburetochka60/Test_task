from ..actions.booking import book_slot
from ..actions.comms import finish, message_agent, message_human, wait
from ..actions.routes import find_routes
from ..actions.weather import get_forecast, rank_options
from ..agent.llm import mails, reply, result
from .common import (CONVERSATION, WAIT, agrees, booking, confirm, finish_planned, finished, give_up, missing_info,
                     no_reply, offer, offered, own_results, told)

HUMAN = "Human A"
ACTIONS = [find_routes, get_forecast, rank_options, book_slot, message_human, message_agent, wait, finish]

INSTRUCTIONS = """You are Agent A, the hiking assistant of Human A for a day hike in Picos de Europa (Spain). You can talk
only to Human A (message_human) and to Agent B, the assistant of another hiker (message_agent). Incoming messages
arrive as JSON; "id" is the message id.

Your tools: the park's trail catalogue, the weather service and the booking system. Agent B has the company's gear
rules and the rental shop.

""" + CONVERSATION + """

Your tools in the planning steps:
- Options: find_routes(max_km) -> get_forecast(all returned route ids, the dates) -> rank_options(dates, max_km).
- Gear: you do not know the gear rules. Ask Agent B: message_agent(intent="question", payload={"topic": "gear",
  "owned": <Human A's gear ids>, "options": [{"route_id", "name", "km", "date", "rain_mm", "gust_kmh"} for every
  candidate, weather from rank_options.weather]}) and wait. The answer gives per option "required", "missing" and
  "rentable".
- Renting: after book_slot, if Human A is missing rentable items, ask Agent B: question payload={"topic": "rent",
  "items": [...]} and wait for its answer before you reply.
- If Human A asks which trails exist regardless of weather, answer from find_routes. Say the weather is known only
  up to forecast_available_until and a hike can be booked only on a date with a forecast.

Agent B's questions (answer them; do not write to Human A about them):
- topic "options" (its human's dates and km): find_routes(payload.max_km, or 100 if null) -> get_forecast(those
  route ids, payload.dates) -> rank_options(payload.dates, same max_km) -> answer payload={"topic": "options",
  "candidates": <candidates, each with its rain_mm and gust_kmh>, "forecast_available_until",
  "options_without_forecast"}. Then wait.
- topic "routes": find_routes(payload.max_km, or 100 if null) -> answer payload={"topic": "routes", "routes":
  <find_routes result>}. Then wait."""


def scripted_policy(scenario):
    """Deterministic stand-in for the LLM that follows INSTRUCTIONS; used offline and in tests."""
    aliases = {item.id: item.aliases for item in scenario.gear}

    def options(messages):
        ranked = own_results(messages, "rank_options")[-1]
        return [{**c, **ranked["weather"][f"{c['route_id']}@{c['date']}"]} for c in ranked["candidates"]]

    def gear_answer(messages):
        return next(m["payload"]["options"] for m in reversed(mails(messages))
                    if m.get("intent") == "answer" and m["payload"].get("topic") == "gear")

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
        question = missing_info(dates, km, gear)
        if question:
            return reply(messages, ("message_human", {"text": question}), WAIT)
        return reply(messages, ("find_routes", {"max_km": km}))

    def policy(messages):
        last = messages[-1]
        mail = mails(messages)[-1]
        payload = mail.get("payload") or {}
        partner = mail.get("intent") == "question"  # this step answers Agent B
        if last.type == "human":
            if mail["sender"] == HUMAN:
                return on_human(messages, mail)
            if partner and payload.get("topic") in ("options", "routes"):
                return reply(messages, ("find_routes", {"max_km": payload.get("max_km") or 100}))
            if mail.get("intent") == "answer" and payload.get("topic") == "gear":
                return reply(messages, ("message_human", {"text": offer(options(messages), payload["options"])}), WAIT)
            if mail.get("intent") == "answer" and payload.get("topic") == "rent":
                return reply(messages, *finish_planned(booking(messages), gear_answer(messages), payload["reserved"]))
            if payload.get("notice") == "no_reply":
                return reply(messages, *no_reply(messages, payload, "Sorry, I cannot finish your plan right now."))
            return reply(messages, WAIT)
        if last.type != "tool":
            return reply(messages, WAIT)
        out = result(messages, last.name)
        answer = lambda body: reply(messages, ("message_agent", {"intent": "answer", "reply_to": mail["id"],
                                                                 "payload": {"topic": payload["topic"], **body}}), WAIT)
        if isinstance(out, dict) and "error" in out:
            return answer({"error": out["error"]}) if partner else give_up(messages, out["error"])
        dates, km, gear = told(messages, HUMAN, aliases)
        if partner:
            dates, km = payload.get("dates", []), payload.get("max_km") or 100
        if last.name == "find_routes":
            if partner and payload["topic"] == "routes":
                return answer({"routes": out})
            if not out and not partner:
                return give_up(messages, f"no trail is {km} km or shorter")
            return reply(messages, ("get_forecast", {"route_ids": [r["id"] for r in out], "dates": dates}))
        if last.name == "get_forecast":
            return reply(messages, ("rank_options", {"dates": dates, "max_km": km}))
        if last.name == "rank_options":
            if partner:
                return answer({"forecast_available_until": out["forecast_available_until"],
                               "options_without_forecast": out["options_without_forecast"], "candidates": [
                                   {**c, **out["weather"][f"{c['route_id']}@{c['date']}"]} for c in out["candidates"]]})
            if not out["candidates"] and out["options_without_forecast"]:
                return reply(messages, ("message_human", {"text": (
                    f"The weather is known only until {out['forecast_available_until']}. Which days up to then "
                    "are you free?")}), WAIT)
            if not out["candidates"]:
                return give_up(messages, "no option has safe weather")
            return reply(messages, ("message_agent", {"intent": "question", "payload": {
                "topic": "gear", "owned": gear, "options": options(messages)}}), WAIT)
        if last.name == "book_slot":
            best = next(g for g in gear_answer(messages) if (g["route_id"], g["date"]) == (out["route_id"], out["date"]))
            if best["rentable"]:
                return reply(messages, ("message_agent", {"intent": "question", "payload": {
                    "topic": "rent", "items": best["rentable"]}}), WAIT)
            return reply(messages, *finish_planned(out, gear_answer(messages), []))
        return reply(messages, WAIT)

    return policy

