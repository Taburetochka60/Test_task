"""What both agents share: the conversation rules and the helpers of their scripted (offline) policies."""
import json
import re

from langchain_core.messages import HumanMessage, ToolMessage

from ..agent.llm import mails, reply, result, sent

CONVERSATION = """Each agent plans and books a hike for its OWN human only; the other agent is not a partner in your booking,
it only lends you its tools: whatever needs them, ask it (message_agent intent "question", payload.topic) and wait
for the "answer"; whatever it asks you, answer with your tools (intent "answer", reply_to = its id, same topic) and
never write to your human about it.

Your human must feel they talk to ONE assistant that does everything itself. Never mention another assistant or
agent, or that you are asking, checking with or waiting for anyone; present what you get as your own findings.

You only answer. Write to your human exactly once for each message they send (one message_human answers everything
they wrote since your last reply), and never on your own. First do all the work the answer needs (your tools, the
other agent's answers), then reply. Answer every message, also after the hike is booked (from the booking, without
booking again).

Planning a hike for your human:
1. You need their free dates, the longest distance in km they can walk, and the gear they own (gear ids: boots,
   water, rain_shell, headlamp, windproof_layer; "nothing" means []). Turn vague dates ("next week", "until the
   21st") into explicit YYYY-MM-DD dates yourself, using today's date. If any of the three is missing, reply asking
   only for what is missing (end with "?") and wait.
2. Get the safe options with their weather, then the gear each option needs and what your human is missing (see
   your tools below).
3. If there is no option only because the forecast does not reach their dates (options_without_forecast > 0,
   forecast_available_until earlier than the dates), reply asking for dates up to forecast_available_until, and
   wait. If there is no safe option at all, reply why, then finish(status="no_plan").
4. Reply with an offer: the best option (the first) with trail name, km, date, rain and gusts, the gear it needs,
   what they are missing and that it can be rented; then the other options in one line each. End by asking
   whether to book the first one (and rent the missing items), and wait. Never book before they say yes.
5. When they agree (or pick another option): book_slot(route_id, date), rent what they are missing for it, then
   reply with the confirmation (trail, date, booking id, the gear to bring, what is rented, anything still
   missing) and finish(status="planned", route_id, date, booking_id, missing_gear=<the "missing" list of the
   gear check, rented items included>, rented). If they decline, ask what to change.
6. A message from "runtime" with notice "no_reply" means the other agent did not answer. On the FIRST such notice,
   resend the original message with message_agent and wait. On a SECOND notice, reply to your human that you
   cannot finish the plan now, then finish(status="no_plan", reason="partner_timeout").
If a tool keeps failing, reply why and finish(status="no_plan").

Write to your human in the language of their own messages (English if they write English), whatever the
country of the hike. Never invent trails, weather, gear or bookings: use tool results and
the other agent's answers only. Tool errors come back as {"error": ...}; transient errors were already retried for
you. To wait, call wait."""

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
KM = re.compile(r"(\d+(?:\.\d+)?)\s*(?:km|км)", re.I)
NOTHING = ("nothing", "no gear", "нічого")
YES = re.compile(r"\b(yes|book it|please book|так|sounds good)\b", re.I)  # whole words: "eyes" is not "yes"
NO = re.compile(r"\s*(no|ні|не)\b", re.I)  # "Ні, не так" contains "так" but is a no
WAIT = ("wait", {"reason": "waiting for the next message"})


def told(messages, human, aliases):
    """What the human said in the chat: free dates, km limit, gear ids (None while not said)."""
    said = " ".join(m["text"] for m in mails(messages) if m["sender"] == human)
    km = KM.search(said)
    gear = [gid for gid, names in aliases.items() if any(n in said.lower() for n in names)]
    known = gear or any(word in said.lower() for word in NOTHING)
    return sorted(set(DATE.findall(said))), float(km.group(1)) if km else None, gear if known else None


def missing_info(dates, km, gear):
    wanted = [what for what, unknown in (("which days you are free (YYYY-MM-DD)", not dates),
                                         ("how many km you can walk", km is None),
                                         ("what gear you have", gear is None))  # [] = owns nothing: an answer
              if unknown]
    return f"To plan your hike I need to know {' and '.join(wanted)}?" if wanted else None


def agrees(text):
    return bool(YES.search(text)) and not NO.match(text)


def booking(messages):
    out = result(messages, "book_slot")
    return out if out and "error" not in out else None


def finished(messages):
    return next(iter(sent(messages, "finish")), None)


def offer(options, gear):
    """The offer text: the best option in full, the others in one line; asks whether to book."""
    need = {(g["route_id"], g["date"]): g for g in gear}
    lines = []
    for o in options:
        g = need[(o["route_id"], o["date"])]
        lines.append(f"{o.get('name', o['route_id'])} ({o['km']} km) on {o['date']}: {o['rain_mm']} mm rain, gusts "
                     f"{o['gust_kmh']} km/h; gear: {', '.join(g['required'])}; you are missing: "
                     f"{', '.join(g['missing']) or 'nothing'}")
    best = need[(options[0]["route_id"], options[0]["date"])]
    rent = f" and rent {', '.join(best['rentable'])} for you" if best["rentable"] else ""
    others = f" Other options: {'; '.join(lines[1:])}." if lines[1:] else ""
    return f"Best option: {lines[0]}.{others} Shall I book the first one{rent}?"


def confirm(plan):
    return (f"Booked: {plan['route_id']} on {plan['date']} (booking {plan['booking_id']}). "
            f"Rented for you: {', '.join(plan['rented']) or 'nothing'}; "
            f"still missing: {', '.join(sorted(set(plan['missing_gear']) - set(plan['rented']))) or 'nothing'}.")


def give_up(messages, why):
    return reply(messages, ("message_human", {"text": f"Sorry, I could not plan the hike: {why}."}),
                 ("finish", {"status": "no_plan", "reason": why}))


def finish_planned(book, gear, rented):
    g = next(g for g in gear if (g["route_id"], g["date"]) == (book["route_id"], book["date"]))
    plan = {"status": "planned", "reason": "booked after my human agreed", "route_id": book["route_id"],
            "date": book["date"], "booking_id": book["booking_id"], "missing_gear": g["missing"], "rented": rented}
    return ("message_human", {"text": confirm(plan)}), ("finish", plan)


def own_results(messages, name):
    """Outputs of tool `name` from steps working for our own human (not answering the other agent's question)."""
    out, trigger = [], {}
    for m in messages:
        if isinstance(m, HumanMessage):
            trigger = json.loads(m.content)
        elif isinstance(m, ToolMessage) and m.name == name and trigger.get("intent") != "question":
            out.append(json.loads(m.content))
    return out


def offered(messages):
    """Whether our latest reply to the human was a booking offer still waiting for their yes."""
    replies = sent(messages, "message_human")
    return bool(replies) and replies[-1]["text"].startswith("Best option") and booking(messages) is None


def no_reply(messages, payload, human_text):
    """Runtime notice: resend once, give up on the second notice."""
    if sum((m.get("payload") or {}).get("notice") == "no_reply" for m in mails(messages)) > 1:
        return [("message_human", {"text": human_text}),
                ("finish", {"status": "no_plan", "reason": "partner_timeout"})]
    return [("message_agent", payload["original"]), WAIT]
