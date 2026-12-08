from typing import Literal

from ..agent.tooling import action
from ..env.bus import TopologyError
from .gear import gear_check
from .routes import Ctx


@action()
async def message_human(ctx: Ctx, text: str) -> dict:
    """Reply to the person you assist: one message answering everything they wrote since your last reply. You only
    answer; you never write on your own. End it with a question mark if you need an answer.

    Args:
        text: Plain-language message.
    """
    if ctx.memory.unanswered == 0:
        raise ValueError("your human has not written since your last reply: you only answer, so do not write now; "
                         "call wait")
    envelope = ctx.bus.send(ctx.agent, ctx.human, ctx.tick, ctx.cause, text=text)
    ctx.memory.unanswered, ctx.memory.replies = 0, ctx.memory.replies + 1
    return {"sent": envelope.id}


@action()
async def message_agent(ctx: Ctx, intent: Literal["question", "answer"], payload: dict,
                        reply_to: int | None = None) -> dict:
    """Send a structured message to the partner agent. It is delivered on the next tick.

    Args:
        intent: question (ask the partner for something only its tools can give; payload.topic says what) or
            answer (reply to its question: reply_to = its id, same payload.topic).
        payload: Message content (see your instructions for the fields of each topic).
        reply_to: Id of the message you are answering.
    """
    peer = "Agent B" if ctx.agent == "Agent A" else "Agent A"
    if intent == "answer" and payload.get("topic") == "gear" and not all(
            {"required", "missing"} <= set(option) for option in payload.get("options") or [{}]):
        raise ValueError('a gear answer needs payload.options exactly as recommend_gear returned them, each with '
                         '"required" and "missing"')
    if intent == "answer" and payload.get("topic") == "gear":
        _check_gear_answer(ctx, payload, reply_to)
    try:
        envelope = ctx.bus.send(ctx.agent, peer, ctx.tick, ctx.cause, intent=intent, payload=payload, reply_to=reply_to)
    except TopologyError as error:
        raise ValueError(str(error)) from error
    if intent == "question":
        ctx.memory.pending[envelope.id] = (ctx.tick, intent, payload)
    return {"sent": envelope.id}


@action(ends_step=True)
async def wait(ctx: Ctx, reason: str) -> dict:
    """End your turn until new mail arrives (a partner reply, a human message or a runtime notice).

    Args:
        reason: What you are waiting for.
    """
    if ctx.memory.unanswered and not ctx.memory.pending:
        raise ValueError("your human is waiting for an answer: reply with message_human (or ask the partner agent "
                         "for what you still need) before you wait")
    return {"waiting": reason}


@action(ends_step=True)
async def finish(ctx: Ctx, status: Literal["planned", "no_plan"], reason: str, route_id: str | None = None,
                 date: str | None = None, booking_id: str | None = None, missing_gear: list[str] = [],
                 rented: list[str] = []) -> dict:
    """Close your human's planning with the final outcome, after you told them.

    A planned trip needs a booking you made with book_slot for that route and date.

    Args:
        status: planned or no_plan.
        reason: One short sentence.
        route_id: Booked trail id (planned only).
        date: Booked date (planned only).
        booking_id: Booking id from book_slot (planned only).
        missing_gear: Required gear your human did not own for that trip, rented items included: the "missing"
            list of the gear check (planned only).
        rented: Gear rented for your human (planned only).
    """
    if status == "no_plan" and ctx.memory.pending:
        raise ValueError("a question to the partner agent is still awaiting its reply: call wait instead of "
                         "finishing; a runtime no_reply notice will wake you if it never comes")
    plan = {"status": status, "reason": reason, "route_id": None, "date": None, "booking_id": None,
            "missing_gear": [], "rented": []}
    if status == "planned":
        booking = ctx.memory.facts.get("bookings", {}).get(booking_id)
        if booking is None or (booking["route_id"], booking["date"]) != (route_id, date):
            raise ValueError(f"no booking {booking_id} for {route_id} on {date}: book_slot first, after your human agreed")
        check = gear_check(ctx, route_id, date)
        if check and sorted(missing_gear) != sorted(check["missing"]):
            raise ValueError(f"missing_gear must be the gear check's missing list for {route_id} on {date}: "
                             f"{check['missing']} (rented items included)")
        if not set(rented) <= set(missing_gear):
            raise ValueError(f"rented {sorted(set(rented) - set(missing_gear))} is not in missing_gear")
        reserved = ctx.memory.facts.get("rented", []) + [item for answer in ctx.memory.answers("rent")
                                                         for item in answer.get("reserved") or []]
        if not set(rented) <= set(reserved):
            raise ValueError(f"rented {sorted(set(rented) - set(reserved))} was never reserved: rent it first")
        plan.update(route_id=route_id, date=date, booking_id=booking_id, missing_gear=sorted(missing_gear),
                    rented=sorted(rented))
    ctx.finish(plan)
    return {"finished": True}


def _check_gear_answer(ctx, payload, reply_to):
    """A gear answer must use the owned list of the question it answers, not your own human's gear."""
    asked = next((m for m in reversed(ctx.memory.received) if m.intent == "question" and m.payload
                  and m.payload.get("topic") == "gear" and reply_to in (None, m.id)), None)
    owned = set((asked.payload if asked else {}).get("owned") or [])
    for option in payload.get("options") or []:
        if asked and sorted(option["missing"]) != sorted(set(option["required"]) - owned):
            raise ValueError(f"option {option.get('route_id')} {option.get('date')}: \"missing\" must be \"required\" "
                             f"minus the owned gear of question #{asked.id} ({sorted(owned)}): call "
                             "recommend_gear with that question's options and owned, and send its result")
