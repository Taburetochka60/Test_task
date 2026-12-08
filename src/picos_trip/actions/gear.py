from pydantic import BaseModel

from ..agent.tooling import action
from .routes import Ctx


class TripOption(BaseModel):
    route_id: str
    date: str
    rain_mm: float
    gust_kmh: float


@action()
async def recommend_gear(ctx: Ctx, options: list[TripOption], owned: list[str]) -> dict:
    """Required gear for each trip option (trail + date + its forecast), from the company's equipment rules, and what
    the hiker is missing and the shop can rent.

    Args:
        options: Trail id, date and forecast peak rain (mm) and wind gusts (km/h) of each option.
        owned: Gear ids the hiker said they own ([] if nothing).
    """
    rules = ctx.world.scenario.gear_rules
    routes = {r.id: r for r in ctx.world.scenario.routes}
    out = []
    for option in options:
        route = routes.get(option.route_id)
        if route is None:
            raise ValueError(f"unknown route id {option.route_id}")
        required = set(rules.baseline)
        if route.km >= rules.long_route_km:
            required |= set(rules.long_route)
        if option.gust_kmh >= rules.windy_kmh:
            required |= set(rules.windy)
        missing = sorted(required - set(owned))
        out.append({"route_id": option.route_id, "date": option.date, "required": sorted(required), "missing": missing,
                    "rentable": [item for item in missing if ctx.world.stock.get(item, 0) > 0]})
    if not ctx.for_partner:  # remembered for book_slot and finish; a check made for the other agent's hiker is not ours
        ctx.memory.facts.setdefault("gear", {}).update({f"{o['route_id']}@{o['date']}": o for o in out})
    return {"options": out}


def gear_check(ctx, route_id, date):
    """The gear check of one trip for this agent's own human: its own recommend_gear, or the other agent's answer."""
    known = ctx.memory.facts.get("gear", {}).get(f"{route_id}@{date}")
    if known:
        return known
    answers = [m.payload for m in reversed(ctx.memory.received) if m.intent == "answer" and m.payload
               and m.payload.get("topic") == "gear"]
    return next((o for a in answers for o in a.get("options") or [] if (o.get("route_id"), o.get("date")) ==
                 (route_id, date)), None)


@action(timeout=5, retries=1, fault_key="reserve_rental")
async def reserve_rental(ctx: Ctx, items: list[str]) -> dict:
    """Reserve rental gear from the company shop (one of each item).

    Args:
        items: Gear ids to rent.
    """
    # shortcut: no idempotency key, a retry after a real (not injected) timeout could double-reserve; add one if the shop becomes remote.
    stock, reserved, unavailable = ctx.world.stock, [], []
    for item in items:  # checked one by one: ["headlamp", "headlamp"] with one in stock reserves one
        if stock.get(item, 0) > 0:
            stock[item] -= 1
            reserved.append(item)
        else:
            unavailable.append(item)
    if not ctx.for_partner:  # remembered for finish; a rental for the other agent's hiker is not ours
        ctx.memory.facts.setdefault("rented", []).extend(reserved)
    return {"reserved": reserved, "unavailable": unavailable}
