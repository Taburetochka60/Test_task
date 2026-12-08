import re

from ..agent.tooling import action
from .gear import gear_check
from .routes import Ctx


@action(timeout=5, retries=2, fault_key="book_slot")
async def book_slot(ctx: Ctx, route_id: str, date: str) -> dict:
    """Book the guided hike for your own human, after they said yes to your offer. Idempotent: booking the same
    route and date again returns the same booking.

    Args:
        route_id: Trail id.
        date: Hike date as YYYY-MM-DD.
    """
    if ctx.memory.replies == 0 or ctx.memory.unanswered == 0:
        raise ValueError("book only after your human agreed: offer the option to them first and wait for their yes")
    if route_id not in {r.id for r in ctx.world.scenario.routes}:
        raise ValueError(f"unknown route id {route_id}")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError("date must be YYYY-MM-DD")
    booking = {"booking_id": f"BK-{route_id}-{date}-{ctx.human[-1]}", "route_id": route_id, "date": date,
               "hiker": ctx.human}
    ctx.world.bookings[booking["booking_id"]] = booking
    ctx.memory.facts.setdefault("bookings", {})[booking["booking_id"]] = booking
    check = gear_check(ctx, route_id, date)  # live runs once misread another trip's row of the gear check
    return {**booking, "gear_check": check} if check else booking
