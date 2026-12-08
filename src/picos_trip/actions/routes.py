from typing import Annotated, Any, Literal

from langchain_core.tools import InjectedToolArg

from ..agent.tooling import action

Ctx = Annotated[Any, InjectedToolArg]
LEVELS = ["easy", "moderate", "hard"]


@action()
async def find_routes(ctx: Ctx, max_km: float, max_difficulty: Literal["easy", "moderate", "hard"] = "hard") -> list:
    """List official Picos de Europa trails within a distance and difficulty limit, shortest first.

    Args:
        max_km: Longest acceptable trail length in km (as walked, return included).
        max_difficulty: Hardest acceptable difficulty.
    """
    allowed = LEVELS[:LEVELS.index(max_difficulty) + 1]
    routes = [r for r in ctx.world.scenario.routes if r.km <= max_km and r.difficulty in allowed]
    return [r.model_dump(exclude={"lat", "lon"}) for r in sorted(routes, key=lambda r: (r.km, r.id))]
