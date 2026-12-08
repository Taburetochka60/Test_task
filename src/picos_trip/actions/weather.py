import asyncio
import math

import httpx

from ..agent.tooling import TransientError, action
from .routes import Ctx

SAFE_RAIN_MM = 2.0
SAFE_GUST_KMH = 40.0
MAX_CANDIDATES = 3


@action(timeout=10, retries=2, fault_key="get_forecast")
async def get_forecast(ctx: Ctx, route_ids: list[str], dates: list[str]) -> dict:
    """Peak hourly rain (mm) and wind gusts (km/h) during the hike (09:00 start) for each route and date.

    A date outside the forecast horizon gets null; `available_until` is the last date with a forecast.

    Args:
        route_ids: Trail ids from find_routes.
        dates: Dates as YYYY-MM-DD.
    """
    routes = {r.id: r for r in ctx.world.scenario.routes}
    unknown = sorted(set(route_ids) - set(routes))
    if unknown:
        raise ValueError(f"unknown route ids {unknown}")
    if ctx.world.scenario.weather_source == "live":
        async with httpx.AsyncClient() as client:  # all routes at once: the tool timeout covers the slowest, not the sum
            fetched = await asyncio.gather(*(live_forecast(client, routes[rid], dates) for rid in route_ids))
        forecast = {rid: days for rid, (days, _) in zip(route_ids, fetched)}
        until = min((last_day for _, last_day in fetched), default=None)
    else:
        cache = ctx.world.scenario.forecasts
        forecast = {rid: {d: w.model_dump() if (w := cache.get(rid, {}).get(d)) else None for d in dates}
                    for rid in route_ids}
        until = max((d for days in cache.values() for d in days), default=None)
    known = ctx.memory.facts.setdefault("forecast", {})
    for rid, days in forecast.items():
        known.setdefault(rid, {}).update(days)
    ctx.memory.facts["available_until"] = until
    return {"forecasts": forecast, "available_until": until}


async def live_forecast(client, route, dates):
    response = await client.get("https://api.open-meteo.com/v1/forecast", timeout=8, params={
        "latitude": route.lat, "longitude": route.lon, "timezone": "Europe/Madrid",
        "hourly": "precipitation,wind_gusts_10m", "forecast_days": 16})
    if response.status_code >= 500:
        raise TransientError(f"open-meteo {response.status_code}")
    response.raise_for_status()
    hourly = response.json()["hourly"]
    slots = dict(zip(hourly["time"], zip(hourly["precipitation"], hourly["wind_gusts_10m"])))
    result = {}
    for day in dates:
        values = [slots.get(f"{day}T{hour:02d}:00") for hour in range(9, min(24, 9 + math.ceil(route.duration_h)))]
        complete = values and all(v is not None and None not in v for v in values)
        result[day] = {"rain_mm": max(v[0] for v in values), "gust_kmh": max(v[1] for v in values)} if complete else None
    return result, hourly["time"][-1][:10]


@action()
async def rank_options(ctx: Ctx, dates: list[str], max_km: float, exclude: list[str] = []) -> dict:
    """Rank safe (route, date) options from forecasts already fetched with get_forecast.

    Deterministic: least rain, then least wind, then earliest date. Returns the best few safe options as candidates
    and the total number of safe options. Unsafe or unknown weather is never proposed.

    Args:
        dates: Dates that are acceptable to everyone, as YYYY-MM-DD.
        max_km: Longest acceptable trail length in km for everyone.
        exclude: Options already rejected, as "route_id@date".
    """
    known = ctx.memory.facts.get("forecast")
    if not known:
        raise ValueError("no forecast yet: call get_forecast first")
    routes = {r.id: r for r in ctx.world.scenario.routes}
    options, unknown = [], []
    for rid, days in sorted(known.items()):
        for day in dates:
            if routes[rid].km > max_km or f"{rid}@{day}" in exclude:
                continue
            weather = days.get(day)
            if weather is None:
                unknown.append(f"{rid}@{day}")
            elif weather["rain_mm"] <= SAFE_RAIN_MM and weather["gust_kmh"] <= SAFE_GUST_KMH:
                options.append(({"route_id": rid, "name": routes[rid].name, "km": routes[rid].km, "date": day}, weather))
    options.sort(key=lambda o: (o[1]["rain_mm"], o[1]["gust_kmh"], o[0]["date"], o[0]["route_id"]))
    best = options[:MAX_CANDIDATES]
    return {"candidates": [c for c, _ in best],
            "weather": {f"{c['route_id']}@{c['date']}": w for c, w in best},  # for your human; the partner asks
            "safe_options_total": len(options),
            "options_without_forecast": len(unknown),
            "forecast_available_until": ctx.memory.facts.get("available_until"),
            "safety_limits": {"rain_mm": SAFE_RAIN_MM, "gust_kmh": SAFE_GUST_KMH}}
