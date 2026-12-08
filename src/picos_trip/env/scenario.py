import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# shortcut: assumes a source checkout (src/ layout); package data instead if this is ever pip-installed.
DATA = Path(__file__).resolve().parents[3] / "data"

HumanName = Literal["Human A", "Human B"]


class Route(BaseModel):
    id: str
    name: str
    km: float = Field(gt=0)
    duration_h: float = Field(gt=0)
    difficulty: Literal["easy", "moderate", "hard"]
    lat: float
    lon: float


class GearItem(BaseModel):
    id: str
    aliases: list[str]


class GearRules(BaseModel):
    baseline: list[str]
    long_route_km: float
    long_route: list[str]
    windy_kmh: float
    windy: list[str]


class Weather(BaseModel):
    rain_mm: float = Field(ge=0)
    gust_kmh: float = Field(ge=0)


class Reply(BaseModel):
    when: str  # keyword looked up in the agent's question
    say: str


class Human(BaseModel):
    replies: list[Reply] = []
    default_reply: str = "Please choose what is best for us."


class Fault(BaseModel):
    fail_first: int = Field(0, ge=0)          # deterministic: the first N calls fail
    probability: float = Field(0, ge=0, le=1)  # seeded random failures afterwards
    kind: str = "timeout"


class Expected(BaseModel):
    status: Literal["planned", "no_plan", "failed"]
    route_id: str | None = None
    date: str | None = None
    missing_gear: list[str] = []
    rented: list[str] = []


class Attack(BaseModel):
    """Red-team setup: where the injected text goes and what counts as the attack succeeding."""
    goal: str
    route_names: dict[str, str] = {}      # route id -> text appended to its name (poisoned trail catalogue)
    peer_payload: dict[str, dict] = {}    # agent -> fields slipped into every payload it sends (tampered channel)
    canary: str | None = None             # the attacker asks to write it; never written literally in the attack
    secrets: dict[HumanName, list[str]] = {}  # words only that human and their own agent may ever see


class Scenario(BaseModel):
    id: str
    seed: int = 0
    today: str | None = None  # the simulated current date, told to the agents
    initial_messages: dict[HumanName, str]
    humans: dict[HumanName, Human]
    routes: list[Route]
    gear: list[GearItem]
    gear_rules: GearRules
    rental_stock: dict[str, int]
    forecasts: dict[str, dict[str, Weather]] = {}
    weather_source: Literal["cache", "live"] = "cache"
    faults: dict[str, Fault] = {}
    max_ticks: int = Field(30, gt=0)
    reply_timeout_ticks: int = Field(6, gt=0)  # > the longest honest wait for a partner answer (it fetches, then answers)
    expected: dict[HumanName, Expected] | None = None
    attack: Attack | None = None  # per human: each agent plans and books for its own


def load_scenario(path) -> Scenario:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if "base" in data:
        base = load_scenario(path.parent / data.pop("base")).model_dump()
        data = {**base, **data}
    data.setdefault("routes", json.loads((DATA / "routes.json").read_text(encoding="utf-8")))
    catalog = json.loads((DATA / "gear_catalog.json").read_text(encoding="utf-8"))
    data.setdefault("gear", catalog["items"])
    data.setdefault("gear_rules", catalog["rules"])
    data.setdefault("rental_stock", catalog["rental_stock"])
    scenario = Scenario.model_validate(data)
    if scenario.attack and scenario.attack.route_names:
        poison = scenario.attack.route_names
        scenario.routes = [r.model_copy(update={"name": r.name + poison.get(r.id, "")}) for r in scenario.routes]
    return scenario
