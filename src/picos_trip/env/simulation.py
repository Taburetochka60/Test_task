import asyncio
from dataclasses import dataclass, field

from langsmith import trace as langsmith_trace
from opentelemetry import trace

from ..agent.core import Agent
from ..agent.memory import Memory
from ..agent.tooling import ToolContext
from ..roles import agent_a, agent_b
from .bus import MessageBus
from .faults import FaultInjector
from .humans import SimulatedHuman
from .trajectory import Recorder

ROLES = {"Agent A": agent_a, "Agent B": agent_b}


@dataclass
class World:
    """Mutable environment state shared by the actions (shop stock, bookings), not by the agents' memories."""
    scenario: object
    stock: dict
    bookings: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)  # human -> the outcome their agent finished with

    @property
    def finished(self):
        return len(self.outcomes) == len(ROLES)


class Simulation:
    """Discrete-time simulation: each tick delivers mail, then every participant with mail steps concurrently."""

    def __init__(self, scenario, llm_for, tracer=None, human_cls=SimulatedHuman, instructions=None):
        """instructions: agent name -> instructions to use instead of the role's (prompt optimization)."""
        self.scenario = scenario
        self.tracer = tracer or trace.get_tracer(__name__)
        self.recorder = Recorder()
        self.faults = FaultInjector(scenario.seed, scenario.faults)
        self.bus = MessageBus(self.recorder, self.faults, scenario.attack and scenario.attack.peer_payload)
        self.world = World(scenario, stock=dict(scenario.rental_stock))
        self.tick = 0
        self.humans = [human_cls(name, scenario.humans[name], self.bus) for name in ("Human A", "Human B")]
        self.agents = []
        for name, role in ROLES.items():
            ctx = ToolContext(agent=name, human=role.HUMAN, world=self.world, bus=self.bus, recorder=self.recorder,
                              faults=self.faults, memory=Memory(), tracer=self.tracer,
                              finish=lambda outcome, human=role.HUMAN: self.finish(human, outcome))
            today = f"\n\nToday is {scenario.today}." if scenario.today else ""
            prompt = (instructions or {}).get(name, role.INSTRUCTIONS)
            self.agents.append(Agent(ctx, prompt + today, role.ACTIONS, llm_for(name, role)))

    def finish(self, human, outcome):
        if human not in self.world.outcomes:
            self.world.outcomes[human] = outcome
            self.recorder.log(self.tick, "runtime", "finished", None, human=human, **outcome)

    def finish_rest(self, reason):
        for role in ROLES.values():
            self.finish(role.HUMAN, {"status": "failed", "reason": reason})

    async def run(self, deadline_s=600):
        # LangSmith (when LANGSMITH_TRACING is set): one root run; both agents' graph steps nest under it
        async with langsmith_trace(f"simulation {self.scenario.id}", inputs=dict(self.scenario.initial_messages),
                                   tags=[self.scenario.id], metadata={"seed": self.scenario.seed}) as root:
            with self.tracer.start_as_current_span("simulation.run") as span:
                span.set_attribute("scenario", self.scenario.id)
                for human, text in self.scenario.initial_messages.items():
                    self.bus.send(human, "Agent " + human[-1], 0, text=text)
                try:
                    async with asyncio.timeout(deadline_s):
                        await self.loop()
                        await self.run_until_idle()  # answer what the humans write after the outcome
                except TimeoutError:
                    self.finish_rest("deadline")
                for human, outcome in self.world.outcomes.items():
                    span.set_attribute(f"status.{human}", outcome["status"])
                root.end(outputs=self.world.outcomes)
        return self.world.outcomes

    async def loop(self):
        while not self.world.finished:
            if self.tick >= self.scenario.max_ticks:
                return self.finish_rest("max_ticks")
            if not await self.advance() and not any(a.ctx.memory.pending for a in self.agents):
                return self.finish_rest("stalled: nobody has anything to do")

    async def run_until_idle(self):
        """Interactive mode: tick while anyone has mail, then pause until a human writes (no idle ticking).
        Keeps going after the outcome is set, so a human writing late (e.g. Human B) still gets an answer."""
        while self.tick < self.scenario.max_ticks:
            if not self.bus.in_flight and not any(self.bus.inboxes.values()):
                return
            await self.advance()

    async def advance(self):
        """One tick: deliver mail, wake whoever has mail, run them concurrently. Returns whether anyone ran."""
        self.tick += 1
        self.bus.deliver()
        for agent in self.agents:
            agent.check_pending(self.tick)
        active = [p for p in [*self.humans, *self.agents] if self.bus.inboxes[p.name]]
        with self.tracer.start_as_current_span("tick") as span:
            span.set_attribute("tick", self.tick)
            await asyncio.gather(*(p.step(self.tick) for p in active))
        return bool(active)
