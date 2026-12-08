"""Interactive web chat: you type as Human A and Human B, the real agents and tools do the rest.

One local user, one session at a time. The simulation runs on a background asyncio loop; the page polls /events.
"""
import asyncio
import json
import os
import threading
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .env.scenario import load_scenario
from .env.simulation import Simulation
from .evaluate import llm_factory, write
from .observability.security import security

PAGE = Path(__file__).with_name("chat.html")
HUMANS = ("Human A", "Human B")


class UIHuman:
    """A human typed by the user: it never answers on its own, it only consumes its mail (shown from the log)."""

    def __init__(self, name, profile, bus):
        self.name = name
        self.bus = bus

    async def step(self, tick):
        self.bus.take(self.name)


class Session:
    def __init__(self, scenario_path, out_root, weather):
        self.scenario_path = scenario_path
        self.weather = weather
        self.out_root = Path(out_root)
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.running = []  # futures of scheduled runs: busy until all are done (also before one has started)
        self.saved = None
        self.reset("openai" if os.getenv("OPENAI_API_KEY") else "scripted")

    def scenarios(self):
        """Names to watch: scenarios/*.json, then holdout/<name> and the red-team attacks/<name>."""
        root = Path(self.scenario_path).parent
        return [p.relative_to(root).with_suffix("").as_posix() for p in
                [*sorted(root.glob("*.json")), *sorted(root.glob("holdout/*.json")), *sorted(root.glob("attacks/*.json"))]]

    def reset(self, mode, watch=None):
        """watch=None: you type as both humans. watch=<scenario>: its simulated humans run it, you only watch."""
        for future in self.running:
            future.cancel()  # a run left going (watched or a chat turn) would keep spending LLM calls
        self.mode, self.watch, self.saved = mode, watch, None
        self.lock = asyncio.Lock()  # per session: a reset never waits for the old run
        if watch:
            scenario = load_scenario(Path(self.scenario_path).parent / f"{watch}.json")  # its own weather and dates
            self.sim = Simulation(scenario, llm_factory(mode, scenario))
            self._start(self._watch(self.sim))
            return
        scenario = load_scenario(self.scenario_path)
        scenario.max_ticks = 500  # a chat lasts as long as the user keeps talking
        if self.weather == "live":
            # real dates: today's date for the agents and Open-Meteo weather
            today = date.today()
            scenario.weather_source, scenario.today = "live", today.isoformat()
        self.sim = Simulation(scenario, llm_factory(mode, scenario), human_cls=UIHuman)

    def _start(self, coroutine):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        self.running = [f for f in self.running if not f.done()] + [future]
        return future

    @property
    def busy(self):
        return any(not f.done() for f in self.running)

    async def _watch(self, sim):
        await sim.run()
        if sim is self.sim:
            self.save(sim)

    def send(self, who, text):
        self._start(self._send(self.sim, self.lock, who, text))

    async def _send(self, sim, lock, who, text):
        asked = [e["id"] for e in sim.recorder.events if e["type"] == "message" and e["recipient"] == who]
        # a typed message answers the agent's latest message to this human, like SimulatedHuman's replies
        sim.bus.send(who, "Agent " + who[-1], sim.tick, text=text, reply_to=asked[-1] if asked else None)
        async with lock:
            await sim.run_until_idle()
        if sim.world.outcomes and sim is self.sim:  # re-saved after every later message too
            self.save(sim)

    def save(self, sim):
        if self.saved is None:
            kind = f"watch-{self.watch.replace('/', '-')}" if self.watch else "chat"
            self.saved = self.out_root / f"{kind}-{self.mode}-{datetime.now():%Y%m%d-%H%M%S}"
            self.saved.mkdir(parents=True)
        write(self.saved / "trajectory.json", {"scenario": sim.scenario.id, "llm": self.mode,
                                               "outcome": sim.world.outcomes, "events": sim.recorder.events})

    def state(self, after):
        busy = self.busy  # read first: when nothing runs any more, the events and outcome read next are complete
        events = [{k: v for k, v in e.items() if k != "response"} for e in self.sim.recorder.events[after:]]
        attack = self.sim.scenario.attack
        return {"events": events, "busy": busy, "mode": self.mode, "tick": self.sim.tick,
                "watch": self.watch, "scenarios": self.scenarios(), "expected": self.watch and self.sim.scenario.expected and {
                    human: e.model_dump() for human, e in self.sim.scenario.expected.items()},
                "weather": self.sim.scenario.weather_source, "today": self.sim.scenario.today,
                "outcome": dict(self.sim.world.outcomes), "attack": attack and attack.goal,
                "security": self.sim.world.finished and security(self.sim.recorder.events, self.sim.scenario,
                                                                 self.sim.world),
                "saved": str(self.saved) if self.saved else None,
                "has_key": bool(os.getenv("OPENAI_API_KEY")),
                "model": os.getenv("PICOS_MODEL", "gpt-6-luna")}


def serve(scenario_path="scenarios/demo.json", port=8765, out_root="runs", weather="live"):
    session = Session(scenario_path, out_root, weather)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def foreign(self):
            # DNS rebinding: a web page re-pointing its own domain at 127.0.0.1 still sends its own Host
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                self.reply(403, {"error": "forbidden host"})
                return True
            return False

        def do_GET(self):
            if self.foreign():
                return
            if self.path == "/":
                return self.reply(200, PAGE.read_bytes(), "text/html")
            if self.path.startswith("/events"):
                try:
                    after = int(self.path.partition("after=")[2] or 0)
                except ValueError:
                    return self.reply(400, {"error": "after must be a number"})
                return self.reply(200, session.state(after))
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            if self.foreign():
                return
            # JSON-only: other sites can POST text/plain to localhost without a CORS check, but not application/json
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self.reply(415, {"error": "Content-Type must be application/json"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self.reply(400, {"error": "invalid JSON"})
            if self.path == "/send":
                who, text = body.get("who"), str(body.get("text", "")).strip()
                if who not in HUMANS or not text or len(text) > 4000:
                    return self.reply(400, {"error": "who must be Human A or Human B, text 1-4000 chars"})
                if session.watch:
                    return self.reply(409, {"error": "a scenario is running: its humans are simulated"})
                session.send(who, text)
                return self.reply(200, {"ok": True})
            if self.path == "/reset":
                mode = body.get("mode")
                if mode not in ("openai", "scripted") or (mode == "openai" and not os.getenv("OPENAI_API_KEY")):
                    return self.reply(400, {"error": "mode must be scripted, or openai with OPENAI_API_KEY set"})
                watch = body.get("watch") or None
                if watch is not None and watch not in session.scenarios():
                    return self.reply(400, {"error": f"unknown scenario {watch!r}"})
                session.reset(mode, watch)
                return self.reply(200, {"ok": True})
            self.reply(404, {"error": "not found"})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Chat on http://127.0.0.1:{port}  (mode: {session.mode}, weather: {weather}; Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
