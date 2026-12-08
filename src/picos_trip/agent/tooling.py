import asyncio
from dataclasses import dataclass
from time import monotonic
from typing import Any
from collections.abc import Callable

import httpx
from pydantic import ValidationError


class TransientError(Exception):
    """A failure worth retrying (timeouts, 5xx, injected faults)."""


@dataclass
class ToolContext:
    """What an action may touch. Injected by the runtime, never visible to the LLM."""
    agent: str
    human: str
    world: Any
    bus: Any
    recorder: Any
    faults: Any
    memory: Any
    finish: Callable
    tracer: Any
    tick: int = 0
    cause: int | None = None
    for_partner: str | None = None  # set while a step only serves the other agent's question


@dataclass(frozen=True)
class ActionPolicy:
    timeout: float = 10.0
    retries: int = 0
    fault_key: str | None = None
    ends_step: bool = False  # the agent yields after this action (e.g. wait)


def action(timeout=10.0, retries=0, fault_key=None, ends_step=False):
    """Mark a coroutine as an agent action and attach its reliability policy."""
    def mark(fn):
        fn.policy = ActionPolicy(timeout, retries, fault_key, ends_step)
        return fn
    return mark


async def execute(tool, policy, args, ctx):
    """Validate → inject fault → timeout → retry with backoff. Errors come back as data, never as exceptions."""
    attempts = policy.retries + 1
    for attempt in range(1, attempts + 1):
        started = monotonic()
        with ctx.tracer.start_as_current_span(f"tool.{tool.name}") as span:
            span.set_attributes({"agent": ctx.agent, "attempt": attempt})
            try:
                fault = policy.fault_key and ctx.faults.fail(policy.fault_key)
                if fault:
                    ctx.recorder.log(ctx.tick, "runtime", "fault", ctx.cause, target=tool.name, kind=fault.kind)
                    raise TransientError(f"injected {fault.kind}")
                result = await asyncio.wait_for(tool.ainvoke({**args, "ctx": ctx}), policy.timeout)
            except (TransientError, TimeoutError, httpx.TransportError) as error:
                retry = attempt < attempts
                log(ctx, tool, args, started, attempt, "retry" if retry else "error", error=describe(error))
                if retry:
                    await asyncio.sleep(0.05 * 2 ** attempt)
                    continue
                return {"error": f"{describe(error)} (gave up after {attempts} attempts)"}
            except (ValidationError, ValueError, KeyError, httpx.HTTPStatusError) as error:
                log(ctx, tool, args, started, attempt, "error", error=describe(error))
                return {"error": describe(error)}
        if ctx.for_partner and isinstance(result, dict):
            # a live run once offered its own human the ranking it had just made for the other agent's hiker
            result = {**result, "computed_for": ctx.for_partner}
        log(ctx, tool, args, started, attempt, "ok", result=result)
        return result


def describe(error):
    return f"{type(error).__name__}: {error}".strip(": ")


def log(ctx, tool, args, started, attempt, status, **data):
    ctx.recorder.log(ctx.tick, ctx.agent, "tool_call", ctx.cause, name=tool.name, args=args, status=status,
                     attempt=attempt, latency_ms=round((monotonic() - started) * 1000), **data)
