import json
from time import monotonic

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, MessagesState, StateGraph

from .guards import Guards
from .tooling import execute


def settles(reply, message_id, sent):
    """Whether a partner message answers a pending one; matched by kind too, since the LLM may omit reply_to."""
    payload = sent[2]
    if reply.reply_to is not None:
        return reply.reply_to == message_id
    return reply.intent == "answer" and (reply.payload or {}).get("topic") == (payload or {}).get("topic")


class Agent:
    """One generic agent. Everything role-specific comes in through `instructions` and `actions`.

    Each `step` is a LangGraph ReAct loop (llm → tools → llm …) over the agent's private history. The step ends
    when the LLM answers without tool calls or calls a step-ending action (`wait`, `finish`), or hits the per-step
    LLM budget.
    """

    def __init__(self, ctx, instructions, actions, llm, max_llm_calls=8):
        self.ctx = ctx
        self.name = ctx.agent
        self.instructions = instructions
        self.max_llm_calls = max_llm_calls
        self.tools = {fn.__name__: StructuredTool.from_function(coroutine=fn, parse_docstring=True,
                                                                error_on_invalid_docstring=False)
                      for fn in actions}
        self.policies = {fn.__name__: fn.policy for fn in actions}
        self.llm = llm.bind_tools(list(self.tools.values()))
        self.llm_calls = 0
        graph = StateGraph(MessagesState)
        graph.add_node("llm", self.call_llm)
        graph.add_node("tools", self.run_tools)
        graph.add_edge(START, "llm")
        graph.add_conditional_edges("llm", self.after_llm)
        graph.add_conditional_edges("tools", self.after_tools)
        self.graph = graph.compile()

    async def step(self, tick):
        ctx, memory = self.ctx, self.ctx.memory
        mail = ctx.bus.take(self.name)
        ctx.tick, ctx.cause = tick, mail[-1].id
        asked = [e for e in mail if e.sender.startswith("Agent") and e.intent == "question"]
        ctx.for_partner = (f"{asked[-1].sender}'s question #{asked[-1].id}: use this only in your answer to it, "
                           "never as your own human's options") if asked and not any(
            e.sender == ctx.human for e in mail) else None
        for envelope in mail:
            if envelope.sender.startswith("Agent"):
                for message_id in [i for i, sent in memory.pending.items() if settles(envelope, i, sent)]:
                    del memory.pending[message_id]
                memory.received.append(envelope)
            elif envelope.sender == ctx.human:
                memory.unanswered += 1
            memory.messages.append(HumanMessage(content=envelope.render()))
        self.llm_calls = 0
        self.yielded = False
        self.guards = Guards()  # brakes are per step: a long chat must not exhaust a lifetime budget
        with ctx.tracer.start_as_current_span("agent.step") as span:
            span.set_attribute("agent", self.name)
            try:
                # save after every node, so a failure mid-step keeps the tool calls that already happened
                config = {"run_name": f"{self.name} · tick {tick}", "tags": [self.name],
                          "metadata": {"tick": tick, "caused_by": ctx.cause}}  # how the step shows in LangSmith
                async for state in self.graph.astream({"messages": memory.messages}, config, stream_mode="values"):
                    memory.messages = state["messages"]
            except Exception as error:  # provider outage etc.: history up to the failure is kept, the run goes on
                ctx.recorder.log(tick, self.name, "llm_error", ctx.cause, error=f"{type(error).__name__}: {error}")

    def check_pending(self, tick):
        """Wake the agent with a runtime notice if its partner has not answered in time."""
        timeout = self.ctx.world.scenario.reply_timeout_ticks
        for message_id, (sent_at, intent, payload) in list(self.ctx.memory.pending.items()):
            if tick - sent_at >= timeout:
                del self.ctx.memory.pending[message_id]
                self.ctx.bus.notify(self.name, tick, message_id, {
                    "notice": "no_reply", "waiting_for": message_id, "ticks": tick - sent_at,
                    "original": {"intent": intent, "payload": payload}})

    async def call_llm(self, state):
        self.llm_calls += 1
        started = monotonic()
        with self.ctx.tracer.start_as_current_span("llm.call") as span:
            response = await self.llm.ainvoke([SystemMessage(self.instructions), *state["messages"]])
            usage = response.usage_metadata or {}
            span.set_attributes({"input_tokens": usage.get("input_tokens", 0),
                                 "output_tokens": usage.get("output_tokens", 0),
                                 "tool_calls": [c["name"] for c in response.tool_calls]})
        self.ctx.recorder.log(self.ctx.tick, self.name, "llm_call", self.ctx.cause,
                              latency_ms=round((monotonic() - started) * 1000),
                              input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
                              response={"content": response.content, "tool_calls": response.tool_calls})
        return {"messages": [response]}

    async def run_tools(self, state):
        outputs = []
        for call in state["messages"][-1].tool_calls:  # every call gets a ToolMessage, as providers require
            name, args = call["name"], call["args"]
            problem = (f"unknown tool {name}; available: {sorted(self.tools)}" if name not in self.tools
                       else self.guards.check(name, args))
            if problem:
                self.ctx.recorder.log(self.ctx.tick, self.name, "guard", self.ctx.cause, name=name, reason=problem)
                result = {"error": problem}
            else:
                result = await execute(self.tools[name], self.policies[name], args, self.ctx)
                self.yielded |= self.policies[name].ends_step and "error" not in result
            outputs.append(ToolMessage(content=json.dumps(result, ensure_ascii=False, default=str),
                                       tool_call_id=call["id"], name=name))
        return {"messages": outputs}

    # async edges: LangGraph runs sync ones in a thread pool, which makes concurrent agents log in random order
    async def after_llm(self, state):
        return "tools" if state["messages"][-1].tool_calls else END

    async def after_tools(self, state):
        if self.yielded:  # wait/finish; not world.finished, so agents still work in a chat after the plan
            return END
        if self.llm_calls >= self.max_llm_calls:
            self.ctx.recorder.log(self.ctx.tick, self.name, "guard", self.ctx.cause,
                                  reason=f"step budget of {self.max_llm_calls} LLM calls reached")
            return END
        return "llm"
