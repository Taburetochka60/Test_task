import json
import os
from typing import Any
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def openai_llm():
    from langchain_openai import ChatOpenAI

    # No temperature/seed: reasoning models reject them. Outcome determinism comes from code-made choices
    # (rank_options, recommend_gear, book_slot and finish validation), not from sampling settings.
    return ChatOpenAI(model=os.getenv("PICOS_MODEL", "gpt-6-luna"), max_retries=2, timeout=90)


class _Offline(BaseChatModel):
    """Base for offline chat models: tools are bound by the agent, so binding is a no-op here."""

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self.respond(messages))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # no executor thread: concurrent agents then log in the same order on every run
        return self._generate(messages)


class ScriptedChatModel(_Offline):
    """Deterministic stand-in for the LLM (no key, no network): a role policy picks the next tool calls."""
    policy: Callable

    @property
    def _llm_type(self):
        return "scripted"

    def respond(self, messages):
        return self.policy(messages)


class ReplayChatModel(_Offline):
    """Replays the LLM responses recorded in a trajectory, in order."""
    responses: list[Any]

    @property
    def _llm_type(self):
        return "replay"

    def respond(self, messages):
        if not self.responses:
            raise RuntimeError("replay exhausted: the run diverged from the recording")
        recorded = self.responses.pop(0)
        return AIMessage(content=recorded["content"], tool_calls=recorded["tool_calls"])


# Helpers for scripted policies: read the agent's own history.

def reply(messages, *calls, text=""):
    """AIMessage with tool calls given as (name, args) pairs; no calls ends the agent's step."""
    return AIMessage(content=text, tool_calls=[
        {"name": name, "args": args, "id": f"call_{len(messages)}_{i}", "type": "tool_call"}
        for i, (name, args) in enumerate(calls)])


def mails(messages):
    return [json.loads(m.content) for m in messages if isinstance(m, HumanMessage)]


def result(messages, name):
    """Parsed output of the latest call to tool `name`."""
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and message.name == name:
            return json.loads(message.content)
    return None


def sent(messages, name):
    """Args of every call this agent made to tool `name`."""
    return [call["args"] for m in messages if isinstance(m, AIMessage) for call in m.tool_calls if call["name"] == name]
