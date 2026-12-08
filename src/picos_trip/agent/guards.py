import json


class Guards:
    """Cheap brakes against runaway agents: a tool-call budget and identical-call loop detection."""

    def __init__(self, max_tool_calls=40, max_repeats=3):
        self.max_tool_calls = max_tool_calls
        self.max_repeats = max_repeats
        self.calls = []

    def check(self, name, args):
        key = (name, json.dumps(args, sort_keys=True, default=str))
        self.calls.append(key)
        if len(self.calls) > self.max_tool_calls:
            return f"tool call budget of {self.max_tool_calls} exhausted; finish or stop"
        if self.calls[-self.max_repeats:] == [key] * self.max_repeats:
            return f"{name} called {self.max_repeats} times with identical arguments; change approach"
        return None
