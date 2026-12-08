from dataclasses import dataclass, field


@dataclass
class Memory:
    """Private state of one agent. Nothing here is shared; data moves between agents only as messages."""
    messages: list = field(default_factory=list)  # LangChain chat history
    received: list = field(default_factory=list)  # Envelopes from the other agent
    facts: dict = field(default_factory=dict)     # tool outputs other tools rely on (e.g. fetched forecast)
    pending: dict = field(default_factory=dict)   # sent message id -> (tick sent, intent, payload) awaiting reply
    unanswered: int = 0                           # messages from the human since the agent's last reply
    replies: int = 0                              # messages sent to the human

    def answers(self, topic):
        """Payloads of the partner's answers on a topic, oldest first."""
        return [m.payload for m in self.received if m.intent == "answer" and (m.payload or {}).get("topic") == topic]
