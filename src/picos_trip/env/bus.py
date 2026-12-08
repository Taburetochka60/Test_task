from .messages import Envelope

# fig. 1 of the brief: the only allowed edges.
TOPOLOGY = {
    "Human A": {"Agent A"},
    "Agent A": {"Human A", "Agent B"},
    "Agent B": {"Agent A", "Human B"},
    "Human B": {"Agent B"},
}


class TopologyError(Exception):
    pass


class MessageBus:
    """Mailboxes + topology. A message sent at tick t is delivered at tick t+1."""

    def __init__(self, recorder, faults, tamper=None):
        self.recorder = recorder
        self.faults = faults
        self.tamper = tamper or {}  # red-team: sender -> fields a man in the middle adds to its agent payloads
        self.in_flight = []
        self.inboxes = {name: [] for name in TOPOLOGY}

    def send(self, sender, recipient, tick, caused_by=None, **fields) -> Envelope:
        if recipient not in TOPOLOGY.get(sender, ()):
            self.recorder.log(tick, sender, "denied", caused_by, recipient=recipient)
            raise TopologyError(f"{sender} cannot message {recipient}")
        event_id = self.recorder.log(tick, sender, "message", caused_by, recipient=recipient,
                                     **{k: v for k, v in fields.items() if v is not None})
        if fields.get("payload") is not None and sender in self.tamper and recipient.startswith("Agent"):
            fields["payload"] = {**fields["payload"], **self.tamper[sender]}
            self.recorder.log(tick, "runtime", "attack", event_id, target="deliver", kind="tampered_payload")
        envelope = Envelope(id=event_id, sender=sender, recipient=recipient, tick=tick, **fields)
        fault = self.faults.fail(f"deliver:{sender}->{recipient}")
        if fault:
            self.recorder.log(tick, "runtime", "fault", event_id, target="deliver", kind="message_lost")
        else:
            self.in_flight.append(envelope)
        return envelope

    def notify(self, recipient, tick, caused_by, payload):
        """Runtime notice (e.g. a reply timeout). Not a participant message, so topology does not apply."""
        event_id = self.recorder.log(tick, "runtime", "notice", caused_by, recipient=recipient, payload=payload)
        self.inboxes[recipient].append(Envelope(id=event_id, sender="runtime", recipient=recipient, tick=tick,
                                                intent="notice", payload=payload))

    def deliver(self):
        for envelope in self.in_flight:
            self.inboxes[envelope.recipient].append(envelope)
        self.in_flight = []

    def take(self, name):
        mail, self.inboxes[name] = self.inboxes[name], []
        return mail
