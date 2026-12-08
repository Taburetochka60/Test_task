class Recorder:
    """Append-only event log. Every event can point at the event that caused it (`caused_by`)."""

    def __init__(self):
        self.events = []

    def log(self, tick, actor, type, caused_by=None, **data) -> int:
        event_id = len(self.events) + 1
        self.events.append({"id": event_id, "tick": tick, "actor": actor, "type": type,
                            "caused_by": caused_by, **data})
        return event_id
