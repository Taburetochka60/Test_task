class SimulatedHuman:
    """Scripted human: answers only questions, by keyword rules. No LLM, so humans add no nondeterminism."""

    def __init__(self, name, profile, bus):
        self.name = name
        self.agent = "Agent " + name[-1]
        self.profile = profile
        self.bus = bus

    async def step(self, tick):
        for mail in self.bus.take(self.name):
            text = (mail.text or "").lower()
            if "?" not in text:
                continue
            reply = next((rule.say for rule in self.profile.replies if rule.when.lower() in text),
                         self.profile.default_reply)
            self.bus.send(self.name, self.agent, tick, caused_by=mail.id, text=reply, reply_to=mail.id)
