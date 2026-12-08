from typing import Literal

from pydantic import BaseModel

Intent = Literal["question", "answer"]


class Envelope(BaseModel):
    """One message on the bus. Humans use `text`; agents talk to each other with `intent` + `payload`."""
    id: int  # = trajectory event id, so causality links point at real events
    sender: str
    recipient: str
    tick: int
    text: str | None = None
    intent: Intent | Literal["notice"] | None = None
    reply_to: int | None = None
    payload: dict | None = None

    def render(self) -> str:
        return self.model_dump_json(exclude_none=True, exclude={"recipient", "tick"})
