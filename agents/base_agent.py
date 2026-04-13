"""Base Agent: Abstract base class for all agents in the system."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    """Message passed between agents via the message bus."""
    sender: str
    receiver: str
    msg_type: str
    payload: dict[str, Any]
    timestamp: int = 0


class MessageBus:
    """Simple message bus for inter-agent communication."""

    def __init__(self):
        self._messages: list[Message] = []
        self._step = 0

    def send(self, sender: str, receiver: str, msg_type: str, payload: dict[str, Any]):
        msg = Message(sender=sender, receiver=receiver, msg_type=msg_type,
                      payload=payload, timestamp=self._step)
        self._messages.append(msg)

    def receive(self, receiver: str, msg_type: str | None = None) -> list[Message]:
        """Get all messages for a receiver, optionally filtered by type."""
        msgs = [m for m in self._messages if m.receiver == receiver]
        if msg_type:
            msgs = [m for m in msgs if m.msg_type == msg_type]
        return msgs

    def get_latest(self, receiver: str, msg_type: str | None = None) -> Message | None:
        msgs = self.receive(receiver, msg_type)
        return msgs[-1] if msgs else None

    def tick(self):
        self._step += 1

    def clear(self):
        self._messages.clear()
        self._step = 0

    @property
    def step(self) -> int:
        return self._step


class BaseAgent(ABC):
    """Abstract base class for all agents."""

    def __init__(self, name: str, message_bus: MessageBus):
        self.name = name
        self.bus = message_bus
        self.memory: list[dict[str, Any]] = []

    @abstractmethod
    def act(self, **kwargs) -> dict[str, Any]:
        """Perform the agent's primary action."""
        ...

    def send_message(self, receiver: str, msg_type: str, payload: dict[str, Any]):
        self.bus.send(self.name, receiver, msg_type, payload)

    def receive_messages(self, msg_type: str | None = None) -> list[Message]:
        return self.bus.receive(self.name, msg_type)

    def remember(self, entry: dict[str, Any]):
        self.memory.append(entry)

    def reset(self):
        self.memory.clear()
