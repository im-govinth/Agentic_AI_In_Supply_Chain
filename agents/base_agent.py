"""
base_agent.py  —  SupplyMind AI v3
6-step agentic loop with partial observability and bidirectional messaging.
"""

from abc import ABC, abstractmethod
from datetime import datetime


class BaseAgent(ABC):

    def __init__(self, name: str):
        self.name          = name
        self.goal          = ""
        self.memory        = []
        self.inbox         = []
        self.outbox        = []
        self.current_state = {}
        self.last_action   = None
        self.confidence    = 1.0
        self.cycle         = 1

    # Step 1 — Perceive (partial / bounded view)
    @abstractmethod
    def perceive(self, **kwargs) -> dict:
        pass

    # Step 2 — Store
    def store(self, obs: dict):
        self.memory.append({
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "cycle":     self.cycle,
            "obs":       obs,
        })
        self.memory = self.memory[-20:]

    # Step 3 — Deliberate
    @abstractmethod
    def deliberate(self) -> dict:
        pass

    # Step 4 — Communicate
    def send(self, to: "BaseAgent", content: dict):
        envelope = {"from": self.name, "to": to.name,
                    "cycle": self.cycle, "content": content}
        to.inbox.append(envelope)
        self.outbox.append(envelope)
        nl = content.get("natural_language", str(content))
        print(f"  📨 [{self.name}] → [{to.name}]: {str(nl)[:90]}")

    def read_inbox(self) -> list:
        msgs, self.inbox = self.inbox.copy(), []
        return msgs

    # Step 5 — Negotiate
    def negotiate(self, proposal: dict, messages: list) -> dict:
        """Default: accept proposal as-is. Subclasses override for LLM negotiation."""
        return proposal

    # Step 6 — Act
    @abstractmethod
    def act(self, decision: dict) -> dict:
        pass

    # Full loop
    def run(self, **kwargs) -> dict:
        print(f"\n{'─'*52}")
        print(f"🤖  {self.name}  (cycle {self.cycle})")
        print(f"{'─'*52}")

        obs      = self.perceive(**kwargs)
        self.store(obs)
        proposal = self.deliberate()
        msgs     = self.read_inbox()
        if msgs:
            for m in msgs:
                print(f"  📬 [{self.name}] inbox from [{m['from']}]")
        final        = self.negotiate(proposal, msgs)
        result       = self.act(final)
        self.last_action = result
        return result
