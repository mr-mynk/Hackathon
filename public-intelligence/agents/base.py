"""
Base agent class — defines the interface all domain agents implement.
"""

from abc import ABC, abstractmethod
from sqlalchemy.orm import Session


class BaseAgent(ABC):
    """Every domain agent must implement `handle`."""

    name: str = "base"
    description: str = ""
    # Keywords used by the orchestrator for routing
    keywords: list[str] = []

    @abstractmethod
    async def handle(self, query: str, region: str, db: Session, language: str = "en") -> dict:
        """
        Process a user query and return a structured response dict:
        {
            "answer": str,
            "sources": [str, ...],
            "predictions": dict | None,
            "alerts": [dict, ...],
        }
        """
        ...
