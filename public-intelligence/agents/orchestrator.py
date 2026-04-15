"""
Query orchestrator — routes incoming natural-language queries
to the most appropriate domain agent based on keyword matching
and intent classification.
"""

from sqlalchemy.orm import Session

from agents.agriculture import AgricultureAgent
from agents.disaster import DisasterAgent

# Registry of available agents
AGENTS = [
    AgricultureAgent(),
    DisasterAgent(),
]

# General-purpose fallback uses the agriculture agent (most common domain)
DEFAULT_AGENT = AGENTS[0]


def classify_query(query: str) -> str:
    """
    Simple keyword-based routing.
    Returns the agent name with the highest keyword overlap.
    More sophisticated: could use an LLM classifier or embedding similarity.
    """
    query_lower = query.lower()
    scores = {}
    for agent in AGENTS:
        score = sum(1 for kw in agent.keywords if kw in query_lower)
        scores[agent.name] = score

    if max(scores.values()) == 0:
        return DEFAULT_AGENT.name

    return max(scores, key=scores.get)


def get_agent(name: str):
    """Retrieve an agent instance by name."""
    for agent in AGENTS:
        if agent.name == name:
            return agent
    return DEFAULT_AGENT


async def route_query(query: str, region: str, db: Session, language: str = "en") -> dict:
    """
    Main entry point: classify → route → execute → return response.
    For non-English queries, translates to English for routing, then
    delegates to the agent which handles the full translation pipeline.
    """
    # Translate query to English for keyword-based routing
    routing_query = query
    if language != "en":
        from services.translation import translate_text, is_supported
        if is_supported(language):
            routing_query = await translate_text(query, language, "en")

    agent_name = classify_query(routing_query)
    agent = get_agent(agent_name)
    result = await agent.handle(query, region, db, language)
    result["agent_used"] = agent_name
    return result
