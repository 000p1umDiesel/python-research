"""Specialized agent configs — port of internal/agent/specializations.go.

Keywords, expertise and system-prompt files are copied 1:1 from the Go specs.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .base import BaseAgent

# AgentType values (port of agent.go AgentType constants)
AGENT_TECH = "tech"
AGENT_MARKET = "market"
AGENT_REGULATORY = "regulatory"
AGENT_TRENDS = "trends"

# Канонический список ключей агентов: по нему планировщик проверяет своё поле
# ``agents``, а координатор отбирает исполнителей.
AGENT_TYPES = (AGENT_TECH, AGENT_MARKET, AGENT_REGULATORY, AGENT_TRENDS)


_SPECS: Dict[str, dict] = {
    AGENT_TECH: {
        "name": "tech-specialist",
        "keywords": [
            "API", "integrat", "security", "blockchain", "infrastructure",
            "протокол", "интеграц",
        ],
        "expertise": [
            "API design and integration",
            "security architecture",
            "blockchain technology",
            "infrastructure planning",
            "protocol implementation",
        ],
        "prompt_file": "agent_tech_system.md",
    },
    AGENT_MARKET: {
        "name": "market-analyst",
        "keywords": [
            "market", "revenue", "valuation", "competitors", "growth",
            "investment", "funding", "рынк", "выручк", "конкурент",
        ],
        "expertise": [
            "market size analysis",
            "competitive landscape",
            "M&A activity",
            "investment trends",
            "revenue forecasting",
        ],
        "prompt_file": "agent_market_system.md",
    },
    AGENT_REGULATORY: {
        "name": "regulatory-expert",
        "keywords": [
            "regulation", "compliance", "license", "law", "legal", "GDPR", "PSD2",
            "ЦБ", "закон", "лицензия",
        ],
        "expertise": [
            "regulatory compliance",
            "licensing requirements",
            "legal frameworks",
            "GDPR and data protection",
            "PSD2 and open banking",
            "Central Bank regulations",
        ],
        "prompt_file": "agent_regulatory_system.md",
    },
    AGENT_TRENDS: {
        "name": "trends-analyst",
        "keywords": [
            "trend", "startup", "innovation", "future", "emerging",
            "AI", "machine learning", "тренд", "стартап",
        ],
        "expertise": [
            "startup ecosystem",
            "innovation trends",
            "emerging technologies",
            "AI and machine learning",
            "future of fintech",
        ],
        "prompt_file": "agent_trends_system.md",
    },
}


def agent_catalog() -> List[dict]:
    """Каталог агентов для промпта планировщика: ключ + чем занимается."""
    return [
        {"Key": key, "Name": _SPECS[key]["name"],
         "Expertise": ", ".join(_SPECS[key]["expertise"])}
        for key in AGENT_TYPES
    ]


def new_agent(agent_type: str, llm_client) -> Optional[BaseAgent]:
    spec = _SPECS.get(agent_type)
    if spec is None:
        return None
    # Системный промпт НЕ рендерится здесь: правила отчёта зависят от плана запроса,
    # а агенты создаются один раз на запуск. Рендерит сам агент, на каждый запрос.
    return BaseAgent(
        key=agent_type,
        name=spec["name"],
        expertise=spec["expertise"],
        keywords=spec["keywords"],
        prompt_file=spec["prompt_file"],
        llm_client=llm_client,
    )


def new_all_agents(llm_client) -> List[BaseAgent]:
    """Port of registry.go NewAllAgents (order: market, regulatory, tech, trends)."""
    return [
        new_agent(AGENT_MARKET, llm_client),
        new_agent(AGENT_REGULATORY, llm_client),
        new_agent(AGENT_TECH, llm_client),
        new_agent(AGENT_TRENDS, llm_client),
    ]
