"""Coordinator — port of internal/agent/coordinator.go.

Orchestrates specialist agents: select (keyword routing or LLM planner) → run
(parallel or serial, each with a mandate) → synthesize into one answer.

Go goroutines + sync.WaitGroup are replaced by a ThreadPoolExecutor (agent work is
blocking LLM I/O, so threads give the same concurrency semantics: failures are logged
and skipped).
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import List, Optional

from ..config import env_bool
from ..models import StrategyType
from .base import AgentRequest, AgentResponse, BaseAgent, extract_json_object

logger = logging.getLogger("core.coordinator")

MIN_CONFIDENCE = 0.3


class NoAgentResponsesError(Exception):
    """No agent produced a response (port of ErrNoAgentResponses)."""


@dataclass
class CoordinatorResponse:
    final_answer: str
    agent_responses: List[AgentResponse] = field(default_factory=list)
    agents_used: List[str] = field(default_factory=list)
    processing_time: float = 0.0


# --------------------------------------------------------------------------- #
# Feature flags (runtime env — 1:1 with Go)
# --------------------------------------------------------------------------- #

def _planner_enabled() -> bool:
    return env_bool("AGENT_PLANNER_ENABLED", False)


def _mandates_enabled() -> bool:
    # Go default is ON (empty value == true).
    return env_bool("AGENT_MANDATES_ENABLED", True)


def _serial_agents_enabled() -> bool:
    return env_bool("AGENT_SERIAL_EXECUTION", False)


def _agent_delay() -> float:
    import os
    raw = (os.getenv("AGENT_REQUEST_DELAY_SECONDS") or "").strip()
    if not raw:
        return 0.0
    try:
        seconds = float(raw)
    except ValueError:
        return 0.0
    return seconds if seconds > 0 else 0.0


class Coordinator:
    def __init__(self, agents: List[BaseAgent], llm_client) -> None:
        self._agents = agents
        self._llm = llm_client
        self._min_confidence = MIN_CONFIDENCE

    def process(self, req: AgentRequest) -> CoordinatorResponse:
        start = time.monotonic()
        req.validate()

        max_agents = self._max_agents_for(req.strategy)
        # состав агентов задаёт план запроса; пустой список — старый keyword-роутинг
        selected = self._agents_from_plan(req.agents, max_agents)
        if not selected:
            selected = self._select_agents(req.question, max_agents)
        if not req.agents and _planner_enabled():
            try:
                planned = self._plan_agents(req, max_agents)
                if planned:
                    selected = planned
            except Exception as exc:  # noqa: BLE001
                logger.warning("planner failed, using keyword routing: %s", exc)

        logger.info("Selected agents: count=%d strategy=%s",
                    len(selected), req.strategy.type if req.strategy else "")

        responses = self._run(selected, req)
        if not responses:
            raise NoAgentResponsesError("no agent responses received")

        names = [r.agent_name for r in responses]

        # quick strategy / single response: don't synthesize, just take the answer
        if len(responses) == 1:
            answer = responses[0].content
        else:
            answer = self._synthesize(responses, req.question, req.brief_rules)

        return CoordinatorResponse(
            final_answer=answer,
            agent_responses=responses,
            agents_used=names,
            processing_time=time.monotonic() - start,
        )

    # --- selection --------------------------------------------------------- #

    def _select_agents(self, question: str, max_agents: int) -> List[BaseAgent]:
        if not self._agents:
            return []
        scored = [(a, a.can_handle(question)) for a in self._agents]
        scored.sort(key=lambda t: t[1], reverse=True)

        result = [a for a, score in scored if score >= self._min_confidence]
        if not result:  # fallback: take all
            result = [a for a, _ in scored]
        return result[:max_agents]

    def _agents_from_plan(self, keys: List[str], max_agents: int) -> List[BaseAgent]:
        """Отобрать агентов по ключам из плана, в порядке плана."""
        if not keys:
            return []
        by_key = {a.key(): a for a in self._agents if a is not None}
        selected = []
        for key in keys:
            agent = by_key.get(key)
            if agent is not None and agent not in selected:
                selected.append(agent)
        return selected[:max_agents]

    def _plan_agents(self, req: AgentRequest, max_agents: int) -> List[BaseAgent]:
        if self._llm is None:
            raise ValueError("planner llm is nil")

        by_name = {a.name(): a for a in self._agents}
        available = ", ".join(by_name.keys())

        system = "You are a cheap routing planner. Return JSON only."
        user = (
            f"Question: {req.question}\n"
            f"Available agents: {available}\n"
            f'Return up to {max_agents} subtasks as JSON: '
            '{"subtasks":[{"agent":"agent-name","objective":"what to verify",'
            '"search_hints":["query hint"]}]}'
        )

        raw = self._llm.complete_with_system(system, user)
        parsed = json.loads(extract_json_object(raw))

        selected: List[BaseAgent] = []
        seen = set()
        for subtask in parsed.get("subtasks", []):
            name = subtask.get("agent")
            if name in seen or name not in by_name:
                continue
            selected.append(by_name[name])
            seen.add(name)
            if len(selected) >= max_agents:
                break
        if not selected:
            raise ValueError("planner returned no known agents")
        return selected

    # --- execution --------------------------------------------------------- #

    def _run(self, agents: List[BaseAgent], req: AgentRequest) -> List[AgentResponse]:
        if not agents:
            return []
        if _serial_agents_enabled():
            return self._run_serial(agents, req)
        return self._run_parallel(agents, req)

    def _run_parallel(self, agents: List[BaseAgent], req: AgentRequest) -> List[AgentResponse]:
        def work(agent: BaseAgent) -> Optional[AgentResponse]:
            agent_req = self._agent_request(agent, req, agents)
            try:
                return agent.process(agent_req)
            except Exception as exc:  # noqa: BLE001
                logger.warning("agent failed: %s: %s", agent.name(), exc)
                return None

        results: List[AgentResponse] = []
        with ThreadPoolExecutor(max_workers=max(1, len(agents))) as pool:
            for resp in pool.map(work, agents):
                if resp is not None:
                    results.append(resp)
        return results

    def _run_serial(self, agents: List[BaseAgent], req: AgentRequest) -> List[AgentResponse]:
        results: List[AgentResponse] = []
        delay = _agent_delay()
        for a in agents:
            agent_req = self._agent_request(a, req, agents)
            try:
                results.append(a.process(agent_req))
            except Exception as exc:  # noqa: BLE001
                logger.warning("agent failed: %s: %s", a.name(), exc)
                continue
            if delay > 0:
                time.sleep(delay)
        return results

    def _agent_request(self, agent: BaseAgent, req: AgentRequest,
                        selected: List[BaseAgent]) -> AgentRequest:
        mandate = ""
        if _mandates_enabled():
            mandate = self._build_mandate(agent, req.question, selected)
        return AgentRequest(
            question=req.question,
            search_results=req.search_results,
            context=req.context,
            strategy=req.strategy,
            mandate=mandate,
            brief_rules=req.brief_rules,
        )

    def _build_mandate(self, agent: BaseAgent, question: str,
                       selected: List[BaseAgent]) -> str:
        other = [a.name() for a in selected if a.name() != agent.name()]
        focus = ", ".join(agent.expertise()) or agent.name()

        parts = [
            f"Focus only on {focus} aspects relevant to: {question}.\n",
            "Verify concrete facts, cite source markers next to factual and numeric "
            "claims, and avoid repeating generic background.\n",
        ]
        if other:
            parts.append(
                "Do not cover areas assigned to other agents unless needed for "
                f"context: {', '.join(other)}.\n"
            )
        parts.append("Return only findings inside this mandate.")
        return "".join(parts)

    def _synthesize(self, responses: List[AgentResponse], question: str,
                    brief_rules: str = "") -> str:
        if not responses:
            return ""
        buf = []
        for i, r in enumerate(responses):
            buf.append(f"[Expert {i + 1}: {r.agent_name}]\n{r.content}\n\n")

        from .. import company, prompts  # local import to avoid cycle at module load
        sys_prompt = prompts.render(
            "synthesizer_system.tmpl",
            {"Responses": "".join(buf), "ProductRules": brief_rules},
        )
        user_prompt = prompts.render(
            "synthesizer_user.tmpl",
            {"Question": question, "Company": company.profile_text()},
        )
        return self._llm.complete_with_system(sys_prompt, user_prompt)

    @staticmethod
    def _max_agents_for(strategy) -> int:
        if strategy is None:
            return 2
        t = strategy.type
        if t == StrategyType.QUICK:
            return 1
        if t == StrategyType.STANDARD:
            return 2
        if t == StrategyType.DEEP:
            return 4
        return 2
