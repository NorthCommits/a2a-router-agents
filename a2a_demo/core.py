from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable, Union, Tuple


# Configure logging once for the whole app
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("a2a.core")


@dataclass(slots=True)
class Message:
    """User message envelope.

    Attributes:
        user_id: Identifier of the requesting user.
        text: Raw text content of the request.
        metadata: Optional metadata for additional context.
    """

    user_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Agent(Protocol):
    """Agent protocol for all handlers in the directory."""

    name: str
    description: str

    async def handle(self, msg: Message, directory: "Directory") -> Dict[str, Any]:
        """Process a message and return a result payload."""

    def get_card(self) -> Dict[str, Any]:  # pragma: no cover - trivial data accessor
        """Return an AgentCard-like dictionary for discovery UIs."""
        ...


@dataclass(slots=True)
class AgentCard:
    """Describes an agent's capabilities for discovery UIs."""

    name: str
    version: str
    description: str
    inputs: List[str]
    outputs: List[str]
    capability_tags: List[str]
    examples: List[str]

    def to_dict(self) -> Dict[str, Any]:  # pragma: no cover - trivial
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "capability_tags": self.capability_tags,
            "examples": self.examples,
        }


class Directory:
    """Service registry for agents."""

    def __init__(self) -> None:
        self._agents: Dict[str, Agent] = {}

    def register(self, agent: Agent) -> None:
        """Register an agent by its unique name."""

        if agent.name in self._agents:
            raise ValueError(f"Agent '{agent.name}' already registered")
        self._agents[agent.name] = agent
        logger.info("Registered agent: %s", agent.name)

    def get(self, name: str) -> Agent:
        """Retrieve a registered agent by name."""

        if name not in self._agents:
            raise KeyError(f"Agent '{name}' not found")
        return self._agents[name]

    def list(self) -> List[Agent]:
        """List all registered agent instances."""

        return list(self._agents.values())


class Router:
    """Agent router supporting rules and LLM-based selection."""

    def __init__(self) -> None:
        self._logger = logging.getLogger("a2a.router")

    def choose_rules(self, msg: Message, directory: Directory) -> str:
        """Keyword-based routing with simple heuristics.

        Priority: math → wiki → summarizer → medical → default wiki.
        """

        text = msg.text.lower()
        # Normalize spacing for operator detection
        spaced = f" {text} "

        math_keywords = (
            " add ",
            " sum",
            " subtract",
            " multiply",
            " divide",
            " calculate",
        )
        # Detect arithmetic operators with separation to avoid false positives
        has_operator = any(op in spaced for op in (" + ", " - ", " * ", " / ", " % ")) or "**" in text
        if has_operator or any(kw in text for kw in math_keywords):
            # Prefer explain_math when user asks to explain
            if "explain" in text:
                return "explain_math"
            return "math"

        wiki_keywords = ("what is", "explain", "define", "wiki", "how does")
        if any(kw in text for kw in wiki_keywords):
            return "wiki"

        summarizer_keywords = ("summarize", "tl;dr", "shorten", "compress")
        if any(kw in text for kw in summarizer_keywords):
            return "summarizer"

        medical_keywords = (
            "symptom",
            "diagnosis",
            "treatment",
            "drug",
            "dose",
            "contraindication",
            "side effect",
        )
        if any(kw in text for kw in medical_keywords):
            return "medical_qa"

        return "wiki"

    async def choose(self, msg: Message, directory: Directory, mode_override: Optional[str] = None) -> str:
        """Select an agent name.

        If `ROUTER_MODE=llm` and OPENAI is configured, use the LLM router.
        Otherwise, or on any failure, fall back to rules.
        """

        mode_env = os.getenv("ROUTER_MODE", "rules").strip().lower()
        mode = (mode_override or mode_env).strip().lower()
        self._logger.info("Router mode: %s", mode)

        candidates = [a.name for a in directory.list()]
        if mode == "llm":
            if not os.getenv("OPENAI_API_KEY"):
                self._logger.warning(
                    "OPENAI_API_KEY missing; falling back to rules routing"
                )
                return self.choose_rules(msg, directory)
            try:
                return await self.llm_choose(prompt=msg.text, candidates=candidates)
            except Exception as exc:  # noqa: BLE001 - surface all failures to fallback
                self._logger.warning(
                    "LLM routing failed (%s); falling back to rules", exc
                )
                return self.choose_rules(msg, directory)
        else:
            return self.choose_rules(msg, directory)

    async def llm_choose(self, prompt: str, candidates: List[str]) -> str:
        """Ask an OpenAI model to select exactly one candidate agent name.

        Raises on invalid responses so callers can fall back to rules.
        """

        from openai import OpenAI  # Local import to avoid hard dependency at import time

        system_prompt = (
            "You are a strict router. Return EXACTLY one agent name from: "
            f"{candidates}. No punctuation. No extra text."
        )

        client = OpenAI()
        resp = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            ),
        )

        choice = (resp.choices[0].message.content or "").strip()
        if choice not in candidates:
            raise ValueError(f"Invalid router choice '{choice}' not in {candidates}")
        return choice

    def propose_plan(self, msg: Message, directory: Directory) -> Optional[Plan]:
        """Optionally propose a simple plan based on rules.

        Demo behavior:
        - If the message looks like a wiki/info query, then summarization is useful → ["wiki", "summarizer"].
        - If the message looks like math with 'explain', route to explain_math as a single step plan.
        Returns None if no plan is suggested.
        """

        text = msg.text.lower()
        # If it's a wiki-like question, plan wiki then summarizer
        if any(kw in text for kw in ("what is", "explain", "define", "wiki", "how does")):
            return ["wiki", "summarizer"]
        # If math and user wants explanation
        spaced = f" {text} "
        has_operator = any(op in spaced for op in (" + ", " - ", " * ", " / ", " % ")) or "**" in text
        if has_operator and "explain" in text:
            return ["explain_math"]
        return None


# Plan types: sequence of steps; each step is either a single agent name (str)
# or a list of agent names to run in parallel.
PlanStep = Union[str, List[str]]
Plan = List[PlanStep]


class PlanExecutor:
    """Executes a plan of agents, passing outputs via Message.metadata['context']."""

    def __init__(self, directory: Directory) -> None:
        self._directory = directory
        self._logger = logging.getLogger("a2a.plan")

    async def _run_single(self, agent_name: str, msg: Message) -> Tuple[str, Dict[str, Any]]:
        agent = self._directory.get(agent_name)
        start = time.perf_counter()
        result = await agent.handle(msg, self._directory)
        duration_ms = (time.perf_counter() - start) * 1000.0
        trace = msg.metadata.setdefault("trace", [])
        trace.append({"event": "agent_end", "agent": agent_name, "duration_ms": round(duration_ms, 2)})
        return agent_name, result

    async def run(self, msg: Message, plan: Plan) -> Dict[str, Any]:
        # Shared context across steps
        context: Dict[str, Any] = {}
        msg.metadata.setdefault("context", context)
        final_results: Dict[str, Any] = {}

        for step in plan:
            if isinstance(step, str):
                # Sequential single agent
                msg.metadata["context"] = context
                _, res = await self._run_single(step, msg)
                context[step] = res
                final_results = res
            else:
                # Parallel agents on the same input
                msg.metadata["context"] = context
                tasks = [self._run_single(agent_name, msg) for agent_name in step]
                results = await asyncio.gather(*tasks)
                for agent_name, res in results:
                    context[agent_name] = res
                final_results = {name: res for name, res in results}

        return final_results


# Lazy import to avoid circular and optional deps
import time  # noqa: E402


