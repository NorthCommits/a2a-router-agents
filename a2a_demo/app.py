from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List

from fastapi import FastAPI, Header
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional in some envs
    load_dotenv = None  # type: ignore[assignment]

from a2a_demo.core import Directory, Message, Router, PlanExecutor, Plan
from a2a_demo.agents.math_agent import MathAgent
from a2a_demo.agents.summarizer_agent import SummarizerAgent
from a2a_demo.agents.wiki_agent import WikiAgent
from a2a_demo.agents.medical_qa_agent import MedicalQAAgent
from a2a_demo.agents.explain_math_agent import ExplainMathAgent


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("a2a.app")

if load_dotenv is not None:  # Load .env if available
    load_dotenv()


def build_directory() -> Directory:
    directory = Directory()
    directory.register(MathAgent())
    directory.register(SummarizerAgent())
    directory.register(WikiAgent())
    directory.register(MedicalQAAgent())
    directory.register(ExplainMathAgent())
    return directory


router = Router()
directory = build_directory()
executor = PlanExecutor(directory)
api = FastAPI(title="A2A Demo")


class AskRequest(BaseModel):
    text: str
    user_id: str | None = "demo"
    plan: list[str] | list[list[str]] | None = None
    trace: bool | None = False


async def handle_user(text: str, user_id: str = "demo", plan: Plan | None = None, want_trace: bool = False, router_mode: str | None = None) -> Dict[str, Any]:
    """Top-level request handler used by API and CLI."""

    start = time.perf_counter()
    msg = Message(user_id=user_id, text=text)
    if want_trace:
        msg.metadata["trace"] = [{"event": "start", "ts": time.time()}]

    if plan:
        chosen = "plan"
        result = await executor.run(msg, plan)
    else:
        chosen = await router.choose(msg, directory, mode_override=router_mode)
        agent = directory.get(chosen)
        result = await agent.handle(msg, directory)
    latency_ms = (time.perf_counter() - start) * 1000.0
    logger.info("Chosen agent: %s | latency_ms=%.1f", chosen, latency_ms)
    resp: Dict[str, Any] = {"routed_to": chosen, "result": result}
    if want_trace:
        resp["trace"] = msg.metadata.get("trace", [])
    return resp


@api.get("/healthz")
async def healthz() -> Dict[str, bool]:
    return {"ok": True}


@api.get("/agents")
async def list_agents() -> List[Dict[str, Any]]:
    enriched: List[Dict[str, Any]] = []
    for a in directory.list():
        card = getattr(a, "get_card", None)
        enriched.append(card() if callable(card) else {"name": a.name, "description": a.description})
    return enriched


@api.post("/ask")
async def ask(req: AskRequest, x_router_mode: str | None = Header(default=None, convert_underscores=False)) -> Dict[str, Any]:
    return await handle_user(
        text=req.text,
        user_id=req.user_id or "demo",
        plan=req.plan,  # type: ignore[arg-type]
        want_trace=bool(req.trace),
        router_mode=x_router_mode,
    )


def _main() -> int:
    # CLI mode: python -m a2a_demo.app "your text here"
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        result = asyncio.run(handle_user(text=text, user_id="cli"))
        print(json.dumps(result, ensure_ascii=False))
        return 0
    # If no args, print brief usage
    print("Usage: python -m a2a_demo.app \"your text here\"")
    return 1


if __name__ == "__main__":  # pragma: no cover - manual invocation
    sys.exit(_main())


