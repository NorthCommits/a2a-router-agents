from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any, Dict, Optional

from a2a_demo.core import Directory, Message


logger = logging.getLogger("a2a.agents.wiki")


class WikiAgent:
    """Returns a brief topic blurb, then delegates to SummarizerAgent."""

    name = "wiki"
    description = "Topic blurb for 'python', 'a2a' or a generic fallback; summarized."

    _TOPICS: Dict[str, str] = {
        "python": (
            "Python is a high-level, versatile programming language known for its "
            "readability and vast ecosystem. It supports multiple paradigms and is "
            "widely used in web development, data science, automation, and AI."
        ),
        "a2a": (
            "Agent-to-Agent (A2A) systems connect specialized agents through a hub to "
            "coordinate tasks. A router selects the right agent, and agents can call "
            "other agents to compose solutions."
        ),
        "__generic__": (
            "This is a concise topic overview placeholder. It provides a short, neutral "
            "description suitable for quick orientation."
        ),
    }

    @staticmethod
    def _extract_topic(text: str) -> str:
        lowered = text.lower()
        # Remove common prefixes
        lowered = re.sub(
            r"^(what is|explain|define|wiki|how does)\s+",
            "",
            lowered,
        ).strip(" ?!.")
        # If the topic is within the string
        if "python" in lowered:
            return "python"
        # Normalize common A2A phrasing variants
        if (
            "a2a" in lowered
            or "agent-to-agent" in lowered
            or re.search(r"\bagent\s+to\s+agent\b", lowered) is not None
        ):
            return "a2a"
        # Default to the first token if present
        first = lowered.split()[0] if lowered else ""
        return first or "__generic__"

    async def _maybe_generate_blurb_with_llm(self, query: str) -> Optional[str]:
        """Optionally generate a brief topic blurb using OpenAI if enabled.

        Controlled by env var `WIKI_USE_LLM`. Requires `OPENAI_API_KEY`.
        Returns None on any failure so callers can fall back to a generic blurb.
        """

        use_llm = os.getenv("WIKI_USE_LLM", "0").strip().lower() in {"1", "true", "yes"}
        if not use_llm or not os.getenv("OPENAI_API_KEY"):
            return None

        try:
            from openai import OpenAI  # local import to avoid hard dependency at import time

            system_prompt = (
                "You write brief, neutral topic blurbs (2–3 sentences). "
                "No preface, no citations, no extra commentary."
            )
            client = OpenAI()
            resp = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query},
                    ],
                ),
            )
            content = (resp.choices[0].message.content or "").strip()
            return content or None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Wiki LLM blurb generation failed: %s", exc)
            return None

    async def handle(self, msg: Message, directory: Directory) -> Dict[str, Any]:
        topic = self._extract_topic(msg.text)
        if topic in self._TOPICS:
            blurb = self._TOPICS[topic]
        else:
            # Try LLM generation if enabled; else fallback to generic
            generated = await self._maybe_generate_blurb_with_llm(msg.text)
            blurb = generated if generated else self._TOPICS["__generic__"]

        # Delegate to summarizer agent
        summarizer = directory.get("summarizer")
        summary_result = await summarizer.handle(Message(user_id=msg.user_id, text=blurb), directory)
        summary = summary_result.get("summary", blurb)

        return {
            "agent": self.name,
            "ok": True,
            "topic": topic or "__generic__",
            "summary": summary,
        }

    def get_card(self) -> Dict[str, Any]:  # pragma: no cover - trivial data
        return {
            "name": self.name,
            "version": "1.0.1",
            "description": self.description,
            "inputs": ["text:question or topic"],
            "outputs": ["summary:string", "topic:string", "ok:bool"],
            "capability_tags": ["wiki", "summarization", "a2a"],
            "examples": [
                "what is A2A?",
                "define python",
            ],
        }


