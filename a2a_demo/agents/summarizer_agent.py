from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any, Dict, List, Optional

from a2a_demo.core import Directory, Message


logger = logging.getLogger("a2a.agents.summarizer")


class SummarizerAgent:
    """Simple extractive summarizer: first 2–3 sentences."""

    name = "summarizer"
    description = "Extractive summary: returns the first 2–3 sentences."

    def get_card(self) -> Dict[str, Any]:  # pragma: no cover - trivial data
        return {
            "name": self.name,
            "version": "1.0.0",
            "description": self.description,
            "inputs": ["text:string"],
            "outputs": ["summary:string", "ok:bool"],
            "capability_tags": ["summarization", "extractive"],
            "examples": [
                "summarize this long paragraph...",
            ],
        }

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []
        # Basic sentence segmentation on punctuation
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if p.strip()]

    async def _maybe_summarize_with_llm(self, text: str) -> Optional[str]:
        use_llm = os.getenv("SUMMARIZER_USE_LLM", "0").strip().lower() in {"1", "true", "yes"}
        if not use_llm or not os.getenv("OPENAI_API_KEY"):
            return None
        try:
            from openai import OpenAI

            system_prompt = (
                "Summarize the user-provided text in 2–3 concise sentences. Be neutral and clear."
            )
            client = OpenAI()
            resp = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": text},
                    ],
                ),
            )
            content = (resp.choices[0].message.content or "").strip()
            return content or None
        except Exception:  # noqa: BLE001
            return None

    async def handle(self, msg: Message, directory: Directory) -> Dict[str, Any]:
        llm_summary = await self._maybe_summarize_with_llm(msg.text)
        if llm_summary:
            return {
                "agent": self.name,
                "ok": True,
                "summary": llm_summary,
            }
        sentences = self._split_sentences(msg.text)
        summary = " ".join(sentences[:3]) if sentences else msg.text.strip()
        return {
            "agent": self.name,
            "ok": True,
            "summary": summary,
        }


