from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

from a2a_demo.core import Directory, Message


logger = logging.getLogger("a2a.agents.summarizer")


class SummarizerAgent:
    """Simple extractive summarizer: first 2–3 sentences."""

    name = "summarizer"
    description = "Extractive summary: returns the first 2–3 sentences."

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []
        # Basic sentence segmentation on punctuation
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if p.strip()]

    async def handle(self, msg: Message, directory: Directory) -> Dict[str, Any]:
        sentences = self._split_sentences(msg.text)
        summary = " ".join(sentences[:3]) if sentences else msg.text.strip()
        return {
            "agent": self.name,
            "ok": True,
            "summary": summary,
        }


