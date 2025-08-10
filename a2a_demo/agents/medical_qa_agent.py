from __future__ import annotations

import logging
import re
import os
from typing import Any, Dict, Optional

from a2a_demo.core import Directory, Message


logger = logging.getLogger("a2a.agents.medical")


class MedicalQAAgent:
    """Rule-based, safety-first medical information.

    Provides only generic guidance and always includes a clear disclaimer.
    """

    name = "medical_qa"
    description = "General medical information with safety disclaimers. Not medical advice."

    DISCLAIMER = (
        "Informational only; not medical advice. Consult a qualified professional."
    )

    async def _maybe_answer_with_llm(self, text: str) -> Optional[str]:
        """Optionally answer via LLM when MEDICAL_USE_LLM is enabled.

        Returns None on any error to allow safe fallback to rules.
        """
        use_llm = os.getenv("MEDICAL_USE_LLM", "0").strip().lower() in {"1", "true", "yes"}
        if not use_llm or not os.getenv("OPENAI_API_KEY"):
            return None
        try:
            from openai import OpenAI
            import asyncio

            system_prompt = (
                "You provide brief, general medical information in 2–3 sentences. "
                "Do not diagnose, prescribe, or provide personal dosing. "
                "Be neutral, evidence-aware, and encourage professional consultation."
            )
            user_prompt = (
                f"Question: {text}\n"
                "Respond with 2–3 neutral sentences. No extra preface."
            )
            client = OpenAI()
            resp = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                ),
            )
            content = (resp.choices[0].message.content or "").strip()
            return content or None
        except Exception:
            return None

    async def handle(self, msg: Message, directory: Directory) -> Dict[str, Any]:
        text = msg.text.lower()

        # Try LLM path first if enabled
        llm_answer = await self._maybe_answer_with_llm(msg.text)
        if llm_answer:
            return {
                "agent": self.name,
                "ok": True,
                "answer": llm_answer,
                "disclaimer": self.DISCLAIMER,
            }

        answer: str
        # Generic name / brand name intent
        if "generic name" in text:
            if "advil" in text or "motrin" in text:
                answer = (
                    "The generic name is ibuprofen. It is a nonsteroidal anti-inflammatory drug (NSAID)."
                )
            elif "ibuprofen" in text:
                answer = (
                    "Ibuprofen is already the generic name. Common brand names include Advil and Motrin."
                )
            else:
                answer = (
                    "Generic names identify the active ingredient of a medication, while brand names are "
                    "the manufacturer labels. Check the medication label or consult a pharmacist to confirm."
                )
        elif "symptom" in text:
            # Attempt to extract the condition after "symptoms of ..."
            m = re.search(r"symptoms? of ([a-zA-Z\-\s]+)", text)
            condition = (m.group(1).strip() if m else "").strip(" .?!")

            # Normalize common condition aliases
            cond_norm = condition.replace("-", " ")
            cond_norm = re.sub(r"\s+", " ", cond_norm)
            if any(k in cond_norm for k in ["gall stone", "gallstone", "cholelithiasis", "gallbladder stone"]):
                answer = (
                    "Possible symptoms of gallstones can include right upper abdominal pain (often after fatty meals), "
                    "nausea, vomiting, and pain that may radiate to the back or right shoulder. In some cases there may be "
                    "jaundice (yellowing of the skin/eyes) if a duct is blocked, and fever with chills if infection occurs. "
                    "Seek prompt medical care for severe, persistent, or worsening symptoms."
                )
            elif "dehydration" in cond_norm:
                answer = (
                    "Typical dehydration signs include thirst, dry mouth, reduced urination, dark urine, fatigue, dizziness, and headache. "
                    "Seek prompt care for severe or persistent symptoms."
                )
            else:
                answer = (
                    "Common symptoms vary by condition. Consider the location, severity, and duration of symptoms, and "
                    "seek care if they are severe, persistent, or accompanied by warning signs (fever, severe pain, confusion, "
                    "chest pain, shortness of breath). A clinician can provide condition-specific evaluation."
                )
        elif "side effect" in text or "side effects" in text:
            answer = (
                "Side effects depend on the specific drug. Common ones include nausea, headache, "
                "drowsiness, or gastrointestinal upset. Review the medication guide and consult a "
                "pharmacist or clinician for personalized advice."
            )
        elif "treatment" in text:
            answer = (
                "General treatment guidance depends on diagnosis and severity. Supportive care, "
                "rest, hydration, and over-the-counter options may help mild issues, but a clinician "
                "should direct care for persistent or worsening conditions."
            )
        elif "dose" in text or "dosage" in text:
            answer = (
                "Dosing varies by medication, age, weight, and health factors. Use only labeled "
                "instructions and professional guidance. Do not exceed recommended amounts."
            )
        elif "contraindication" in text:
            answer = (
                "Contraindications are specific situations where a drug or procedure should not be used. "
                "They depend on medical history, allergies, and interactions. Consult a clinician to review risks."
            )
        elif "diagnosis" in text:
            answer = (
                "Only a qualified professional can provide a diagnosis. Consider seeking an in-person evaluation "
                "if you have concerning or persistent symptoms."
            )
        else:
            answer = (
                "For general health questions, prioritize evidence-based sources, consider risk factors, and seek "
                "professional evaluation for urgent or persistent issues."
            )

        return {
            "agent": self.name,
            "ok": True,
            "answer": answer,
            "disclaimer": self.DISCLAIMER,
        }

    def get_card(self) -> Dict[str, Any]:  # pragma: no cover - trivial data
        return {
            "name": self.name,
            "version": "1.0.0",
            "description": self.description,
            "inputs": ["text:question"],
            "outputs": ["answer:string", "disclaimer:string", "ok:bool"],
            "capability_tags": ["medical", "safety"],
            "examples": [
                "what are symptoms of dehydration",
                "what are common side effects of ibuprofen",
            ],
        }


