from __future__ import annotations

import logging
from typing import Any, Dict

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

    async def handle(self, msg: Message, directory: Directory) -> Dict[str, Any]:
        text = msg.text.lower()

        answer: str
        if "symptom" in text:
            answer = (
                "Common symptoms vary by condition. For dehydration, typical signs include "
                "thirst, dry mouth, reduced urination, dark urine, fatigue, dizziness, and headache. "
                "Seek prompt care for severe or persistent symptoms."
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


