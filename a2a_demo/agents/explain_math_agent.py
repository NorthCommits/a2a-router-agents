from __future__ import annotations

import ast
import asyncio
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from a2a_demo.agents.math_agent import SafeEvaluator
from a2a_demo.core import Directory, Message


class ExplainMathAgent:
    """Explains basic arithmetic step-by-step, returning final value too."""

    name = "explain_math"
    description = "Explain arithmetic step-by-step and provide the final result."

    def get_card(self) -> Dict[str, Any]:  # pragma: no cover - trivial data
        return {
            "name": self.name,
            "version": "1.0.0",
            "description": self.description,
            "inputs": ["text:expression"],
            "outputs": ["steps:list", "result:number", "ok:bool"],
            "capability_tags": ["math", "explain"],
            "examples": [
                "explain 12 * 7 / 3",
            ],
        }

    def _extract_expression(self, text: str) -> str:
        import re

        candidates = re.findall(r"[0-9\.\s\+\-\*\/\%\(\)]+", text)
        best = max(candidates, key=len) if candidates else text
        return best.strip()

    # ----------------------------- Calculus (basic polynomials) -----------------------------
    @staticmethod
    def _looks_like_calculus(text: str) -> bool:
        t = text.lower()
        return any(k in t for k in ("differentiate", "derivative", "d/dx", "derive", "diff "))

    @staticmethod
    def _extract_polynomial_region(text: str) -> str:
        lowered = text.lower()
        lowered = re.sub(r"^(differentiate|derivative of|derive|diff)\s+", "", lowered).strip()
        # Keep only x, digits, signs, spaces, ^
        keep = re.findall(r"[0-9xX^\+\-\s\.]+", lowered)
        expr = max(keep, key=len) if keep else lowered
        return expr.strip()

    @staticmethod
    def _parse_polynomial(expr: str) -> List[Tuple[float, int]]:
        """Parse a simple polynomial in x into [(coefficient, exponent)].

        Supports terms like: 3x^2, -4x, + 7, 0.5x^3. Spaces are allowed.
        """

        s = expr.replace("X", "x").replace(" ", "")
        tokens: List[str] = []
        i = 0
        while i < len(s):
            sign = ''
            if s[i] in '+-':
                sign = s[i]
                i += 1
            j = i
            while j < len(s) and s[j] not in '+-':
                j += 1
            token = (sign + s[i:j]) if sign else s[i:j]
            if token:
                tokens.append(token)
            i = j

        terms: List[Tuple[float, int]] = []
        for tok in tokens:
            if not tok:
                continue
            m = re.fullmatch(r"([+-]?)((?:\d*\.\d+)|(?:\d+))?x(?:\^([+-]?\d+))?", tok)
            if m:
                sign, coeff_str, exp_str = m.group(1) or '', m.group(2), m.group(3)
                coeff = float(coeff_str) if coeff_str else 1.0
                if sign == '-':
                    coeff = -coeff
                exp = int(exp_str) if exp_str else 1
                terms.append((coeff, exp))
                continue
            # constant term
            m2 = re.fullmatch(r"([+-]?)((?:\d*\.\d+)|(?:\d+))", tok)
            if m2:
                sign, coeff_str = m2.group(1) or '', m2.group(2)
                coeff = float(coeff_str)
                if sign == '-':
                    coeff = -coeff
                terms.append((coeff, 0))
                continue
            raise ValueError(f"Unrecognized term: {tok}")
        return terms

    @staticmethod
    def _format_polynomial(terms: List[Tuple[float, int]]) -> str:
        parts: List[str] = []
        for coeff, exp in terms:
            if abs(coeff) < 1e-12:
                continue
            sign = '-' if coeff < 0 else '+'
            a = abs(coeff)
            if exp == 0:
                part = f"{a:g}"
            elif exp == 1:
                part = f"{a:g}x"
            else:
                part = f"{a:g}x^{exp}"
            parts.append((sign, part))
        if not parts:
            return "0"
        first_sign, first_part = parts[0]
        out = ("- " if first_sign == '-' else "") + first_part
        for sign, part in parts[1:]:
            out += f" {'- ' if sign=='-' else '+ '}{part}"
        return out

    def _differentiate_polynomial(self, expr: str) -> Tuple[str, List[str]]:
        terms = self._parse_polynomial(expr)
        steps: List[str] = [f"Given f(x) = {expr}"]
        dterms: List[Tuple[float, int]] = []
        for coeff, exp in terms:
            if exp == 0:
                steps.append(f"d/dx of constant {coeff:g} is 0")
                dterms.append((0.0, 0))
            else:
                new_coeff = coeff * exp
                new_exp = exp - 1
                if new_exp == 0:
                    steps.append(f"d/dx of {coeff:g}x^{exp} = {new_coeff:g}")
                elif new_exp == 1:
                    steps.append(f"d/dx of {coeff:g}x^{exp} = {new_coeff:g}x")
                else:
                    steps.append(f"d/dx of {coeff:g}x^{exp} = {new_coeff:g}x^{new_exp}")
                dterms.append((new_coeff, new_exp))
        derivative = self._format_polynomial(dterms)
        steps.append(f"Therefore, f'(x) = {derivative}")
        return derivative, steps

    def _explain(self, expression: str) -> Dict[str, Any]:
        # Very simple step logger by rewriting as we evaluate subexpressions
        steps: List[str] = []
        try:
            tree = ast.parse(expression, mode="eval")
            evaluator = SafeEvaluator()
            result = evaluator.visit(tree)
            steps.append(f"Evaluate: {expression} = {result}")
            return {"ok": True, "steps": steps, "result": result, "expression": expression}
        except Exception:
            return {"ok": False, "steps": steps, "error": "Invalid arithmetic expression", "expression": expression}

    async def _maybe_explain_with_llm(self, text: str) -> Optional[Dict[str, Any]]:
        use_llm = os.getenv("MATH_EXPLAIN_USE_LLM", "0").strip().lower() in {"1", "true", "yes"}
        if not use_llm or not os.getenv("OPENAI_API_KEY"):
            return None
        try:
            from openai import OpenAI

            system_prompt = (
                "Explain step-by-step how to compute the result of the user's arithmetic question. "
                "Keep it to a small list of steps and provide the final numeric answer."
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
            # Simple parsing: split lines as steps; attempt to extract a trailing numeric
            steps = [line.strip("- ") for line in content.splitlines() if line.strip()]
            return {"ok": True, "steps": steps}
        except Exception:
            return None

    async def handle(self, msg: Message, directory: Directory) -> Dict[str, Any]:
        # Calculus path first if the prompt asks for derivative
        if self._looks_like_calculus(msg.text):
            try:
                poly_expr = self._extract_polynomial_region(msg.text)
                derivative, steps = self._differentiate_polynomial(poly_expr)
                return {
                    "agent": self.name,
                    "ok": True,
                    "expression": poly_expr,
                    "result": derivative,
                    "steps": steps,
                    "mode": "calculus",
                }
            except Exception:
                # Fall back to arithmetic explanation if parsing fails
                pass

        # Prefer LLM-generated explanation when enabled, but still compute a verified result
        llm_exp = await self._maybe_explain_with_llm(msg.text)
        expr = self._extract_expression(msg.text)
        explained = self._explain(expr)
        if llm_exp and explained.get("ok"):
            llm_exp.update({"result": explained["result"], "expression": expr, "ok": True})
            llm_exp["agent"] = self.name
            return llm_exp
        explained["agent"] = self.name
        return explained


