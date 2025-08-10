from __future__ import annotations

import ast
import asyncio
import logging
import os
import re
from typing import Any, Dict, Optional

from a2a_demo.core import Agent, Directory, Message


logger = logging.getLogger("a2a.agents.math")


class SafeEvaluator(ast.NodeVisitor):
    """Safely evaluate an arithmetic AST expression.

    Allowed: +, -, *, /, **, %, unary +/-, parentheses, ints/floats.
    """

    def visit_Expression(self, node: ast.Expression) -> Any:  # noqa: N802
        return self.visit(node.body)

    def visit_BinOp(self, node: ast.BinOp) -> Any:  # noqa: N802
        left = self.visit(node.left)
        right = self.visit(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            return left * right
        if isinstance(op, ast.Div):
            return left / right
        if isinstance(op, ast.Pow):
            return left ** right
        if isinstance(op, ast.Mod):
            return left % right
        raise ValueError("Unsupported binary operator")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:  # noqa: N802
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError("Unsupported unary operator")

    def visit_Num(self, node: ast.Num) -> Any:  # pragma: no cover - Py<3.8 legacy
        return node.n

    def visit_Constant(self, node: ast.Constant) -> Any:  # noqa: N802
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed")

    def generic_visit(self, node: ast.AST) -> Any:  # noqa: D401
        """Disallow all other nodes."""

        raise ValueError(f"Unsupported expression node: {type(node).__name__}")


class MathAgent:
    """Performs safe arithmetic evaluation."""

    name = "math"
    description = "Safe arithmetic (+, -, *, /, **, %); rejects non-numeric input."

    def get_card(self) -> Dict[str, Any]:  # pragma: no cover - trivial data
        return {
            "name": self.name,
            "version": "1.0.0",
            "description": self.description,
            "inputs": ["text (expression or sentence containing math)"],
            "outputs": ["result:number", "expression:string", "ok:bool"],
            "capability_tags": ["math", "safe-eval"],
            "examples": [
                "calculate 12 * 7 / 3",
                "add 2 and 5",
            ],
        }

    @staticmethod
    def _extract_expression(text: str) -> str:
        # Pull out the largest arithmetic-like span
        candidates = re.findall(r"[0-9\.\s\+\-\*\/\%\(\)]+", text)
        best = max(candidates, key=len) if candidates else text
        return best.strip()

    async def _maybe_parse_with_llm(self, text: str) -> Optional[str]:
        """Use LLM to convert a word problem into a pure arithmetic expression.

        Controlled by MATH_PARSE_USE_LLM=1. Returns None on failure.
        """
        use_llm = os.getenv("MATH_PARSE_USE_LLM", "0").strip().lower() in {"1", "true", "yes"}
        if not use_llm or not os.getenv("OPENAI_API_KEY"):
            return None
        try:
            from openai import OpenAI

            system_prompt = (
                "Extract ONLY a valid arithmetic expression using + - * / ** % and parentheses, "
                "based on the user's question. No words. No explanation."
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
            expr = (resp.choices[0].message.content or "").strip()
            # Basic sanity check: contains only allowed tokens
            if re.fullmatch(r"[0-9\s\+\-\*\/\%\(\)\.\*]+", expr):
                return expr
            return None
        except Exception:  # noqa: BLE001
            return None

    async def handle(self, msg: Message, directory: Directory) -> Dict[str, Any]:
        expression = await self._maybe_parse_with_llm(msg.text) or self._extract_expression(msg.text)
        try:
            tree = ast.parse(expression, mode="eval")
            evaluator = SafeEvaluator()
            result = evaluator.visit(tree)
            return {
                "agent": self.name,
                "ok": True,
                "expression": expression,
                "result": result,
            }
        except ZeroDivisionError as zde:  # pragma: no cover - rare branch
            logger.warning("Division by zero in expression: %s", expression)
            return {
                "agent": self.name,
                "ok": False,
                "expression": expression,
                "error": "Division by zero",
            }
        except Exception as exc:  # noqa: BLE001
            logger.info("Failed to evaluate expression '%s': %s", expression, exc)
            return {
                "agent": self.name,
                "ok": False,
                "expression": expression,
                "error": "Invalid arithmetic expression",
            }


