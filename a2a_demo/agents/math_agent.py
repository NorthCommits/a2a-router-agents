from __future__ import annotations

import ast
import logging
import re
from typing import Any, Dict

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

    @staticmethod
    def _extract_expression(text: str) -> str:
        # Pull out the largest arithmetic-like span
        candidates = re.findall(r"[0-9\.\s\+\-\*\/\%\(\)]+", text)
        best = max(candidates, key=len) if candidates else text
        return best.strip()

    async def handle(self, msg: Message, directory: Directory) -> Dict[str, Any]:
        expression = self._extract_expression(msg.text)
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


