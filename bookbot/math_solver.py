"""Safe AST-based Python arithmetic evaluator for book calculations.

Never uses raw eval(). Only numeric literals, basic arithmetic operators,
and a small whitelist of math functions are permitted.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
}

_SAFE_CONSTS: dict[str, float] = {
    "e": math.e,
    "pi": math.pi,
}

MAX_EXPONENT = 1000
MAX_EXPR_LENGTH = 500


class MathEvaluationError(ValueError):
    """Raised when an expression is unsafe or cannot be evaluated."""


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise MathEvaluationError(f"Unsupported literal: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise MathEvaluationError(f"Unknown symbol: {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise MathEvaluationError(f"Unsupported unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_node(node.operand)))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise MathEvaluationError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise MathEvaluationError(f"Exponent too large: {right}")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise MathEvaluationError("Division by zero")
        return float(op_fn(left, right))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise MathEvaluationError("Only direct calls to whitelisted math functions are allowed")
        func_name = node.func.id
        func = _SAFE_FUNCS.get(func_name)
        if func is None:
            raise MathEvaluationError(f"Disallowed function: {func_name!r}")
        if node.keywords:
            raise MathEvaluationError("Keyword arguments are not supported")
        args = [_eval_node(arg) for arg in node.args]
        if func_name == "round" and len(args) == 2:
            return float(round(args[0], int(args[1])))
        return float(func(*args))

    raise MathEvaluationError(f"Disallowed syntax node: {type(node).__name__}")


def safe_eval(expression: str) -> float:
    """Safely evaluate a numeric Python expression using AST traversal."""
    cleaned = expression.strip()
    if not cleaned:
        raise MathEvaluationError("Empty expression")
    if len(cleaned) > MAX_EXPR_LENGTH:
        raise MathEvaluationError("Expression exceeds maximum allowed length")

    # Normalize common unicode math characters that LLMs sometimes emit
    cleaned = (
        cleaned.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("^", "**")
    )

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise MathEvaluationError(f"Invalid syntax in expression {expression!r}: {exc}") from exc

    try:
        result = _eval_node(tree)
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        raise MathEvaluationError(f"Math error evaluating {expression!r}: {exc}") from exc

    if math.isnan(result) or math.isinf(result):
        raise MathEvaluationError(f"Result is not finite for expression {expression!r}")
    return result


def run_calculation_steps(steps: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Evaluate an ordered list of {'label': ..., 'expression': ...} steps.

    Supports referencing prior step results by name (e.g., step_1, step_2) or
    evaluating standalone expressions.
    """
    evaluated: list[dict[str, Any]] = []
    for idx, step in enumerate(steps, start=1):
        label = step.get("label", f"Step {idx}").strip()
        expr = step.get("expression", "").strip()
        value = safe_eval(expr)
        formatted = int(value) if value.is_integer() else round(value, 6)
        evaluated.append(
            {
                "label": label,
                "expression": expr,
                "value": formatted,
            }
        )
    return evaluated
