"""Tools the evaluated agent can call. Deterministic, so evals are repeatable."""
from __future__ import annotations

import ast
import operator
from typing import Any, Callable


class ToolError(Exception):
    """Raised when a tool is called with bad input; returned to the model as is_error."""


# -- calculator: safe arithmetic only (no eval) -----------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolError("only numbers and + - * / ** % ( ) are allowed")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ToolError(f"invalid expression {expression!r}; use * for multiplication")
    value = _eval(tree.body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


# -- weather: canned data ---------------------------------------------------
_WEATHER = {
    "hyderabad": "Hyderabad: 31°C, sunny, humidity 40%",
    "bengaluru": "Bengaluru: 24°C, light rain, humidity 78%",
    "mumbai": "Mumbai: 29°C, humid, humidity 85%",
    "delhi": "Delhi: 18°C, hazy, humidity 55%",
}


def get_weather(city: str) -> str:
    report = _WEATHER.get(city.strip().lower())
    if not report:
        raise ToolError(f"no weather data for {city!r}; known: {', '.join(_WEATHER)}")
    return report


# -- docs search: a tiny knowledge base -------------------------------------
_DOCS = {
    "refund": "Refund policy: customers can request a refund within 30 days of purchase.",
    "shipping": "Shipping policy: orders ship in 2 business days; free over ₹999.",
    "support": "Support hours: 9am-6pm IST, Monday to Saturday.",
}


def search_docs(query: str) -> str:
    q = query.lower()
    hits = [text for key, text in _DOCS.items() if key in q]
    if not hits:
        return "No matching documents."
    return "\n".join(hits)


# -- registry ---------------------------------------------------------------
TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "calculator": calculator,
    "get_weather": get_weather,
    "search_docs": search_docs,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression. Use * for multiplication.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. (120 + 45) * 2"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_docs",
        "description": "Search the company policy documents (refunds, shipping, support).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


def run_tool(name: str, tool_input: dict[str, Any]) -> str:
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        raise ToolError(f"unknown tool {name!r}")
    try:
        return fn(**tool_input)
    except TypeError as e:
        raise ToolError(f"bad arguments for {name}: {e}")
