"""Calculadora segura para la herramienta ``calcular``.

Nunca se evalúa texto con ``eval``. Se recorre el AST y solo se permiten números,
paréntesis y operaciones aritméticas. Una inyección como ``__import__('os')`` no
llega a ejecutarse porque el nodo no está en la lista blanca.
"""

from __future__ import annotations

import ast
import math

_MAX_EXPRESSION = 200
_MAX_EXPONENT = 12
_MAX_ABS_RESULT = 1e15

_BIN_OPS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}


class CalculatorError(ValueError):
    """Expresión no permitida o resultado no representable."""


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError("solo se permiten números")
        return float(node.value)

    if isinstance(node, ast.UnaryOp):
        value = _eval(node.operand)
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.USub):
            return -value
        raise CalculatorError("operador unario no permitido")

    if isinstance(node, ast.BinOp):
        operator = _BIN_OPS.get(type(node.op))
        if operator is None:
            raise CalculatorError("operador no permitido")
        left = _eval(node.left)
        right = _eval(node.right)

        if operator == "**" and abs(right) > _MAX_EXPONENT:
            raise CalculatorError(f"el exponente no puede superar {_MAX_EXPONENT}")
        if operator in {"/", "//", "%"} and right == 0:
            raise CalculatorError("no se puede dividir por cero")

        match operator:
            case "+":
                result = left + right
            case "-":
                result = left - right
            case "*":
                result = left * right
            case "/":
                result = left / right
            case "//":
                result = left // right
            case "%":
                result = left % right
            case "**":
                result = left**right
            case _:  # pragma: no cover - cubierto por el diccionario
                raise CalculatorError("operador no permitido")

        if not math.isfinite(result) or abs(result) > _MAX_ABS_RESULT:
            raise CalculatorError("el resultado es demasiado grande")
        return result

    raise CalculatorError("la expresión solo admite números y operaciones aritméticas")


def safe_calculate(expression: str) -> float:
    """Evalúa una expresión aritmética y devuelve su valor."""

    cleaned = expression.strip()
    if not cleaned:
        raise CalculatorError("la expresión está vacía")
    if len(cleaned) > _MAX_EXPRESSION:
        raise CalculatorError(f"la expresión supera {_MAX_EXPRESSION} caracteres")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError("la expresión no es válida") from exc
    return _eval(tree.body)


def format_number(value: float) -> str:
    """Formatea sin ceros sobrantes y con punto decimal, estable para tests."""

    if value.is_integer() and abs(value) < _MAX_ABS_RESULT:
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")
