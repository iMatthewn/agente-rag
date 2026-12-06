from __future__ import annotations

import pytest

from agente_rag.calculator import CalculatorError, format_number, safe_calculate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3", 5.0),
        ("2 + 3 * 4", 14.0),
        ("(2 + 3) * 4", 20.0),
        ("10 / 4", 2.5),
        ("10 // 4", 2.0),
        ("10 % 4", 2.0),
        ("2 ** 10", 1024.0),
        ("-3 + 1", -2.0),
        ("900 - 150", 750.0),
        ("250000 / 1000000 * 0.15", 0.0375),
    ],
)
def test_operaciones_validas(expression: str, expected: float) -> None:
    assert safe_calculate(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "   ",
        "2 +",
        "__import__('os')",
        "open('x')",
        "2 ** 13",
        "1 / 0",
        "1 // 0",
        "1 % 0",
        "True + 1",
        "'a' + 'b'",
        "[1, 2]",
        "2 ** 1000",
        "1" * 201,
    ],
)
def test_expresiones_rechazadas(expression: str) -> None:
    with pytest.raises(CalculatorError):
        safe_calculate(expression)


def test_formato_entero_y_decimal() -> None:
    assert format_number(750.0) == "750"
    assert format_number(0.0375) == "0.0375"
    assert format_number(-2.5) == "-2.5"
    assert format_number(1 / 3) == "0.333333"
