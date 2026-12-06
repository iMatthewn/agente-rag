from __future__ import annotations

import pytest
from pydantic import ValidationError

from agente_rag.config import Settings


def test_defaults_y_campos_del_agente() -> None:
    settings = Settings(_env_file=None)
    assert settings.max_steps == 8
    assert settings.max_tool_calls == 12
    assert settings.tool_timeout_s == 20.0
    assert settings.judge is True
    assert settings.price_input_per_million == 0.0


def test_valida_limites() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_steps=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_tool_calls=41)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, tool_timeout_s=0)


def test_hereda_validacion_de_chunking() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)
