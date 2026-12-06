"""Genera un GIF de demostración a partir de una traza real.

Uso:
    uv run python scripts/demo_gif.py \
        --traza docs/traza-demo.json \
        --salida docs/demo.gif

El GIF no simula la interfaz: dibuja los eventos reales que el agente dejó en la
traza, en orden, con su estado, su tipo y su latencia. Sirve para enseñar el
producto sin grabar la pantalla.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

WIDTH = 1200
HEIGHT = 800
BACKGROUND = "#0b1120"
CARD = "#151f32"
CARD_ALT = "#1b2940"
TEXT = "#e5edf7"
MUTED = "#8ea3bd"
ACCENT = "#38bdf8"
OK = "#34d399"
BAD = "#fb7185"
WARN = "#fbbf24"

STATE_COLORS = {
    "inicio": MUTED,
    "pensando": ACCENT,
    "ejecutando": WARN,
    "observando": OK,
    "respondiendo": ACCENT,
    "terminado": OK,
    "abortado": BAD,
}


def _font(name: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("C:/Windows/Fonts") / name,
        Path("/usr/share/fonts/truetype/dejavu") / name,
        Path(name),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default(size=size)


def _wrap(text: str, width: int) -> list[str]:
    clean = " ".join(text.split())
    return textwrap.wrap(clean, width=width, break_long_words=False) or [""]


def _rounded(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str) -> None:
    draw.rounded_rectangle(box, radius=18, fill=fill)


def _draw_header(draw: ImageDraw.ImageDraw, model: str) -> None:
    draw.text((48, 32), "Agente RAG", font=_font("segoeuib.ttf", 36), fill=TEXT)
    draw.text(
        (48, 78),
        f"traza real · {model} · Ollama",
        font=_font("segoeui.ttf", 18),
        fill=MUTED,
    )
    draw.line((48, 116, WIDTH - 48, 116), fill="#243247", width=2)


def _draw_question(draw: ImageDraw.ImageDraw, question: str) -> int:
    _rounded(draw, (48, 138, WIDTH - 48, 268), CARD)
    draw.text((72, 158), "PREGUNTA", font=_font("segoeuib.ttf", 14), fill=ACCENT)
    y = 184
    for line in _wrap(question, 92)[:3]:
        draw.text((72, y), line, font=_font("segoeui.ttf", 22), fill=TEXT)
        y += 30
    return 292


def _draw_event(
    draw: ImageDraw.ImageDraw,
    event: dict[str, Any],
    top: int,
    index: int,
    active: bool,
) -> int:
    height = 76
    fill = CARD_ALT if active else CARD
    _rounded(draw, (48, top, WIDTH - 48, top + height), fill)
    state = str(event.get("estado", "—"))
    kind = str(event.get("tipo", "—"))
    color = STATE_COLORS.get(state, MUTED)
    draw.ellipse((70, top + 25, 90, top + 45), fill=color)
    draw.text(
        (70, top + 19),
        str(event.get("secuencia", index + 1)),
        font=_font("segoeuib.ttf", 14),
        fill=BACKGROUND,
    )
    draw.text((104, top + 14), f"{state} / {kind}", font=_font("segoeuib.ttf", 18), fill=color)
    detail = str(event.get("detalle", ""))
    draw.text((104, top + 40), detail[:96], font=_font("segoeui.ttf", 16), fill=TEXT)
    latency = event.get("latencia_ms")
    if latency is not None:
        draw.text(
            (WIDTH - 150, top + 22),
            f"{float(latency):.0f} ms",
            font=_font("consola.ttf", 14),
            fill=MUTED,
        )
    return top + height + 8


def _draw_answer(draw: ImageDraw.ImageDraw, answer: str, top: int) -> int:
    _rounded(draw, (48, top, WIDTH - 48, HEIGHT - 92), CARD)
    draw.text((72, top + 20), "RESPUESTA", font=_font("segoeuib.ttf", 14), fill=OK)
    y = top + 50
    for line in _wrap(answer, 88)[:9]:
        draw.text((72, y), line, font=_font("segoeui.ttf", 20), fill=TEXT)
        y += 28
    return y


def _draw_footer(draw: ImageDraw.ImageDraw, metrics: str, frame: int, total: int) -> None:
    draw.line((48, HEIGHT - 72, WIDTH - 48, HEIGHT - 72), fill="#243247", width=2)
    draw.text((48, HEIGHT - 54), metrics, font=_font("consola.ttf", 15), fill=MUTED)
    draw.text(
        (WIDTH - 190, HEIGHT - 54),
        f"proyecto 3 · {frame}/{total}",
        font=_font("segoeui.ttf", 14),
        fill=MUTED,
    )


def _frame(
    question: str,
    events: list[dict[str, Any]],
    visible: int,
    model: str,
    answer: str | None,
    metrics: str,
    frame: int,
    total: int,
) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    _draw_header(draw, model)
    top = _draw_question(draw, question)
    if answer is None:
        limit = HEIGHT - 96
        capacity = max(1, (limit - top - 26) // 84)
        start = max(0, visible - capacity)
        if start > 0:
            hidden = "evento anterior" if start == 1 else "eventos anteriores"
            draw.text(
                (48, top),
                f"… {start} {hidden}",
                font=_font("segoeui.ttf", 14),
                fill=MUTED,
            )
            top += 26
        window = events[start:visible]
        for offset, event in enumerate(window):
            top = _draw_event(
                draw,
                event,
                top,
                start + offset,
                active=offset == len(window) - 1,
            )
    else:
        _draw_answer(draw, answer, top)
    _draw_footer(draw, metrics, frame, total)
    return image


def generate(trace: dict[str, Any], output: Path) -> None:
    question = str(trace.get("pregunta") or trace.get("question") or "Pregunta")
    answer = str(trace.get("respuesta") or trace.get("answer") or "Sin respuesta")
    events = trace.get("traza") or trace.get("trace") or []
    events = [event for event in events if isinstance(event, dict)]
    model = str(trace.get("modelo") or trace.get("model") or "llama3.1:8b")
    steps = trace.get("pasos", len(events))
    tools = trace.get("llamadas_herramientas", 0)
    tokens = trace.get("tokens_totales", 0)
    latency = trace.get("latencia_ms", 0.0)
    latency_s = f"{float(latency) / 1000:.1f}".replace(".", ",")
    tokens_text = f"{int(tokens):,}".replace(",", ".")
    metrics = f"pasos={steps}  herramientas={tools}  tokens={tokens_text}  latencia={latency_s}s"

    frames: list[Image.Image] = []
    durations: list[int] = []

    intro = _frame(question, events, 0, model, None, metrics, 0, len(events))
    frames.append(intro)
    durations.append(2200)

    for index, _event in enumerate(events, start=1):
        frames.append(_frame(question, events, index, model, None, metrics, index, len(events)))
        durations.append(2800)

    final = _frame(question, events, len(events), model, answer, metrics, len(events), len(events))
    frames.append(final)
    durations.append(12000)

    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera docs/demo.gif desde una traza.")
    parser.add_argument("--traza", type=Path, default=Path("docs/traza-demo.json"))
    parser.add_argument("--salida", type=Path, default=Path("docs/demo.gif"))
    args = parser.parse_args()

    trace = json.loads(args.traza.read_text(encoding="utf-8-sig"))
    generate(trace, args.salida)
    print(f"GIF escrito en {args.salida}")


if __name__ == "__main__":
    main()
