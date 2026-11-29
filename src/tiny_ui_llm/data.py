"""Load JSONL examples and convert them into chat / SFT format.

No torch / HF imports here: the chat conversion is plain Python so it can be
unit-tested without heavy dependencies.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .schema import Example, SchemaError, validate_example

DEFAULT_SYSTEM_PROMPT = (
    "You are a UI design assistant specialized in Figma-like design files. "
    "You read simplified JSON node trees (frames, auto-layout, text, components) "
    "and design tokens, and you answer precisely. When asked for JSON, reply "
    "with JSON only. When asked for CSS, reply with CSS only."
)


def load_jsonl(path: str | Path) -> list[Example]:
    """Read and validate every example in a JSONL file.

    Blank lines and lines starting with ``//`` are ignored. Duplicate ids are
    rejected. Raises SchemaError with the file and line number on bad input.
    """
    path = Path(path)
    examples: list[Example] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            where = f"{path}:{lineno}"
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise SchemaError(f"{where}: invalid JSON: {e}") from e
            ex = validate_example(raw, where)
            if ex.id in seen:
                raise SchemaError(f"{where}: duplicate example id '{ex.id}'")
            seen.add(ex.id)
            examples.append(ex)
    return examples


def load_many(paths: Iterable[str | Path]) -> list[Example]:
    out: list[Example] = []
    for p in paths:
        out.extend(load_jsonl(p))
    return out


def format_user_prompt(instruction: str, inp: dict[str, Any]) -> str:
    """Render the user turn: instruction followed by the UI context as JSON blocks."""
    parts = [instruction.strip(), "", "UI tree:", "```json", _compact(inp["tree"]), "```"]
    if inp.get("tokens"):
        parts += ["", "Design tokens:", "```json", _compact(inp["tokens"]), "```"]
    return "\n".join(parts)


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def to_messages(
    example: Example,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
    include_response: bool = True,
) -> list[dict[str, str]]:
    """Convert an Example into a list of chat messages (OpenAI/HF style)."""
    msgs: list[dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": format_user_prompt(example.instruction, example.input)})
    if include_response:
        msgs.append({"role": "assistant", "content": example.output_text})
    return msgs


def to_sft_records(
    examples: Iterable[Example], system_prompt: str | None = DEFAULT_SYSTEM_PROMPT
) -> list[dict[str, Any]]:
    """Records in the ``{"messages": [...]}`` format used by TRL/HF chat SFT."""
    return [
        {"id": ex.id, "task": ex.task, "messages": to_messages(ex, system_prompt)}
        for ex in examples
    ]
