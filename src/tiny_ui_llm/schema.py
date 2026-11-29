"""Dataset schema for Figma-like UI fine-tuning examples.

Pure-Python (no torch / HF imports) so it can be used and tested anywhere.

A dataset is a JSONL file; each line is one *example*:

    {
      "id": "card-describe-001",
      "task": "describe_layout",
      "instruction": "Describe the layout of this frame.",
      "input": {"tree": { ...node... }, "tokens": { ... }},   # tokens optional
      "output": "The frame 'Card' is a vertical auto-layout ...",  # str or JSON value
      "eval": {"must_contain": ["vertical"], "json": false}       # optional
    }

A *node* is a simplified Figma-like scene-graph node:

    {
      "id": "1:2", "name": "Title", "type": "TEXT",
      "x": 16, "y": 16, "width": 288, "height": 24,
      "layout": {"mode": "VERTICAL", "gap": 8, "padding": [16, 16, 16, 16],
                 "align": "START"},                    # containers only, optional
      "fill": "#FFFFFF" | "{color.surface}",           # optional, hex or token ref
      "text": "Hello", "style": {"fontSize": 16, ...}, # optional
      "radius": 8,                                     # optional
      "children": [ ...nodes... ]                      # optional
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

TASKS: tuple[str, ...] = (
    "describe_layout",
    "rename_layers",
    "suggest_autolayout",
    "apply_token_change",
    "tree_to_css",
    "component_structure",
)

NODE_TYPES: tuple[str, ...] = (
    "FRAME",
    "GROUP",
    "COMPONENT",
    "INSTANCE",
    "TEXT",
    "RECTANGLE",
    "ELLIPSE",
    "VECTOR",
)

CONTAINER_TYPES: frozenset[str] = frozenset({"FRAME", "GROUP", "COMPONENT", "INSTANCE"})
LAYOUT_MODES: tuple[str, ...] = ("NONE", "HORIZONTAL", "VERTICAL")
ALIGN_VALUES: tuple[str, ...] = ("START", "CENTER", "END", "SPACE_BETWEEN")

_NODE_KEYS = {
    "id", "name", "type", "x", "y", "width", "height", "layout", "fill",
    "stroke", "text", "style", "radius", "opacity", "component", "children",
}
_EXAMPLE_KEYS = {"id", "task", "instruction", "input", "output", "eval", "meta"}


class SchemaError(ValueError):
    """Raised when an example or node does not match the schema."""


def _fail(path: str, msg: str) -> None:
    raise SchemaError(f"{path}: {msg}")


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_node(node: Any, path: str = "tree") -> None:
    """Recursively validate a UI node. Raises SchemaError on the first problem."""
    if not isinstance(node, dict):
        _fail(path, "node must be an object")
    unknown = set(node) - _NODE_KEYS
    if unknown:
        _fail(path, f"unknown node keys {sorted(unknown)}")
    for key in ("id", "name", "type"):
        if not isinstance(node.get(key), str) or not node[key]:
            _fail(path, f"'{key}' must be a non-empty string")
    ntype = node["type"]
    if ntype not in NODE_TYPES:
        _fail(path, f"type '{ntype}' not in {NODE_TYPES}")
    for key in ("x", "y", "width", "height"):
        if key in node and not _is_num(node[key]):
            _fail(path, f"'{key}' must be a number")
    for key in ("width", "height"):
        if key in node and node[key] < 0:
            _fail(path, f"'{key}' must be >= 0")

    layout = node.get("layout")
    if layout is not None:
        if ntype not in CONTAINER_TYPES:
            _fail(path, f"'layout' only allowed on {sorted(CONTAINER_TYPES)}")
        if not isinstance(layout, dict):
            _fail(path, "'layout' must be an object")
        mode = layout.get("mode", "NONE")
        if mode not in LAYOUT_MODES:
            _fail(path, f"layout.mode '{mode}' not in {LAYOUT_MODES}")
        if "gap" in layout and not _is_num(layout["gap"]):
            _fail(path, "layout.gap must be a number")
        if "padding" in layout:
            pad = layout["padding"]
            if not (isinstance(pad, list) and len(pad) == 4 and all(_is_num(p) for p in pad)):
                _fail(path, "layout.padding must be [top, right, bottom, left] numbers")
        if "align" in layout and layout["align"] not in ALIGN_VALUES:
            _fail(path, f"layout.align not in {ALIGN_VALUES}")

    if "text" in node:
        if ntype != "TEXT":
            _fail(path, "'text' only allowed on TEXT nodes")
        if not isinstance(node["text"], str):
            _fail(path, "'text' must be a string")
    if "style" in node and not isinstance(node["style"], dict):
        _fail(path, "'style' must be an object")
    for key in ("fill", "stroke", "component"):
        if key in node and not isinstance(node[key], str):
            _fail(path, f"'{key}' must be a string")

    children = node.get("children")
    if children is not None:
        if ntype not in CONTAINER_TYPES:
            _fail(path, f"'children' only allowed on {sorted(CONTAINER_TYPES)}")
        if not isinstance(children, list):
            _fail(path, "'children' must be a list")
        seen: set[str] = set()
        for i, child in enumerate(children):
            validate_node(child, f"{path}.children[{i}]")
            if child["id"] in seen:
                _fail(f"{path}.children[{i}]", f"duplicate sibling id '{child['id']}'")
            seen.add(child["id"])


@dataclass
class Example:
    id: str
    task: str
    instruction: str
    input: dict[str, Any]
    output: Any
    eval: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def output_text(self) -> str:
        """The target response as text (JSON values are serialized compactly)."""
        if isinstance(self.output, str):
            return self.output
        return json.dumps(self.output, ensure_ascii=False, separators=(",", ":"))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "task": self.task,
            "instruction": self.instruction,
            "input": self.input,
            "output": self.output,
        }
        if self.eval:
            d["eval"] = self.eval
        if self.meta:
            d["meta"] = self.meta
        return d


def validate_example(raw: Any, where: str = "example") -> Example:
    """Validate a raw dict and return an Example. Raises SchemaError."""
    if not isinstance(raw, dict):
        _fail(where, "example must be an object")
    unknown = set(raw) - _EXAMPLE_KEYS
    if unknown:
        _fail(where, f"unknown example keys {sorted(unknown)}")
    for key in ("id", "task", "instruction"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            _fail(where, f"'{key}' must be a non-empty string")
    if raw["task"] not in TASKS:
        _fail(where, f"task '{raw['task']}' not in {TASKS}")
    inp = raw.get("input")
    if not isinstance(inp, dict):
        _fail(where, "'input' must be an object")
    if "tree" not in inp:
        _fail(where, "'input.tree' is required")
    validate_node(inp["tree"], f"{where}.input.tree")
    if "tokens" in inp and not isinstance(inp["tokens"], dict):
        _fail(where, "'input.tokens' must be an object")
    if "output" not in raw or raw["output"] is None or raw["output"] == "":
        _fail(where, "'output' is required")
    ev = raw.get("eval", {})
    if not isinstance(ev, dict):
        _fail(where, "'eval' must be an object")
    if "must_contain" in ev and not (
        isinstance(ev["must_contain"], list) and all(isinstance(s, str) for s in ev["must_contain"])
    ):
        _fail(where, "'eval.must_contain' must be a list of strings")
    if ev.get("json") and isinstance(raw["output"], str):
        try:
            json.loads(raw["output"])
        except json.JSONDecodeError as e:
            _fail(where, f"eval.json is true but output is not valid JSON: {e}")
    return Example(
        id=raw["id"],
        task=raw["task"],
        instruction=raw["instruction"],
        input=inp,
        output=raw["output"],
        eval=ev,
        meta=raw.get("meta", {}) or {},
    )
