"""Deterministic synthetic data generator for the sample dataset.

Targets are computed from the trees by small reference functions (layout
description, auto-layout inference, token propagation, tree -> CSS), so the
sample answers are internally consistent. This is a seed set for smoke tests,
not a real training corpus.

    python -m tiny_ui_llm.synth --out data/samples
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any

from .schema import validate_example

Node = dict[str, Any]


# ---------------------------------------------------------------------------
# Base designs (ground-truth names; auto-layout where it applies)
# ---------------------------------------------------------------------------

def _text(id_: str, name: str, text: str, x: float, y: float, w: float, h: float,
          size: int = 14, weight: int = 400, fill: str = "{color.text}") -> Node:
    return {"id": id_, "name": name, "type": "TEXT", "x": x, "y": y, "width": w, "height": h,
            "text": text, "fill": fill, "style": {"fontSize": size, "fontWeight": weight}}


def _rect(id_: str, name: str, x: float, y: float, w: float, h: float,
          fill: str, radius: float | None = None, type_: str = "RECTANGLE") -> Node:
    n: Node = {"id": id_, "name": name, "type": type_, "x": x, "y": y, "width": w, "height": h,
               "fill": fill}
    if radius is not None:
        n["radius"] = radius
    return n


def login_card() -> Node:
    return {
        "id": "1:1", "name": "Login Card", "type": "FRAME", "x": 0, "y": 0,
        "width": 320, "height": 236, "fill": "{color.surface}", "radius": 12,
        "layout": {"mode": "VERTICAL", "gap": 12, "padding": [24, 24, 24, 24], "align": "START"},
        "children": [
            _text("1:2", "Title", "Sign in", 24, 24, 272, 28, size=22, weight=700),
            _rect("1:3", "Email Input", 24, 64, 272, 40, "{color.input}", radius=8),
            _rect("1:4", "Password Input", 24, 116, 272, 40, "{color.input}", radius=8),
            {"id": "1:5", "name": "Submit Button", "type": "INSTANCE", "component": "Button/Primary",
             "x": 24, "y": 168, "width": 272, "height": 44, "fill": "{color.primary}", "radius": 8,
             "layout": {"mode": "HORIZONTAL", "gap": 0, "padding": [12, 16, 12, 16], "align": "CENTER"},
             "children": [_text("1:6", "Label", "Continue", 112, 180, 64, 20, size=16, weight=600,
                                fill="{color.onPrimary}")]},
        ],
    }


def nav_bar() -> Node:
    return {
        "id": "2:1", "name": "Nav Bar", "type": "FRAME", "x": 0, "y": 0,
        "width": 390, "height": 56, "fill": "{color.surface}",
        "layout": {"mode": "HORIZONTAL", "gap": 16, "padding": [12, 16, 12, 16], "align": "CENTER"},
        "children": [
            _rect("2:2", "Back Icon", 16, 16, 24, 24, "{color.text}", type_="VECTOR"),
            _text("2:3", "Page Title", "Settings", 56, 16, 278, 24, size=18, weight=600),
            _rect("2:4", "Menu Icon", 350, 16, 24, 24, "{color.text}", type_="VECTOR"),
        ],
    }


def product_card() -> Node:
    return {
        "id": "3:1", "name": "Product Card", "type": "COMPONENT", "x": 0, "y": 0,
        "width": 240, "height": 312, "fill": "{color.surface}", "radius": 16,
        "layout": {"mode": "VERTICAL", "gap": 8, "padding": [12, 12, 16, 12], "align": "START"},
        "children": [
            _rect("3:2", "Product Image", 12, 12, 216, 180, "{color.muted}", radius=12),
            _text("3:3", "Product Name", "Canvas Tote", 12, 200, 216, 22, size=16, weight=600),
            _text("3:4", "Price", "$24.00", 12, 230, 216, 20, size=14, fill="{color.subtle}"),
            {"id": "3:5", "name": "Add Button", "type": "INSTANCE", "component": "Button/Secondary",
             "x": 12, "y": 258, "width": 216, "height": 38, "fill": "{color.primary}", "radius": 8,
             "layout": {"mode": "HORIZONTAL", "gap": 0, "padding": [9, 16, 9, 16], "align": "CENTER"},
             "children": [_text("3:6", "Label", "Add to cart", 80, 267, 80, 20, size=14, weight=600,
                                fill="{color.onPrimary}")]},
        ],
    }


def profile_row() -> Node:
    return {
        "id": "4:1", "name": "Profile Row", "type": "FRAME", "x": 0, "y": 0,
        "width": 348, "height": 72, "fill": "{color.surface}",
        "layout": {"mode": "HORIZONTAL", "gap": 12, "padding": [12, 16, 12, 16], "align": "CENTER"},
        "children": [
            _rect("4:2", "Avatar", 16, 12, 48, 48, "{color.muted}", radius=24, type_="ELLIPSE"),
            {"id": "4:3", "name": "Text Stack", "type": "FRAME", "x": 76, "y": 15,
             "width": 220, "height": 42,
             "layout": {"mode": "VERTICAL", "gap": 2, "padding": [0, 0, 0, 0], "align": "START"},
             "children": [
                 _text("4:4", "Display Name", "Jamie Park", 76, 15, 220, 22, size=16, weight=600),
                 _text("4:5", "Handle", "@jamie", 76, 39, 220, 18, size=13, fill="{color.subtle}"),
             ]},
            _rect("4:6", "Chevron", 308, 24, 24, 24, "{color.subtle}", type_="VECTOR"),
        ],
    }


def toolbar() -> Node:
    return {
        "id": "5:1", "name": "Toolbar", "type": "FRAME", "x": 0, "y": 0,
        "width": 168, "height": 48, "fill": "{color.surface}", "radius": 10,
        "layout": {"mode": "HORIZONTAL", "gap": 8, "padding": [8, 8, 8, 8], "align": "CENTER"},
        "children": [
            _rect("5:2", "Bold Button", 8, 8, 32, 32, "{color.muted}", radius=6),
            _rect("5:3", "Italic Button", 48, 8, 32, 32, "{color.muted}", radius=6),
            _rect("5:4", "Underline Button", 88, 8, 32, 32, "{color.muted}", radius=6),
            _rect("5:5", "Link Button", 128, 8, 32, 32, "{color.muted}", radius=6),
        ],
    }


def stats_panel() -> Node:
    return {
        "id": "6:1", "name": "Stats Panel", "type": "FRAME", "x": 0, "y": 0,
        "width": 280, "height": 156, "fill": "{color.surface}", "radius": 12,
        "layout": {"mode": "VERTICAL", "gap": 16, "padding": [20, 20, 20, 20], "align": "START"},
        "children": [
            _text("6:2", "Heading", "This week", 20, 20, 240, 24, size=18, weight=700),
            _text("6:3", "Metric Value", "1,284", 20, 60, 240, 40, size=32, weight=700,
                  fill="{color.primary}"),
            _text("6:4", "Metric Caption", "Active users", 20, 116, 240, 20, size=14,
                  fill="{color.subtle}"),
        ],
    }


DESIGNS = {
    "login": login_card,
    "nav": nav_bar,
    "product": product_card,
    "profile": profile_row,
    "toolbar": toolbar,
    "stats": stats_panel,
}

TOKENS = {
    "color.primary": "#4F46E5",
    "color.onPrimary": "#FFFFFF",
    "color.surface": "#FFFFFF",
    "color.input": "#F3F4F6",
    "color.muted": "#E5E7EB",
    "color.text": "#111827",
    "color.subtle": "#6B7280",
}


# ---------------------------------------------------------------------------
# Reference functions (the "ground truth" for each task)
# ---------------------------------------------------------------------------

def iter_nodes(node: Node):
    yield node
    for c in node.get("children", []) or []:
        yield from iter_nodes(c)


def strip_layout(node: Node) -> Node:
    """Remove auto-layout from the root only (children keep absolute positions)."""
    n = copy.deepcopy(node)
    n["layout"] = {"mode": "NONE"}
    return n


def _pad_str(p: list[float]) -> str:
    if len(set(p)) == 1:
        return f"{p[0]:g}px on all sides"
    return f"{p[0]:g}/{p[1]:g}/{p[2]:g}/{p[3]:g}px (top/right/bottom/left)"


def describe_layout(node: Node) -> str:
    lay = node.get("layout", {}) or {}
    mode = lay.get("mode", "NONE")
    kids = node.get("children", []) or []
    head = f"'{node['name']}' is a {node['width']:g}x{node['height']:g} {node['type'].lower()}"
    if mode == "NONE":
        s = head + " with absolutely positioned children."
    else:
        s = (f"{head} using {mode.lower()} auto-layout with a {lay.get('gap', 0):g}px gap, "
             f"padding {_pad_str(lay.get('padding', [0, 0, 0, 0]))}, "
             f"aligned {lay.get('align', 'START').lower().replace('_', '-')}.")
    if kids:
        order = "top to bottom" if mode == "VERTICAL" else "left to right"
        items = ", ".join(f"{c['name']} ({c['type'].lower()})" for c in kids)
        s += f" It contains {len(kids)} children, {order}: {items}."
    return s


def infer_autolayout(node: Node) -> dict[str, Any]:
    """Infer auto-layout settings from absolutely positioned direct children."""
    kids = node.get("children", []) or []
    if len(kids) < 2:
        raise ValueError("need >= 2 children")
    xs = sorted(kids, key=lambda c: c["x"])
    ys = sorted(kids, key=lambda c: c["y"])
    x_overlap = any(b["x"] < a["x"] + a["width"] for a, b in zip(xs, xs[1:]))
    mode = "VERTICAL" if x_overlap else "HORIZONTAL"
    seq = ys if mode == "VERTICAL" else xs
    if mode == "VERTICAL":
        gaps = [b["y"] - (a["y"] + a["height"]) for a, b in zip(seq, seq[1:])]
    else:
        gaps = [b["x"] - (a["x"] + a["width"]) for a, b in zip(seq, seq[1:])]
    gap = round(sum(gaps) / len(gaps))
    nx, ny = node.get("x", 0), node.get("y", 0)
    top = min(c["y"] for c in kids) - ny
    left = min(c["x"] for c in kids) - nx
    bottom = ny + node["height"] - max(c["y"] + c["height"] for c in kids)
    right = nx + node["width"] - max(c["x"] + c["width"] for c in kids)
    out: dict[str, Any] = {"mode": mode, "gap": gap, "padding": [top, right, bottom, left]}
    if len(set(gaps)) > 1:
        out["note"] = "gaps were uneven; using the rounded average"
    return out


def token_refs(node: Node) -> dict[str, list[str]]:
    """token name -> ids of nodes whose fill/stroke references it."""
    refs: dict[str, list[str]] = {}
    for n in iter_nodes(node):
        for key in ("fill", "stroke"):
            v = n.get(key)
            if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
                refs.setdefault(v[1:-1], []).append(n["id"])
    return refs


def apply_token_change(node: Node, name: str, value: str) -> dict[str, Any]:
    return {"tokens": {name: value}, "affected_nodes": token_refs(node).get(name, [])}


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def tree_to_css(node: Node, tokens: dict[str, str]) -> str:
    """Emit simplified CSS: one class per container/text node, flexbox for auto-layout."""
    rules: list[str] = []

    def color(v: str | None) -> str | None:
        if v is None:
            return None
        if v.startswith("{") and v.endswith("}"):
            return f"var(--{slug(v[1:-1])})"
        return v

    def walk(n: Node, is_root: bool) -> None:
        decl: list[str] = []
        lay = n.get("layout", {}) or {}
        mode = lay.get("mode", "NONE")
        if mode != "NONE":
            decl.append("display: flex")
            decl.append(f"flex-direction: {'column' if mode == 'VERTICAL' else 'row'}")
            if lay.get("gap"):
                decl.append(f"gap: {lay['gap']:g}px")
            p = lay.get("padding", [0, 0, 0, 0])
            if any(p):
                decl.append("padding: " + " ".join(f"{v:g}px" for v in p))
            align = {"START": "flex-start", "CENTER": "center", "END": "flex-end",
                     "SPACE_BETWEEN": "space-between"}[lay.get("align", "START")]
            if align == "space-between":
                decl.append("justify-content: space-between")
            else:
                decl.append(f"align-items: {align}")
        if is_root or n["type"] in ("RECTANGLE", "ELLIPSE", "VECTOR", "INSTANCE"):
            decl.append(f"width: {n['width']:g}px")
            decl.append(f"height: {n['height']:g}px")
        c = color(n.get("fill"))
        if c:
            decl.append(("color: " if n["type"] == "TEXT" else "background: ") + c)
        if n.get("radius"):
            decl.append(f"border-radius: {n['radius']:g}px")
        st = n.get("style", {}) or {}
        if "fontSize" in st:
            decl.append(f"font-size: {st['fontSize']}px")
        if "fontWeight" in st:
            decl.append(f"font-weight: {st['fontWeight']}")
        if decl:
            rules.append(f".{slug(n['name'])} {{ " + "; ".join(decl) + "; }")
        for ch in n.get("children", []) or []:
            walk(ch, False)

    used = sorted(token_refs(node))
    if used:
        rules.append(":root { " + "; ".join(f"--{slug(t)}: {tokens[t]}" for t in used) + "; }")
    walk(node, True)
    return "\n".join(rules)


def component_outline(node: Node, depth: int = 0) -> str:
    lines = []
    label = f"{node['name']} [{node['type']}"
    if node.get("component"):
        label += f" of {node['component']}"
    label += "]"
    lines.append("  " * depth + "- " + label)
    for c in node.get("children", []) or []:
        lines.append(component_outline(c, depth + 1))
    return "\n".join(lines)


def genericize_names(node: Node) -> tuple[Node, dict[str, str]]:
    """Replace names with Figma-default style names; return (tree, id->true name)."""
    n = copy.deepcopy(node)
    counter = {"n": 1}
    truth: dict[str, str] = {}
    default = {"FRAME": "Frame", "GROUP": "Group", "COMPONENT": "Component", "INSTANCE": "Instance",
               "TEXT": "Text", "RECTANGLE": "Rectangle", "ELLIPSE": "Ellipse", "VECTOR": "Vector"}
    for m in iter_nodes(n):
        truth[m["id"]] = m["name"]
        m["name"] = f"{default[m['type']]} {counter['n']}"
        counter["n"] += 1
    return n, truth


# ---------------------------------------------------------------------------
# Example builders
# ---------------------------------------------------------------------------

def _ex(id_: str, task: str, instruction: str, inp: dict, output: Any, ev: dict) -> dict:
    return {"id": id_, "task": task, "instruction": instruction, "input": inp,
            "output": output, "eval": ev}


def build_examples() -> list[dict[str, Any]]:
    exs: list[dict[str, Any]] = []
    for key, fn in DESIGNS.items():
        tree = fn()
        mode = tree["layout"]["mode"].lower()
        exs.append(_ex(f"{key}-describe", "describe_layout",
                       "Describe the layout of this frame in one or two sentences.",
                       {"tree": tree}, describe_layout(tree),
                       {"must_contain": [mode, tree["name"]]}))

        generic, truth = genericize_names(tree)
        exs.append(_ex(f"{key}-rename", "rename_layers",
                       "Rename the layers with meaningful names. Reply with a JSON object "
                       "mapping node id to new name.",
                       {"tree": generic}, truth,
                       {"json": True, "must_contain": [tree["children"][0]["name"]]}))

        flat = strip_layout(tree)
        exs.append(_ex(f"{key}-autolayout", "suggest_autolayout",
                       "This frame has no auto-layout. Suggest auto-layout settings for it as "
                       "JSON with keys mode, gap and padding [top, right, bottom, left].",
                       {"tree": flat}, infer_autolayout(flat),
                       {"json": True, "must_contain": [infer_autolayout(flat)["mode"]]}))

        exs.append(_ex(f"{key}-css", "tree_to_css",
                       "Convert this node tree to simplified CSS using flexbox for auto-layout "
                       "and CSS variables for tokens. Reply with CSS only.",
                       {"tree": tree, "tokens": TOKENS}, tree_to_css(tree, TOKENS),
                       {"must_contain": ["display: flex", f".{slug(tree['name'])}"]}))

        if any(n["type"] in ("COMPONENT", "INSTANCE") for n in iter_nodes(tree)):
            exs.append(_ex(f"{key}-components", "component_structure",
                           "List the component structure of this design as an indented outline, "
                           "marking components and instances.",
                           {"tree": tree}, component_outline(tree),
                           {"must_contain": [n["component"] for n in iter_nodes(tree)
                                             if n.get("component")]}))

    token_changes = [
        ("login", "color.primary", "#0EA5E9"),
        ("product", "color.primary", "#16A34A"),
        ("profile", "color.subtle", "#4B5563"),
        ("stats", "color.text", "#0F172A"),
        ("toolbar", "color.muted", "#D1D5DB"),
        ("nav", "color.surface", "#F9FAFB"),
    ]
    for key, name, value in token_changes:
        tree = DESIGNS[key]()
        out = apply_token_change(tree, name, value)
        exs.append(_ex(f"{key}-token-{slug(name)}", "apply_token_change",
                       f"Change the design token {name} to {value}. Reply with JSON containing "
                       "the updated tokens and the ids of nodes that will change.",
                       {"tree": tree, "tokens": TOKENS}, out,
                       {"json": True, "must_contain": [value] + out["affected_nodes"][:1]}))
    for e in exs:
        validate_example(e, e["id"])
    return exs


# Held-out designs/tasks for the sample eval split.
EVAL_IDS = {"stats-describe", "toolbar-autolayout", "profile-rename", "nav-css",
            "product-components", "stats-token-color-text"}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/samples")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exs = build_examples()
    train = [e for e in exs if e["id"] not in EVAL_IDS]
    evals = [e for e in exs if e["id"] in EVAL_IDS]
    for name, rows in (("train.jsonl", train), ("eval.jsonl", evals)):
        with (out / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(train)} train / {len(evals)} eval examples to {out}")

if __name__ == "__main__":
    main()
