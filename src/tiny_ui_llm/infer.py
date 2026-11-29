"""Run a UI prompt through the base model (optionally + a LoRA adapter).

    # from a dataset example
    tiny-ui-infer --adapter outputs/smollm2-135m-ui-lora \\
        --examples data/samples/eval.jsonl --id stats-describe

    # from your own tree
    tiny-ui-infer --adapter outputs/smollm2-135m-ui-lora \\
        --tree my_frame.json --instruction "Suggest auto-layout settings as JSON."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .data import DEFAULT_SYSTEM_PROMPT, load_jsonl, to_messages
from .schema import Example, validate_node


def build_example(args) -> Example:
    if args.examples:
        exs = load_jsonl(args.examples)
        if args.id:
            matches = [e for e in exs if e.id == args.id]
            if not matches:
                raise SystemExit(f"no example with id '{args.id}' in {args.examples}")
            return matches[0]
        return exs[0]
    if not (args.tree and args.instruction):
        raise SystemExit("give --examples [--id] or both --tree and --instruction")
    tree = json.loads(Path(args.tree).read_text(encoding="utf-8"))
    validate_node(tree)
    inp = {"tree": tree}
    if args.tokens:
        inp["tokens"] = json.loads(Path(args.tokens).read_text(encoding="utf-8"))
    return Example(id="cli", task="describe_layout", instruction=args.instruction,
                   input=inp, output="-")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--adapter", help="LoRA adapter dir from tiny-ui-train (omit for base model)")
    ap.add_argument("--examples", help="JSONL dataset to take the prompt from")
    ap.add_argument("--id", help="example id inside --examples")
    ap.add_argument("--tree", help="path to a UI node tree JSON file")
    ap.add_argument("--tokens", help="optional design tokens JSON file")
    ap.add_argument("--instruction", help="instruction to apply to --tree")
    ap.add_argument("--show-prompt", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    ex = build_example(args)
    messages = to_messages(ex, cfg.data.system_prompt or DEFAULT_SYSTEM_PROMPT, include_response=False)
    if args.show_prompt:
        print(messages[-1]["content"])
        print("-" * 40)

    from .modeling import generate, load_for_inference

    model, tok = load_for_inference(cfg, args.adapter)
    print(generate(model, tok, messages, cfg.generate.max_new_tokens,
                   cfg.generate.temperature, cfg.generate.top_p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
