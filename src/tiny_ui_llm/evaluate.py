"""Score model outputs on the sample UI tasks.

Two modes:

    # generate with base (+ adapter) and score
    tiny-ui-eval --adapter outputs/smollm2-135m-ui-lora --examples data/samples/eval.jsonl

    # score predictions you already have (JSONL of {"id": ..., "prediction": ...})
    tiny-ui-eval --examples data/samples/eval.jsonl --predictions preds.jsonl

Metrics per example (all in [0, 1]):
  - must_contain: fraction of eval.must_contain strings found (case-insensitive)
  - json_valid:   prediction parses as JSON (only for eval.json examples)
  - field_match:  for JSON targets, fraction of target top-level keys whose values match
  - exact:        normalized exact match (JSON-equal for JSON targets, whitespace-normalized text)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .schema import Example

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def _strip_fences(text: str) -> str:
    return _FENCE.sub("", text.strip()).strip()


def _try_json(text: str) -> tuple[bool, Any]:
    try:
        return True, json.loads(_strip_fences(text))
    except (json.JSONDecodeError, TypeError):
        return False, None


def _norm(text: str) -> str:
    return " ".join(_strip_fences(text).split()).lower()


def score_example(ex: Example, prediction: str) -> dict[str, Any]:
    ev = ex.eval or {}
    res: dict[str, Any] = {"id": ex.id, "task": ex.task}
    must = ev.get("must_contain") or []
    if must:
        low = prediction.lower()
        res["must_contain"] = sum(s.lower() in low for s in must) / len(must)
    is_json_task = bool(ev.get("json")) or not isinstance(ex.output, str)
    if is_json_task:
        ok, parsed = _try_json(prediction)
        res["json_valid"] = float(ok)
        target = ex.output if not isinstance(ex.output, str) else json.loads(ex.output)
        res["exact"] = float(ok and parsed == target)
        if isinstance(target, dict) and target:
            got = parsed if isinstance(parsed, dict) else {}
            res["field_match"] = sum(got.get(k) == v for k, v in target.items()) / len(target)
    else:
        res["exact"] = float(_norm(prediction) == _norm(ex.output_text))
    return res


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = ("must_contain", "json_valid", "field_match", "exact")

    def avg(subset: list[dict[str, Any]]) -> dict[str, float]:
        out = {}
        for m in metrics:
            vals = [r[m] for r in subset if m in r]
            if vals:
                out[m] = round(sum(vals) / len(vals), 4)
        return out

    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    return {"n": len(rows), "overall": avg(rows),
            "by_task": {t: {"n": len(v), **avg(v)} for t, v in sorted(by_task.items())}}


def score(examples: list[Example], predictions: dict[str, str]) -> dict[str, Any]:
    missing = [e.id for e in examples if e.id not in predictions]
    if missing:
        raise SystemExit(f"missing predictions for ids: {missing}")
    rows = [score_example(e, predictions[e.id]) for e in examples]
    return {"summary": aggregate(rows), "examples": rows}


def _print_summary(summary: dict[str, Any]) -> None:
    print(f"examples: {summary['n']}")
    print("overall: " + json.dumps(summary["overall"]))
    for task, m in summary["by_task"].items():
        print(f"  {task:22s} " + json.dumps(m))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--examples", default="data/samples/eval.jsonl")
    ap.add_argument("--predictions", help="JSONL with {id, prediction}; skips generation")
    ap.add_argument("--adapter", help="LoRA adapter dir (generation mode)")
    ap.add_argument("--out", help="write the full report JSON here")
    ap.add_argument("--save-predictions", help="write generated predictions JSONL here")
    args = ap.parse_args(argv)

    from .data import DEFAULT_SYSTEM_PROMPT, load_jsonl, to_messages

    examples = load_jsonl(args.examples)
    if args.predictions:
        preds = {}
        for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                preds[r["id"]] = r["prediction"]
    else:
        from .config import load_config
        from .modeling import generate, load_for_inference

        cfg = load_config(args.config, args.overrides)
        model, tok = load_for_inference(cfg, args.adapter)
        system = cfg.data.system_prompt or DEFAULT_SYSTEM_PROMPT
        preds = {}
        for ex in examples:
            preds[ex.id] = generate(model, tok, to_messages(ex, system, include_response=False),
                                    cfg.generate.max_new_tokens, cfg.generate.temperature,
                                    cfg.generate.top_p)
            print(f"[{ex.id}] {preds[ex.id][:200]!r}")
        if args.save_predictions:
            with open(args.save_predictions, "w", encoding="utf-8") as f:
                for k, v in preds.items():
                    f.write(json.dumps({"id": k, "prediction": v}, ensure_ascii=False) + "\n")

    report = score(examples, preds)
    _print_summary(report["summary"])
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
