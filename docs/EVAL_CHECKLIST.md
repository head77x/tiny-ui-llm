# Eval checklist for the sample UI tasks

`tiny-ui-eval` computes automatic metrics (see the module docstring). Use this
checklist for a quick manual review of generations as well — tiny models can
score on keywords while being structurally wrong.

| Task | Automatic metrics | Manual check |
|---|---|---|
| `describe_layout` | must_contain (layout direction, frame name) | Direction, gap, padding and child order are correct; no invented children |
| `rename_layers` | json_valid, field_match, exact | Every node id present; names are semantic (e.g. "Submit Button", not "Rectangle 3"); ids unchanged |
| `suggest_autolayout` | json_valid, field_match, exact | `mode` matches the visual stacking; `gap` and `padding` match geometry |
| `apply_token_change` | json_valid, field_match, exact | Only the requested token changed; `affected_nodes` lists exactly the nodes that reference it |
| `tree_to_css` | must_contain, exact | Valid CSS; flex direction matches layout mode; tokens become `var(--...)` |
| `component_structure` | must_contain (component names), exact | Hierarchy indentation matches the tree; instances name their main component |

General:

- [ ] Output follows the requested format only (JSON only / CSS only), no chatter.
- [ ] Ran on `data/samples/eval.jsonl` (held out from `train.jsonl`).
- [ ] Compared base model vs. base + adapter with the same config and greedy decoding.
- [ ] Recorded the base model id, adapter dir, and config in the report (`--out report.json`).

Note: the sample eval split has only 6 examples. Numbers on it are a smoke
signal, not a benchmark. Build a larger held-out set before drawing conclusions.
