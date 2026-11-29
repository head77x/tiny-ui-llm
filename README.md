# tiny-ui-llm

Open-source framework for fine-tuning **tiny local LLMs** to specialize in
**Figma-like UI tasks**: reading layout/node trees, design tokens, component
structure, and following edit instructions. v0 is text-only.

## 한국어 요약

`tiny-ui-llm`은 작은 로컬 LLM(기본: `HuggingFaceTB/SmolLM2-135M-Instruct`, 135M 파라미터)을
Figma 스타일 UI 작업에 특화시키기 위한 오픈소스 파인튜닝 프레임워크입니다.

- **입력**: 단순화된 Figma 노드 트리(JSON), 디자인 토큰, 자연어 지시문
- **작업 예시**: 레이아웃 설명, 레이어 이름 변경, 오토레이아웃 제안, 디자인 토큰 변경 적용, 트리 → CSS 변환, 컴포넌트 구조 정리
- **학습 방식**: Hugging Face `transformers` + `peft` LoRA(옵션: CUDA에서 QLoRA)
- **빠른 시작**: `pip install -e ".[train,dev]"` → `tiny-ui-train --config configs/smoke.yaml` → `tiny-ui-infer` / `tiny-ui-eval`
- 베이스 모델은 `configs/default.yaml`의 `model.id` 값만 바꾸면 교체할 수 있습니다 (예: `google/gemma-3-270m`, `Qwen/Qwen3-0.6B`).
- v0은 텍스트 전용이며, 이미지(스크린샷) 입력을 위한 VLM 경로는 추후 확장 예정입니다.
- 실제로 검증된 범위는 아래 [Verification status](#verification-status) 섹션을 참고하세요.

---

## What's in the box

```
configs/default.yaml        # model id, LoRA, batch, lr, epochs, output dir, data paths
configs/smoke.yaml          # a few CPU steps for a smoke run
data/samples/*.jsonl        # synthetic sample data (train 26 / eval 6)
src/tiny_ui_llm/
  schema.py                 # dataset + node-tree schema and validator (no torch)
  data.py                   # JSONL loader -> chat/SFT messages (no torch)
  synth.py                  # deterministic generator for the sample data
  train.py                  # LoRA / QLoRA SFT (transformers Trainer + PEFT)
  infer.py                  # base + adapter inference on a UI prompt
  evaluate.py               # metrics on the sample tasks
  modeling.py               # model/tokenizer loading, generation
scripts/make_tiny_test_model.py  # offline random tiny model for pipeline smoke tests
docs/EVAL_CHECKLIST.md      # manual eval checklist
tests/                      # schema / loader / config / eval tests
```

## Install

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"          # torch, transformers, peft, accelerate, pytest
# optional, CUDA only:
pip install -e ".[qlora]"              # bitsandbytes for 4-bit QLoRA
```

Only the data tooling and tests? `pip install -e ".[dev]"` (just `pyyaml` + `pytest`).

## Tasks

| `task` | What the model learns | Target format |
|---|---|---|
| `describe_layout` | Summarize a frame's layout (direction, gap, padding, children) | text |
| `rename_layers` | Replace default names ("Rectangle 3") with semantic ones | JSON `{node_id: name}` |
| `suggest_autolayout` | Infer auto-layout from absolutely positioned children | JSON `{mode, gap, padding}` |
| `apply_token_change` | Apply a design-token edit and list affected nodes | JSON `{tokens, affected_nodes}` |
| `tree_to_css` | Emit simplified flexbox CSS + CSS variables for tokens | CSS |
| `component_structure` | Outline components / instances in the tree | indented text |

## Data format

One JSON object per line (JSONL):

```json
{
  "id": "login-autolayout",
  "task": "suggest_autolayout",
  "instruction": "This frame has no auto-layout. Suggest auto-layout settings ...",
  "input": {
    "tree": {
      "id": "1:1", "name": "Login Card", "type": "FRAME",
      "x": 0, "y": 0, "width": 320, "height": 236,
      "layout": {"mode": "NONE"},
      "children": [
        {"id": "1:2", "name": "Title", "type": "TEXT", "x": 24, "y": 24,
         "width": 272, "height": 28, "text": "Sign in", "fill": "{color.text}"}
      ]
    },
    "tokens": {"color.text": "#111827"}
  },
  "output": {"mode": "VERTICAL", "gap": 12, "padding": [24, 24, 24, 24]},
  "eval": {"json": true, "must_contain": ["VERTICAL"]}
}
```

- `input.tree` (required): a node. Node keys: `id`, `name`, `type`
  (`FRAME | GROUP | COMPONENT | INSTANCE | TEXT | RECTANGLE | ELLIPSE | VECTOR`),
  optional `x, y, width, height`, `layout` (`mode: NONE|HORIZONTAL|VERTICAL`, `gap`,
  `padding: [t, r, b, l]`, `align`), `fill`/`stroke` (hex or `{token.ref}`), `radius`,
  `opacity`, `text` + `style` (TEXT only), `component` (main component name for
  instances), `children` (containers only).
- `input.tokens` (optional): flat `{name: value}` design tokens.
- `output` (required): a string, or any JSON value (serialized compactly as the target).
- `eval` (optional): `must_contain` strings and `json: true` for JSON targets.

The full validator lives in [`src/tiny_ui_llm/schema.py`](src/tiny_ui_llm/schema.py).
The loader turns each example into chat messages
(`system` → `user` = instruction + tree/tokens as JSON code blocks → `assistant` = output),
which are rendered with the base model's own chat template during training.

Validate a data file without loading a model:

```bash
tiny-ui-train --dry-run --set 'data.train_files=[my_data.jsonl]'
```

Regenerate the sample set: `python -m tiny_ui_llm.synth --out data/samples`.
The sample targets are computed from the trees by reference functions in
`synth.py`, so they are self-consistent, but the set is tiny (32 examples) —
it is for smoke tests, not for producing a useful model.

## Train

```bash
# real run (GPU recommended; 135M also trains on CPU, slowly)
tiny-ui-train --config configs/default.yaml

# smoke run: 4 optimizer steps, tiny LoRA
tiny-ui-train --config configs/smoke.yaml

# override anything with --set
tiny-ui-train --config configs/default.yaml --set train.epochs=5 --set lora.r=32

# QLoRA (CUDA + bitsandbytes)
tiny-ui-train --config configs/default.yaml --set model.load_in_4bit=true
```

The adapter, tokenizer, and the resolved config (`tiny_ui_llm_config.yaml`) are
saved to `train.output_dir`. Loss is masked to assistant tokens by default
(`data.train_on_prompt: false`). Set `lora.enabled: false` for a full fine-tune.

### Offline smoke test (no Hub access)

`scripts/make_tiny_test_model.py` builds a ~140K-parameter **random** Llama model
and a BPE tokenizer trained on the sample data, entirely locally. It exercises
the full pipeline when Hugging Face Hub is unreachable (CI, sandboxes). Its
outputs are noise.

```bash
python scripts/make_tiny_test_model.py --out outputs/tiny-test-model
tiny-ui-train --config configs/smoke.yaml --set model.id=outputs/tiny-test-model
tiny-ui-infer --config configs/smoke.yaml --set model.id=outputs/tiny-test-model \
  --adapter outputs/smoke --examples data/samples/eval.jsonl --id stats-describe
tiny-ui-eval  --config configs/smoke.yaml --set model.id=outputs/tiny-test-model \
  --adapter outputs/smoke --examples data/samples/eval.jsonl
```

## Inference

```bash
# a prompt from the dataset
tiny-ui-infer --adapter outputs/smollm2-135m-ui-lora \
  --examples data/samples/eval.jsonl --id toolbar-autolayout --show-prompt

# your own tree
tiny-ui-infer --adapter outputs/smollm2-135m-ui-lora \
  --tree my_frame.json --tokens my_tokens.json \
  --instruction "Convert this node tree to simplified CSS. Reply with CSS only."
```

Omit `--adapter` to run the base model for comparison. Use the same
`--config` / `--set model.id=...` you trained with.

## Evaluate

```bash
# generate + score
tiny-ui-eval --adapter outputs/smollm2-135m-ui-lora \
  --examples data/samples/eval.jsonl --out report.json --save-predictions preds.jsonl

# score existing predictions ({"id": ..., "prediction": ...} per line), no model needed
tiny-ui-eval --examples data/samples/eval.jsonl --predictions preds.jsonl
```

Metrics: `must_contain`, `json_valid`, `field_match` (JSON top-level keys), and
normalized `exact`, overall and per task. See also the manual
[eval checklist](docs/EVAL_CHECKLIST.md).

## Swapping the base model

The base model is just `model.id` in the config (any HF causal LM with a chat
template, or a local path):

```bash
tiny-ui-train --config configs/default.yaml \
  --set model.id=google/gemma-3-270m --set train.output_dir=outputs/gemma3-270m-ui-lora
```

| Model | Size | Notes |
|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` (default) | 135M | Apache-2.0, 8K context, trains on CPU |
| `google/gemma-3-270m` | 270M | Gemma license (accept terms on the Hub; may need `huggingface-cli login`) |
| `Qwen/Qwen3-0.6B` | 0.6B | Apache-2.0; larger, more capable; GPU recommended |

When switching models, keep `lora.target_modules: all-linear` (works across
architectures) or list module names explicitly. Check `data.max_length` against
the model's context window — UI trees get long quickly.

## Roadmap: vision / VLM path (not in v0)

v0 is deliberately text-first: designs are passed as JSON node trees. A future
multimodal path would add screenshots/renders alongside (or instead of) trees:

- Schema: an optional `input.image` (path) field next to `input.tree`.
- Loader: emit multimodal chat content (`[{"type": "image"}, {"type": "text", ...}]`).
- Model: a small VLM (e.g. the SmolVLM family) loaded via `AutoModelForImageTextToText`
  with a processor instead of a tokenizer, in a separate `train_vlm.py`.

Nothing in v0 depends on this; contributions welcome.

## Verification status

Honest status of the initial commit. It was developed in a CPU-only sandbox
(4 cores, no GPU) that **could not reach huggingface.co**, so no real base model
was downloaded.

| What | Status |
|---|---|
| `pytest` — schema, loader, config, eval scoring, sample data matches generator (30 tests, no torch) | ✅ passed |
| `pytest` — pipeline smoke (prompt-masking check, 2-step LoRA train, adapter reload + generate) on the local random tiny model | ✅ passed (3 tests; skipped when torch is not installed) |
| `tiny-ui-train --dry-run` on the sample data | ✅ ran |
| `tiny-ui-train --config configs/smoke.yaml` with the offline random model (4 steps on CPU, adapter saved) | ✅ ran |
| `tiny-ui-infer` / `tiny-ui-eval` with base + that adapter | ✅ ran end to end (predictions are noise, scores 0, as expected for a random model) |
| Training / inference with the real `SmolLM2-135M-Instruct` weights | ❌ **not run here** (Hub blocked) |
| QLoRA (`load_in_4bit`) | ❌ not run (needs CUDA + bitsandbytes) |
| Gemma 3 / Qwen3 swaps | ❌ not run |

Tested with Python 3.13, torch 2.15 (CPU), transformers 5.24, peft 0.22.
`train.py` handles the transformers 4.x/5.x `warmup_ratio` → `warmup_steps`
rename; other 4.x versions (≥ 4.56) are expected but untested.

The real-model smoke run is expected to work on any machine with Hub access
(`tiny-ui-train --config configs/smoke.yaml`) and fit easily in CPU RAM; please
open an issue if it doesn't.

## License

Apache-2.0 — see [LICENSE](LICENSE). Base models carry their own licenses;
check them before distributing fine-tuned weights.
