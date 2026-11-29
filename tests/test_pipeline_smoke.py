"""End-to-end smoke test on a locally built random tiny model (no downloads).

Skipped automatically when the training extras (torch/transformers/peft) are
not installed.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

for mod in ("torch", "transformers", "peft", "tokenizers"):
    pytest.importorskip(mod)

from tiny_ui_llm.config import load_config  # noqa: E402
from tiny_ui_llm.data import load_jsonl, to_messages  # noqa: E402
from tiny_ui_llm.train import IGNORE_INDEX, build_features, train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny-model")
    script = ROOT / "scripts" / "make_tiny_test_model.py"
    subprocess.run([sys.executable, str(script), "--out", str(out),
                    "--data", str(ROOT / "data" / "samples")], check=True)
    return out


def _cfg(model_dir, out_dir):
    return load_config(ROOT / "configs" / "smoke.yaml", [
        f"model.id={model_dir}", f"train.output_dir={out_dir}", "train.max_steps=2",
        f"data.train_files=[{ROOT / 'data/samples/train.jsonl'}]",
        f"data.eval_files=[{ROOT / 'data/samples/eval.jsonl'}]",
        "generate.max_new_tokens=8",
    ])


def test_prompt_tokens_are_masked(tiny_model, tmp_path):
    from tiny_ui_llm.modeling import load_tokenizer

    cfg = _cfg(tiny_model, tmp_path / "out")
    tok = load_tokenizer(str(tiny_model))
    exs = load_jsonl(ROOT / "data" / "samples" / "train.jsonl")[:3]
    feats = build_features(exs, tok, cfg)
    for f, ex in zip(feats, exs):
        labels = f["labels"]
        n_masked = sum(lbl == IGNORE_INDEX for lbl in labels)
        assert 0 < n_masked < len(labels)
        assert labels[:n_masked] == [IGNORE_INDEX] * n_masked  # mask is a prefix
        target = tok.decode([t for t in labels if t != IGNORE_INDEX], skip_special_tokens=True)
        assert ex.output_text.strip() in target


def test_train_then_infer(tiny_model, tmp_path):
    from tiny_ui_llm.modeling import generate, load_for_inference

    cfg = _cfg(tiny_model, tmp_path / "adapter")
    out = Path(train(cfg))
    assert (out / "adapter_model.safetensors").exists()
    assert (out / "tiny_ui_llm_config.yaml").exists()
    model, tok = load_for_inference(cfg, str(out))
    ex = load_jsonl(ROOT / "data" / "samples" / "eval.jsonl")[0]
    text = generate(model, tok, to_messages(ex, include_response=False), max_new_tokens=8)
    assert isinstance(text, str)


def test_peft_available():
    assert importlib.util.find_spec("peft") is not None
