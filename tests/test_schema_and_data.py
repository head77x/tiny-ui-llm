import copy
import json
from pathlib import Path

import pytest

from tiny_ui_llm import synth
from tiny_ui_llm.config import load_config
from tiny_ui_llm.data import (
    DEFAULT_SYSTEM_PROMPT,
    format_user_prompt,
    load_jsonl,
    to_messages,
    to_sft_records,
)
from tiny_ui_llm.evaluate import score, score_example
from tiny_ui_llm.schema import TASKS, SchemaError, validate_example, validate_node

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"


def _example(**overrides):
    ex = {
        "id": "t-1",
        "task": "describe_layout",
        "instruction": "Describe this.",
        "input": {"tree": synth.login_card()},
        "output": "A vertical card.",
    }
    ex.update(overrides)
    return ex


# --- schema -------------------------------------------------------------------

def test_valid_example_roundtrip():
    ex = validate_example(_example())
    assert ex.task == "describe_layout"
    assert ex.to_dict()["output"] == "A vertical card."


@pytest.mark.parametrize("key", ["id", "task", "instruction", "input", "output"])
def test_missing_required_key(key):
    raw = _example()
    del raw[key]
    with pytest.raises(SchemaError):
        validate_example(raw)


def test_unknown_task_rejected():
    with pytest.raises(SchemaError, match="task"):
        validate_example(_example(task="paint_pixels"))


def test_unknown_example_key_rejected():
    with pytest.raises(SchemaError, match="unknown example keys"):
        validate_example(_example(extra=1))


def test_bad_node_type():
    tree = synth.login_card()
    tree["children"][0]["type"] = "BUTTON"
    with pytest.raises(SchemaError, match=r"children\[0\]"):
        validate_node(tree)


def test_children_on_leaf_rejected():
    tree = synth.login_card()
    tree["children"][0]["children"] = []
    with pytest.raises(SchemaError, match="children"):
        validate_node(tree)


def test_text_only_on_text_nodes():
    tree = synth.login_card()
    tree["text"] = "nope"
    with pytest.raises(SchemaError, match="text"):
        validate_node(tree)


def test_bad_padding_and_layout_mode():
    tree = synth.login_card()
    tree["layout"]["padding"] = [1, 2]
    with pytest.raises(SchemaError, match="padding"):
        validate_node(tree)
    tree = synth.login_card()
    tree["layout"]["mode"] = "GRID"
    with pytest.raises(SchemaError, match="mode"):
        validate_node(tree)


def test_duplicate_sibling_ids():
    tree = synth.login_card()
    tree["children"][1]["id"] = tree["children"][0]["id"]
    with pytest.raises(SchemaError, match="duplicate"):
        validate_node(tree)


def test_json_eval_requires_json_string_output():
    with pytest.raises(SchemaError, match="JSON"):
        validate_example(_example(output="not json", eval={"json": True}))
    validate_example(_example(output='{"a": 1}', eval={"json": True}))


def test_json_output_serialized_compactly():
    ex = validate_example(_example(output={"mode": "VERTICAL", "gap": 8}))
    assert ex.output_text == '{"mode":"VERTICAL","gap":8}'


# --- loader -------------------------------------------------------------------

def test_sample_files_load_and_cover_all_tasks():
    train = load_jsonl(SAMPLES / "train.jsonl")
    evals = load_jsonl(SAMPLES / "eval.jsonl")
    assert len(train) >= 10 and len(evals) >= 3
    assert {e.task for e in train} == set(TASKS)
    assert not {e.id for e in train} & {e.id for e in evals}


def test_sample_files_match_generator(tmp_path):
    synth.main(["--out", str(tmp_path)])
    for name in ("train.jsonl", "eval.jsonl"):
        assert (tmp_path / name).read_text() == (SAMPLES / name).read_text(), (
            f"{name} is stale; run `python -m tiny_ui_llm.synth --out data/samples`"
        )


def test_loader_reports_line_numbers(tmp_path):
    p = tmp_path / "bad.jsonl"
    good = json.dumps(_example())
    p.write_text(good + "\n\n// comment\n{not json}\n")
    with pytest.raises(SchemaError, match=r"bad.jsonl:4"):
        load_jsonl(p)


def test_loader_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "dup.jsonl"
    line = json.dumps(_example())
    p.write_text(line + "\n" + line + "\n")
    with pytest.raises(SchemaError, match="duplicate example id"):
        load_jsonl(p)


def test_to_messages_structure():
    ex = validate_example(_example(input={"tree": synth.login_card(), "tokens": synth.TOKENS}))
    msgs = to_messages(ex)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == DEFAULT_SYSTEM_PROMPT
    assert msgs[1]["content"].startswith("Describe this.")
    assert "UI tree:" in msgs[1]["content"] and "Design tokens:" in msgs[1]["content"]
    assert msgs[2]["content"] == "A vertical card."
    # The tree is embedded as valid compact JSON.
    block = msgs[1]["content"].split("```json\n")[1].split("\n```")[0]
    assert json.loads(block) == synth.login_card()


def test_to_messages_without_system_or_response():
    ex = validate_example(_example())
    msgs = to_messages(ex, system_prompt=None, include_response=False)
    assert [m["role"] for m in msgs] == ["user"]


def test_tokens_block_omitted_when_absent():
    assert "Design tokens" not in format_user_prompt("x", {"tree": synth.nav_bar()})


def test_sft_records():
    recs = to_sft_records(load_jsonl(SAMPLES / "train.jsonl"))
    assert all(r["messages"][-1]["role"] == "assistant" for r in recs)


# --- synthetic reference functions -------------------------------------------

def test_autolayout_inference_recovers_declared_layout():
    for fn in (synth.login_card, synth.product_card, synth.toolbar, synth.stats_panel,
               synth.profile_row):
        tree = fn()
        got = synth.infer_autolayout(synth.strip_layout(tree))
        assert got["mode"] == tree["layout"]["mode"]
        assert got["gap"] == tree["layout"]["gap"]
        assert got["padding"] == tree["layout"]["padding"]


def test_token_refs():
    refs = synth.token_refs(synth.login_card())
    assert refs["color.primary"] == ["1:5"]
    assert "1:1" in refs["color.surface"]


# --- config / eval ------------------------------------------------------------

def test_default_config_and_overrides():
    cfg = load_config(ROOT / "configs" / "default.yaml",
                      ["model.id=google/gemma-3-270m", "train.lr=1e-4", "lora.r=4"])
    assert cfg.model.id == "google/gemma-3-270m"
    assert cfg.train.lr == pytest.approx(1e-4)
    assert cfg.lora.r == 4
    assert load_config(ROOT / "configs" / "default.yaml").model.id == \
        "HuggingFaceTB/SmolLM2-135M-Instruct"


def test_config_rejects_unknown_keys():
    with pytest.raises(KeyError):
        load_config(None, ["train.learning_rate=1"])


def test_eval_perfect_predictions_score_one():
    exs = load_jsonl(SAMPLES / "eval.jsonl")
    preds = {e.id: e.output_text for e in exs}
    overall = score(exs, preds)["summary"]["overall"]
    assert all(v == 1.0 for v in overall.values()), overall


def test_eval_partial_json():
    ex = validate_example(_example(task="suggest_autolayout",
                                   output={"mode": "VERTICAL", "gap": 8, "padding": [0, 0, 0, 0]},
                                   eval={"json": True, "must_contain": ["VERTICAL"]}))
    r = score_example(ex, '```json\n{"mode": "VERTICAL", "gap": 4, "padding": [0,0,0,0]}\n```')
    assert r["json_valid"] == 1.0 and r["exact"] == 0.0
    assert r["field_match"] == pytest.approx(2 / 3)
    assert score_example(ex, "no idea")["json_valid"] == 0.0


def test_generator_is_deterministic():
    a = synth.build_examples()
    b = synth.build_examples()
    assert a == b
    assert copy.deepcopy(a) == a
