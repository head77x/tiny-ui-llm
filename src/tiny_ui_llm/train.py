"""LoRA / QLoRA supervised fine-tuning on UI examples.

    tiny-ui-train --config configs/default.yaml
    tiny-ui-train --config configs/smoke.yaml               # a few CPU steps
    tiny-ui-train --config configs/default.yaml --dry-run   # validate data/config only, no torch

Uses the plain Hugging Face stack (transformers Trainer + PEFT). Each example
is rendered with the model's own chat template; by default the loss is
computed on the assistant response only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from .config import Config, load_config
from .data import DEFAULT_SYSTEM_PROMPT, load_many, to_messages

IGNORE_INDEX = -100


def build_features(examples, tok, cfg: Config) -> list[dict[str, list[int]]]:
    """Tokenize examples into input_ids/labels with prompt tokens masked."""
    system = cfg.data.system_prompt or DEFAULT_SYSTEM_PROMPT
    feats = []
    for ex in examples:
        msgs = to_messages(ex, system)
        prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_text = tok.apply_chat_template(msgs, tokenize=False)
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
        if tok.eos_token_id is not None and (not full_ids or full_ids[-1] != tok.eos_token_id):
            full_ids = full_ids + [tok.eos_token_id]
        labels = list(full_ids)
        if not cfg.data.train_on_prompt:
            if full_ids[: len(prompt_ids)] == prompt_ids:
                labels[: len(prompt_ids)] = [IGNORE_INDEX] * len(prompt_ids)
            else:
                print(f"[warn] {ex.id}: chat template prompt is not a prefix of the full "
                      "conversation; training on all tokens for this example", file=sys.stderr)
        if len(full_ids) > cfg.data.max_length:
            print(f"[warn] {ex.id}: {len(full_ids)} tokens > max_length "
                  f"{cfg.data.max_length}; truncating", file=sys.stderr)
            full_ids = full_ids[: cfg.data.max_length]
            labels = labels[: cfg.data.max_length]
        if all(lbl == IGNORE_INDEX for lbl in labels):
            print(f"[warn] {ex.id}: no response tokens left after truncation; skipping",
                  file=sys.stderr)
            continue
        feats.append({"input_ids": full_ids, "attention_mask": [1] * len(full_ids),
                      "labels": labels})
    return feats


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        n = max(len(b["input_ids"]) for b in batch)

        def pad(key: str, value: int):
            return torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch])

        return {"input_ids": pad("input_ids", self.pad_id),
                "attention_mask": pad("attention_mask", 0),
                "labels": pad("labels", IGNORE_INDEX)}


def dry_run(cfg: Config) -> int:
    train = load_many(cfg.data.train_files)
    evals = load_many(cfg.data.eval_files) if cfg.data.eval_files else []
    by_task: dict[str, int] = {}
    for ex in train:
        by_task[ex.task] = by_task.get(ex.task, 0) + 1
    print(f"config OK. base model: {cfg.model.id}  lora: {cfg.lora.enabled} (r={cfg.lora.r})")
    print(f"train examples: {len(train)}  eval examples: {len(evals)}")
    print("train examples per task: " + json.dumps(by_task, sort_keys=True))
    sample = to_messages(train[0], cfg.data.system_prompt or DEFAULT_SYSTEM_PROMPT)
    print("first example as chat messages:")
    print(json.dumps(sample, ensure_ascii=False, indent=2)[:1500])
    return 0


def train(cfg: Config) -> str:
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    from .modeling import load_base_model, load_tokenizer

    set_seed(cfg.train.seed)
    tok = load_tokenizer(cfg.model.id, cfg.model.revision, cfg.model.trust_remote_code)
    train_feats = build_features(load_many(cfg.data.train_files), tok, cfg)
    eval_feats = (build_features(load_many(cfg.data.eval_files), tok, cfg)
                  if cfg.data.eval_files and cfg.train.eval_strategy != "no" else None)
    if not train_feats:
        raise SystemExit("no training features produced")
    lengths = [len(f["input_ids"]) for f in train_feats]
    print(f"train features: {len(train_feats)}  tokens/example min={min(lengths)} "
          f"max={max(lengths)} mean={sum(lengths) / len(lengths):.0f}")

    model = load_base_model(cfg, for_training=True)
    if cfg.lora.enabled:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(
            r=cfg.lora.r, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
            target_modules=cfg.lora.target_modules, task_type="CAUSAL_LM",
        ))
        model.print_trainable_parameters()
    if cfg.train.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if cfg.lora.enabled:
            model.enable_input_require_grads()

    cuda = torch.cuda.is_available()
    param_dtype = next(model.parameters()).dtype
    import inspect

    warmup: dict[str, Any]
    if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters:
        warmup = {"warmup_ratio": cfg.train.warmup_ratio}  # transformers 4.x
    else:
        warmup = {"warmup_steps": cfg.train.warmup_ratio}  # 5.x: float in [0, 1) = ratio
    args = TrainingArguments(
        **warmup,
        output_dir=cfg.train.output_dir,
        num_train_epochs=cfg.train.epochs,
        max_steps=cfg.train.max_steps,
        per_device_train_batch_size=cfg.train.batch_size,
        per_device_eval_batch_size=cfg.train.batch_size,
        gradient_accumulation_steps=cfg.train.grad_accum,
        learning_rate=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        lr_scheduler_type=cfg.train.lr_scheduler,
        logging_steps=cfg.train.logging_steps,
        save_strategy=cfg.train.save_strategy,
        eval_strategy=cfg.train.eval_strategy if eval_feats else "no",
        seed=cfg.train.seed,
        report_to=[] if cfg.train.report_to in (None, "none") else [cfg.train.report_to],
        bf16=cuda and param_dtype == torch.bfloat16,
        fp16=cuda and param_dtype == torch.float16,
        use_cpu=not cuda,
        remove_unused_columns=False,
        save_total_limit=2,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_feats, eval_dataset=eval_feats,
                      data_collator=PadCollator(tok.pad_token_id))
    result = trainer.train()
    out = Path(cfg.train.output_dir)
    trainer.save_model(str(out))  # LoRA adapter only when lora.enabled
    tok.save_pretrained(str(out))
    with (out / "tiny_ui_llm_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    print(f"training done: {json.dumps(result.metrics)}")
    print(f"saved {'adapter' if cfg.lora.enabled else 'model'} to {out}")
    return str(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="KEY=VALUE", help="override a config value, e.g. train.lr=1e-4")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate config + data and print a rendered sample; no model download")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.dry_run:
        return dry_run(cfg)
    train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
