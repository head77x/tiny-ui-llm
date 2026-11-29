"""YAML config loading with dotted-key CLI overrides (``--set train.lr=1e-4``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    # Any HF causal-LM id or local path with a chat template.
    id: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    revision: str | None = None
    trust_remote_code: bool = False
    dtype: str = "auto"  # auto | float32 | bfloat16 | float16
    load_in_4bit: bool = False  # QLoRA; needs CUDA + bitsandbytes


@dataclass
class LoraConfig:
    enabled: bool = True
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    # "all-linear" lets PEFT pick every linear layer except the LM head.
    target_modules: Any = "all-linear"


@dataclass
class DataConfig:
    train_files: list[str] = field(default_factory=lambda: ["data/samples/train.jsonl"])
    eval_files: list[str] = field(default_factory=lambda: ["data/samples/eval.jsonl"])
    system_prompt: str | None = None  # None -> data.DEFAULT_SYSTEM_PROMPT
    max_length: int = 2048
    train_on_prompt: bool = False  # False = loss only on the assistant response


@dataclass
class TrainConfig:
    output_dir: str = "outputs/smollm2-135m-ui-lora"
    epochs: float = 3.0
    max_steps: int = -1  # >0 overrides epochs
    batch_size: int = 4
    grad_accum: int = 2
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    logging_steps: int = 5
    save_strategy: str = "epoch"
    eval_strategy: str = "no"
    seed: int = 42
    gradient_checkpointing: bool = False
    report_to: str = "none"


@dataclass
class GenerateConfig:
    max_new_tokens: int = 512
    temperature: float = 0.0  # 0 -> greedy
    top_p: float = 1.0


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, values: dict[str, Any], path: str) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise KeyError(f"unknown config keys under '{path or 'root'}': {sorted(unknown)}")
    kwargs = {}
    defaults = cls()
    for name, value in values.items():
        current = getattr(defaults, name)
        if is_dataclass(current):
            kwargs[name] = _build(type(current), value or {}, f"{path}.{name}".lstrip("."))
        else:
            kwargs[name] = _coerce(value, current, f"{path}.{name}".lstrip("."))
    return cls(**kwargs)


def _coerce(value: Any, default: Any, path: str) -> Any:
    """Coerce to the default's type for numbers (YAML 1.1 reads `1e-4` as a string)."""
    if isinstance(default, bool) or value is None:
        return value
    try:
        if isinstance(default, float) and isinstance(value, (int, str)):
            return float(value)
        if isinstance(default, int) and isinstance(value, str):
            return int(value)
    except ValueError as e:
        raise ValueError(f"config '{path}': expected a number, got {value!r}") from e
    return value


def _parse_scalar(text: str) -> Any:
    return yaml.safe_load(text)


def apply_overrides(raw: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got '{item}'")
        key, value = item.split("=", 1)
        node = raw
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_scalar(value)
    return raw


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    raw: dict[str, Any] = {}
    if path:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    raw = apply_overrides(raw, overrides)
    return _build(Config, raw, "")
