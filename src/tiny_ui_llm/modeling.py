"""Model / tokenizer loading and generation helpers (imports torch lazily)."""

from __future__ import annotations

from typing import Any

from .config import Config


def resolve_dtype(name: str):
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def load_tokenizer(model_id: str, revision: str | None = None, trust_remote_code: bool = False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not getattr(tok, "chat_template", None):
        raise ValueError(
            f"Tokenizer for '{model_id}' has no chat template. Use an *-Instruct/chat model "
            "or set tokenizer.chat_template before training."
        )
    return tok


def load_base_model(cfg: Config, for_training: bool = False):
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {
        "revision": cfg.model.revision,
        "trust_remote_code": cfg.model.trust_remote_code,
        "dtype": resolve_dtype(cfg.model.dtype),
    }
    if cfg.model.load_in_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("model.load_in_4bit (QLoRA) requires a CUDA GPU.")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=resolve_dtype("auto"),
        )
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(cfg.model.id, **kwargs)
    if for_training and cfg.model.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.train.gradient_checkpointing
        )
    return model


def load_for_inference(cfg: Config, adapter: str | None = None):
    """Load tokenizer + base model, then apply a LoRA adapter if given."""
    import torch

    tok_source = adapter or cfg.model.id
    try:
        tok = load_tokenizer(tok_source, None if adapter else cfg.model.revision,
                             cfg.model.trust_remote_code)
    except (OSError, ValueError):
        tok = load_tokenizer(cfg.model.id, cfg.model.revision, cfg.model.trust_remote_code)
    model = load_base_model(cfg)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    if not cfg.model.load_in_4bit:
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return model, tok


def generate(model, tok, messages: list[dict[str, str]], max_new_tokens: int = 512,
             temperature: float = 0.0, top_p: float = 1.0) -> str:
    import torch

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
    }
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **gen_kwargs)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
