#!/usr/bin/env python3
"""Real GPU SFT + LoRA training script (TRL 1.20 + Transformers 5.27 + PEFT 0.22).

Trains Qwen/Qwen2.5-0.5B-Instruct on data/sft_train.jsonl (112 curated samples
from 14 unique topics/answers x 8 wrappers) with eval on data/sft_val.jsonl
(24 samples from 3 unique topics/answers), saves LoRA adapter and merged SFT
checkpoint (clean base for subsequent DPO stage), and records exact GPU metrics
in outputs/sft_metrics.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

def _configure_hf_env() -> None:
    """Respect optional cross-platform HF_HOME / HF_ENDPOINT env vars without hardcoding paths or mirrors."""
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        os.environ["HF_HOME"] = str(Path(hf_home).expanduser())
    else:
        os.environ.pop("HF_HOME", None)

    hf_endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    else:
        os.environ.pop("HF_ENDPOINT", None)


_configure_hf_env()

from datasets import Dataset
from peft import LoraConfig, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "你是一名严谨的嵌入式与机器人系统评审工程师。请严格按以下三段式格式回复：\n"
    "[结论]\n...\n[关键检查项]\n- ...\n[风险与边界]\n...\n"
    "若缺少硬件手册、波形或实测数据，请明确指出待实测边界，严禁编造指标。"
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_text_dataset(rows: list[dict], tokenizer) -> Dataset:
    texts = []
    for r in rows:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["response"]},
        ]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
    return Dataset.from_dict({"text": texts})


def main() -> None:
    set_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = build_text_dataset(load_jsonl(DATA_DIR / "sft_train.jsonl"), tokenizer)
    val_ds = build_text_dataset(load_jsonl(DATA_DIR / "sft_val.jsonl"), tokenizer)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=dtype,
        device_map="auto",
        use_kernels=False,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_cfg = SFTConfig(
        output_dir=str(OUT_DIR / "sft_ckpt"),
        dataset_text_field="text",
        max_length=512,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=4,
        weight_decay=0.01,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )

    t0 = time.perf_counter()
    train_res = trainer.train()
    runtime_s = round(time.perf_counter() - t0, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    # Save LoRA adapter
    lora_dir = OUT_DIR / "sft_lora"
    trainer.model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    # Merge LoRA into base for clean DPO reference checkpoint
    merged_dir = OUT_DIR / "sft_merged"
    merged_model = trainer.model.merge_and_unload()
    merged_model.config.use_cache = True
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    train_hist = []
    eval_hist = []
    for log in trainer.state.log_history:
        if "loss" in log and "eval_loss" not in log:
            train_hist.append({"step": int(log["step"]), "epoch": round(float(log.get("epoch", 0)), 3), "loss": round(float(log["loss"]), 5)})
        if "eval_loss" in log:
            eval_hist.append({"step": int(log["step"]), "epoch": round(float(log.get("epoch", 0)), 3), "eval_loss": round(float(log["eval_loss"]), 5)})

    metrics = {
        "stage": "SFT",
        "base_model": BASE_MODEL_ID,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": 3,
        "lr": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "train_loss_final": round(float(train_res.training_loss), 5),
        "eval_loss_final": eval_hist[-1]["eval_loss"] if eval_hist else None,
        "runtime_s": runtime_s,
        "peak_vram_gb": peak_vram_gb,
        "train_loss_history": train_hist,
        "eval_loss_history": eval_hist,
    }
    (OUT_DIR / "sft_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SFT DONE] runtime={runtime_s}s peak_vram={peak_vram_gb}GB train_loss={metrics['train_loss_final']} eval_loss={metrics['eval_loss_final']}")


if __name__ == "__main__":
    main()
