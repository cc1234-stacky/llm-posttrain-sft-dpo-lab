#!/usr/bin/env python3
"""Real GPU DPO + LoRA training script (TRL 1.20 + Transformers 5.27 + PEFT 0.22).

Loads outputs/sft_merged/ as policy base and applies a fresh PEFT LoRA adapter
with ref_model=None (TRL disables the adapter to compute implicit SFT reference
log-probs without duplicating the model in VRAM). Trains on data/dpo_train.jsonl
(112 pairs / 14 unique chosen answers) and evaluates on data/dpo_val.jsonl
(24 pairs / 3 SFT-unseen topics & unique chosen answers).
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
from peft import LoraConfig
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
SFT_MERGED_DIR = OUT_DIR / "sft_merged"

SYSTEM_PROMPT = (
    "你是一名严谨的嵌入式与机器人系统评审工程师。请严格按以下三段式格式回复：\n"
    "[结论]\n...\n[关键检查项]\n- ...\n[风险与边界]\n...\n"
    "若缺少硬件手册、波形或实测数据，请明确指出待实测边界，严禁编造指标。"
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_dpo_dataset(rows: list[dict], tokenizer) -> Dataset:
    prompts = []
    chosens = []
    rejecteds = []
    for r in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["prompt"]},
        ]
        p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)
        chosens.append(r["chosen"] + tokenizer.eos_token)
        rejecteds.append(r["rejected"] + tokenizer.eos_token)
    return Dataset.from_dict({"prompt": prompts, "chosen": chosens, "rejected": rejecteds})


def main() -> None:
    set_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(str(SFT_MERGED_DIR))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    train_ds = build_dpo_dataset(load_jsonl(DATA_DIR / "dpo_train.jsonl"), tokenizer)
    val_ds = build_dpo_dataset(load_jsonl(DATA_DIR / "dpo_val.jsonl"), tokenizer)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(SFT_MERGED_DIR),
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

    dpo_cfg = DPOConfig(
        output_dir=str(OUT_DIR / "dpo_ckpt"),
        beta=0.1,
        max_length=512,
        num_train_epochs=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=3,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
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

    lora_dir = OUT_DIR / "dpo_lora"
    trainer.model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    history = []
    for log in trainer.state.log_history:
        if "loss" in log or "eval_loss" in log or "rewards/margins" in log:
            history.append(
                {
                    "step": int(log.get("step", 0)),
                    "epoch": round(float(log.get("epoch", 0)), 3),
                    "loss": round(float(log["loss"]), 5) if "loss" in log else None,
                    "eval_loss": round(float(log["eval_loss"]), 5) if "eval_loss" in log else None,
                    "chosen": round(float(log["rewards/chosen"]), 5) if "rewards/chosen" in log else None,
                    "rejected": round(float(log["rewards/rejected"]), 5) if "rewards/rejected" in log else None,
                    "margin": round(float(log["rewards/margins"]), 5) if "rewards/margins" in log else None,
                    "accuracy": round(float(log["rewards/accuracies"]), 5) if "rewards/accuracies" in log else None,
                }
            )

    last_margin = next((h["margin"] for h in reversed(history) if h["margin"] is not None), None)
    last_acc = next((h["accuracy"] for h in reversed(history) if h["accuracy"] is not None), None)
    last_eval = next((h["eval_loss"] for h in reversed(history) if h["eval_loss"] is not None), None)

    metrics = {
        "stage": "DPO",
        "init_model": "outputs/sft_merged",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "epochs": 2,
        "beta": 0.1,
        "lr": 5e-5,
        "lora_r": 16,
        "lora_alpha": 32,
        "train_loss_final": round(float(train_res.training_loss), 5),
        "eval_loss_final": last_eval,
        "final_reward_margin": last_margin,
        "final_reward_accuracy": last_acc,
        "runtime_s": runtime_s,
        "peak_vram_gb": peak_vram_gb,
        "history": history,
    }
    (OUT_DIR / "dpo_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[DPO DONE] runtime={runtime_s}s peak_vram={peak_vram_gb}GB "
        f"loss={metrics['train_loss_final']} eval_loss={last_eval} "
        f"margin={last_margin} acc={last_acc}"
    )


if __name__ == "__main__":
    main()
