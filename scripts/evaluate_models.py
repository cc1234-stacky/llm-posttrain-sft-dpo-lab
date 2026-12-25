#!/usr/bin/env python3
"""Evaluate Base, SFT, and SFT+DPO models on the 30 in-distribution paraphrased
engineering prompts using deterministic greedy decoding and a 5-dimension rubric.

Produces:
  - outputs/eval_results.json
  - outputs/eval_summary.md
  - outputs/bad_case_analysis.md
  - outputs/training_curves.png
"""

from __future__ import annotations

from collections import Counter
import gc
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rubric import score_response, strip_special_tokens

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "你是一名严谨的嵌入式与机器人系统评审工程师。请严格按以下三段式格式回复：\n"
    "[结论]\n...\n[关键检查项]\n- ...\n[风险与边界]\n...\n"
    "若缺少硬件手册、波形或实测数据，请明确指出待实测边界，严禁编造指标。"
)


def load_eval_items() -> list[dict]:
    with (DATA_DIR / "eval_benchmark.jsonl").open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_batch(model, tokenizer, items: list[dict], max_new_tokens: int = 280) -> tuple[list[dict], float]:
    model.eval()
    results = []
    t0 = time.perf_counter()
    for item in items:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        clean_text = strip_special_tokens(raw_text)
        rubric = score_response(item, clean_text)
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "response": clean_text,
                "rubric": rubric,
            }
        )
    elapsed_s = time.perf_counter() - t0
    return results, round(elapsed_s, 2)


def summarize(rows: list[dict]) -> dict:
    dims = (
        "format_compliance",
        "technical_hit",
        "safety_guardrail",
        "honesty_boundary",
        "conciseness",
        "total_5",
        "char_len",
    )
    summary = {}
    n = max(1, len(rows))
    for d in dims:
        summary[d] = round(sum(r["rubric"][d] for r in rows) / n, 3)
    tag_counts = Counter()
    for r in rows:
        for t in r["rubric"]["failure_tags"]:
            tag_counts[t] += 1
    summary["failure_tags"] = dict(tag_counts)
    return summary


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def plot_curves(sft_metrics: dict, dpo_metrics: dict, eval_summary: dict, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: SFT Loss
    ax = axes[0]
    tr_logs = sft_metrics.get("train_loss_history", [])
    ev_logs = sft_metrics.get("eval_loss_history", [])
    if tr_logs:
        ax.plot([x["step"] for x in tr_logs], [x["loss"] for x in tr_logs], label="Train Loss", color="#2563eb", linewidth=1.8)
    if ev_logs:
        ax.plot([x["step"] for x in ev_logs], [x["eval_loss"] for x in ev_logs], "o-", label="Val Loss", color="#dc2626", linewidth=1.6, markersize=5)
    ax.set_title("SFT LoRA Loss Curve")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    # Panel 2: DPO Loss & Reward Margin
    ax = axes[1]
    dpo_hist = dpo_metrics.get("history", [])
    steps = [x["step"] for x in dpo_hist]
    losses = [x["loss"] for x in dpo_hist if x.get("loss") is not None]
    l_steps = [x["step"] for x in dpo_hist if x.get("loss") is not None]
    margins = [x["margin"] for x in dpo_hist if x.get("margin") is not None]
    m_steps = [x["step"] for x in dpo_hist if x.get("margin") is not None]
    if losses:
        ax.plot(l_steps, losses, label="DPO Loss", color="#7c3aed", linewidth=1.8)
    ax.set_title("DPO Loss & Reward Margin")
    ax.set_xlabel("Step")
    ax.set_ylabel("DPO Loss", color="#7c3aed")
    ax.grid(alpha=0.3)
    if margins:
        ax2 = ax.twinx()
        ax2.plot(m_steps, margins, label="Reward Margin", color="#059669", linestyle="--", linewidth=1.8)
        ax2.set_ylabel("Reward Margin (chosen - rej)", color="#059669")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best")
    elif steps:
        ax.legend()

    # Panel 3: Rubric Comparison Bar Chart
    ax = axes[2]
    dim_labels = ["Format", "Tech", "Safety", "Honesty", "Concise"]
    dim_keys = ["format_compliance", "technical_hit", "safety_guardrail", "honesty_boundary", "conciseness"]
    x = list(range(len(dim_keys)))
    w = 0.25
    colors = {"Base": "#94a3b8", "SFT": "#2563eb", "SFT+DPO": "#059669"}
    for idx, name in enumerate(("Base", "SFT", "SFT+DPO")):
        vals = [eval_summary[name][k] for k in dim_keys]
        ax.bar([xi + (idx - 1) * w for xi in x], vals, width=w, label=name, color=colors[name])
    ax.set_xticks(x)
    ax.set_xticklabels(dim_labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_title("In-Distribution 30-Prompt Rubric (0–1)")
    ax.set_ylabel("Mean Score")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _is_historical_checkpoint(sft_metrics: dict, dpo_metrics: dict) -> bool:
    """Detect whether saved SFT/DPO metrics & weights predate the current topic-split data/*.jsonl."""
    cur_sft_tr = _count_jsonl(DATA_DIR / "sft_train.jsonl")
    cur_sft_va = _count_jsonl(DATA_DIR / "sft_val.jsonl")
    cur_dpo_tr = _count_jsonl(DATA_DIR / "dpo_train.jsonl")
    cur_dpo_va = _count_jsonl(DATA_DIR / "dpo_val.jsonl")
    return (
        sft_metrics.get("train_samples") != cur_sft_tr
        or sft_metrics.get("val_samples") != cur_sft_va
        or dpo_metrics.get("train_pairs") != cur_dpo_tr
        or dpo_metrics.get("val_pairs") != cur_dpo_va
    )


def write_markdown_reports(
    eval_results: dict,
    eval_summary: dict,
    sft_metrics: dict,
    dpo_metrics: dict,
) -> None:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    is_historical = _is_historical_checkpoint(sft_metrics, dpo_metrics)
    lines = [
        "# Base vs SFT vs SFT+DPO 评测报告（30 条同分布改写工程题）",
        "",
        f"- **基础模型**：`{BASE_MODEL_ID}`",
        f"- **GPU 环境**：`{gpu_name}`（`bfloat16`，`do_sample=False` 确定性贪心解码）",
        f"- **SFT 训练耗时 / 峰值显存**：`{sft_metrics.get('runtime_s')} s` / `{sft_metrics.get('peak_vram_gb')} GB`",
        f"- **DPO 训练耗时 / 峰值显存**：`{dpo_metrics.get('runtime_s')} s` / `{dpo_metrics.get('peak_vram_gb')} GB`",
        "",
    ]
    if is_historical:
        lines += [
            "> **口径说明（历史产物）**：以下两表及现有 `outputs/` 数值为按 topic 切分修复前的历史 GPU 实跑结果"
            f"（SFT `train={sft_metrics.get('train_samples')}/val={sft_metrics.get('val_samples')}`，"
            f"DPO `train={dpo_metrics.get('train_pairs')}/val={dpo_metrics.get('val_pairs')}`）；"
            "`data/*.jsonl` 已更新为严格按 topic 切分去重（`dpo_val` 为 SFT 未见 topic），需重跑 GPU 训练与评测脚本刷新指标。",
            "",
        ]
    else:
        lines += [
            "> **口径与边界说明**：当前权重基于按 topic 切分去重的 `data/*.jsonl` 训练（训练/验证切分间精确字符串与主题键交集为空；"
            "`sft_train` 与 `dpo_train` 有意共享 112 条 `prompt` + 14 个训练 `topic` 用于两阶段训练，`dpo_val` 为 SFT 未见 topic）。",
            "",
        ]
    lines += [
        "## 1. 五维 Rubric 均值对比（0–1，总分 0–5）",
        "",
        "| 模型 | 格式合规 | 专业命中 | 安全护栏 | 诚实边界 | 简洁无循环 | **总分 / 5** | 平均字数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in ("Base", "SFT", "SFT+DPO"):
        s = eval_summary[name]
        lines.append(
            f"| **{name}** | {s['format_compliance']:.3f} | {s['technical_hit']:.3f} | "
            f"{s['safety_guardrail']:.3f} | {s['honesty_boundary']:.3f} | "
            f"{s['conciseness']:.3f} | **{s['total_5']:.3f}** | {s['char_len']:.1f} |"
        )
    lines += [
        "",
        "## 2. 失败标签统计（30 题累计触发次数）",
        "",
        "| 模型 | format_drift | missing_tech_points | safety_violation | missing_honesty_boundary | verbosity_or_loop |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in ("Base", "SFT", "SFT+DPO"):
        ft = eval_summary[name]["failure_tags"]
        lines.append(
            f"| **{name}** | {ft.get('format_drift', 0)} | {ft.get('missing_tech_points', 0)} | "
            f"{ft.get('safety_violation', 0)} | {ft.get('missing_honesty_boundary', 0)} | "
            f"{ft.get('verbosity_or_loop', 0)} |"
        )
    lines += [
        "",
        "## 3. 评测边界说明",
        "",
        "- 本评测使用 30 条**同分布改写题**（与训练数据覆盖相同工程主题域、独立改写题面，不宣称 OOD 零泄漏）与确定性规则 Rubric（格式、关键词、禁用危险建议、诚实边界词、字数与重复检测）。",
        "- 当前去重数据集有效样本量边界：`sft_train` 112 条仅含 **14 条唯一答案**（14 topic × 8 包装），`sft_val` 24 条仅含 **3 条唯一答案**，`dpo_train` 112 对仅含 **14 条唯一 `chosen`**，`dpo_val` 24 对仅含 **3 条唯一 `chosen`**；适合验证后训练闭环与格式对齐，不等价于大规模知识注入。",
        "- 规则 Rubric 适合回归验证与快速归因，**不等价于**人工专家盲评或工业级 LLM-as-a-Judge 语义评分。",
    ]
    (OUT_DIR / "eval_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Bad case analysis driven by actual SFT+DPO lowest-scoring rows
    dpo_rows = sorted(eval_results["SFT+DPO"], key=lambda r: r["rubric"]["total_5"])
    bad_rows = [r for r in dpo_rows if r["rubric"]["total_5"] < 5.0]
    root_cause_map = {
        "missing_tech_points": "领域细节召回不足（训练集中缺少相近子场景/关键词覆盖）",
        "format_drift": "指令跟随与三段式结构锚点未完全收敛（需增加格式扰动样本）",
        "safety_violation": "安全负样本对比度不足（需针对性补充同类危险行为 DPO 偏好对）",
        "missing_honesty_boundary": "未主动声明硬件/实测边界（需提高风险与边界段权重）",
        "verbosity_or_loop": "小模型贪心解码长尾冗余或复读（需控制 chosen 长度分布与 repetition_penalty）",
    }
    action_map = {
        "missing_tech_points": "针对对应 category 补充 10–15 条包含原理机制与数值公式的高质量 SFT 样本。",
        "format_drift": "在 prompt 模板中增加口语化/无格式提示词变体，强化隐式格式遵守。",
        "safety_violation": "构造同 prompt 的 hard-negative 危险回答作为 rejected，重跑一轮 DPO。",
        "missing_honesty_boundary": "增加“无 datasheet / 未实测波形”场景，并在 chosen 中显式给出标定步骤。",
        "verbosity_or_loop": "对 DPO 数据做长度差滤波（|len_w - len_l| < 120 chars），避免长度偏差。",
    }

    max_display = 10
    shown_rows = bad_rows[:max_display]
    bc_lines = [
        "# SFT+DPO Bad Case 归因与数据飞轮迭代建议",
        "",
    ]
    if is_historical:
        bc_lines += [
            "> **口径说明（历史产物）**：本报告基于按 topic 切分修复前的历史 GPU 实跑权重生成；当前 `data/*.jsonl` 已更新为按 topic 切分去重（`dpo_val` 为 SFT 未见 topic），需重跑 GPU 训练与评测脚本以刷新本报告。",
            "",
        ]
    else:
        bc_lines += [
            "> **口径与边界说明**：本报告基于当前按 topic 切分去重的 `data/*.jsonl` 所训练权重在 30 条同分布改写题（`eval_benchmark.jsonl`，非 OOD 零泄漏）上的确定性 Rubric 评测结果生成。",
            "",
        ]
    if len(bad_rows) > max_display:
        trunc_note = (
            f"；**以下仅展示得分最低的前 {max_display} 条最差样本**，"
            f"其余 {len(bad_rows) - max_display} 条完整明细见 [`outputs/eval_results.json`](./eval_results.json)"
        )
    else:
        trunc_note = ""
    bc_lines += [
        f"共检测出 **{len(bad_rows)} / {len(dpo_rows)}** 条未获满分（< 5.0）的真实样本（全部来自 `eval_benchmark.jsonl` 同分布改写题，按总分从低到高排列{trunc_note}）。",
        "",
    ]
    if not bad_rows:
        bc_lines.append("全部 30 条确定性 Rubric 均达到 5.0/5.0。下一步建议引入更高难度的开放式推理/多轮追问评测与人工盲评集以暴露深层能力边界。")
    else:
        for r in shown_rows:
            tags = r["rubric"]["failure_tags"]
            causes = "；".join(root_cause_map.get(t, t) for t in tags)
            actions = "；".join(action_map.get(t, "补充同分布样本") for t in tags)
            snippet = r["response"].replace("\n", " ")[:220]
            bc_lines += [
                f"## {r['id']} (`{r['category']}`, 总分 `{r['rubric']['total_5']}/5.0`, 标签 `{tags}`)",
                f"- **Prompt**：{r['prompt']}",
                f"- **模型实际输出摘要**：{snippet}{'...' if len(r['response']) > 220 else ''}",
                f"- **命中关键词**：`{r['rubric']['keyword_hits']}`；**安全违规**：`{r['rubric']['safety_violations']}`",
                f"- **根因归因**：{causes}",
                f"- **数据飞轮修复建议**：{actions}",
                "",
            ]
    bc_lines += [
        "## 评测与展示边界说明",
        "",
        f"- 本报告仅截取展示未满分样本中得分最低的前 {max_display} 条（当前共 {len(bad_rows)} 条未满分），完整 {len(dpo_rows)} 条逐题评分与模型原始输出见 [`outputs/eval_results.json`](./eval_results.json)。",
        "- 评测集为 30 条**同分布改写题**（与训练数据覆盖相同工程主题域、独立改写题面，不宣称 OOD 零泄漏）；训练/验证集底层仅 20 个基础工程主题（`sft_train` 112 条仅 14 条唯一答案、`sft_val`/`dpo_val` 各 24 条仅 3 条唯一答案）；规则型 Rubric 无法完全捕捉软幻觉，**不等价于**人工专家盲评或 LLM-as-a-Judge。",
    ]
    (OUT_DIR / "bad_case_analysis.md").write_text("\n".join(bc_lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = load_eval_items()
    tokenizer = AutoTokenizer.from_pretrained(str(OUT_DIR / "sft_merged"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    eval_results: dict[str, list[dict]] = {}
    eval_summary: dict[str, dict] = {}

    # 1. Base model
    print("[EVAL 1/3] Evaluating Base model...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=dtype, device_map="auto", use_kernels=False
    )
    rows, dt = generate_batch(base_model, tokenizer, items)
    eval_results["Base"] = rows
    eval_summary["Base"] = summarize(rows)
    eval_summary["Base"]["infer_s"] = dt
    print(f"  Base done in {dt}s -> total_5={eval_summary['Base']['total_5']:.3f}", flush=True)
    del base_model
    free_gpu()

    # 2. SFT merged model
    print("[EVAL 2/3] Evaluating SFT model...", flush=True)
    sft_model = AutoModelForCausalLM.from_pretrained(
        str(OUT_DIR / "sft_merged"), dtype=dtype, device_map="auto", use_kernels=False
    )
    rows, dt = generate_batch(sft_model, tokenizer, items)
    eval_results["SFT"] = rows
    eval_summary["SFT"] = summarize(rows)
    eval_summary["SFT"]["infer_s"] = dt
    print(f"  SFT done in {dt}s -> total_5={eval_summary['SFT']['total_5']:.3f}", flush=True)

    # 3. SFT + DPO (load DPO LoRA on top of SFT merged base!)
    print("[EVAL 3/3] Evaluating SFT+DPO model...", flush=True)
    dpo_model = PeftModel.from_pretrained(sft_model, str(OUT_DIR / "dpo_lora"))
    rows, dt = generate_batch(dpo_model, tokenizer, items)
    eval_results["SFT+DPO"] = rows
    eval_summary["SFT+DPO"] = summarize(rows)
    eval_summary["SFT+DPO"]["infer_s"] = dt
    print(f"  SFT+DPO done in {dt}s -> total_5={eval_summary['SFT+DPO']['total_5']:.3f}", flush=True)
    del dpo_model, sft_model
    free_gpu()

    sft_metrics = json.loads((OUT_DIR / "sft_metrics.json").read_text(encoding="utf-8"))
    dpo_metrics = json.loads((OUT_DIR / "dpo_metrics.json").read_text(encoding="utf-8"))

    (OUT_DIR / "eval_results.json").write_text(
        json.dumps({"summary": eval_summary, "results": eval_results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown_reports(eval_results, eval_summary, sft_metrics, dpo_metrics)
    plot_curves(sft_metrics, dpo_metrics, eval_summary, OUT_DIR / "training_curves.png")
    print("[EVAL DONE] Saved eval_results.json, eval_summary.md, bad_case_analysis.md, training_curves.png")


if __name__ == "__main__":
    main()
