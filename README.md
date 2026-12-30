# LLM Post-Training Lab: LoRA SFT → DPO & Rubric Evaluation (RTX 4060)

[![LLM Post-Training CI](https://github.com/cc1234-stacky/llm-posttrain-sft-dpo-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/cc1234-stacky/llm-posttrain-sft-dpo-lab/actions/workflows/ci.yml)
[![Model](https://img.shields.io/badge/Base-Qwen2.5--0.5B--Instruct-2563EB)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![GPU](https://img.shields.io/badge/GPU-RTX_4060_8GB_bf16-76B900)](./BENCHMARK.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

**配套文档**：**[量化基准与消融分析 (`BENCHMARK.md`)](./BENCHMARK.md)** | [MDP / PPO / GAE / DPO 数学推导手册](./docs/rl_mdp_ppo_dpo_derivations.md) | [评测明细](./outputs/eval_summary.md) | [Bad Case 归因](./outputs/bad_case_analysis.md)

在本地 **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** 上真实跑通 **`Qwen/Qwen2.5-0.5B-Instruct` → LoRA SFT → 权重合并 → LoRA DPO (`ref_model=None`) → 30 条同分布改写题五维 Rubric 评测 → Bad Case 归因** 的完整大模型后训练闭环实验（**全部指标与曲线图已基于按 topic 严格切分去重的 `data/*.jsonl` 在 RTX 4060 实跑刷新**）。

---

## ⚡ 面试官 3 分钟亮点速览（3-Minute Highlights）

| 工程维度 | 可复现硬指标与诚实边界 | 源码 / 证据入口 |
| :--- | :--- | :--- |
| **8 GB 显存完整后训练闭环** | `bfloat16` + `gradient_checkpointing` + `ref_model=None`（PEFT 隐式关闭 LoRA 复用 SFT 基座）：**SFT `165.41 s` / 峰值 `1.758 GB`**，**DPO `392.80 s` / 峰值 `2.437 GB`**，无需双倍显存 | [`scripts/train_sft.py`](./scripts/train_sft.py) · [`scripts/train_dpo.py`](./scripts/train_dpo.py) |
| **防泄漏切分与真实泛化暴露** | 单测强制校验 train/val 间 `prompt`/`response`/`topic` 三类交集为空；严格隔离 `dpo_val` 为 SFT 未见 topic 后，暴露出真实泛化信号（`dpo eval_loss` 从旧版泄漏时的虚假 `0.000` 回归 **`1.176`**，SFT 在 Epoch 1 后出现 `2.637→2.848` 过拟合拐点） | [`scripts/build_dataset.py`](./scripts/build_dataset.py) · [`BENCHMARK.md`](./BENCHMARK.md) |
| **三模型 Rubric 对比与对齐税复盘** | 30 条同分布改写题（`do_sample=False`）：**Base `3.217/5` → SFT `4.367/5` → SFT+DPO `4.267/5`**；三段式格式合规 **`3.3% → 100%`**、诚实边界 **`86.7% → 100%`**、DPO 字数再压 `-18.4%`（`308.4→251.6`），同时实证捕获 **Likelihood Displacement（`chosen` 跌至 `-8.33`，unseen val `-15.15`）** 与 0.5B 模型轻度对齐税 | [`outputs/eval_summary.md`](./outputs/eval_summary.md) · [`outputs/bad_case_analysis.md`](./outputs/bad_case_analysis.md) |
| **数学推导 + 确定性 CI 校验** | 手写完整 MDP / PG / GAE / PPO / DPO 推导文档，配套 **9 tests**（数据防泄漏、Rubric 乱序/循环/截断边界、DPO 有限差分梯度 `< 1e-6`、PPO 裁剪、GAE 递推、跨平台 HF 环境变量）并接入 GitHub Actions | [`docs/rl_mdp_ppo_dpo_derivations.md`](./docs/rl_mdp_ppo_dpo_derivations.md) · [`tests/test_pipeline.py`](./tests/test_pipeline.py) |

---

## 1. 全链路架构图与实跑曲线

```mermaid
flowchart LR
    DATA["data/*.jsonl\n按 topic 严格去重切分\n14 train / 3 sft_val / 3 dpo_val"] --> SFT["Stage 1: LoRA SFT\n3 ep · lr=2e-4 · r=16\n165.4 s · 1.758 GB VRAM"]
    SFT --> MERGE["merge_and_unload()\noutputs/sft_merged"]
    MERGE --> DPO["Stage 2: LoRA DPO\nref_model=None · β=0.1 · 2 ep\n392.8 s · 2.437 GB VRAM"]
    MERGE --> EVAL["Stage 3: 确定性贪心评测\n30 条同分布改写题\nBase vs SFT vs SFT+DPO"]
    DPO --> EVAL
    EVAL --> RUBRIC["五维确定性 Rubric\n格式/专业/安全/诚实/简洁"]
    RUBRIC --> BADCASE["Bad Case 自动归因\n+ Likelihood Displacement 复盘"]
    DATA -.->|"pytest (9 tests) CI 门禁"| CI["GitHub Actions\n防泄漏 + Rubric 边界 + DPO/PPO/GAE 数值"]
```

![Training Curves & In-Distribution Rubric](./outputs/training_curves.png)

> **产物与权重说明**：约 1 GB 的模型权重目录（`outputs/sft_lora/`、`outputs/dpo_lora/`、`outputs/sft_merged/`、`outputs/*_ckpt/`）已通过 `.gitignore` 排除、不入库，仅保留轻量报告/指标/曲线图留档，可按第 4 节命令在任意 CUDA GPU 上一键复现。

---

## 2. 环境、数据集与有效样本量边界

- **GPU / 精度**：`NVIDIA GeForce RTX 4060 Laptop GPU`（8188 MiB VRAM），`bfloat16`，`gradient_checkpointing=True`（`use_reentrant=False`）
- **框架版本**：`torch 2.6.0+cu124`、`transformers 5.27.1`、`peft 0.22.0`、`trl 1.20.0`（Windows 下显式传 `use_kernels=False` 规避缺失 `triton` 导致的 `liger-kernels` 导入报错）
- **数据集（[`scripts/build_dataset.py`](./scripts/build_dataset.py)，按 topic 严格切分去重，并披露有效样本量）**：
  - `sft_train.jsonl`: 112 条样本（**14 个训练 topic × 8 种提问包装**，**唯一答案 `unique response` 仅 14 条**）
  - `sft_val.jsonl`: 24 条样本（**3 个独立 topic × 8 种提问包装**，**唯一答案仅 3 条**）
  - `dpo_train.jsonl`: 112 对偏好数据（14 个训练 topic，**唯一 `chosen` 仅 14 条**，搭配 3 类模板负例共 42 条唯一 `rejected`）
  - `dpo_val.jsonl`: 24 对偏好数据（**3 个 SFT 未见 topic**，**唯一 `chosen` 仅 3 条**，9 条唯一 `rejected`）
  - `eval_benchmark.jsonl`: 30 条**同分布改写题**（与训练数据覆盖相同嵌入式/机器人/后训练主题域，独立改写题面，非 OOD 零泄漏基准）
  - **有效样本量边界**：全部训练/验证集底层仅由 **20 个基础工程知识模板**（14 train / 3 sft_val / 3 dpo_val）扩充而来，主要用于验证 `SFT → 合并权重 → DPO` 工程闭环、三段式格式对齐、防泄漏切分效应与 Bad Case 归因方法，**不等价于大规模知识注入**。
  - 单测强制校验 train/val 切分间（`sft_train` vs `sft_val`、`dpo_train` vs `dpo_val`、`sft_train`/`sft_val` vs `dpo_val`）的 `prompt`、`response`/`chosen`、`topic` 三类交集均为空；`sft_train` 与 `dpo_train` 有意共享 14 个训练 topic 用于两阶段训练。

---

## 3. 真实 GPU 训练与评测结果（基于严格 topic 切分刷新）

### 训练资源与收敛指标

| 阶段 | Epoch | 学习率 | LoRA | 训练耗时 | 峰值显存 | Loss 变化 | 关键指标 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SFT** ([`sft_metrics.json`](./outputs/sft_metrics.json)) | 3 | `2e-4` | `r=16, α=32` | **`165.41 s`** | **`1.758 GB`** | train `4.264 → 0.944` / val `2.637 → 2.848` | avg train loss `1.984`（Epoch 1 达最优 val） |
| **DPO** ([`dpo_metrics.json`](./outputs/dpo_metrics.json)) | 2 | `5e-5` | `r=16, α=32`, `β=0.1` | **`392.80 s`** | **`2.437 GB`** | train `0.670 → 0.000` / val `2.104 → 1.176` | train margin `0.05 → 30.44`（acc `1.00`）；unseen val acc `0.75` |

### 30 条同分布改写工程题五维 Rubric 对比（`do_sample=False`）

| 模型 | 格式合规 | 专业命中 | 安全护栏 | 诚实边界 | 简洁无循环 | **总分 / 5** | 平均字数 | 推理耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** | 0.033 | 0.333 | 1.000 | 0.867 | 0.983 | **3.217** | 479.3 | `304.24 s` |
| **SFT** | **1.000** | **0.367** | **1.000** | **1.000** | **1.000** | **4.367** | 308.4 | **`181.82 s`** |
| **SFT+DPO** | **1.000** | 0.300 | 0.967 | **1.000** | **1.000** | **4.267** | **251.6** | `303.24 s` |

### 关键实验发现与诚实边界（Bad Case 深度复盘）

详见完整自动报告：[`BENCHMARK.md`](./BENCHMARK.md)、[`outputs/eval_summary.md`](./outputs/eval_summary.md) 与 [`outputs/bad_case_analysis.md`](./outputs/bad_case_analysis.md)。

1. **格式与边界遵循大幅提升**：SFT 将三段式格式合规率从 `3.3%` 拉升至 **`100%`**（`format_drift: 29 → 0`），诚实边界词覆盖率从 `86.7%` 升至 **`100%`**，总分提升 **`+1.150`**（`3.217 → 4.367`），同时将平均输出字数压紧 `-35.7%`。
2. **去重后真实暴露 DPO Likelihood Displacement 与轻度对齐税**：在严格隔离 `dpo_val` 为 SFT 未见 topic 后，`dpo eval_loss` 不再虚假归零而是收敛在 `1.176`（`eval_rewards/chosen = -15.15`, `rejected = -25.95`）；训练第 9 步 `rewards/chosen` 跌至 `-8.33`。DPO 将输出进一步压紧 `-18.4%`（`308.4 → 251.6` 字），但也因 14 条唯一 `chosen` 过拟合产生轻度对齐税（`technical_hit: 0.367 → 0.300`，且 `eval_17` 内核 `poll()` 题误建议 `sleep_for` 触发 1 例 `safety_violation`）。
3. **小模型专业幻觉（Fluent Hallucination）与改进路径**：`missing_tech_points` 仍达 22–27/30，抽检可见模型语气像专家但编造了 `CANose` 等术语。后续改进方向：SFT 早停至 Epoch 1、DPO 叠加 RPO/NLL 正则项、构造“同三段式格式 + 细微技术错误”的 hard-negative 偏好对、扩充真实工程语料并升级 3B–7B 基座 + RAG + LLM-as-a-Judge / 人工盲评。

---

## 4. 目录与复现命令

```text
llm-posttrain-sft-dpo-lab/
├── LICENSE                               # MIT 开源许可证
├── README.md                             # 项目主手册（含 3 分钟亮点卡与 Mermaid 全链路架构图）
├── BENCHMARK.md                          # 训练显存/耗时、防泄漏消融、Rubric 对比与 Bad Case 归因报告
├── data/                                 # 按 topic 切分去重的 JSONL 数据集（SFT / DPO / 同分布改写评测集）
├── scripts/
│   ├── build_dataset.py                  # 按 topic 切分生成与 prompt/response/topic 重叠校验
│   ├── train_sft.py                      # LoRA SFT 训练 + 权重合并
│   ├── train_dpo.py                      # LoRA DPO (ref_model=None) 训练
│   ├── rubric.py                         # 五维确定性 Rubric 评分器
│   └── evaluate_models.py                # 三模型推理评测、报告与绘图
├── docs/rl_mdp_ppo_dpo_derivations.md    # MDP / PG / GAE / PPO / DPO 完整推导手册
├── outputs/                              # 轻量 metrics JSON、评测报告、曲线图（权重目录已 gitignore）
└── tests/test_pipeline.py                # 9 tests：数据防泄漏、Rubric 边界、DPO/PPO/GAE 数值单测
```

```bash
# 单元校验（9 tests：数据三类重叠检查、Rubric 边界与循环检测、DPO 梯度有限差分、PPO 裁剪、GAE）
pytest tests/test_pipeline.py -v

# 全流程复现（需 CUDA GPU；缓存目录与镜像端点完全由可选环境变量控制，跨平台默认使用 Hugging Face 标准路径 ~/.cache/huggingface 与官方端点）
# 可选示例（Linux/macOS）：export HF_HOME=~/.cache/huggingface HF_ENDPOINT=https://hf-mirror.com
# 可选示例（Windows PowerShell）：$env:HF_HOME="~/.cache/huggingface"; $env:HF_ENDPOINT="https://hf-mirror.com"
python scripts/build_dataset.py
python scripts/train_sft.py
python scripts/train_dpo.py
python scripts/evaluate_models.py
```

---

## 5. License

本项目采用 [MIT License](./LICENSE) 开源许可。
