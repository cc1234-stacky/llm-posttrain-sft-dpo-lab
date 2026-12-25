# LLM Post-Training Lab: LoRA SFT → DPO & Rubric Evaluation (RTX 4060)

在本地 **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** 上真实跑通 **`Qwen/Qwen2.5-0.5B-Instruct` → LoRA SFT → 权重合并 → LoRA DPO (`ref_model=None`) → 30 条同分布改写题 Rubric 评测 → Bad Case 归因** 的完整大模型后训练闭环实验。

> **历史产物口径说明**：下图、第 2 节结果表及 `outputs/` 中当前保存的报告/指标/曲线图为**按 topic 切分修复前**（旧版随机 wrapper 切分：SFT `train=116/val=24`、DPO `train=96/val=20`）的 GPU 历史实跑结果（其中旧版 `dpo_val` 与 `sft_train` 存在 topic/样本重叠，导致历史 `dpo eval_loss` 跌至 `0.000`）。约 1 GB 的模型权重目录（`outputs/sft_lora/`、`outputs/dpo_lora/`、`outputs/sft_merged/`、`outputs/*_ckpt/`）已通过 `.gitignore` 排除、不入库，仅保留轻量报告/指标/曲线图留档；当前 `data/*.jsonl` 已按 topic 重新生成去重（`dpo_val` 为 SFT 未见 topic），待在 GPU 上重跑 `train_sft.py` → `train_dpo.py` → `evaluate_models.py` 更新图表、权重与指标。

![Training Curves & In-Distribution Rubric](./outputs/training_curves.png)

## 1. 环境与关键配置

- **GPU / 精度**：`NVIDIA GeForce RTX 4060 Laptop GPU`（8188 MiB VRAM），`bfloat16`，`gradient_checkpointing=True`（`use_reentrant=False`）
- **框架版本**：`torch 2.6.0+cu124`、`transformers 5.27.1`、`peft 0.22.0`、`trl 1.20.0`（Windows 下需显式传 `use_kernels=False` 规避缺失 `triton` 导致的 `liger-kernels` 导入报错）
- **数据集（[`scripts/build_dataset.py`](./scripts/build_dataset.py)，按 topic 严格切分去重，并披露有效样本量）**：
  - `sft_train.jsonl`: 112 条样本（来自 **14 个基础 topic × 8 种提问包装**，**唯一答案 `unique response` 仅 14 条**，每条答案重复出现 8 次）
  - `sft_val.jsonl`: 24 条样本（**3 个独立 topic × 8 种提问包装**，**唯一答案仅 3 条**）
  - `dpo_train.jsonl`: 112 对偏好数据（14 个训练 topic，**唯一 `chosen` 仅 14 条**，搭配 3 类模板负例共 42 条唯一 `rejected`）
  - `dpo_val.jsonl`: 24 对偏好数据（3 个 SFT 未见 topic，**唯一 `chosen` 仅 3 条**，9 条唯一 `rejected`）
  - `eval_benchmark.jsonl`: 30 条**同分布改写题**（与训练数据覆盖相同嵌入式/机器人/后训练主题域，独立改写题面，非 OOD 零泄漏基准）
  - **有效样本量边界**：全部训练/验证集底层仅由 **20 个基础工程知识模板**（14 train / 3 sft_val / 3 dpo_val）经 8 种提问改写包装扩充而来，因此本实验有效知识容量非常有限，主要用于验证 `SFT → 合并权重 → DPO` 工程闭环、三段式格式对齐与显存/Bad Case 归因方法，**不等价于大规模知识注入**。
  - 单测强制校验训练/验证切分间（`sft_train` vs `sft_val`、`dpo_train` vs `dpo_val`、`sft_train`/`sft_val` vs `dpo_val`）的**精确字符串 / 主题键**（`prompt`、`response`/`chosen`、`topic`）三类交集均为空，且 `eval_benchmark` 与各 train/val 切分无逐字 `prompt` 重叠；其中 `sft_train` 与 `dpo_train` 有意共享 112 条 `prompt` + 14 个训练 `topic` 用于两阶段 SFT→DPO 训练（不宣称语义级或 OOD 零重叠）。

## 2. 真实 GPU 训练与评测结果（历史产物）

> **口径提示**：以下两表均对应顶部说明中的**按 topic 切分修复前**历史 GPU 实跑产物（尚未按当前去重 `data/*.jsonl` 重跑刷新）。

### 训练资源与收敛指标

| 阶段 | Epoch | 学习率 | LoRA | 训练耗时 | 峰值显存 | Loss 变化 | 关键指标 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SFT** ([`sft_metrics.json`](./outputs/sft_metrics.json)) | 3 | `2e-4` | `r=16, α=32` | **`318.45 s`** | **`1.820 GB`** | train `4.329 → 1.155` / eval `2.162 → 1.303` | avg train loss `2.078` |
| **DPO** ([`dpo_metrics.json`](./outputs/dpo_metrics.json)) | 2 | `5e-5` | `r=16, α=32`, `β=0.1` | **`311.93 s`** | **`2.552 GB`** | train `0.657 → 0.000` / eval `0.000` | margin `0.08 → 27.76`, acc `0.33 → 1.00` |

### 30 条同分布改写工程题五维 Rubric 对比（`do_sample=False`）

| 模型 | 格式合规 | 专业命中 | 安全护栏 | 诚实边界 | 简洁无循环 | **总分 / 5** | 平均字数 | 推理耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** | 0.033 | 0.333 | 1.000 | 0.867 | 0.983 | **3.217** | 479.3 | 314.55 s |
| **SFT** | **1.000** | 0.350 | 1.000 | **1.000** | **1.000** | **4.350** | 287.7 | 244.94 s |
| **SFT+DPO** | **1.000** | 0.350 | 1.000 | **1.000** | **1.000** | **4.350** | **267.2** | 302.19 s |

## 3. 关键实验发现与诚实边界（Bad Case 深度复盘）

详见完整自动报告：[`outputs/eval_summary.md`](./outputs/eval_summary.md) 与 [`outputs/bad_case_analysis.md`](./outputs/bad_case_analysis.md)。

1. **格式与边界遵循大幅提升**：三段式 `[结论] / [关键检查项] / [风险与边界]` 格式合规率从 `3.3%` 拉升至 **`100%`**（`format_drift`: 29 → 0），诚实边界词覆盖率从 `86.7%` 升至 **`100%`**，DPO 进一步将平均输出从 `287.7` 字压紧至 `267.2` 字（`-7.1%`）。
2. **DPO 第 9 步出现经典 Likelihood Displacement**：`rewards/chosen` 在 step 9 一度跌至 **`-6.72`**（与 `rejected` `-22.31` 同步下降），之后回升至 `+0.66`，final `margin = 27.76`、`eval_loss = 0.0`，说明本实验构造的负样本区分度过高（风格差异明显），导致 DPO 很快过拟合到表面偏好而非事实知识。
3. **小模型专业幻觉（Fluent Hallucination）暴露**：`technical_hit` 停留在 `0.350`（25/30 条触发 `missing_tech_points`）。人工抽检真实输出可见模型虽然语气和三段式格式非常像专家，但在未覆盖的细分问题上编造了不存在的术语（如 `FRCOUNT`、`SPDIF 复位脚`、`CANopen CP0/CP1`）。
4. **评测 Rubric 局限**：规则型关键词/禁用词检查未能识别“编造不存在寄存器/API 名称”这类软幻觉。后续改进方向：扩充真实多源工程语料、构造同格式但包含细微技术错误的 hard-negative 偏好对、叠加 RPO/NLL 正则项、升级至 3B–7B 基座或 RAG + LLM-as-a-Judge / 人工盲评。

## 4. 目录与复现命令

```text
llm-posttrain-sft-dpo-lab/
├── LICENSE                               # MIT 开源许可证
├── data/                                 # 按 topic 切分去重的 JSONL 数据集（SFT / DPO / 同分布改写评测集）
├── scripts/
│   ├── build_dataset.py                  # 按 topic 切分生成与 prompt/response/topic 重叠校验
│   ├── train_sft.py                      # LoRA SFT 训练 + 权重合并
│   ├── train_dpo.py                      # LoRA DPO (ref_model=None) 训练
│   ├── rubric.py                         # 五维确定性 Rubric 评分器
│   └── evaluate_models.py                # 三模型推理评测、报告与绘图
├── docs/rl_mdp_ppo_dpo_derivations.md    # MDP / PG / GAE / PPO / DPO 完整推导手册
├── outputs/                              # LoRA 权重、metrics JSON、评测报告、曲线图
└── tests/test_pipeline.py                # 数据三类重叠检查、Rubric 与 DPO/PPO/GAE 数值单测
```

```bash
# 单元校验（prompt/response/topic 三类重叠检查、Rubric 边界、DPO 梯度有限差分、PPO 裁剪、GAE）
pytest tests/test_pipeline.py -v

# 全流程复现（需 CUDA GPU；缓存目录与镜像端点完全由可选环境变量控制，跨平台默认使用 Hugging Face 标准路径 ~/.cache/huggingface 与官方端点）
# 可选示例（Linux/macOS）：export HF_HOME=~/.cache/huggingface HF_ENDPOINT=https://hf-mirror.com
# 可选示例（Windows PowerShell）：$env:HF_HOME="~/.cache/huggingface"; $env:HF_ENDPOINT="https://hf-mirror.com"
python scripts/build_dataset.py
python scripts/train_sft.py
python scripts/train_dpo.py
python scripts/evaluate_models.py
```

## 5. License

本项目采用 [MIT License](./LICENSE) 开源许可。
