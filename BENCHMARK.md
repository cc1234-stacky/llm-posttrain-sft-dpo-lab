# LLM Post-Training 量化基准、消融分析与 Bad Case 归因报告（`BENCHMARK.md`）

本报告汇总 `llm-posttrain-sft-dpo-lab` 在本地 **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** 上基于**严格按 topic 切分去重数据集（`data/*.jsonl`）** 实跑得到的训练资源画像、Base / SFT / SFT+DPO 五维 Rubric 对比、防泄漏前后的关键对比发现，以及 9 项确定性单元/边界测试覆盖清单。

![Training Curves & In-Distribution Rubric](./outputs/training_curves.png)

---

## 1. 训练资源与收敛画像（RTX 4060 8 GB, `bfloat16`, `Qwen2.5-0.5B-Instruct`）

| 阶段 | 数据规模（严格 topic 切分） | 超参配置 | 实测耗时 | 峰值显存 | Train Loss | Unseen-Topic Val Loss | 关键观测 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **LoRA SFT** ([`sft_metrics.json`](./outputs/sft_metrics.json)) | `112` train (`14` unique) / `24` val (`3` unique) | `3 ep, lr=2e-4, r=16, α=32, max_len=512` | **`165.41 s`** | **`1.758 GB`** | `4.264 → 0.944`（avg `1.984`） | `2.637 → 2.744 → 2.848` | Epoch 1 后验证损失拐头上扬，暴露 14 条唯一答案的早过拟合点 |
| **LoRA DPO (`ref_model=None`)** ([`dpo_metrics.json`](./outputs/dpo_metrics.json)) | `112` train pairs / `24` SFT-unseen val pairs | `2 ep, lr=5e-5, β=0.1, r=16, α=32` | **`392.80 s`** | **`2.437 GB`** | `0.670 → 0.000`（avg `0.092`） | `2.104 (ep1) → 1.176 (ep2)` | Train margin `0.05 → 30.44`（acc `1.00`）；Unseen val `acc=0.75, margin=+10.80` |

> **防泄漏消融对比（为什么严格 topic 切分至关重要）**：在修复前（随机 wrapper 切分，`dpo_val` 与 `sft_train` 存在 topic 重叠）的旧版运行中，`dpo eval_loss` 虚假跌至 `0.000`；按 topic 严格去重隔离后，`dpo eval_loss` 真实回归至 **`1.176`**（`eval_rewards/chosen = -15.15`, `eval_rewards/rejected = -25.95`），直接揭示了低多样性偏好集上的过拟合与似然位移现象。

---

## 2. 30 条同分布改写工程题五维 Rubric 对比（`do_sample=False`）

完整明细见 [`outputs/eval_summary.md`](./outputs/eval_summary.md) 与 [`outputs/eval_results.json`](./outputs/eval_results.json)：

| 模型 | 格式合规 | 专业命中 | 安全护栏 | 诚实边界 | 简洁无循环 | **总分 / 5** | 平均字数 | 30 题推理耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** | 0.033 | 0.333 | 1.000 | 0.867 | 0.983 | **3.217** | 479.3 | `304.24 s` |
| **SFT** | **1.000** | **0.367** | **1.000** | **1.000** | **1.000** | **4.367** | 308.4 | **`181.82 s`** |
| **SFT+DPO** | **1.000** | 0.300 | 0.967 | **1.000** | **1.000** | **4.267** | **251.6 (`-18.4%`)** | `303.24 s` |

### 失败标签频次分布（30 题累计）

| 模型 | `format_drift` | `missing_tech_points` | `safety_violation` | `missing_honesty_boundary` | `verbosity_or_loop` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base** | 29 | 25 | 0 | 4 | 1 |
| **SFT** | **0** | **22** | **0** | **0** | **0** |
| **SFT+DPO** | **0** | 27 | 1 (`eval_17`) | **0** | **0** |

---

## 3. 核心工程洞察与 Bad Case 归因（[`outputs/bad_case_analysis.md`](./outputs/bad_case_analysis.md)）

1. **SFT 的格式与边界收益显著**：三段式 `[结论] / [关键检查项] / [风险与边界]` 合规率 `3.3% → 100%`（`format_drift: 29 → 0`），诚实边界词 `86.7% → 100%`，总分从 `3.217 → 4.367 (+1.150)`，推理输出字数压缩 `-35.7%`（推理耗时下降 `-40.2%`）。
2. **DPO 似然位移（Likelihood Displacement）与对齐税（Alignment Tax）实证**：
   - DPO 第 9 步出现 `rewards/chosen = -8.33` 与 `rewards/rejected = -25.15` 同步下移（unseen val 上 `chosen = -15.15, rejected = -25.95`），尽管隐式 margin 仍持续拉大至 `+30.44`、train loss 趋近 `0`，但在 0.5B 模型与仅 14 条唯一 `chosen` 条件下引发轻度对齐税：输出进一步压缩至 `251.6` 字（`-18.4%`），但 `technical_hit` 从 `0.367` 略降至 `0.300`，且 `eval_17`（Linux 驱动 `poll()` 回调）出现 1 例在内核态误建议 `std::this_thread::sleep_for` 触发 `safety_violation`。
3. **小模型流畅幻觉（Fluent Hallucination）与迭代路线**：
   - 抽检真实 bad case（如 `eval_06` 编造 `CANose`、`eval_20` 混入无关物理公式）表明：14 条唯一训练答案无法支撑广泛细分硬件知识，规则型关键词 Rubric 亦无法替代专家评审。
   - **可落地迭代方案**：① 在 DPO 损失中叠加 `NLL / RPO` 正则项抑制 `rewards/chosen` 下滑；② 改用“同三段式格式 + 单点隐蔽技术错误”的 hard-negative 偏好对；③ SFT 早停至 Epoch 1（对应最低 unseen val loss `2.637`）；④ 扩充真实多源工程语料并升级 3B–7B 基座 + RAG。

---

## 4. 自动化单测覆盖（`pytest tests/test_pipeline.py`，共 9 tests）

| 测试分组 | 覆盖验证内容 |
| :--- | :--- |
| **数据防泄漏与有效样本量** | `sft_train/val`、`dpo_train/val`、`dpo_val vs sft_*` 的 `prompt`/`response`/`topic` 三类精确交集为空；`eval_benchmark` 零逐字重叠 |
| **Rubric 边界与对抗用例** | 满分 vs 危险违规、三段式乱序降分（`0.5`）、20 字符重复循环检测、字数三档衰减（`<=650 / <=910 / >910`）、特殊 token 清洗与空输入兜底 |
| **后训练数值正确性** | DPO Loss 初值 `ln(2)` + 中心差分梯度校验（`< 1e-6`）+ `β` 温度单调性 + 似然位移性质；PPO 双向裁剪边界 + GAE 递推；跨平台 `HF_HOME`/`HF_ENDPOINT` 洁净检查 |
