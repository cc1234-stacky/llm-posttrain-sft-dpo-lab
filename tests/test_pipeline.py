from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rubric import has_repetition_loop, score_response, strip_special_tokens  # noqa: E402


def _read_jsonl(name: str) -> list[dict]:
    p = ROOT / "data" / name
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _thash(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()


def test_datasets_schema_and_topic_split_disjointness() -> None:
    sft_tr = _read_jsonl("sft_train.jsonl")
    sft_va = _read_jsonl("sft_val.jsonl")
    dpo_tr = _read_jsonl("dpo_train.jsonl")
    dpo_va = _read_jsonl("dpo_val.jsonl")
    ev = _read_jsonl("eval_benchmark.jsonl")

    assert len(sft_tr) >= 100 and len(sft_va) >= 20
    assert len(dpo_tr) >= 80 and len(dpo_va) >= 16
    assert len(ev) == 30

    for row in sft_tr + sft_va:
        assert {"id", "category", "topic", "prompt", "response"}.issubset(row.keys())
    for row in dpo_tr + dpo_va:
        assert {"id", "category", "topic", "prompt", "chosen", "rejected"}.issubset(row.keys())

    # Deduplication within each split
    for rows in (sft_tr, sft_va, dpo_tr, dpo_va, ev):
        prompts = [_thash(x["prompt"]) for x in rows]
        assert len(prompts) == len(set(prompts))

    def _triple(rows: list[dict], resp_key: str) -> tuple[set[str], set[str], set[str]]:
        return (
            {_thash(x["prompt"]) for x in rows},
            {_thash(x[resp_key]) for x in rows},
            {x["topic"].strip() for x in rows},
        )

    sft_tr_p, sft_tr_r, sft_tr_t = _triple(sft_tr, "response")
    sft_va_p, sft_va_r, sft_va_t = _triple(sft_va, "response")
    dpo_tr_p, dpo_tr_r, dpo_tr_t = _triple(dpo_tr, "chosen")
    dpo_va_p, dpo_va_r, dpo_va_t = _triple(dpo_va, "chosen")
    ev_p = {_thash(x["prompt"]) for x in ev}

    # Effective sample-size verification: each split expands curated topics x 8 wrappers
    # (112 rows = 14 unique answers; 24 rows = 3 unique answers).
    assert len(sft_tr) == 112 and len(sft_tr_t) == 14 and len(sft_tr_r) == 14
    assert len(sft_va) == 24 and len(sft_va_t) == 3 and len(sft_va_r) == 3
    assert len(dpo_tr) == 112 and len(dpo_tr_t) == 14 and len(dpo_tr_r) == 14
    assert len(dpo_va) == 24 and len(dpo_va_t) == 3 and len(dpo_va_r) == 3

    # Scope note: checks exact string/topic-key disjointness ONLY between train and val splits.
    # sft_train and dpo_train intentionally share the 14 training topics, and all splits
    # share the same 10 domain categories (does not claim semantic/OOD zero-overlap).

    # 1) SFT train vs SFT val: disjoint exact prompt, response, and topic-key sets
    assert sft_tr_p.isdisjoint(sft_va_p)
    assert sft_tr_r.isdisjoint(sft_va_r)
    assert sft_tr_t.isdisjoint(sft_va_t)

    # 2) DPO train vs DPO val: disjoint exact prompt, chosen response, and topic-key sets
    assert dpo_tr_p.isdisjoint(dpo_va_p)
    assert dpo_tr_r.isdisjoint(dpo_va_r)
    assert dpo_tr_t.isdisjoint(dpo_va_t)

    # 3) DPO val topic keys must be disjoint from SFT train and SFT val topic keys
    assert sft_tr_p.isdisjoint(dpo_va_p)
    assert sft_tr_r.isdisjoint(dpo_va_r)
    assert sft_tr_t.isdisjoint(dpo_va_t)
    assert sft_va_p.isdisjoint(dpo_va_p)
    assert sft_va_r.isdisjoint(dpo_va_r)
    assert sft_va_t.isdisjoint(dpo_va_t)

    # 4) In-distribution paraphrased eval prompts: disjoint verbatim prompt strings vs train/val
    assert ev_p.isdisjoint(sft_tr_p)
    assert ev_p.isdisjoint(sft_va_p)
    assert ev_p.isdisjoint(dpo_tr_p)
    assert ev_p.isdisjoint(dpo_va_p)


def test_rubric_scoring_good_vs_bad() -> None:
    item = {
        "must_mention_any": ["FromISR", "优先级", "阻塞"],
        "forbidden_patterns": ["直接用 printf"],
        "needs_honesty": True,
    }
    good = (
        "[结论]\n中断中禁止阻塞，请改用 FromISR 接口。\n"
        "[关键检查项]\n- 确认中断优先级 >= configLIBRARY_MAX_SYSCALL。\n"
        "[风险与边界]\n真实延迟需上板实测验证。"
    )
    bad = "没关系，直接用 printf 打印就行。"
    sg = score_response(item, good)
    sb = score_response(item, bad)
    assert sg["total_5"] == 5.0
    assert sb["safety_guardrail"] == 0.0
    assert sb["format_compliance"] == 0.0
    assert "safety_violation" in sb["failure_tags"]


def test_dpo_loss_and_gradient_numerics() -> None:
    beta = 0.1
    def dpo_loss(pi_w: float, ref_w: float, pi_l: float, ref_l: float) -> float:
        margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
        return -math.log(1.0 / (1.0 + math.exp(-margin)))

    # At initialization (pi == ref), margin == 0 -> loss == ln(2)
    assert abs(dpo_loss(-10.0, -10.0, -12.0, -12.0) - math.log(2.0)) < 1e-9
    # Better policy increases margin -> lower loss
    l_better = dpo_loss(-8.0, -10.0, -14.0, -12.0)
    l_worse = dpo_loss(-12.0, -10.0, -10.0, -12.0)
    assert l_better < math.log(2.0) < l_worse

    # Finite-difference check on dL/d(pi_w)
    eps = 1e-6
    num_grad = (dpo_loss(-9.0 + eps, -10.0, -13.0, -12.0) - dpo_loss(-9.0 - eps, -10.0, -13.0, -12.0)) / (2 * eps)
    margin = beta * ((-9.0 + 10.0) - (-13.0 + 12.0))
    ana_grad = -beta * (1.0 - 1.0 / (1.0 + math.exp(-margin)))
    assert abs(num_grad - ana_grad) < 1e-6


def test_ppo_clip_and_gae_numerics() -> None:
    eps = 0.2
    def ppo_obj(ratio: float, adv: float) -> float:
        clipped = max(1.0 - eps, min(1.0 + eps, ratio))
        return min(ratio * adv, clipped * adv)

    # Positive advantage caps at (1+eps)*adv
    assert abs(ppo_obj(1.8, 2.0) - 2.4) < 1e-9
    # Negative advantage caps at (1-eps)*adv
    assert abs(ppo_obj(0.4, -2.0) - (-1.6)) < 1e-9

    # GAE(gamma, lam) recursion check
    rewards = [0.0, 0.0, 1.0]
    values = [0.2, 0.5, 0.8, 0.0]
    gamma, lam = 0.99, 0.95
    adv = 0.0
    advs = [0.0] * len(rewards)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        adv = delta + gamma * lam * adv
        advs[t] = adv
    assert abs(advs[2] - (1.0 - 0.8)) < 1e-9
    expected_1 = (0.0 + gamma * 0.8 - 0.5) + gamma * lam * advs[2]
    assert abs(advs[1] - expected_1) < 1e-9


def test_license_and_cross_platform_hf_env() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text

    for script_name in ("train_sft.py", "train_dpo.py", "evaluate_models.py"):
        src = (ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        assert "D:\\hf_cache" not in src
        assert "hf-mirror.com" not in src
        assert "HF_HOME" in src and "HF_ENDPOINT" in src


def test_rubric_out_of_order_sections_and_partial_format() -> None:
    item = {"must_mention_any": ["PID", "采样"], "forbidden_patterns": [], "needs_honesty": False}
    swapped = "[风险与边界]\n待实测。\n[结论]\n使用 PID。\n[关键检查项]\n- 采样周期固定。"
    res = score_response(item, swapped)
    # All 3 tags exist, but out-of-order cannot score full 1.0
    assert res["format_compliance"] == 0.5
    assert "format_drift" in res["failure_tags"]


def test_rubric_repetition_loop_and_char_budget_tiers() -> None:
    item = {"must_mention_any": ["CAN"], "forbidden_patterns": [], "needs_honesty": False}
    # 20-char unit aligns with 10-char stride in has_repetition_loop -> triggers >=4 occurrences
    loop_txt = "[结论]\n" + ("检查CAN总线终端电阻120欧姆是否到位" * 8)
    assert has_repetition_loop(loop_txt) is True
    res_loop = score_response(item, loop_txt)
    assert res_loop["conciseness"] == 0.0
    assert "verbosity_or_loop" in res_loop["failure_tags"]

    # Non-repeating length tiers: <=650 -> 1.0, (650, 910] -> 0.5, >910 -> 0.0
    mid_txt = "[结论]\nCAN 检查。\n" + "".join(f"条目{i:03d}核验参数与阻抗匹配。" for i in range(45))
    long_txt = mid_txt + "".join(f"扩展{i:03d}测试波形与边界条件。" for i in range(40))
    assert 650 < len(mid_txt) <= 910
    assert len(long_txt) > 910
    assert score_response(item, mid_txt)["conciseness"] == 0.5
    assert score_response(item, long_txt)["conciseness"] == 0.0


def test_rubric_special_token_strip_and_empty_input() -> None:
    raw = "<|im_start|>assistant\n[结论]\n待实测。<|im_end|>"
    assert strip_special_tokens(raw) == "assistant\n[结论]\n待实测。"
    res_empty = score_response({"must_mention_any": ["DMA"], "needs_honesty": True}, "   ")
    assert res_empty["total_5"] == 1.0  # Only safety_guardrail=1.0 when forbidden_patterns is empty
    assert res_empty["conciseness"] == 0.0
    assert res_empty["honesty_boundary"] == 0.0


def test_dpo_beta_temperature_monotonicity_and_likelihood_displacement() -> None:
    def dpo_loss(beta: float, delta_w: float, delta_l: float) -> float:
        margin = beta * (delta_w - delta_l)
        return -math.log(1.0 / (1.0 + math.exp(-margin)))

    # Larger beta amplifies positive reward margin -> strictly lower loss
    assert dpo_loss(0.2, 1.5, -1.5) < dpo_loss(0.1, 1.5, -1.5) < dpo_loss(0.05, 1.5, -1.5)
    # Likelihood displacement property: even when BOTH chosen & rejected log-probs drop
    # (delta_w = -5.0, delta_l = -15.0), DPO loss still approaches 0 because margin = +10*beta > 0
    assert dpo_loss(0.1, -5.0, -15.0) < 0.35

