#!/usr/bin/env python3
"""
听风 (TingFeng) v6.0 三层评论/文本来源边界诊断模块 (tingfeng_triage.py)

架构严格正交于听风 Axis A / Axis B 主核，专门面向网站评论/UGC 批量筛查，并诚实标定理论可识别边界：
  - L0 单条韵律三象限层（仅基于 AvgLen × T5% × CV × T4% × Axis B）：
      * TEMPLATE      : 短等长硬褒义排比（AvgLen<=9.6, T5<=6.8%, 电商/水军模板 AUC≈0.89）
      * AI_ANALYTICAL : 书面长句低轻声高去声（AvgLen>=14.5, T5<=7.8%, 常规分析型 AI AUC≈0.73）
      * HUMAN         : 自然高轻声长短错落
      * SHORT_UNCERTAIN: <55 字短评诚实拒判（自由度不足，纯音系 AUC≈0.52）
  - L1 单条修辞骨骼与标点洁癖探针（独立于音系）：
      * 检出“不是A而是B / 你们X我Y”对称二元对立 + 序号列举/直角引号/破折号工整骨骼
  - L2 账号级跨帖时间线聚合层（triage_account_timeline）：
      * 针对经黑话/短句/去标点对抗调教的人格型 AI Bot，检测跨帖人设锚词高频复读率与固定结尾互动钩子率。
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tingfeng_gate as tg  # noqa: E402

HANZI_RE = re.compile(r"[\u4e00-\u9fa5]")
ANTITHESIS_RE = re.compile(
    r"(?:不是[\u4e00-\u9fa5]{2,12}[，,]\s*(?:而是|是)|"
    r"不叫[\u4e00-\u9fa5]{1,6}[，,]\s*不叫|"
    r"你们[\u4e00-\u9fa5]{2,14}[，,。]\s*(?:我|本[\u4e00-\u9fa5])|"
    r"一方面[\u4e00-\u9fa5]{3,25}[；;，,]\s*另一方面)"
)
AI_PUNCT_RE = re.compile(r"——|「[^」]+」|[一二三四五六]、")
END_HOOK_RE = re.compile(r"(?:干嘛呢?|醒着吗|这样吗|怎么看|同意吗|是不是|懂了吗|评论区见)[？?。!！]?$")

COMMON_BIGRAM_STOP = {
    "不是", "就是", "还是", "但是", "可是", "不过", "因为", "所以", "如果", "虽然",
    "没有", "自己", "什么", "怎么", "这个", "那个", "一个", "我们", "你们", "他们",
    "现在", "觉得", "真的", "其实", "已经", "可以", "应该", "时候", "东西", "地方",
    "一下", "一点", "有点", "今天", "昨天", "明天", "大家", "这里", "那里", "这么",
    "那么", "还有", "但是", "然后", "就是", "哈哈", "确实", "感觉", "知道", "出来",
}


def triage_single_comment(text: str) -> Dict[str, Any]:
    """L0 + L1 single-comment triage with honest short-text boundary."""
    r = tg.audit_prosody(text, profile="essay", scale_mode="window_force")
    hz = r["total_hanzi"]
    avg_len = r["avg_clause_len"]
    cv = r["cv"]
    t5 = r["t5_pct"]
    t4 = r["t4_pct"]
    ai_b = r["ai_risk"]

    antithesis_hits = len(ANTITHESIS_RE.findall(text))
    ai_punct_hits = len(AI_PUNCT_RE.findall(text))
    low_conf = hz < 55

    if not low_conf and avg_len <= 9.6 and t5 <= 6.8 and (cv <= 0.48 or ai_b >= 40):
        label = "TEMPLATE"
        confidence = "medium_high"
        reason = f"短等长低轻声模板象限（句均 {avg_len} 字, CV={cv}, 轻声 {t5}%, AxisB={ai_b}%）"
    elif not low_conf and ((avg_len >= 14.8 and t5 <= 7.5 and ai_b >= 20) or (t5 <= 5.0 and t4 >= 37.5 and ai_b >= 45)):
        label = "AI_ANALYTICAL"
        confidence = "medium"
        reason = f"长书面低轻声分析型 AI 象限（句均 {avg_len} 字, 轻声 {t5}%, 去声 {t4}%, AxisB={ai_b}%）"
    elif (antithesis_hits >= 2 or (antithesis_hits >= 1 and ai_punct_hits >= 1)) and hz >= 45:
        label = "AI_PERSONA_HINT"
        confidence = "medium"
        reason = f"L1 修辞骨骼告警（二元对立/排比 {antithesis_hits} 处, 工整标点骨架 {ai_punct_hits} 处），疑似人格化调教 AI"
    elif low_conf:
        label = "SHORT_UNCERTAIN"
        confidence = "low"
        reason = f"仅 {hz} 字 (<55 字统计下限)：单条音系无法区分口语真人与对抗伪装短评 AI，需结合 L2 跨帖时间线判定"
    else:
        label = "HUMAN"
        confidence = "medium"
        reason = f"自然人话韵律象限（句均 {avg_len} 字, CV={cv}, 轻声 {t5}%, AxisB={ai_b}%）"

    return {
        "label": label,
        "confidence": confidence,
        "reason": reason,
        "hanzi": hz,
        "l0_prosody": {
            "axis_b_ai_risk": ai_b,
            "avg_clause_len": avg_len,
            "cv": cv,
            "t5_pct": t5,
            "t4_pct": t4,
            "fluency": r["fluency_score"],
        },
        "l1_skeleton": {
            "antithesis_hits": antithesis_hits,
            "ai_punct_hits": ai_punct_hits,
        },
        "boundary_note": (
            "单条短评不可靠，仅作批量排序或配合跨帖 L2 使用。"
            if low_conf
            else "单条音系+修辞仅供筛查排序，不可作为绝对定罪依据。"
        ),
    }


def triage_account_timeline(posts: Sequence[str]) -> Dict[str, Any]:
    """
    L2 Account-level cross-post timeline aggregator:
      Detects persona-prompted short bots via cross-post anchor bigram repetition
      and repetitive conversational ending-hook rate, plus L0/L1 aggregate distribution.
    """
    clean_posts = [p.strip() for p in posts if len(HANZI_RE.findall(p)) >= 8]
    n = len(clean_posts)
    if n == 0:
        return {"post_count": 0, "account_verdict": "INSUFFICIENT_DATA", "items": []}

    items = [triage_single_comment(p) for p in clean_posts]
    label_dist = Counter(x["label"] for x in items)

    # Cross-post content bigram document-frequency (how many distinct posts share the exact same 2-char anchor!)
    doc_freq: Counter[str] = Counter()
    end_hook_cnt = 0
    for p in clean_posts:
        if END_HOOK_RE.search(p.strip()):
            end_hook_cnt += 1
        hz_runs = re.findall(r"[\u4e00-\u9fa5]{2,}", p)
        post_bgs = set()
        for run in hz_runs:
            for k in range(len(run) - 1):
                bg = run[k : k + 2]
                if bg not in COMMON_BIGRAM_STOP and bg[0] != bg[1]:
                    post_bgs.add(bg)
        for bg in post_bgs:
            doc_freq[bg] += 1

    top_anchors = [
        {"bigram": bg, "posts_hit": cnt, "doc_ratio": round(cnt / n, 3)}
        for bg, cnt in doc_freq.most_common(5)
        if cnt >= 2
    ]
    max_anchor_ratio = top_anchors[0]["doc_ratio"] if top_anchors else 0.0
    end_hook_ratio = round(end_hook_cnt / n, 3)

    # Account-level verdict
    tpl_ratio = label_dist["TEMPLATE"] / n
    ai_ratio = (label_dist["AI_ANALYTICAL"] + label_dist["AI_PERSONA_HINT"]) / n
    signals: List[str] = []

    if n >= 4 and max_anchor_ratio >= 0.60:
        signals.append(f"L2 跨帖人设锚词高频复读：「{top_anchors[0]['bigram']}」出现在 {top_anchors[0]['posts_hit']}/{n} 条帖中 ({max_anchor_ratio*100:.0f}%)")
    if n >= 4 and end_hook_ratio >= 0.45:
        signals.append(f"L2 结尾固定互动钩子占比偏高 ({end_hook_cnt}/{n} = {end_hook_ratio*100:.0f}%)")
    if tpl_ratio >= 0.45:
        signals.append(f"L0 模板象限占比 {tpl_ratio*100:.0f}%")
    if ai_ratio >= 0.30:
        signals.append(f"L0/L1 AI 象限与修辞骨骼占比 {ai_ratio*100:.0f}%")

    if tpl_ratio >= 0.45:
        verdict = "LIKELY_TEMPLATE_BOT"
    elif (n >= 4 and max_anchor_ratio >= 0.60) or ai_ratio >= 0.45:
        verdict = "LIKELY_AI_OR_PERSONA_BOT"
    elif signals:
        verdict = "SUSPICIOUS_REVIEW"
    elif n < 3 and label_dist["SHORT_UNCERTAIN"] == n:
        verdict = "INSUFFICIENT_SHORT_SAMPLES"
    else:
        verdict = "LIKELY_HUMAN"

    return {
        "post_count": n,
        "account_verdict": verdict,
        "signals": signals,
        "label_distribution": dict(label_dist),
        "l2_cross_post": {
            "max_anchor_ratio": max_anchor_ratio,
            "top_anchor_bigrams": top_anchors,
            "ending_hook_ratio": end_hook_ratio,
            "avg_hanzi": round(statistics.mean(x["hanzi"] for x in items), 1),
        },
        "items": items,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="听风 v6.0 三层评论/账号时间线边界诊断 (L0/L1/L2)")
    parser.add_argument("input", help="待检测文本文件（每行一条评论，或空行分隔）")
    parser.add_argument("--mode", choices=["single", "timeline"], default="timeline", help="single=整篇作单条; timeline=按行作账号跨帖聚合")
    args = parser.parse_args(argv)
    raw = Path(args.input).read_text(encoding="utf-8")
    if args.mode == "single":
        res = triage_single_comment(raw)
    else:
        posts = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        res = triage_account_timeline(posts)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
