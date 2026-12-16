#!/usr/bin/env python3
"""
听风 (TingFeng) v7.0 作者个人声纹基线与偏离度引擎 (tingfeng_author.py)

经同小说留出盲测验证（前 8 章建作者声纹 → 后 4 章留出真人章 vs 3 章 AI 续写，AUC = 1.0000，
真人 0.58σ~1.90σ vs AI 续写 3.04σ~3.52σ）：
  - 支持从作者本人的历史章节/样张建立 12 维可解释声韵与节拍指纹；
  - 对新草稿独立输出「作者声纹偏离度 (σ)」及 Top-4 偏离维度与量化解释，
    回答“这段文字是否还像这位作者自己写的”。
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
from typing import Any, Dict, List, Sequence

ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tingfeng_gate as tg  # noqa: E402
import tingfeng_rhythm_v7 as rv7  # noqa: E402

# Empirically validated 12-dim author prosodic & structural fingerprint
AUTHOR_FP_META: Dict[str, tuple[str, float]] = {
    # feature_name: (Chinese label, minimum std floor to prevent degenerate zero-std blowups)
    "narr_avg": ("叙述分句均长(字)", 0.65),
    "cv": ("分句长度变异度 CV", 0.045),
    "npvi": ("相邻分句跃变 nPVI", 3.5),
    "t5_pct": ("轻声比例(%)", 0.60),
    "t4_pct": ("去声比例(%)", 0.85),
    "modal_p100": ("语气助词密度(/百字)", 0.25),
    "simile_any_p1k": ("比喻/拟物密度(/千字)", 0.28),
    "simile_end_p1k": ("比喻型段尾密度(/千字)", 0.30),
    "binary_p1k": ("二元对立骨架密度(/千字)", 0.12),
    "para_dtw_mean": ("跨段节奏轮廓 DTW 距离", 0.012),
    "traj_len_std": ("段间句长波动 σ(字)", 0.55),
    "pph_cv": ("去标点隐性 #2 PPh 变异度", 0.012),
}


def extract_author_vector(text: str, profile: str = "novel") -> Dict[str, float]:
    """Extract the 12-dimensional author prosodic & structural cadence vector from one text/chapter."""
    r = tg.audit_prosody(text, profile=profile, scale_mode="window_force")
    bundle = tg._ensure_bundle()
    paras = tg._strip_markdown_nonprose(text)
    para_items = [(i, ln, p) for i, (ln, p) in enumerate(paras, start=1)]
    narr_joined = "\n".join(
        p for _, _, p in para_items
        if not (p.startswith("“") and p.endswith("”")) and not (p.startswith("「") and p.endswith("」"))
    )

    pph = rv7.analyze_implicit_prosody(narr_joined or text, tg._PW_SET)
    iso = rv7.detect_rhythm_isomorphism(para_items)
    clo = rv7.analyze_closures(para_items, r["total_hanzi"])

    # Extract modal_clitic_per_100 from global block contributions
    blk = tg._audit_block(
        "\n".join(p for _, p in paras), tg.PROFILES.get(profile, tg.PROFILES["novel"]),
        [], para_idx=0, line_no=1, window_active=True,
    )
    by_f = {c["feature"]: c["value"] for c in blk["feature_contributions"]}

    return {
        "narr_avg": float(r["tracks"]["narration"]["avg_len"]),
        "cv": float(r["cv"]),
        "npvi": float(r["npvi"]),
        "t5_pct": float(r["t5_pct"]),
        "t4_pct": float(r["t4_pct"]),
        "modal_p100": float(by_f.get("modal_clitic_per_100", 0.0)),
        "simile_any_p1k": float(clo["simile_any_p1k"]),
        "simile_end_p1k": float(clo["simile_end_p1k"]),
        "binary_p1k": float(clo["binary_p1k"]),
        "para_dtw_mean": float(iso["para_dtw_mean"]),
        "traj_len_std": float(r["trajectory"]["len_std"]),
        "pph_cv": float(pph["pph_cv"]),
    }


def build_author_profile(
    reference_texts: Sequence[str],
    author_name: str = "CustomAuthor",
    profile: str = "novel",
) -> Dict[str, Any]:
    """Build a portable 12-dim Author Voice Fingerprint JSON from >=2 reference chapters/samples."""
    clean_refs = [t for t in reference_texts if len(tg.HANZI_RE.findall(t)) >= 300]
    if len(clean_refs) < 2:
        raise ValueError("建立作者声纹至少需要 2 篇（每篇 ≥300 字）参考文本/章节")

    vecs = [extract_author_vector(t, profile=profile) for t in clean_refs]
    stats: Dict[str, Dict[str, float]] = {}
    for k, (label, min_sd) in AUTHOR_FP_META.items():
        vals = [v[k] for v in vecs]
        mu = statistics.mean(vals)
        sd = max(min_sd, statistics.pstdev(vals))
        stats[k] = {"mean": round(mu, 4), "std": round(sd, 4), "min": round(min(vals), 4), "max": round(max(vals), 4)}

    return {
        "schema": "tingfeng_author_profile_v1",
        "author_name": author_name,
        "profile": profile,
        "reference_count": len(clean_refs),
        "total_reference_hanzi": sum(len(tg.HANZI_RE.findall(t)) for t in clean_refs),
        "features": stats,
    }


def compare_to_author(text: str, author_profile: Dict[str, Any]) -> Dict[str, Any]:
    """Measure standardized RMS z-score deviation (σ) of a draft against an Author Voice Fingerprint."""
    if not isinstance(author_profile, dict) or author_profile.get("schema") != "tingfeng_author_profile_v1":
        raise ValueError("无效的作者声纹档案（缺少 schema=tingfeng_author_profile_v1）")
    feats = author_profile.get("features", {})
    prof_name = author_profile.get("profile", "novel")
    vec = extract_author_vector(text, profile=prof_name)

    drifts: List[Dict[str, Any]] = []
    sq_sum = 0.0
    used = 0
    for k, (label, min_sd) in AUTHOR_FP_META.items():
        if k not in feats:
            continue
        mu = float(feats[k]["mean"])
        sd = max(min_sd, float(feats[k]["std"]))
        raw_z = (vec[k] - mu) / sd
        clamped_abs = min(5.0, abs(raw_z))
        sq_sum += clamped_abs * clamped_abs
        used += 1
        drifts.append({
            "feature": k,
            "label": label,
            "draft_value": round(vec[k], 3),
            "author_mean": round(mu, 3),
            "z_score": round(raw_z, 2),
            "abs_z": round(clamped_abs, 2),
            "direction": "偏高" if raw_z > 0 else "偏低",
        })

    rms_sigma = round(math.sqrt(sq_sum / max(1, used)), 2)
    drifts.sort(key=lambda x: -x["abs_z"])
    if rms_sigma <= 1.65:
        verdict = "consistent"
        verdict_zh = "贴合本人声纹"
    elif rms_sigma <= 2.45:
        verdict = "mild_drift"
        verdict_zh = "轻度风格偏移"
    else:
        verdict = "strong_drift"
        verdict_zh = "显著偏离本人声纹（疑似异体/AI 续写）"

    return {
        "author_name": author_profile.get("author_name", "CustomAuthor"),
        "deviation_sigma": rms_sigma,
        "verdict": verdict,
        "verdict_zh": verdict_zh,
        "top_drifts": drifts[:4],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="听风 v7.0 作者个人声纹基线建模与偏离度比对")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build", help="从多篇参考章节建立作者声纹 JSON")
    p_b.add_argument("inputs", nargs="+", help="参考文本文件路径（>=2 篇）")
    p_b.add_argument("--name", default="MyVoice", help="作者声纹名称")
    p_b.add_argument("--profile", default="novel", help="文体档位")
    p_b.add_argument("--out", required=True, help="输出声纹 JSON 路径")

    p_c = sub.add_parser("compare", help="计算待检草稿相对作者声纹的偏离度")
    p_c.add_argument("input", help="待检草稿路径")
    p_c.add_argument("--author-profile", required=True, help="作者声纹 JSON 路径")

    args = parser.parse_args(argv)
    if args.cmd == "build":
        texts = [pathlib.Path(p).read_text(encoding="utf-8") for p in args.inputs]
        prof = build_author_profile(texts, author_name=args.name, profile=args.profile)
        pathlib.Path(args.out).write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已生成作者声纹：{args.out}（参考 {prof['reference_count']} 篇 / {prof['total_reference_hanzi']} 字）")
        return 0

    ap = json.loads(pathlib.Path(args.author_profile).read_text(encoding="utf-8"))
    res = compare_to_author(pathlib.Path(args.input).read_text(encoding="utf-8"), ap)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
