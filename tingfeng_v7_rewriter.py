#!/usr/bin/env python3
r"""
听风 (TingFeng) v7.2.1 纯音韵局部归因与原文参与帕累托重排引擎 (tingfeng_v7_rewriter.py)

职责边界（严格限定于 Tier-0 音韵与韵律层）：
  - 本模块职责（In-Scope）：
      1. 段落级音韵/节奏定位（跨段 DTW 同构团簇 + Axis B 段落热点 + 留一段全局贡献度 I_i = S(X) - S(X \ p_i)）；
      2. 原文 x_0 参与帕累托竞争 (C = {x_0, x_1, ..., x_n})，显式输出 IMPROVED / TRADEOFF / KEEP_ORIGINAL / NO_FEASIBLE；
      3. 音韵与机械安全护栏：锁定词/《书名》完整与顺序保护 + 多重集差集零新增声韵硬伤 H_new = H(x') \ H(x) + 篇幅防截断 + 引号栈嵌套。
  - 显式越界声明（Out-of-Scope，已从本模块剔除，交由上游写作/审校层或人工确认）：
      * 命题真值、否定/情态语义等价、人物动作关系与剧情线索校验；
      * 句法语法完整性判定（如无动词病句检测）；
      * 修辞比喻/二元对立词典与比喻尾句自动删减。
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

HANZI_RE = re.compile(r"[\u4e00-\u9fa5]")
TITLE_RE = re.compile(r"《[^》\r\n]{2,24}》")
BROKEN_PUNCT_RE = re.compile(r"(?:，，|，。|。，|；。|、。|^\s*[，。！？；：、])")

SCOPE_BOUNDARY: Dict[str, Any] = {
    "tier": "Tier-0 Phonology & Prosody",
    "in_scope": [
        "声调连读变调、音段冲突与顺口度 (Axis A)",
        "标点免疫纯音系通道、标点—变调分歧与高阶声调条件熵",
        "去标点隐性 #2 PPh 估算、全篇跨段 DTW 同构与宏观节奏波形",
        "12 维纯音韵作者声纹偏离度",
        "锁定词/《书名》保护、多重集零新增声韵硬伤与原文 x_0 帕累托竞争",
    ],
    "out_of_scope": [
        "命题语义等价（否定极性、情态、施受关系与事实真值）",
        "句法语法完整性判定",
        "修辞比喻/二元对立/剧情线索与角色人设审查",
    ],
    "note": "听风仅对音韵、气口与节奏维度背书；语义等价、语法正确性与剧情修辞由上游审校层或人工确认。",
}


def _check_balanced_nested_pairs(text: str) -> Tuple[bool, str]:
    """Stack-based quote & bracket nesting check (mechanical format guard)."""
    pairs = {"“": "”", "「": "」", "《": "》", "（": "）", "(": ")"}
    closing = set(pairs.values())
    stack: List[str] = []
    for ch in text:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                return False, f"引号或括号顺序错乱（提前出现「{ch}」）"
            stack.pop()
    if stack:
        return False, f"引号或括号未闭合（缺少「{stack[-1]}」）"
    return True, ""


def _entity_occurrence_sequence(text: str, entities: Sequence[str]) -> List[str]:
    hits: List[Tuple[int, str]] = []
    for ent in entities:
        if not ent:
            continue
        pos = text.find(ent)
        while pos >= 0:
            hits.append((pos, ent))
            pos = text.find(ent, pos + len(ent))
    hits.sort(key=lambda x: x[0])
    return [e for _, e in hits]


def localize_ai_targets(
    audit_res: Dict[str, Any],
    para_text_map: Dict[int, str],
    para_line_map: Dict[int, int],
    locked_terms: Sequence[str] = (),
    profile: str = "novel",
) -> List[Dict[str, Any]]:
    r"""
    Pure phonology/prosody paragraph-level localization:
      Combines full-document DTW rhythm isomorphism clusters + Axis B paragraph hotspots
      + Leave-One-Paragraph-Out counterfactual global contribution I_i = S(X) - S(X \ p_i).
    """
    import tingfeng_gate as tg

    scores: Dict[int, float] = {}
    reasons: Dict[int, List[str]] = {}
    tags: Dict[int, List[str]] = {}

    def bump(p: int, w: float, tag: str, rsn: str) -> None:
        if p <= 0 or p not in para_text_map:
            return
        scores[p] = scores.get(p, 0.0) + w
        if tag not in tags.setdefault(p, []):
            tags[p].append(tag)
        if rsn not in reasons.setdefault(p, []):
            reasons[p].append(rsn)

    # 1. Cross-paragraph DTW rhythm isomorphism clusters (pure prosody)
    iso = audit_res.get("rhythm_isomorphism") or {}
    for clu in iso.get("isomorphic_clusters", []):
        cad = clu["sample_cadences"][0] if clu.get("sample_cadences") else ""
        for p in clu.get("paras", []):
            bump(int(p), 1.8, "跨段节奏同构", f"与同簇 {clu['count']} 段共用节奏轮廓 ({cad}字)")

    # 2. Axis B paragraph hotspots (pure prosodic rhythm)
    attr = audit_res.get("ai_attribution") or {}
    for h in attr.get("paragraph_hotspots", [])[:6]:
        p = int(h["para"])
        if h.get("ai_similarity", 0) >= 42:
            bump(
                p,
                1.2 + max(0.0, (h["ai_similarity"] - 42) / 30.0),
                "韵律高相似",
                f"段落局部 AI 节律相似度 {h['ai_similarity']}%（主推手：{h.get('top_driver', '')}）",
            )

    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:6]

    # True Leave-One-Paragraph-Out counterfactual global contribution I_i = S(X) - S(X \ p_i)
    ordered_pids = sorted(para_text_map.keys())
    base_global_ai = float(audit_res.get("ai_similarity", 0))
    prof_obj = tg.PROFILES.get(profile, tg.PROFILES["novel"])
    loo_map: Dict[int, float] = {}
    if len(ordered_pids) >= 3 and ranked:
        for p, _ in ranked:
            without_p = "\n".join(para_text_map[k] for k in ordered_pids if k != p)
            if len(HANZI_RE.findall(without_p)) >= 20:
                blk_wo = tg._audit_block(without_p, prof_obj, locked_terms, para_idx=0, line_no=1, window_active=True)
                loo_map[p] = round(base_global_ai - float(blk_wo["ai_risk"]), 2)

    targets: List[Dict[str, Any]] = []
    for p, sc in ranked:
        ptxt = para_text_map[p]
        targets.append({
            "para": p,
            "line": para_line_map.get(p, p),
            "leverage_score": round(sc, 2),
            "global_ai_contrib": loo_map.get(p, 0.0),
            "tags": tags.get(p, []),
            "reasons": reasons.get(p, [])[:3],
            "preview": ptxt[:42] + ("…" if len(ptxt) > 42 else ""),
        })
    return targets


def check_hard_constraints(
    orig_text: str,
    cand_text: str,
    orig_audit: Dict[str, Any],
    cand_audit: Dict[str, Any],
    locked_terms: Sequence[str] = (),
    max_length_drift: float = 0.25,
) -> Tuple[bool, List[str]]:
    r"""
    Strictly in-scope phonological & mechanical guardrails (zero semantic/grammar overclaim):
      1. LockedSpanChanged == 0 (all 《book titles》 & locked terms preserved in count & relative order)
      2. Zero NEW Phonological Hard Fails via multiset diff H_new = H(x') \ H(x)
      3. LengthDrift <= max_length_drift (blocks deletion hacking)
      4. Stack-balanced quotes/brackets + no punctuation collisions (mechanical format integrity)
    """
    violations: List[str] = []

    # 1. Locked spans count & relative order
    must_keep = set(TITLE_RE.findall(orig_text))
    for lt in locked_terms:
        if lt and lt in orig_text:
            must_keep.add(lt)
    ordered_keep = sorted(must_keep)
    for term in ordered_keep:
        if cand_text.count(term) < orig_text.count(term):
            violations.append(f"破坏锁定词/书名「{term}」")
    if len(ordered_keep) >= 2:
        orig_seq = _entity_occurrence_sequence(orig_text, ordered_keep)
        cand_seq = _entity_occurrence_sequence(cand_text, ordered_keep)
        if len(orig_seq) == len(cand_seq) and orig_seq != cand_seq:
            violations.append(f"锁定词相对顺序变动（{'→'.join(orig_seq[:4])} 变为 {'→'.join(cand_seq[:4])}）")

    # 2. True multiset difference for Zero NEW Phonological Hard Fails: H_new = H(x') \ H(x)
    orig_hard_bag = Counter((x["code"], x["snippet"]) for x in orig_audit.get("hard_fails", []))
    cand_hard_bag = Counter((x["code"], x["snippet"]) for x in cand_audit.get("hard_fails", []))
    new_hard_bag = cand_hard_bag - orig_hard_bag
    if new_hard_bag:
        sample_new = "、".join(f"[{c}]「{s}」" for (c, s) in list(new_hard_bag.keys())[:2])
        violations.append(f"引入了新的声韵硬伤：{sample_new}")

    # 3. Mechanical length preservation bound
    orig_hz = max(1, orig_audit["total_hanzi"])
    cand_hz = cand_audit["total_hanzi"]
    drift = abs(cand_hz - orig_hz) / orig_hz
    if cand_hz == 0:
        violations.append("候选为空文本")
    elif drift > max_length_drift:
        violations.append(f"字数漂移过大 ({drift * 100:.1f}% > {max_length_drift * 100:.0f}%)")

    # 4. Mechanical quote/bracket nesting & punctuation sanity
    ok_bal, bal_msg = _check_balanced_nested_pairs(cand_text)
    if not ok_bal:
        violations.append(bal_msg)
    if BROKEN_PUNCT_RE.search(cand_text):
        violations.append("出现非法标点碰撞或句首悬空标点")

    return len(violations) == 0, violations


def _compute_prosodic_naturalness(audit_res: Dict[str, Any]) -> float:
    """100% pure phonology & prosody naturalness score (0-100, higher = less mechanical rhythm)."""
    ai_sim = float(audit_res.get("ai_similarity", 50))
    sub = audit_res.get("subscores") or {}
    phon_sim = float(sub.get("phon_only_similarity", ai_sim))
    iso = audit_res.get("rhythm_isomorphism") or {}
    iso_pen = min(15.0, len(iso.get("isomorphic_clusters", [])) * 7.5)
    base = 100.0 - (0.50 * ai_sim + 0.50 * phon_sim)
    return round(max(0.0, min(100.0, base - iso_pen + 15.0)), 2)


def _is_dominated(a: Dict[str, float], b: Dict[str, float], keys: Sequence[str]) -> bool:
    ge_all = all(b[k] >= a[k] - 1e-6 for k in keys)
    gt_any = any(b[k] > a[k] + 1e-6 for k in keys)
    return ge_all and gt_any


def rerank_candidates_v71(
    orig_text: str,
    candidates: Sequence[str],
    profile: str = "novel",
    locked_terms: Sequence[str] = (),
    author_profile: Optional[Dict[str, Any]] = None,
    max_length_drift: float = 0.25,
) -> Dict[str, Any]:
    """
    Pure-prosody multi-objective constrained Pareto re-ranker WITH original text x_0 competing.
    Explicitly declares semantic/grammar verification as out-of-scope (for upstream/human review).
    """
    import tingfeng_gate as tg

    orig_audit = tg.audit_prosody(
        orig_text,
        profile=profile,
        locked_terms=locked_terms,
        scale_mode="window_force",
        author_profile=author_profile,
    )
    orig_fluency = float(orig_audit["fluency_score"])
    orig_nat = _compute_prosodic_naturalness(orig_audit)
    orig_dev = orig_audit["author_deviation"]["deviation_sigma"] if orig_audit.get("author_deviation") else None
    orig_author_fit = round(max(0.0, 100.0 - orig_dev * 25.0), 2) if orig_dev is not None else None

    x0_quality_objs: Dict[str, float] = {"fluency": orig_fluency, "anti_ai": orig_nat}
    if orig_author_fit is not None:
        x0_quality_objs["author_fidelity"] = orig_author_fit
    quality_keys = list(x0_quality_objs.keys())
    all_obj_keys = quality_keys + ["edit_minimality"]
    x0_all_objs = dict(x0_quality_objs, edit_minimality=100.0)

    evaluated: List[Dict[str, Any]] = []
    for idx, c_txt in enumerate(candidates, start=1):
        c_clean = str(c_txt).strip()
        cand_audit = tg.audit_prosody(
            c_clean,
            profile=profile,
            locked_terms=locked_terms,
            scale_mode="window_force",
            author_profile=author_profile,
        )
        feasible, violations = check_hard_constraints(
            orig_text, c_clean, orig_audit, cand_audit, locked_terms=locked_terms, max_length_drift=max_length_drift
        )

        fluency = float(cand_audit["fluency_score"])
        anti_ai = _compute_prosodic_naturalness(cand_audit)
        sim_ratio = difflib.SequenceMatcher(None, orig_text, c_clean).ratio()
        edit_min = round(sim_ratio * 100.0, 2)

        cand_dev = cand_audit["author_deviation"]["deviation_sigma"] if cand_audit.get("author_deviation") else None
        author_fit = round(max(0.0, 100.0 - cand_dev * 25.0), 2) if cand_dev is not None else None

        objs: Dict[str, float] = {
            "fluency": fluency,
            "anti_ai": anti_ai,
            "edit_minimality": edit_min,
        }
        if author_fit is not None:
            objs["author_fidelity"] = author_fit

        strictly_beats_x0 = feasible and _is_dominated(x0_quality_objs, objs, quality_keys)
        dominated_by_x0 = _is_dominated(objs, x0_all_objs, all_obj_keys)

        if author_fit is not None:
            composite = round(0.28 * fluency + 0.30 * anti_ai + 0.27 * author_fit + 0.15 * edit_min, 2)
        else:
            composite = round(0.38 * fluency + 0.40 * anti_ai + 0.22 * edit_min, 2)

        evaluated.append({
            "index": idx,
            "text": c_clean,
            "feasible": feasible,
            "prosody_verified_only": True,
            "violations": violations,
            "beats_original": strictly_beats_x0,
            "dominated_by_original": dominated_by_x0,
            "pareto_optimal": False,
            "composite_score": composite,
            "objectives": objs,
            "metrics": {
                "fluency_score": cand_audit["fluency_score"],
                "ai_similarity": cand_audit["ai_similarity"],
                "phon_only_similarity": cand_audit["subscores"]["phon_only_similarity"],
                "punct_sandhi_divergence": cand_audit["subscores"]["punct_sandhi_divergence"],
                "hard_fail_count": cand_audit["hard_fail_count"],
                "author_deviation_sigma": cand_dev,
                "edit_similarity_pct": edit_min,
            },
            "deltas": {
                "fluency": cand_audit["fluency_score"] - orig_audit["fluency_score"],
                "anti_ai": round(anti_ai - orig_nat, 2),
                "ai_similarity": cand_audit["ai_similarity"] - orig_audit["ai_similarity"],
                "author_sigma": round(cand_dev - orig_dev, 2) if (cand_dev is not None and orig_dev is not None) else None,
            },
        })

    feas_list = [e for e in evaluated if e["feasible"]]
    non_dominated_by_x0: List[Dict[str, Any]] = []
    for a in feas_list:
        if a["dominated_by_original"]:
            continue
        if not any(_is_dominated(a["objectives"], b["objectives"], all_obj_keys) for b in feas_list if b is not a):
            a["pareto_optimal"] = True
            non_dominated_by_x0.append(a)

    evaluated.sort(
        key=lambda x: (
            0 if (x["feasible"] and not x["dominated_by_original"]) else 1,
            0 if x["pareto_optimal"] else 1,
            -x["composite_score"],
        )
    )

    picks: Dict[str, Optional[int]] = {
        "minimal_edit": None,
        "most_fluent": None,
        "strongest_de_ai": None,
        "best_author_fit": None,
    }

    if not feas_list:
        verdict = "NO_FEASIBLE"
        status = "no_feasible_candidate"
    elif not non_dominated_by_x0:
        verdict = "KEEP_ORIGINAL"
        status = "keep_original"
    else:
        has_strict_imp = any(e["beats_original"] for e in non_dominated_by_x0)
        verdict = "IMPROVED" if has_strict_imp else "TRADEOFF"
        status = "ok"
        picks["minimal_edit"] = max(non_dominated_by_x0, key=lambda x: (x["objectives"]["edit_minimality"], x["composite_score"]))["index"]
        flu_pool = [e for e in non_dominated_by_x0 if e["objectives"]["fluency"] >= orig_fluency]
        if flu_pool:
            picks["most_fluent"] = max(flu_pool, key=lambda x: (x["objectives"]["fluency"], x["composite_score"]))["index"]
        ai_pool = [e for e in non_dominated_by_x0 if e["objectives"]["anti_ai"] > orig_nat]
        if ai_pool:
            picks["strongest_de_ai"] = max(ai_pool, key=lambda x: (x["objectives"]["anti_ai"], x["composite_score"]))["index"]
        if orig_author_fit is not None:
            au_pool = [e for e in non_dominated_by_x0 if e["objectives"]["author_fidelity"] > orig_author_fit]
            if au_pool:
                picks["best_author_fit"] = max(au_pool, key=lambda x: (x["objectives"]["author_fidelity"], x["composite_score"]))["index"]

    return {
        "status": status,
        "verdict": verdict,
        "keep_original_recommended": verdict in ("KEEP_ORIGINAL", "NO_FEASIBLE"),
        "feasible_count": len(feas_list),
        "improved_over_original_count": len(non_dominated_by_x0),
        "total_candidates": len(evaluated),
        "scope_boundary": SCOPE_BOUNDARY,
        "baseline": {
            "fluency_score": orig_audit["fluency_score"],
            "ai_similarity": orig_audit["ai_similarity"],
            "anti_ai_score": orig_nat,
            "hard_fail_count": orig_audit["hard_fail_count"],
            "author_deviation_sigma": orig_dev,
        },
        "picks": picks,
        "candidates": evaluated,
    }


def format_v71_targeted_prompt(
    audit_res: Dict[str, Any],
    locked_terms: Sequence[str] = (),
) -> str:
    """Generate a pure-prosody paragraph-pinpointed rewrite instruction for upstream/LLM editing."""
    targets = audit_res.get("rewrite_targets") or []
    hard = audit_res.get("hard_fails") or []
    ad = audit_res.get("author_deviation")

    lines = [
        "请严格按照听风 v7.2 纯音韵与节奏诊断，仅对下方点名段落做最小侵入声韵/节拍微调（未点名段落一字不动）：",
        "- 护栏：严禁改动《书名》及锁定专名" + (f"（{'、'.join(locked_terms)}）" if locked_terms else "") + "；严格保持原语义、语法正确性与篇幅（±15% 内）；不得引入新的声韵硬伤。",
    ]
    if ad and ad.get("top_drifts"):
        drift_s = "、".join(f"{d['label']}({d['direction']} {d['z_score']:+.1f}σ)" for d in ad["top_drifts"][:3])
        lines.append(f"- 纯音韵作者声纹对齐目标（当前经验偏离 {ad['deviation_sigma']:.2f}σ）：重点调整 {drift_s}。")

    if hard:
        lines.append("\n### 一、必须先修的局部声韵硬伤")
        for i, it in enumerate(hard[:6], 1):
            sug = f"（参考替换：{' / '.join(s['replacement'] for s in it['suggestions'][:2])}）" if it.get("suggestions") else ""
            lines.append(f"{i}. [P{it['para']} L{it['line']} {it['code']}] 「{it['snippet']}」→ {it['fix']}{sug}")

    if targets:
        lines.append("\n### 二、高杠杆韵律/节拍重点段落（仅改以下段落）")
        for i, tg_it in enumerate(targets[:5], 1):
            tag_s = "/".join(tg_it["tags"])
            rsn_s = "；".join(tg_it["reasons"])
            loo = tg_it.get("global_ai_contrib", 0.0)
            loo_s = f" · 全局贡献 {loo:+.1f}分" if loo else ""
            lines.append(f"{i}. **P{tg_it['para']} (L{tg_it['line']}) [{tag_s}{loo_s}]** 「{tg_it['preview']}」")
            lines.append(f"   - 韵律定位：{rsn_s}")

    if not hard and not targets:
        return "当前文本听风 v7.2 纯音韵与节奏指标已全部通过，建议保留原文。"

    lines.append("\n请输出 2~3 个不同取向的声韵微调版本，用单独一行 `---` 分隔，回贴听风与原文 x_0 同场帕累托验算（语义与语法保真由上游/人工复核）。")
    return "\n".join(lines) + "\n"
