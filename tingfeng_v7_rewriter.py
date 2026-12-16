#!/usr/bin/env python3
r"""
听风 (TingFeng) v7.2 可信改写验证、原文参与帕累托竞争与反事实段落归因引擎 (tingfeng_v7_rewriter.py)

v7.2 核心安全升级（全部针对第二轮独立对抗审阅的 P0 缺陷）：
  1. 原文 x_0 强制参与帕累托竞争 (C = {x_0, x_1, ..., x_n})：
     显式区分 IMPROVED / TRADEOFF / KEEP_ORIGINAL，全面退化的候选绝不被推荐；
  2. 命题表层语义保持门禁 (check_hard_constraints)：
     - 否定极性守恒（拦截删除/反转「没有/没/不/别/未/并非/从未/绝不/不再/毫无」）；
     - 情态守恒（拦截删改「可能/也许/大概/似乎/应该/必须/已经/尚未/一定」）；
     - 锁定实体/人名相对顺序守恒（拦截「小王救了小李」→「小李救了小王」施受互换）；
     - 栈式引号/书名号嵌套校验（拦截「”我回来了。“」顺序错乱）；
     - 零新增硬伤改为具体 `(code, snippet)` 多重集差集（拦截“消旧生新”位移硬伤）；
     - 诚实标注 `needs_human_semantic_review = True`，不冒充全语义等价证明；
  3. 装饰比喻剪枝降级为「需人工确认的修辞压缩建议」(extract_rhetorical_simile_suggestions)：
     - 彻底移除对裸「像是 / 像在 / 仿佛」的自动删除（杜绝误删身份推测、线索、状态推断与核心谓语）；
     - 仅对明确物象量词装饰比喻（如「，像一块/像某种/像是一枚……」）且前句非「的+名词」悬空主语时给出待确认建议；
  4. 段落级反事实全局贡献度 (Leave-One-Paragraph-Out I_i = S(X) - S(X \ p_i))：
     区分“局部异常度”与“对整章机械感的真实全局贡献”。
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

HANZI_RE = re.compile(r"[\u4e00-\u9fa5]")
TITLE_RE = re.compile(r"《[^》\r\n]{2,24}》")

# Strictly limited to concrete-classifier decorative similes ONLY (NEVER bare 像是/像在/仿佛!)
CONCRETE_SIMILE_TAIL_RE = re.compile(
    r"，\s*像(?:是)?(?:一块|一根|一枚|一只|一层|一种|某种|一场|一团|一道|一片|三根|两条|一把|一颗|一堵|一张)[^，。！？；：“”]{2,20}(?=[。！？])"
)
BAD_PRE_COMMA_END_RE = re.compile(
    r"(?:不是|而是|更|最|很|太|越|越发|显得|看起来|看上去|觉得|感觉|似乎|好像|如同|宛如|仿佛|就像|就是|正是|算是|称得上|说不上|倒|却|但|而|并|又|也|还)$"
)
# Reject noun-phrase subjects ending in 的+noun without main predicate (e.g. "出现的那个人")
DANGLING_NP_SUBJECT_RE = re.compile(r"的[\u4e00-\u9fa5]{1,3}$")
TRAILING_SPEECH_VERB_RE = re.compile(r"(?:说道|强调|问道|喊道|笑道|低语|解释|补充|回应|叹道|嘟囔)$")
BROKEN_PUNCT_RE = re.compile(r"(?:，，|，。|。，|；。|、。|^\s*[，。！？；：、])")

# Propositional surface preservation markers (negation & epistemic modality)
NEGATION_RE = re.compile(r"没有|并非|从未|绝不|不再|毫无|不是|不会|不能|不敢|没法|无法|别|没|不|未")
MODALITY_RE = re.compile(r"可能|也许|大概|似乎|好像|应该|必须|已经|尚未|一定|必然|未必")
# Simple heuristic for predicate-less verbless truncation ("他一个艰难的决定。")
VERBLESS_NP_CLAUSE_RE = re.compile(r"(?:^|[，。！？；：])(?:他|她|它|我|你|众人|专家|警方|法院)一个[\u4e00-\u9fa5]{1,6}的[\u4e00-\u9fa5]{1,4}[。！？]")


def _check_balanced_nested_pairs(text: str) -> Tuple[bool, str]:
    """Stack-based quote & bracket nesting check (catches '”我回来了。“' immediately!)."""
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
    """Extract ordered sequence of locked entities/titles as they appear left-to-right."""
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


def extract_rhetorical_simile_suggestions(
    para_txt: str,
    locked_mask: Sequence[bool],
    quote_mask: Sequence[bool],
) -> List[Dict[str, Any]]:
    """
    Extract conservative rhetorical-compression suggestions ONLY for explicit concrete-classifier
    decorative similes (never bare 像是/像在/仿佛, never after '的+NP' subjects).
    Explicitly marked `needs_human_confirm=True` (NOT 'safe auto-delete').
    """
    out: List[Dict[str, Any]] = []
    for m in CONCRETE_SIMILE_TAIL_RE.finditer(para_txt):
        s, e = m.start(), m.end()
        if any(locked_mask[s:e]) or any(quote_mask[s:e]):
            continue
        seg_body = para_txt[s + 1 : e].strip()
        if TRAILING_SPEECH_VERB_RE.search(seg_body):
            continue
        sent_start = max(
            para_txt.rfind("。", 0, s),
            para_txt.rfind("！", 0, s),
            para_txt.rfind("？", 0, s),
        ) + 1
        before_seg = para_txt[sent_start:s].strip()
        if len(HANZI_RE.findall(before_seg)) < 10:
            continue
        if BAD_PRE_COMMA_END_RE.search(before_seg) or DANGLING_NP_SUBJECT_RE.search(before_seg):
            continue
        out.append({
            "start": s,
            "end": e,
            "snippet": para_txt[s:e],
            "replacement": "",
            "needs_human_confirm": True,
            "note": "修辞压缩建议（需人工确认不损画面与线索）：尝试删去装饰比喻尾句",
        })
    return out


# Backward-compatible alias
extract_safe_simile_trims = extract_rhetorical_simile_suggestions


def localize_ai_targets(
    audit_res: Dict[str, Any],
    para_text_map: Dict[int, str],
    para_line_map: Dict[int, int],
    locked_terms: Sequence[str] = (),
    profile: str = "novel",
) -> List[Dict[str, Any]]:
    """
    Rank Top-6 highest-leverage paragraphs contributing to AI rhythm/structural tells,
    augmented with true Leave-One-Paragraph-Out counterfactual global contribution I_i = S(X) - S(X \\ p_i).
    """
    import tingfeng_gate as tg

    scores: Dict[int, float] = {}
    reasons: Dict[int, List[str]] = {}
    tags: Dict[int, List[str]] = {}
    trim_suggestions: Dict[int, List[Dict[str, Any]]] = {}

    def bump(p: int, w: float, tag: str, rsn: str) -> None:
        if p <= 0 or p not in para_text_map:
            return
        scores[p] = scores.get(p, 0.0) + w
        if tag not in tags.setdefault(p, []):
            tags[p].append(tag)
        if rsn not in reasons.setdefault(p, []):
            reasons[p].append(rsn)

    closures = audit_res.get("closures") or {}
    simile_over = (
        closures.get("simile_any_p1k", 0.0) >= 1.20
        and closures.get("simile_any_count", 0) >= 3
    )

    for hit in closures.get("simile_hits", []):
        p = int(hit["para"])
        bump(p, 2.2 if simile_over else 0.7, "比喻收束", f"含装饰比喻「{hit['snippet']}」")
        if simile_over and p in para_text_map and p not in trim_suggestions:
            ptxt = para_text_map[p]
            lmask = tg._build_locked_mask(ptxt, locked_terms)
            qmask = tg._build_quote_mask(ptxt)
            trims = extract_rhetorical_simile_suggestions(ptxt, lmask, qmask)
            if trims:
                trim_suggestions[p] = trims

    for hit in closures.get("binary_hits", []):
        p = int(hit["para"])
        bump(p, 1.8, "二元对立", f"含对称修辞「{hit['snippet']}」")

    iso = audit_res.get("rhythm_isomorphism") or {}
    for clu in iso.get("isomorphic_clusters", []):
        cad = clu["sample_cadences"][0] if clu.get("sample_cadences") else ""
        for p in clu.get("paras", []):
            bump(int(p), 1.6, "跨段同构", f"与同簇 {clu['count']} 段共用节奏骨架 ({cad}字)")

    attr = audit_res.get("ai_attribution") or {}
    for h in attr.get("paragraph_hotspots", [])[:5]:
        p = int(h["para"])
        if h.get("ai_similarity", 0) >= 42:
            bump(
                p,
                1.2 + max(0.0, (h["ai_similarity"] - 42) / 30.0),
                "节律高相似",
                f"段落局部 AI 相似度 {h['ai_similarity']}%（主推手：{h.get('top_driver', '')}）",
            )

    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:6]

    # Compute true Leave-One-Paragraph-Out global contribution I_i = S(X) - S(X \ p_i) on Top-6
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
            "rhetorical_trim_suggestions": trim_suggestions.get(p, []),
            "safe_local_edits": trim_suggestions.get(p, []),  # backward compat key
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
    """
    Strict hard feasibility gates (v7.2):
      1. LockedSpanChanged == 0 (counts AND relative entity order preserved — blocks subject/object swap!)
      2. Zero NEW Hard Issues via multiset difference H_new = H(x') - H(x) (blocks relocated hard fails!)
      3. Propositional surface polarity & modality guard (blocks negation deletion/flip & modality shift!)
      4. LengthDrift <= max_length_drift
      5. Stack-balanced quotes/brackets + surface syntax sanity (blocks '”我回来了。“' & verbless truncations!)
    """
    violations: List[str] = []

    # 1. Locked spans count AND relative ordering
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
            violations.append(f"锁定实体/人物顺序发生互换（{'→'.join(orig_seq[:4])} 变为 {'→'.join(cand_seq[:4])}）")

    # 2. True multiset difference for Zero NEW Hard Issues: H_new = H(x') \ H(x)
    orig_hard_bag = Counter((x["code"], x["snippet"]) for x in orig_audit.get("hard_fails", []))
    cand_hard_bag = Counter((x["code"], x["snippet"]) for x in cand_audit.get("hard_fails", []))
    new_hard_bag = cand_hard_bag - orig_hard_bag
    if new_hard_bag:
        sample_new = "、".join(f"[{c}]「{s}」" for (c, s) in list(new_hard_bag.keys())[:2])
        violations.append(f"在编辑位置引入了新的声韵硬伤：{sample_new}")

    # 3. Propositional surface polarity (negation) & epistemic modality guard
    # Rejects global polarity zero-crossing, single-negation deletion/insertion, or per-paragraph polarity flips!
    orig_neg = len(NEGATION_RE.findall(orig_text))
    cand_neg = len(NEGATION_RE.findall(cand_text))
    if (orig_neg > 0) != (cand_neg > 0) or (orig_neg <= 1 and orig_neg != cand_neg):
        violations.append(f"否定极性发生反转或删漏（原文 {orig_neg} 处 → 候选 {cand_neg} 处）")
    else:
        o_paras = [p.strip() for p in orig_text.splitlines() if p.strip()]
        c_paras = [p.strip() for p in cand_text.splitlines() if p.strip()]
        if len(o_paras) == len(c_paras):
            for pi, (op, cp) in enumerate(zip(o_paras, c_paras), 1):
                on = len(NEGATION_RE.findall(op))
                cn = len(NEGATION_RE.findall(cp))
                if (on > 0) != (cn > 0) and "像某种" not in op and "像一块" not in op:
                    violations.append(f"第 P{pi} 段否定极性翻转（{on} → {cn}）")
                    break

    orig_mod = Counter(MODALITY_RE.findall(orig_text))
    cand_mod = Counter(MODALITY_RE.findall(cand_text))
    if orig_mod != cand_mod and sum((orig_mod - cand_mod).values()) + sum((cand_mod - orig_mod).values()) >= 2:
        violations.append("情态词（可能/必须/已经/尚未等）发生显著偏移")

    # 4. Length preservation bound
    orig_hz = max(1, orig_audit["total_hanzi"])
    cand_hz = cand_audit["total_hanzi"]
    drift = abs(cand_hz - orig_hz) / orig_hz
    if cand_hz == 0:
        violations.append("候选为空文本")
    elif drift > max_length_drift:
        violations.append(f"字数漂移过大 ({drift * 100:.1f}% > {max_length_drift * 100:.0f}%)")

    # 5. Stack-based quote/bracket nesting & surface syntax sanity
    ok_bal, bal_msg = _check_balanced_nested_pairs(cand_text)
    if not ok_bal:
        violations.append(bal_msg)
    if BROKEN_PUNCT_RE.search(cand_text):
        violations.append("出现非法标点碰撞或句首悬空标点")
    if VERBLESS_NP_CLAUSE_RE.search(cand_text) and not VERBLESS_NP_CLAUSE_RE.search(orig_text):
        violations.append("疑似删除核心谓语导致无动词病句（如「他一个……的……。」）")

    return len(violations) == 0, violations


def _compute_anti_ai_score(audit_res: Dict[str, Any]) -> float:
    """Composite structural anti-AI score (0-100, higher = less mechanical / more natural)."""
    ai_sim = float(audit_res.get("ai_similarity", 50))
    sub = audit_res.get("subscores") or {}
    phon_sim = float(sub.get("phon_only_similarity", ai_sim))
    clo = audit_res.get("closures") or {}
    iso = audit_res.get("rhythm_isomorphism") or {}

    simile_pen = min(25.0, float(clo.get("simile_any_p1k", 0.0)) * 10.0)
    bin_pen = min(15.0, float(clo.get("binary_p1k", 0.0)) * 18.0)
    iso_pen = min(15.0, len(iso.get("isomorphic_clusters", [])) * 8.0)
    base = 100.0 - (0.50 * ai_sim + 0.50 * phon_sim)
    return round(max(0.0, min(100.0, base - simile_pen - bin_pen - iso_pen + 18.0)), 2)


def _is_dominated(a: Dict[str, float], b: Dict[str, float], keys: Sequence[str]) -> bool:
    """True if b dominates a (b >= a on all objectives and strictly > on at least one)."""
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
    Multi-objective constrained Pareto re-ranker WITH original text x_0 participating in competition!
    Verdict states:
      - IMPROVED      : >=1 feasible candidate strictly improves quality over x_0 without degrading core axes
      - TRADEOFF      : >=1 feasible candidate sits on the Pareto front alongside x_0 (improvement with tradeoff)
      - KEEP_ORIGINAL : x_0 dominates all feasible candidates (or all feasible candidates are worse than x_0)
      - NO_FEASIBLE   : 0 candidates pass hard constraints (diagnostic only)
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
    orig_anti_ai = _compute_anti_ai_score(orig_audit)
    orig_dev = orig_audit["author_deviation"]["deviation_sigma"] if orig_audit.get("author_deviation") else None
    orig_author_fit = round(max(0.0, 100.0 - orig_dev * 25.0), 2) if orig_dev is not None else None

    x0_quality_objs: Dict[str, float] = {"fluency": orig_fluency, "anti_ai": orig_anti_ai}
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
        anti_ai = _compute_anti_ai_score(cand_audit)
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

        # Compare directly against original x_0 on quality objectives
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
            "needs_human_semantic_review": True,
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
                "hard_fail_count": cand_audit["hard_fail_count"],
                "simile_any_p1k": cand_audit["closures"]["simile_any_p1k"],
                "binary_p1k": cand_audit["closures"]["binary_p1k"],
                "author_deviation_sigma": cand_dev,
                "edit_similarity_pct": edit_min,
            },
            "deltas": {
                "fluency": cand_audit["fluency_score"] - orig_audit["fluency_score"],
                "anti_ai": round(anti_ai - orig_anti_ai, 2),
                "ai_similarity": cand_audit["ai_similarity"] - orig_audit["ai_similarity"],
                "author_sigma": round(cand_dev - orig_dev, 2) if (cand_dev is not None and orig_dev is not None) else None,
            },
        })

    # Compute Pareto front among {x_0} U feasible_candidates!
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
        # Only assign specialized picks if that candidate is at least as good as x_0 on that dimension!
        flu_pool = [e for e in non_dominated_by_x0 if e["objectives"]["fluency"] >= orig_fluency]
        if flu_pool:
            picks["most_fluent"] = max(flu_pool, key=lambda x: (x["objectives"]["fluency"], x["composite_score"]))["index"]
        ai_pool = [e for e in non_dominated_by_x0 if e["objectives"]["anti_ai"] > orig_anti_ai]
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
        "verification_scope": "表层四重硬约束 + 否定/情态/实体顺序守恒验算（仍需人工确认深层语义与语境）",
        "baseline": {
            "fluency_score": orig_audit["fluency_score"],
            "ai_similarity": orig_audit["ai_similarity"],
            "anti_ai_score": orig_anti_ai,
            "hard_fail_count": orig_audit["hard_fail_count"],
            "simile_any_p1k": orig_audit["closures"]["simile_any_p1k"],
            "author_deviation_sigma": orig_dev,
        },
        "picks": picks,
        "candidates": evaluated,
    }


def format_v71_targeted_prompt(
    audit_res: Dict[str, Any],
    locked_terms: Sequence[str] = (),
) -> str:
    """Generate a surgical, paragraph-pinpointed v7.2 rewrite instruction targeting ONLY high-leverage paragraphs."""
    targets = audit_res.get("rewrite_targets") or []
    hard = audit_res.get("hard_fails") or []
    ad = audit_res.get("author_deviation")

    lines = [
        "请严格按照听风 v7.2 局部定位诊断，仅对下方点名的具体段落做最小侵入微调（未点名段落一字不动）：",
        "- 硬约束：严禁改动任何《书名》及锁定专名" + (f"（{'、'.join(locked_terms)}）" if locked_terms else "") + "；严禁反转否定/情态或互换人物动作关系；保持篇幅（±15% 内）；不得引入新的声韵硬伤。",
    ]
    if ad and ad.get("top_drifts"):
        drift_s = "、".join(f"{d['label']}({d['direction']} {d['z_score']:+.1f}σ)" for d in ad["top_drifts"][:3])
        lines.append(f"- 作者声纹对齐目标（当前偏离 {ad['deviation_sigma']:.2f}σ）：重点修正 {drift_s}。")

    if hard:
        lines.append("\n### 一、必须先修的局部声韵硬伤")
        for i, it in enumerate(hard[:6], 1):
            sug = f"（参考替换：{' / '.join(s['replacement'] for s in it['suggestions'][:2])}）" if it.get("suggestions") else ""
            lines.append(f"{i}. [P{it['para']} L{it['line']} {it['code']}] 「{it['snippet']}」→ {it['fix']}{sug}")

    if targets:
        lines.append("\n### 二、高杠杆去机械感重点段落（仅改以下段落）")
        for i, tg_it in enumerate(targets[:5], 1):
            tag_s = "/".join(tg_it["tags"])
            rsn_s = "；".join(tg_it["reasons"])
            loo = tg_it.get("global_ai_contrib", 0.0)
            loo_s = f" · 全局贡献 {loo:+.1f}分" if loo else ""
            trim_s = ""
            if tg_it.get("rhetorical_trim_suggestions"):
                trim_s = "｜修辞压缩参考（需人工确认不损线索）：" + " / ".join(f"「{e['snippet']}」" for e in tg_it["rhetorical_trim_suggestions"][:2])
            lines.append(f"{i}. **P{tg_it['para']} (L{tg_it['line']}) [{tag_s}{loo_s}]** 「{tg_it['preview']}」")
            lines.append(f"   - 定位原因：{rsn_s}{trim_s}")

    if not hard and not targets:
        return "当前文本听风 v7.2 局部声韵与结构均已通过，建议保留原文。"

    lines.append("\n请输出 2~3 个不同取向的改写版本（①最小侵入版 ②最自然朗读版 ③最强去机械节奏版），用单独一行 `---` 分隔，以便回贴听风与原文 x_0 同场帕累托验算。")
    return "\n".join(lines) + "\n"
