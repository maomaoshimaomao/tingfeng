#!/usr/bin/env python3
"""
听风 (TingFeng) v6.0 反事实最小替换候选搜索引擎 (tingfeng_counterfactual.py)

原理（Counterfactual Diagnosis）：
  针对已检出的局部冲突片段，生成 1 处最小语义等价/去壳微调候选，并调用 tingfeng_gate.audit_prosody
  在内存中做真实反事实重算，严格验证：
    1. 原冲突消除或认知负荷显著下降 (delta_load < 0)；
    2. 不引入任何新的硬伤 (new_hard <= orig_hard)；
  仅返回经声韵引擎实际验算通过的替换候选。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

# Curated tone-contrasting / anti-cliché synonym pairs (source -> tone-shifted alternatives)
TONE_SWAP_SYNONYMS: Dict[str, List[str]] = {
    # T4-heavy verbs/adverbs -> Ping (T1/T2) equivalents
    "立刻": ["马上", "当即", "随即", "登时"],
    "迅速": ["飞快", "疾速", "连忙", "急忙"],
    "彻底": ["完全", "全然", "通通"],
    "放弃": ["舍弃", "停手", "撒手"],
    "对抗": ["抗衡", "周旋", "迎战"],
    "继续": ["接着", "持续", "照常"],
    "必须": ["须得", "总得", "务必"],
    "竟然": ["居然", "偏生"],
    "突然": ["忽然", "猛然", "陡然"],
    "现在": ["如今", "眼下", "此刻"],
    "最后": ["终究", "末了", "临了"],
    "重要": ["关键", "紧要", "核心"],
    "巨大": ["庞大", "惊人", "深沉"],
    "愤怒": ["恼怒", "气急", "暴怒"],
    "害怕": ["发慌", "心慌", "畏惧"],
    "世界": ["人间", "天地", "尘世"],
    "现实": ["眼前", "当下", "真实"],
    "事件": ["风波", "变故", "旧事"],
    "情况": ["情形", "局势", "光景"],
    "变化": ["转折", "波澜", "更迭"],
    "地方": ["去处", "所在", "地界"],
    "时候": ["光景", "当口", "时分"],
    "决定": ["拿定", "决意", "定夺"],
    "注意": ["留神", "留意", "当心"],
    "发现": ["察觉", "瞧见", "撞见"],
    "出现": ["浮现", "冒出", "现身"],
    "但是": ["然而", "不过", "只是"],
    "因为": ["由于", "缘于"],
    "所以": ["于是", "因而", "故而", "故此"],
    "非常": ["十分", "格外", "颇为", "极其"],
    "特别": ["格外", "尤甚", "颇为"],
    "一定": ["必然", "准保", "势必"],
    "确实": ["的确", "着实", "果真"],
    "其实": ["实则", "说来", "原是"],
    "直接": ["径直", "干脆", "索性"],
    "逐渐": ["渐渐", "慢慢", "徐徐"],
    "缓慢": ["迟缓", "徐徐", "慢慢"],
    "寂静": ["沉寂", "清寂", "幽静"],
    "黑暗": ["幽暗", "漆黑", "昏黑"],
    # T3-heavy words -> Ping (T1/T2) equivalents
    "永远": ["始终", "长久", "恒常"],
    "可以": ["能够", "足以", "不妨"],
    "也许": ["兴许", "或许", "怕是"],
    "简直": ["几乎", "直如"],
    "已经": ["业已", "早已"],
    "而且": ["并且", "况且"],
    "怎么": ["如何", "怎生"],
    "为什么": ["为何", "缘何"],
    "自己": ["自身", "自家"],
    "理解": ["领会", "明悟", "读懂"],
    "影响": ["波及", "牵动", "撼动"],
    "准备": ["筹备", "预备", "备好"],
    "检查": ["查验", "核查", "巡查"],
    "处理": ["处置", "操办", "应对"],
    "解决": ["化解", "摆平", "破局"],
    "表示": ["表明", "宣称", "言明"],
    "保护": ["护持", "守卫", "庇护"],
    # Common bureaucratic shells
    "进行": [""],
    "予以": [""],
    "作出": [""],
}

# Only unambiguous 2-char clause-level conjunctions (never single-char 而/但/就/便 which split parallel modifiers)
PIVOT_COMMA_WORDS = ("于是", "随后", "然而", "可是", "不过", "只是", "但是", "因此", "所以", "并且", "而且", "同时", "接着", "反而")


def _generate_local_candidates(code: str, snippet: str) -> List[Tuple[str, str]]:
    """Return list of (candidate_snippet, note) minimal edits."""
    cands: List[Tuple[str, str]] = []
    seen = {snippet}

    def push(s: str, note: str, allow_empty: bool = False) -> None:
        s = s.strip()
        if (s or allow_empty) and s not in seen:
            seen.add(s)
            cands.append((s, note))

    if code == "REGIONAL_ERHUA" and snippet.endswith("儿") and len(snippet) >= 2:
        push(snippet[:-1], "去儿化")

    elif code == "TAIL_FOCUS_WEAK":
        # Only offer automatic 1-click deletion for standalone trailing hedges (而已/罢了);
        # nouns like "的情况/的问题/的过程中" require human rephrasing of the governing verb/preposition.
        stripped2 = re.sub(r"(?:而已|罢了)$", "", snippet)
        if stripped2 != snippet:
            push(stripped2, "删去弱虚尾词", allow_empty=True)

    elif code in ("DE_NOMINAL", "DE_TRANSLATIONESE"):
        # Grammar-safety gate: never blindly delete light verbs (进行/予以/作出), which destroys predicates
        # in structures like "作出了一个艰难的决定" / "进行了深入的分析". Diagnostic guidance only.
        return []

    elif code in ("BREATH_EXTREME", "BREATH_LONG") and len(snippet) >= 16:
        mid = len(snippet) // 2
        best_splits: List[Tuple[int, str]] = []
        for pv in PIVOT_COMMA_WORDS:
            pos = snippet.find(pv, max(5, mid - 7), min(len(snippet) - 4, mid + 8))
            if pos > 0 and snippet[pos - 1] not in "，、；：":
                best_splits.append((abs(pos - mid), snippet[:pos] + "，" + snippet[pos:]))
        best_splits.sort(key=lambda x: x[0])
        for _, sp in best_splits[:2]:
            push(sp, "中段转折处补逗号气口")

    # Tone-swap synonym search ONLY for phonological/tonal collisions (never game structural shell rules!)
    if code in ("TONE4_HAMMER", "TONE3_RIGHT_JAM", "HETEROTONE_ADJ", "TONAL_MONOTONY", "TONGUE_TWISTER", "PLOSIVE_POP_CLUSTER", "FRICATIVE_HISS_CLUSTER"):
        for src, alts in TONE_SWAP_SYNONYMS.items():
            if src in snippet:
                for alt in alts:
                    cand = snippet.replace(src, alt, 1)
                    if cand and cand != snippet:
                        push(cand, f"「{src}」→「{alt or '(删)'}」")

    return cands[:8]


def attach_suggestions(
    issues: List[Dict[str, Any]],
    para_text_map: Dict[int, str],
    profile: str = "novel",
    locked_terms: Sequence[str] = (),
    max_issues_to_search: int = 12,
) -> None:
    """In-place attach counterfactual verified `suggestions` to top-priority issues."""
    import tingfeng_gate as tg

    # Prioritize hard fails + high cognitive load issues to stay millisecond-fast
    ordered = sorted(
        [it for it in issues if it.get("para", 0) in para_text_map and it.get("end", 0) > it.get("start", 0)],
        key=lambda x: (0 if x.get("severity") == "hard" else 1, -x.get("cog_load", 1.0)),
    )[:max_issues_to_search]

    lock_cache: Dict[int, List[bool]] = {}
    for it in ordered:
        p_id = it["para"]
        para_txt = para_text_map[p_id]
        s_idx, e_idx = it["start"], it["end"]
        snippet = para_txt[s_idx:e_idx]
        if not snippet:
            continue

        # Double-check locked spans (titles 《...》 & custom locked_terms) — zero edit leakage allowed
        if p_id not in lock_cache:
            lock_cache[p_id] = tg._build_locked_mask(para_txt, locked_terms)
        lmask = lock_cache[p_id]
        if it["code"] not in ("BREATH_EXTREME", "BREATH_LONG") and any(lmask[s_idx:e_idx]):
            continue

        raw_cands = _generate_local_candidates(it["code"], snippet)
        if not raw_cands:
            continue

        # Evaluate baseline on the enclosing local window (±24 chars) for speed & exactness
        w_s = max(0, s_idx - 24)
        w_e = min(len(para_txt), e_idx + 24)
        base_win = para_txt[w_s:w_e]
        base_audit = tg.audit_prosody(base_win, profile=profile, locked_terms=locked_terms, scale_mode="beat_only")
        base_hard = base_audit["hard_fail_count"]
        base_load = sum(x.get("cog_load", 1.0) for x in base_audit["hard_fails"] + base_audit["soft_warnings"])
        base_ai = base_audit["ai_risk"]
        base_hz = base_audit["total_hanzi"]

        verified: List[Dict[str, Any]] = []
        for cand_snip, note in raw_cands:
            # For BREATH comma insertion, ensure the comma is not inserted inside any locked span
            if it["code"] in ("BREATH_EXTREME", "BREATH_LONG") and "，" in cand_snip:
                ins_pos = cand_snip.find("，")
                if ins_pos > 0 and (s_idx + ins_pos < len(lmask)) and lmask[s_idx + ins_pos - 1] and lmask[s_idx + ins_pos]:
                    continue
            cand_win = para_txt[w_s:s_idx] + cand_snip + para_txt[e_idx:w_e]
            cand_audit = tg.audit_prosody(cand_win, profile=profile, locked_terms=locked_terms, scale_mode="beat_only")
            cand_hard = cand_audit["hard_fail_count"]
            cand_load = sum(x.get("cog_load", 1.0) for x in cand_audit["hard_fails"] + cand_audit["soft_warnings"])
            delta_load = round(cand_load - base_load, 2)
            delta_ai = cand_audit["ai_risk"] - base_ai
            # Strict multi-gate acceptance:
            #   1. Zero new hard fails
            #   2. Strictly lower cognitive load (or strictly fewer hard fails)
            #   3. On medium+ windows (>=40 Hz), do not spike AI rhythm similarity by > +8 pts
            if cand_hard <= base_hard and (delta_load < -0.05 or cand_hard < base_hard) and (base_hz < 40 or delta_ai <= 8):
                verified.append({
                    "replacement": cand_snip,
                    "note": note,
                    "delta_load": delta_load,
                    "delta_ai": delta_ai,
                    "new_hard_count": cand_hard,
                    "verified": True,
                })

        verified.sort(key=lambda x: (x["new_hard_count"], x["delta_load"]))
        if verified:
            it["suggestions"] = verified[:3]
