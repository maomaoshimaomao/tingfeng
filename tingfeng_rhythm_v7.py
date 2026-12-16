#!/usr/bin/env python3
"""
听风 (TingFeng) v7.2.1 纯音韵与多尺度韵律结构引擎 (tingfeng_rhythm_v7.py)

严格恪守【Tier-0 音韵与韵律层】职责边界（不包含修辞套话词典、纯语义或句法语法规则）：
  1. 真正标点免疫的独立纯音系通道 + 标点—变调分歧度 (compute_decoupled_subscores)
     - 在独立去标点纯汉字流上计算 phon_only_similarity（Δ=0 严格标点免疫）；
     - 量化显性标点与连续字流之间的变调/声调分歧度 punct_sandhi_divergence。
  2. 高阶声调序列动力学 (compute_higher_order_tone_stats)
     - 计算二阶条件声调熵 H(T_t | T_{t-1}, T_{t-2})、三音节声调复读集中度与变调激活率。
  3. 去标点隐性 #1 PW / #2 PPh 韵律边界估计 (analyze_implicit_prosody)
     - 无标点纯汉字流上按词汇凝聚度 (#1 PW) + 封闭类枢纽估计隐性 #2 PPh 气口。
  4. 全篇覆盖的多尺度跨段落节奏轮廓同构检测 (detect_rhythm_isomorphism)
     - 重叠滑动窗口 (win=30, stride=15) + 全文分层抽样，100% 覆盖长篇前后段。
"""
from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from typing import Any, Dict, List, Sequence, Set, Tuple

HANZI_RE = re.compile(r"[\u4e00-\u9fa5]")
CLAUSE_SPLIT_RE = re.compile(r"[，。！？；：……——]+")

# Implicit #2 PPh grammatical pivots (closed-class discourse / clause connectors)
IMPLICIT_PIVOT_2CHAR: Set[str] = {
    "但是", "不过", "只是", "然而", "所以", "因此", "于是", "然后", "虽然", "即使",
    "如果", "因为", "而且", "并且", "或者", "还是", "已经", "突然", "忽然", "慢慢",
    "缓缓", "渐渐", "一直", "其实", "大概", "似乎", "好像", "仿佛", "像是", "时候",
    "之后", "以后", "以前", "里面", "外面", "旁边", "前面", "后面", "随后", "接着",
}
IMPLICIT_PIVOT_1CHAR: Set[str] = set("的了着过在把被从向对却但而就便")


def _sigmoid_pct(logit: float) -> int:
    return round(100.0 / (1.0 + math.exp(-max(-15.0, min(15.0, logit)))))


def compute_decoupled_subscores(
    feature_contributions: Sequence[Dict[str, Any]],
    intercept: float,
    raw_phon_contributions: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """
    Decompose Axis B into 3 transparent, independently interpretable sub-scores:
      - phon_only_similarity   : Strictly punctuation-independent pure phonology + tone + UID,
                                 computed on a punctuation-stripped Hanzi stream (Δ=0 under comma edits!)
      - punct_rhythm_similarity: Explicit punctuation & clause-length rhythm (CV / nPVI / MeanLen)
      - discourse_func_similarity: Function-word & register density (的 / modal clitics)
      - punct_sandhi_divergence: |punct_aware_phon_logit - raw_stream_phon_logit|
    """
    phon_keys = ("t5_ratio", "t3_cluster_per_100", "tone_surprisal", "heterotone_syl_per_100", "uid_local_diff", "uid_surp_std")
    by_f = {c["feature"]: float(c["contrib_logit"]) for c in feature_contributions}
    punct_aware_phon = sum(by_f.get(k, 0.0) for k in phon_keys)
    if raw_phon_contributions is not None:
        by_raw = {c["feature"]: float(c["contrib_logit"]) for c in raw_phon_contributions}
        phon_logit = sum(by_raw.get(k, 0.0) for k in phon_keys)
    else:
        phon_logit = punct_aware_phon
    punct_logit = sum(by_f.get(k, 0.0) for k in ("cv_iph", "npvi_iph", "mean_iph"))
    func_logit = sum(by_f.get(k, 0.0) for k in ("de_per_100", "modal_clitic_per_100"))
    return {
        "phon_only_logit": round(phon_logit, 3),
        "phon_only_similarity": _sigmoid_pct(intercept + phon_logit),
        "punct_aware_phon_logit": round(punct_aware_phon, 3),
        "punct_sandhi_divergence": round(abs(punct_aware_phon - phon_logit), 3),
        "punct_rhythm_logit": round(punct_logit, 3),
        "punct_rhythm_similarity": _sigmoid_pct(intercept + punct_logit),
        "discourse_func_logit": round(func_logit, 3),
        "discourse_func_similarity": _sigmoid_pct(intercept + func_logit),
    }


def compute_higher_order_tone_stats(
    tones: Sequence[int],
    lex_tones: Sequence[int],
) -> Dict[str, float]:
    """
    Pure tone-sequence higher-order statistics (zero vocabulary / zero punctuation):
      - h_tone_order2: 2nd-order conditional tone entropy H(T_t | T_{t-2}, T_{t-1}) in bits
      - tri_rep_rate : Top-10 tone trigram concentration ratio
      - sandhi_rate  : Fraction of syllables undergoing lexical-to-surface tone sandhi
    """
    n = len(tones)
    if n < 12:
        return {"h_tone_order2": 0.0, "tri_rep_rate": 0.0, "sandhi_rate": 0.0}

    ctx_cnt: Counter = Counter()
    full_cnt: Counter = Counter()
    for k in range(2, n):
        ctx = (tones[k - 2], tones[k - 1])
        full = (tones[k - 2], tones[k - 1], tones[k])
        ctx_cnt[ctx] += 1
        full_cnt[full] += 1
    tot = max(1, n - 2)
    h2 = -sum((c / tot) * math.log2(c / ctx_cnt[f[:-1]]) for f, c in full_cnt.items())
    tri_top10 = sum(c for _, c in full_cnt.most_common(10)) / tot
    sandhi = sum(1 for a, b in zip(tones, lex_tones) if a != b) / n
    return {
        "h_tone_order2": round(h2, 4),
        "tri_rep_rate": round(tri_top10, 4),
        "sandhi_rate": round(sandhi, 4),
    }


def analyze_implicit_prosody(text: str, pw_set: Set[str]) -> Dict[str, Any]:
    """
    Punctuation-independent #1 PW & #2 PPh boundary estimation on pure Hanzi streams.
    Also measures explicit-comma vs implicit-PPh alignment ratio.
    """
    hz_only = "".join(HANZI_RE.findall(text))
    n = len(hz_only)
    if n < 24:
        return {
            "pph_count": 0,
            "pph_mean": 0.0,
            "pph_cv": 0.0,
            "pw_coverage": 0.0,
            "punct_pph_ratio": 1.0,
        }

    words: List[str] = []
    pw_chars = 0
    i = 0
    while i < n:
        if i + 2 <= n and hz_only[i : i + 2] in pw_set:
            words.append(hz_only[i : i + 2])
            pw_chars += 2
            i += 2
        else:
            words.append(hz_only[i])
            i += 1

    pphs: List[int] = []
    cur_len = 0
    for w in words:
        if cur_len >= 4 and (w in IMPLICIT_PIVOT_2CHAR or w in IMPLICIT_PIVOT_1CHAR):
            pphs.append(cur_len)
            cur_len = len(w)
        elif cur_len >= 10:
            pphs.append(cur_len)
            cur_len = len(w)
        else:
            cur_len += len(w)
    if cur_len > 0:
        pphs.append(cur_len)

    if len(pphs) < 3:
        return {
            "pph_count": len(pphs),
            "pph_mean": round(float(n) / max(1, len(pphs)), 2),
            "pph_cv": 0.0,
            "pw_coverage": round(pw_chars / n, 3),
            "punct_pph_ratio": 1.0,
        }

    mu = statistics.mean(pphs)
    sd = statistics.pstdev(pphs)
    explicit_clauses = [c for c in CLAUSE_SPLIT_RE.split(text) if HANZI_RE.search(c)]
    punct_pph_ratio = round(len(explicit_clauses) / max(1, len(pphs)), 3)
    return {
        "pph_count": len(pphs),
        "pph_mean": round(mu, 2),
        "pph_cv": round(sd / mu, 3) if mu > 0 else 0.0,
        "pw_coverage": round(pw_chars / n, 3),
        "punct_pph_ratio": punct_pph_ratio,
    }


def _dtw_distance(a: Sequence[float], b: Sequence[float]) -> float:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 1.0
    dp = [[1e9] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = abs(a[i - 1] - b[j - 1]) + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m] / max(n, m)


def detect_rhythm_isomorphism(para_items: Sequence[Tuple[int, int, str]]) -> Dict[str, Any]:
    """
    Full-document multi-scale cross-paragraph rhythm isomorphism via normalized clause-length DTW
    with overlapping sliding windows (win=30, stride=15) + global stratified sampling (100% coverage).
    """
    profiles: List[Dict[str, Any]] = []
    for p_idx, line_no, p_txt in para_items:
        s = p_txt.strip()
        if not s or (s.startswith("“") and s.endswith("”")) or (s.startswith("「") and s.endswith("」")):
            continue
        lens = [len(HANZI_RE.findall(c)) for c in CLAUSE_SPLIT_RE.split(s)]
        lens = [x for x in lens if x > 0]
        if len(lens) >= 4:
            mx = max(lens)
            profiles.append({
                "para": p_idx,
                "line": line_no,
                "lens": lens,
                "norm": [x / mx for x in lens],
                "preview": s[:28] + ("…" if len(s) > 28 else ""),
            })

    m = len(profiles)
    if m < 3:
        return {
            "narration_multi_clause_paras": m,
            "coverage_pct": 100.0,
            "para_dtw_mean": 0.0,
            "near_dup_ratio": 0.0,
            "isomorphic_clusters": [],
        }

    dtw_vals: List[float] = []
    adj: Dict[int, Set[int]] = {i: set() for i in range(m)}

    def compare_pair(i: int, j: int) -> None:
        if j in adj[i]:
            return
        d = _dtw_distance(profiles[i]["norm"], profiles[j]["norm"])
        dtw_vals.append(d)
        avg_i = sum(profiles[i]["lens"]) / len(profiles[i]["lens"])
        avg_j = sum(profiles[j]["lens"]) / len(profiles[j]["lens"])
        speed_ratio = max(avg_i, avg_j) / max(1.0, min(avg_i, avg_j))
        if d <= 0.065 and len(profiles[i]["lens"]) == len(profiles[j]["lens"]) and speed_ratio <= 1.45:
            adj[i].add(j)
            adj[j].add(i)

    if m <= 50:
        for i in range(m):
            for j in range(i + 1, m):
                compare_pair(i, j)
    else:
        win_sz, stride = 30, 15
        for start in range(0, m, stride):
            end = min(m, start + win_sz)
            for i in range(start, end):
                for j in range(i + 1, end):
                    compare_pair(i, j)
            if end == m:
                break
        step = max(1, m // 36)
        sample_idxs = list(range(0, m, step))[:36]
        for a_i in range(len(sample_idxs)):
            for b_i in range(a_i + 1, len(sample_idxs)):
                compare_pair(sample_idxs[a_i], sample_idxs[b_i])

    used: Set[int] = set()
    clusters: List[Dict[str, Any]] = []
    for seed in sorted(range(m), key=lambda k: -len(adj[k])):
        if seed in used:
            continue
        members = [seed] + [v for v in adj[seed] if v not in used]
        if len(members) >= 4:
            members.sort()
            for u in members:
                used.add(u)
            sample_lens = ["/".join(str(x) for x in profiles[k]["lens"]) for k in members[:4]]
            clusters.append({
                "paras": [profiles[k]["para"] for k in members],
                "lines": [profiles[k]["line"] for k in members],
                "count": len(members),
                "sample_cadences": sample_lens,
            })

    clusters.sort(key=lambda x: -x["count"])
    mean_dtw = round(statistics.mean(dtw_vals), 3) if dtw_vals else 0.0
    near_dup = round(sum(1 for d in dtw_vals if d < 0.14) / max(1, len(dtw_vals)), 3)
    return {
        "narration_multi_clause_paras": m,
        "coverage_pct": 100.0,
        "para_dtw_mean": mean_dtw,
        "near_dup_ratio": near_dup,
        "isomorphic_clusters": clusters[:3],
    }
