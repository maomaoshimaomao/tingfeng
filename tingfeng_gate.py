#!/usr/bin/env python3
"""
听风 (TingFeng) v6.0 单源音系与默读韵律引擎 (tingfeng_gate.py)

核心理论与工程架构：
  1. 零分词依赖、反局部雕花底盘（Tokenizer-Invariant Core）：
     纯字音 / 真 IPA 元音韵核 ([ɿ]/[ʅ]/[i]) / 纯标点气口 / 封闭类虚词；
  2. Aylett & Turk 流畅信号耦合模型（Surprisal-Weighted Cognitive Load）：
     基于 AISHELL-3 音节信息量与高频二元组熟识度对冲突负荷加权（高熟识度常规搭配自动折减，
     高惊异度生僻硬凑冲突自动放大，不靠手写特例白名单）；
  3. 句尾焦点—韵律对齐（Focus-Prosody Alignment）：
     量化分句尾 2~3 字相对句身的信息量增益 ΔS_focus，并定位空洞卸力尾壳（“……的情况/方面”）；
  4. 篇章宏观韵律动力学（Macro-Prosodic Trajectory）：
     沿段落序列计算句均长度、去声密度与顺口度波形方差，检出“通篇匀速履带”单调篇章；
  5. 引号内外双轨分流 + 6 档场景自适应（novel / xianxia / speech / essay / audiobook / cantonese_wu）；
  6. 多尺度统计门禁（<1500 字仅拦局部硬伤，>=1500 字整窗激活篇章统计）+
     严格正交双轴（Axis A ⊥ Axis B，支持同题配对 θ_genre 参数包校验）+
     可选神经 G2P 插件（--engine neural）与反事实最小替换候选（--suggest）。
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from pypinyin import Style, pinyin as pypinyin_fn  # type: ignore
    HAS_PYPINYIN = True
except ImportError:
    pypinyin_fn = None
    Style = None
    HAS_PYPINYIN = False

__version__ = "7.2.0"

ROOT_DIR = pathlib.Path(__file__).resolve().parent
BUNDLE_PATH = ROOT_DIR / "aishell_hc3_bundle.json"

HANZI_RE = re.compile(r"[\u4e00-\u9fa5]")
TITLE_RE = re.compile(r"《([^》\r\n]{2,24})》")
QUOTE_SPAN_RE = re.compile(r"“[^”\r\n]*”|「[^」\r\n]*」")
CLAUSE_SPLIT_MERGE_ENUM_RE = re.compile(r"([，。！？；：——……\n\r]+)")
COORD_NP_SPLIT_RE = re.compile(r"(?:以及|或者|而且|和|与|及|或)")

# Closed-class context-anchored non-aspectual 了/着/过 lexical compound masks
NON_ASPECT_LE_RE = re.compile(
    r"一目了然|不了了之|了不起|(?<![拿取服吃喝配买带吞喂备有没送给递偷换藏])了解(?!药|毒|开|脱|救)|"
    r"明了|了结|了却|了断|了得|了然|知了|未了|终了"
)
NON_ASPECT_ZHE_RE = re.compile(
    r"着装|衣着|沉着|执着|着落|着想|着手|着眼|着急|着迷|着重|着实|着色|着陆|附着|胶着|显著|名著|著作|着火|着凉|着魔|着意"
)
NON_ASPECT_GUO_WORDS = {
    "通过", "经过", "过去", "过程", "超过", "不过", "过度", "过错", "过敏", "过失", "过分", "过剩", "过境", "过渡", "过往", "过滤",
}
NOUN_DI_COMPOUND_RE = re.compile(
    r"地[面方上下步点址区带盘界势形貌理质震基窖牢穴洞底板砖毯契主狱球图铁道皮]"
    r"|[土大空原阵营草雪湿沙山平高盆基场工墓宝福绝死境余田天各本外当异内腹此彼质鬼烂破野荒洼盐冻泥石木青黑红白黄绿]地"
)
LEXICAL_LI_RE = re.compile(r"[公华邻故表千万百十几数一二三四五六七八九两]里|里[程外应外合]")

NOM_RE = re.compile(
    r"(?:进行|实现|完成|展开|作出|予以)了?(?:一次|一番|全面|深度|系统|有效|快速)?[\u4e00-\u9fa5]{2,4}"
    r"|(?:建立|构建|置身)在[\u4e00-\u9fa5，、]{4,22}之上"
    r"|(?:在|当)[\u4e00-\u9fa5]{3,16}的(?:进程|框架|语境|背景|视野|维度)(?:中|下)"
    r"|正在[\u4e00-\u9fa5]{2,10}地[\u4e00-\u9fa5]{2,12}的"
)
# Weak bureaucratic/AI clause-final focus shells (low information density at prosodic nucleus)
WEAK_TAIL_RE = re.compile(
    r"的(?:情况|问题|方面|状态|现象|过程|作用|意义|价值|影响|方式|手段|能力|水平|程度|趋势|结果|表现|特点|特征|因素|环节|基础|前提)(?:下|中)?$"
    r"|(?:之一|而已|罢了)$"
)
ERHUA_RE = re.compile(r"(?:一点|这|那|哪|事|玩|歌|头|味|劲|门|边|影|画|花|块|份|点)儿")

CLOSED_FUNC_CHARS = set(
    "的得地了着过吗呢吧啊呀哇嘛呗啦咯啵咧嘞"
    "在从把被向对与和及或而但又也都很更最太只已正刚将便却仍亦皆既未非不没"
    "这那其此各每你我他她它谁个之所于为以"
    "是时有会要到去来上下里中内外"
)
CLOSED_HETERO_EXEMPT = set(
    "的得地了着过吗呢吧啊呀哇嘛呗在从把被向对与和及或而但又也都很更最太只已正刚将"
    "这那其此各每你我他她它谁个之所于为以是时有会要到去来一不没"
)
STANDARD_MODAL_CLITICS = set("了着过吗呢吧啊呀哇嘛呗")
SOUTHERN_MODAL_CLITICS = set("咧咯啵呐嘛嘞噻喔嘢咩喽哇哟哩")
UNAMBIGUOUS_NEUTRAL_PARTICLES = set("的吗呢吧嘛呗啦咯啵咧嘞")

PLOSIVE_INITIALS = {"p", "t", "k", "b"}
FRICATIVE_SIB_INITIALS = {"s", "sh", "x", "f", "c", "ch", "q"}

PROFILES: Dict[str, Dict[str, Any]] = {
    "novel": {
        "name": "现代白话小说 (v6 双轨)",
        "breath_narr_soft": 20,
        "breath_narr_hard": 28,
        "breath_dlg_soft": 16,
        "breath_dlg_hard": 26,
        "tone4_hard_len": 6,
        "tone4_hard_content": 5,
        "tone3_hard_len": 5,
        "tone3_hard_content": 4,
        "left_mod_soft": 14,
        "left_mod_hard": 19,
        "macro_long_soft": 16,
        "macro_long_hard": 18,
        "metronome_min": 4,
        "final_rep_min": 4,
        "final_rep_t4_min": 5,
        "dialect_narr": "silent",
        "dialect_dlg": "broadcast",
        "southern_protect": False,
        "voiceover_checks": False,
        "check_erhua": False,
        "ai_window_warn": 62,
        "min_window_han": 1500,
    },
    "xianxia": {
        "name": "仙侠/古风/文白小说 (v6 双轨)",
        "breath_narr_soft": 20,
        "breath_narr_hard": 28,
        "breath_dlg_soft": 16,
        "breath_dlg_hard": 26,
        "tone4_hard_len": 6,
        "tone4_hard_content": 5,
        "tone3_hard_len": 5,
        "tone3_hard_content": 4,
        "left_mod_soft": 14,
        "left_mod_hard": 19,
        "macro_long_soft": 16,
        "macro_long_hard": 18,
        "metronome_min": 4,
        "final_rep_min": 4,
        "final_rep_t4_min": 5,
        "dialect_narr": "silent",
        "dialect_dlg": "broadcast",
        "southern_protect": True,
        "voiceover_checks": False,
        "check_erhua": False,
        "ai_window_warn": 65,
        "min_window_han": 1500,
    },
    "speech": {
        "name": "口播/演讲/台词 (v6)",
        "breath_narr_soft": 16,
        "breath_narr_hard": 22,
        "breath_dlg_soft": 16,
        "breath_dlg_hard": 22,
        "tone4_hard_len": 5,
        "tone4_hard_content": 4,
        "tone3_hard_len": 4,
        "tone3_hard_content": 3,
        "left_mod_soft": 11,
        "left_mod_hard": 15,
        "macro_long_soft": 14,
        "macro_long_hard": 16,
        "metronome_min": 3,
        "final_rep_min": 4,
        "final_rep_t4_min": 5,
        "dialect_narr": "broadcast",
        "dialect_dlg": "broadcast",
        "southern_protect": False,
        "voiceover_checks": False,
        "check_erhua": False,
        "ai_window_warn": 58,
        "min_window_han": 800,
    },
    "essay": {
        "name": "评论/长文/说明文 (v6)",
        "breath_narr_soft": 22,
        "breath_narr_hard": 30,
        "breath_dlg_soft": 18,
        "breath_dlg_hard": 26,
        "tone4_hard_len": 6,
        "tone4_hard_content": 5,
        "tone3_hard_len": 5,
        "tone3_hard_content": 4,
        "left_mod_soft": 15,
        "left_mod_hard": 20,
        "macro_long_soft": 18,
        "macro_long_hard": 20,
        "metronome_min": 3,
        "final_rep_min": 4,
        "final_rep_t4_min": 5,
        "dialect_narr": "silent",
        "dialect_dlg": "silent",
        "southern_protect": False,
        "voiceover_checks": False,
        "check_erhua": False,
        "ai_window_warn": 60,
        "min_window_han": 1500,
    },
    "audiobook": {
        "name": "有声书/棚录配音 (v6 声学防喷麦)",
        "breath_narr_soft": 16,
        "breath_narr_hard": 22,
        "breath_dlg_soft": 15,
        "breath_dlg_hard": 20,
        "tone4_hard_len": 5,
        "tone4_hard_content": 4,
        "tone3_hard_len": 4,
        "tone3_hard_content": 3,
        "left_mod_soft": 12,
        "left_mod_hard": 16,
        "macro_long_soft": 15,
        "macro_long_hard": 17,
        "metronome_min": 3,
        "final_rep_min": 4,
        "final_rep_t4_min": 5,
        "dialect_narr": "broadcast",
        "dialect_dlg": "broadcast",
        "southern_protect": False,
        "voiceover_checks": True,
        "check_erhua": False,
        "ai_window_warn": 60,
        "min_window_han": 1000,
    },
    "cantonese_wu": {
        "name": "粤语/吴语区默读保护 (v6 零儿化)",
        "breath_narr_soft": 20,
        "breath_narr_hard": 28,
        "breath_dlg_soft": 16,
        "breath_dlg_hard": 26,
        "tone4_hard_len": 6,
        "tone4_hard_content": 5,
        "tone3_hard_len": 5,
        "tone3_hard_content": 4,
        "left_mod_soft": 14,
        "left_mod_hard": 19,
        "macro_long_soft": 16,
        "macro_long_hard": 18,
        "metronome_min": 4,
        "final_rep_min": 4,
        "final_rep_t4_min": 5,
        "dialect_narr": "silent",
        "dialect_dlg": "silent",
        "southern_protect": True,
        "voiceover_checks": False,
        "check_erhua": True,
        "ai_window_warn": 64,
        "min_window_han": 1500,
    },
}

_BUNDLE: Optional[Dict[str, Any]] = None
_BUILTIN_CHAR_MAP: Dict[str, str] = {}
_BIGRAM_OVERRIDE: Dict[str, Tuple[str, str]] = {}
_PW_SET: Set[str] = set()
_BIGRAM_NEUTRAL: Dict[str, str] = {}
_FAMILIAR_BIGRAMS: Set[str] = set()
_SURP_REF_BITS = 9.5


def _ensure_bundle() -> Dict[str, Any]:
    global _BUNDLE
    if _BUNDLE is not None:
        return _BUNDLE
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(f"Missing lexicon bundle: {BUNDLE_PATH}")
    _BUNDLE = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    for syl, chars in _BUNDLE.get("BUILTIN_SYL_GROUPS", {}).items():
        for ch in chars:
            _BUILTIN_CHAR_MAP[ch] = syl
    for bg, pair in _BUNDLE.get("POLYPHONE_PHRASES", []):
        if isinstance(pair, list) and len(pair) == 2:
            _BIGRAM_OVERRIDE[bg] = (pair[0], pair[1])
            _FAMILIAR_BIGRAMS.add(bg)
    _PW_SET.update(_BUNDLE.get("DISYLLABIC_PW_LIST", []))
    _PW_SET.update(_BUNDLE.get("V4_EXTRA_PW_LIST", []))
    _BIGRAM_NEUTRAL.update(_BUNDLE.get("BIGRAM_NEUTRAL_MAP", {}))
    _FAMILIAR_BIGRAMS.update(_PW_SET)
    _FAMILIAR_BIGRAMS.update(_BIGRAM_NEUTRAL.keys())
    return _BUNDLE


FEATURE_META_ZH: Dict[str, Tuple[str, str]] = {
    "cv_iph": ("分句长度变异度 CV", "拉大长短句落差（如把部分 12~16 字中长句压成 4~7 字短句）"),
    "npvi_iph": ("相邻分句长度跃变 nPVI", "打破相邻句等长或规律交替，引入不对称断句"),
    "mean_iph": ("平均分句长度", "调整分句整体跨度，避免通篇保持同一字数区间"),
    "de_per_100": ("“的”字密度", "精简多余“的”字定语，改用动词直接驱动"),
    "t5_ratio": ("轻声缓冲比例", "在自然语境补入轻声助词/叠词，消解字字重读的书面硬感"),
    "modal_clitic_per_100": ("语气助词密度", "适当恢复自然口语或叙述语气的虚词节奏"),
    "uid_local_diff": ("相邻音节信息量波动", "打破过于平滑的书面选词，交替使用具象词与日常词"),
    "uid_surp_std": ("音节信息量离散度", "减少抽象高频书面套话堆叠"),
    "heterotone_syl_per_100": ("异调同音密度", "错开相邻同音不同调音节"),
    "t3_cluster_per_100": ("三声连读簇密度", "用平声词打断连续上声拥堵"),
    "final_tone_rep": ("句尾同调重复率", "微调连续分句的结尾字声调"),
    "tone_surprisal": ("声调转移惊异度", "丰富声调平仄起伏组合"),
}

LOCK_PROTECTED_CODES: Set[str] = {
    "DE_NOMINAL", "DE_TRANSLATIONESE", "TAIL_FOCUS_WEAK", "REGIONAL_ERHUA",
    "TONE4_HAMMER", "TONE3_RIGHT_JAM", "HETEROTONE_ADJ", "TONAL_MONOTONY",
    "ASSONANCE_IPA_CLUSTER", "TONGUE_TWISTER", "PLOSIVE_POP_CLUSTER", "FRICATIVE_HISS_CLUSTER",
}


def _is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_theta_package(theta: Dict[str, Any]) -> Tuple[bool, str]:
    """Enforce strict same-era topic-matched 1:1 paired protocol, exact 12-dim schema, non-zero stds, and 5-fold ΔAUC>=0.005."""
    if not isinstance(theta, dict):
        return False, "θ 参数必须是 JSON 对象"
    if theta.get("paired_protocol") is not True:
        return False, "拒绝加载：缺少 paired_protocol=true（严禁使用跨年代无配对语料训练回归权重）"
    bundle = _ensure_bundle()
    expected_features = list(bundle["PROSODIC_LR_MODEL"]["features"])
    feats = theta.get("features")
    if not isinstance(feats, list) or feats != expected_features:
        return False, f"拒绝加载：features 必须与标准 12 维特征名严格一致（长度 {len(expected_features)}）"
    for k in ("means", "stds", "betas"):
        v = theta.get(k)
        if not isinstance(v, list) or len(v) != 12 or not all(_is_finite_num(item) for item in v):
            return False, f"拒绝加载：字段 {k} 必须为长度 12 的有限数值列表"
    if any(float(s) <= 1e-6 for s in theta["stds"]):
        return False, "拒绝加载：stds 中存在 <= 0 的非法标准差（会导致标准化除零崩溃）"
    if not _is_finite_num(theta.get("intercept")):
        return False, "拒绝加载：缺少有限数值型 intercept"
    cv_folds = theta.get("cv_folds")
    if not isinstance(cv_folds, int) or isinstance(cv_folds, bool) or cv_folds < 5:
        return False, "拒绝加载：必须提供 cv_folds >= 5 的交叉验证记录"
    baseline_auc = theta.get("baseline_auc")
    cv_auc = theta.get("cv_auc")
    delta_auc = theta.get("delta_auc")
    if not _is_finite_num(baseline_auc) or not (0.5 <= float(baseline_auc) <= 1.0):
        return False, "拒绝加载：必须提供合法的 baseline_auc ∈ [0.5, 1.0]"
    if not _is_finite_num(cv_auc) or not (0.5 <= float(cv_auc) <= 1.0):
        return False, "拒绝加载：必须提供合法的 cv_auc ∈ [0.5, 1.0]"
    if not _is_finite_num(delta_auc) or float(delta_auc) < 0.005:
        return False, "拒绝加载：必须满足实证准入门槛 delta_auc >= 0.005（相对默认基线）"
    if abs((float(cv_auc) - float(baseline_auc)) - float(delta_auc)) > 0.002:
        return False, f"拒绝加载：cv_auc({cv_auc}) - baseline_auc({baseline_auc}) 与宣称的 delta_auc({delta_auc}) 矛盾"
    return True, "符合 12 维同题 1:1 配对协议及 5-Fold 一致性 ΔAUC>=+0.005 准入标准"


def _parse_seg(py: str) -> Tuple[str, str, str, str, str]:
    if not py:
        return "", "", "zero", "open", ""
    s = py.lower().replace("v", "ü")
    inis = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w")
    ini = ""
    for cand in inis:
        if s.startswith(cand):
            ini = cand
            break
    fin = s[len(ini):]
    if ini in ("j", "q", "x", "y") and fin.startswith("u"):
        fin = "ü" + fin[1:]
    if ini in ("b", "p", "m", "f"):
        grp = "labial"
    elif ini in ("d", "t", "n", "l"):
        grp = "alveolar"
    elif ini in ("g", "k", "h"):
        grp = "velar"
    elif ini in ("j", "q", "x"):
        grp = "palatal"
    elif ini in ("zh", "ch", "sh", "r"):
        grp = "retroflex"
    elif ini in ("z", "c", "s"):
        grp = "dental_sib"
    else:
        grp = "zero"
    nasal = "velar_ng" if fin.endswith("ng") else ("alv_n" if fin.endswith("n") else "open")
    if fin == "i":
        if ini in ("z", "c", "s"):
            ipa_fin = "i_dent_apical"
        elif ini in ("zh", "ch", "sh", "r"):
            ipa_fin = "i_retro_apical"
        else:
            ipa_fin = "i_palatal"
    else:
        ipa_fin = fin
    return ini, fin, grp, nasal, ipa_fin


def _compute_cognitive_load(
    seg_tokens: Sequence[Dict[str, Any]],
    raw_base: float,
    text: str,
) -> Tuple[float, float, bool]:
    """
    Aylett & Turk (2004) Smooth Signal Redundancy coupling:
      cog_load = raw_base * (mean_surp / S_ref)^0.75 * (1 - 0.35 * chunk_coverage)
    Returns (cog_load, chunk_coverage, familiarity_discounted).
    """
    if not seg_tokens:
        return round(raw_base, 2), 0.0, False
    surps = [float(t.get("syl_surp", _SURP_REF_BITS)) for t in seg_tokens]
    mean_s = sum(surps) / len(surps)

    # Check how many tokens sit inside high-frequency AISHELL-3 familiar 2-char chunks
    covered = 0
    for t in seg_tokens:
        gi = t["global_index"]
        left_bg = text[gi - 1 : gi + 1] if gi > 0 else ""
        right_bg = text[gi : gi + 2] if gi + 1 < len(text) else ""
        if left_bg in _FAMILIAR_BIGRAMS or right_bg in _FAMILIAR_BIGRAMS:
            covered += 1
    chunk_cov = covered / len(seg_tokens)

    surp_mult = max(0.55, min(1.85, (mean_s / _SURP_REF_BITS) ** 0.75))
    fam_mult = 1.0 - 0.35 * chunk_cov
    load = raw_base * surp_mult * fam_mult
    discounted = (chunk_cov >= 0.65 and mean_s <= _SURP_REF_BITS * 1.05)
    return round(load, 2), round(chunk_cov, 2), discounted


def _resolve_g2p_list(run: str, engine: str = "fast") -> Tuple[List[str], str]:
    """Return (tone3_pinyin_list, active_g2p_backend_name)."""
    if engine == "neural":
        try:
            import tingfeng_neural as tn  # type: ignore
            py_res, backend = tn.neural_g2p_run(run)
            if py_res and len(py_res) == len(run):
                return py_res, backend
        except Exception:
            pass
    if HAS_PYPINYIN and pypinyin_fn is not None:
        raw_py = pypinyin_fn(run, style=Style.TONE3, neutral_tone_with_five=False, errors=lambda x: [""] * len(x))
        return [item[0] if item else "" for item in raw_py], "pypinyin"
    return [], "builtin"


def _analyze_hanzi_run(
    run: str,
    run_locked_mask: Optional[Sequence[bool]] = None,
    engine: str = "fast",
) -> Tuple[List[Dict[str, Any]], str]:
    """Pure phonological syllable analyzer — fast default or optional neural G2P backend."""
    bundle = _ensure_bundle()
    syl_surp = bundle["AISHELL_SYL_SURP"]
    default_surp = float(bundle.get("AISHELL_DEFAULT_SURP", 19.493))
    n = len(run)

    le_lex = {k for m in NON_ASPECT_LE_RE.finditer(run) for k in range(m.start(), m.end()) if run[k] == "了"}
    zhe_lex = {k for m in NON_ASPECT_ZHE_RE.finditer(run) for k in range(m.start(), m.end()) if run[k] == "着"}
    di_noun = {k for m in NOUN_DI_COMPOUND_RE.finditer(run) for k in range(m.start(), m.end()) if run[k] == "地"}
    li_lex = {k for m in LEXICAL_LI_RE.finditer(run) for k in range(m.start(), m.end()) if run[k] == "里"}

    syl_arr = [_BUILTIN_CHAR_MAP.get(ch, "") for ch in run]
    k = 0
    while k < n - 1:
        bg = run[k : k + 2]
        if bg in _BIGRAM_OVERRIDE:
            syl_arr[k], syl_arr[k + 1] = _BIGRAM_OVERRIDE[bg]
            k += 2
        else:
            k += 1

    py_list, g2p_backend = _resolve_g2p_list(run, engine=engine)

    tokens: List[Dict[str, Any]] = []
    for idx, ch in enumerate(run):
        py_raw = ""
        lex_tone = 0
        if py_list and idx < len(py_list) and py_list[idx]:
            s = py_list[idx].replace("v", "ü")
            if s[-1] in "1234":
                lex_tone = int(s[-1])
                py_raw = s[:-1]
            elif s[-1] in "05":
                lex_tone = 0
                py_raw = s[:-1]
            else:
                lex_tone = 0
                py_raw = s
            if g2p_backend == "pypinyin" and syl_arr[idx].endswith("0"):
                lex_tone = 0
                py_raw = syl_arr[idx][:-1].replace("v", "ü")
        elif syl_arr[idx]:
            lex_tone = int(syl_arr[idx][-1]) if syl_arr[idx][-1].isdigit() else 0
            py_raw = syl_arr[idx][:-1].replace("v", "ü")

        if idx > 0:
            bg = run[idx - 1 : idx + 1]
            if bg in _BIGRAM_NEUTRAL:
                lex_tone = 0
                py_raw = _BIGRAM_NEUTRAL[bg][:-1].replace("v", "ü")

        if ch in UNAMBIGUOUS_NEUTRAL_PARTICLES:
            lex_tone = 0
        elif ch == "了":
            if idx in le_lex:
                py_raw, lex_tone = "liao", 3
            else:
                py_raw, lex_tone = "le", 0
        elif ch == "着":
            if idx in zhe_lex:
                if py_raw in ("zhe", ""):
                    py_raw, lex_tone = "zhuo", 2
            elif idx > 0:
                py_raw, lex_tone = "zhe", 0
        elif ch == "过" and idx > 0:
            prev_bg = run[idx - 1 : idx + 1]
            next_bg = run[idx : idx + 2] if idx + 1 < n else ""
            if prev_bg not in NON_ASPECT_GUO_WORDS and next_bg not in NON_ASPECT_GUO_WORDS:
                lex_tone = 0
        elif ch == "地" and idx > 0 and idx < n - 1 and idx not in di_noun:
            py_raw, lex_tone = "de", 0
        elif ch == "里" and idx > 0 and idx not in li_lex:
            lex_tone = 0

        ini, fin, grp, nasal, ipa_fin = _parse_seg(py_raw)
        tokens.append({
            "char": ch, "py_raw": py_raw, "initial": ini, "final": fin, "ipa_fin": ipa_fin,
            "group": grp, "nasal": nasal, "lex_tone": lex_tone, "tone": lex_tone,
            "is_func": ch in CLOSED_FUNC_CHARS,
            "is_locked": bool(run_locked_mask[idx]) if run_locked_mask is not None else False,
        })

    # 一 / 不 sandhi
    ordinals = set("第初十廿零唯统万千百")
    for k in range(n):
        cur = tokens[k]
        nxt = tokens[k + 1] if k + 1 < n else None
        prv = tokens[k - 1] if k > 0 else None
        if cur["char"] == "不" and nxt:
            if prv and prv["char"] == nxt["char"]:
                cur["tone"] = 0
            elif nxt["tone"] == 4:
                cur["tone"] = 2
        elif cur["char"] == "一" and nxt and not (prv and prv["char"] in ordinals):
            if nxt["tone"] == 4 or nxt["char"] == "个":
                cur["tone"] = 2
            elif 1 <= nxt["tone"] <= 3:
                cur["tone"] = 4

    for k in range(n - 1):
        if tokens[k]["tone"] == 3 and tokens[k + 1]["tone"] == 3:
            tokens[k]["tone"] = 2

    for k in range(n):
        t = tokens[k]
        prv = tokens[k - 1] if k > 0 else None
        nxt = tokens[k + 1] if k + 1 < n else None
        atonal = t["py_raw"].lower().replace("ü", "v")
        t["atonal"] = atonal
        t["syl_surp"] = float(syl_surp.get(f"{atonal}{t['tone']}", default_surp)) if atonal else 8.5
        if t["tone"] == 1:
            t["f0_on"], t["f0_off"] = 5.0, 5.0
        elif t["tone"] == 2:
            t["f0_on"], t["f0_off"] = 3.0, 5.0
        elif t["tone"] == 3:
            t["f0_on"], t["f0_off"] = 2.0, (1.1 if nxt else 3.6)
        elif t["tone"] == 4:
            t["f0_on"], t["f0_off"] = 5.0, 1.0
        else:
            t["f0_on"], t["f0_off"] = (3.2, 3.3) if (prv and prv["lex_tone"] == 3) else (3.0, 2.0)
        t["upward_reset"] = max(0.0, t["f0_on"] - prv["f0_off"]) if prv else 0.0

    return tokens, g2p_backend


def _build_locked_mask(text: str, locked_terms: Sequence[str]) -> List[bool]:
    mask = [False] * len(text)
    for term in locked_terms:
        t = term.strip()
        if len(t) < 2:
            continue
        pos = 0
        while True:
            pos = text.find(t, pos)
            if pos == -1:
                break
            for k in range(pos, pos + len(t)):
                mask[k] = True
            pos += len(t)
    for m in TITLE_RE.finditer(text):
        for k in range(m.start(), m.end()):
            mask[k] = True
    return mask


def _build_quote_mask(text: str) -> List[bool]:
    mask = [False] * len(text)
    for m in QUOTE_SPAN_RE.finditer(text):
        for k in range(m.start(), m.end()):
            mask[k] = True
    return mask


def _strip_markdown_nonprose(raw_text: str) -> List[Tuple[int, str]]:
    lines = raw_text.splitlines()
    in_frontmatter = False
    out: List[Tuple[int, str]] = []
    for idx, ln in enumerate(lines, start=1):
        s = ln.strip()
        if idx == 1 and s == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if s == "---":
                in_frontmatter = False
            continue
        if not s or s.startswith("#") or s.startswith(">") or s in ("---", "***", "___"):
            continue
        if len(HANZI_RE.findall(s)) == 0:
            continue
        out.append((idx, s))
    return out


def _extract_project_locked_terms(project_json_path: Optional[str]) -> List[str]:
    if not project_json_path:
        return []
    p = pathlib.Path(project_json_path)
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    found: Set[str] = set()
    for key in ("characters", "speakers", "entities", "locked_terms"):
        val = data.get(key)
        if isinstance(val, list):
            for it in val:
                if isinstance(it, str) and len(it.strip()) >= 2:
                    found.add(it.strip())
                elif isinstance(it, dict):
                    for nk in ("name", "id", "label"):
                        nv = it.get(nk)
                        if isinstance(nv, str) and len(HANZI_RE.findall(nv)) >= 2:
                            found.add(nv.strip())
        elif isinstance(val, dict):
            for k in val.keys():
                if isinstance(k, str) and len(HANZI_RE.findall(k)) >= 2:
                    found.add(k.strip())
    return sorted(found)


def _is_parallel_enum_de(clause_text: str) -> bool:
    if re.search(r"(?:[\u4e00-\u9fa5]{1,2}的){3,}", clause_text):
        return True
    subs = COORD_NP_SPLIT_RE.split(clause_text)
    if len(subs) >= 2 and all(s.count("的") <= 1 for s in subs):
        return True
    return False


def _display_span(text: str, s_idx: int, e_idx: int) -> Tuple[int, int]:
    if e_idx - s_idx == 2:
        if s_idx > 0 and text[s_idx - 1 : s_idx + 1] in _PW_SET:
            s_idx -= 1
        if e_idx < len(text) and text[e_idx - 1 : e_idx + 1] in _PW_SET:
            e_idx += 1
    return s_idx, e_idx


def _audit_block(
    text: str,
    prof: Dict[str, Any],
    locked_terms: Sequence[str],
    para_idx: int = 1,
    line_no: int = 1,
    window_active: bool = True,
    include_tokens: bool = False,
    engine: str = "fast",
    lr_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    bundle = _ensure_bundle()
    ocp_oe = bundle["AISHELL_OCP_OE"]
    tone_trans = bundle["AISHELL_TONE_TRANS"]
    lr = lr_override if lr_override is not None else bundle["PROSODIC_LR_MODEL"]

    locked_mask = _build_locked_mask(text, locked_terms)
    quote_mask = _build_quote_mask(text)

    char_tokens: List[Dict[str, Any]] = []
    active_g2p = "pypinyin"
    idx = 0
    n_txt = len(text)
    while idx < n_txt:
        if HANZI_RE.match(text[idx]):
            end = idx + 1
            while end < n_txt and HANZI_RE.match(text[end]):
                end += 1
            analyzed, g2p_used = _analyze_hanzi_run(text[idx:end], locked_mask[idx:end], engine=engine)
            active_g2p = g2p_used
            for k, a in enumerate(analyzed):
                a["is_hanzi"] = True
                a["global_index"] = idx + k
                a["is_locked"] = locked_mask[idx + k]
                a["track"] = "dialogue" if quote_mask[idx + k] else "narration"
                char_tokens.append(a)
            idx = end
        else:
            char_tokens.append({
                "char": text[idx], "is_hanzi": False, "global_index": idx,
                "is_locked": False, "track": "dialogue" if quote_mask[idx] else "narration",
            })
            idx += 1

    clauses: List[Dict[str, Any]] = []
    cursor = 0
    parts = CLAUSE_SPLIT_MERGE_ENUM_RE.split(text)
    for i in range(0, len(parts), 2):
        content = parts[i] or ""
        punct = parts[i + 1] if i + 1 < len(parts) else ""
        start = cursor
        end = cursor + len(content)
        full_end = end + len(punct)
        toks = [t for t in char_tokens[start:end] if t["is_hanzi"]]
        if content.strip() or toks:
            dlg_hz = sum(1 for t in toks if t["track"] == "dialogue")
            cl_track = "dialogue" if (toks and dlg_hz * 2 >= len(toks)) else "narration"
            clauses.append({
                "id": len(clauses), "text": content, "start": start, "end": end,
                "hanzi_count": len(toks), "tokens": toks, "track": cl_track,
            })
        cursor = full_end

    hard_fails: List[Dict[str, Any]] = []
    soft_warnings: List[Dict[str, Any]] = []
    window_telemetry: List[Dict[str, Any]] = []

    def add_issue(
        severity: str,
        code: str,
        s_idx: int,
        e_idx: int,
        reason: str,
        fix: str,
        track: str = "narration",
        scale: str = "local",
        cog_load: float = 1.0,
        familiarity_discounted: bool = False,
    ) -> None:
        # Unified global lock enforcement: never emit lexical/phonological issues intersecting 《titles》 or locked terms
        if code in LOCK_PROTECTED_CODES and any(locked_mask[max(0, s_idx) : min(n_txt, e_idx)]):
            return
        item = {
            "severity": severity,
            "code": code,
            "track": track,
            "scale": scale,
            "para": para_idx,
            "line": line_no,
            "start": s_idx,
            "end": e_idx,
            "snippet": text[s_idx:e_idx],
            "reason": reason,
            "fix": fix,
            "cog_load": cog_load,
            "familiarity_discounted": familiarity_discounted,
        }
        if scale == "window" and not window_active:
            item["severity"] = "telemetry"
            window_telemetry.append(item)
        elif severity == "hard":
            hard_fails.append(item)
        else:
            soft_warnings.append(item)

    t3_clusters = 0
    f0_up_sum = 0.0
    tone_surp_sum = 0.0
    tone_pairs = 0
    ocp_sum = 0.0
    ocp_pairs = 0
    de_cnt = 0
    modal_cnt = 0
    hetero_w2 = 0
    all_surp: List[float] = []
    tail_surp_vals: List[float] = []
    body_surp_vals: List[float] = []
    final_tones: List[Tuple[int, Dict[str, Any], str]] = []
    axis_a_pen_cnt = {"t3": 0, "t4": 0, "tw": 0, "het": 0, "br": 0, "mod": 0, "vo": 0}

    for cl in clauses:
        toks = cl["tokens"]
        n = len(toks)
        if not n:
            continue
        cl_track = cl["track"]
        cur_dialect = prof["dialect_dlg"] if cl_track == "dialogue" else prof["dialect_narr"]

        cl_de = sum(1 for t in toks if t["char"] == "的")
        de_cnt += cl_de
        for t in toks:
            if t["char"] in STANDARD_MODAL_CLITICS or (prof["southern_protect"] and t["char"] in SOUTHERN_MODAL_CLITICS):
                modal_cnt += 1

        # Focus-Prosody Alignment: compare clause-final 2-char nucleus surprisal vs clause body
        if n >= 6:
            body_surp_vals.append(sum(t["syl_surp"] for t in toks[:-2]) / (n - 2))
            tail_surp_vals.append(sum(t["syl_surp"] for t in toks[-2:]) / 2.0)

        # Weak trailing filler shell at prosodic focus nucleus (e.g. ……的情况 / ……的方面)
        m_tail = WEAK_TAIL_RE.search(cl["text"].strip())
        if m_tail and n >= 8:
            t_start = cl["start"] + cl["text"].rfind(m_tail.group(0))
            t_end = t_start + len(m_tail.group(0))
            add_issue(
                "soft", "TAIL_FOCUS_WEAK", t_start, t_end,
                f"句尾焦点落空：以低信息量虚壳「{m_tail.group(0)}」收尾，默读卸力发飘",
                "删去句尾空壳名词，让前面的具体动词或核心实体直接压尾。",
                track=cl_track, scale="local", cog_load=0.85,
            )

        # 1) Extreme T3 pileup (Surprisal-weighted cognitive load!)
        r = 0
        while r < n:
            if toks[r]["lex_tone"] == 3:
                e = r + 1
                while e < n and toks[e]["lex_tone"] == 3:
                    e += 1
                seg_len = e - r
                if seg_len >= 3:
                    t3_clusters += seg_len - 2
                if seg_len >= prof["tone3_hard_len"]:
                    seg = toks[r:e]
                    content_n = sum(1 for t in seg if not t["is_locked"] and not t["is_func"])
                    if content_n >= prof["tone3_hard_content"] and len({t["char"] for t in seg}) >= 4:
                        cog_load, _, disc = _compute_cognitive_load(seg, 1.5 + 0.25 * (seg_len - prof["tone3_hard_len"]), text)
                        sev = "soft" if (disc and seg_len == prof["tone3_hard_len"]) else "hard"
                        s_i, e_i = seg[0]["global_index"], seg[-1]["global_index"] + 1
                        if sev == "hard":
                            axis_a_pen_cnt["t3"] += 1
                        add_issue(
                            sev, "TONE3_RIGHT_JAM", s_i, e_i,
                            f"连续 {seg_len} 字三声拥堵（实字 {content_n} 字，认知负荷 {cog_load}）",
                            "将中间一两个三声字换为平声（一/二声）近义词断开连读。",
                            track=cl_track, scale="local", cog_load=cog_load, familiarity_discounted=disc,
                        )
                r = e
            else:
                r += 1

        # 2) Extreme T4 hammer (Surprisal-weighted cognitive load!)
        r4 = 0
        while r4 < n:
            if toks[r4]["tone"] == 4:
                e4 = r4 + 1
                while e4 < n and toks[e4]["tone"] == 4:
                    e4 += 1
                seg = toks[r4:e4]
                content_t4 = sum(1 for t in seg if not t["is_locked"] and not t["is_func"])
                if len(seg) >= prof["tone4_hard_len"] and content_t4 >= prof["tone4_hard_content"]:
                    cog_load, _, disc = _compute_cognitive_load(seg, 1.45 + 0.25 * (len(seg) - prof["tone4_hard_len"]), text)
                    sev = "soft" if (disc and len(seg) == prof["tone4_hard_len"]) else "hard"
                    s_i, e_i = seg[0]["global_index"], seg[-1]["global_index"] + 1
                    if sev == "hard":
                        axis_a_pen_cnt["t4"] += 1
                    add_issue(
                        sev, "TONE4_HAMMER", s_i, e_i,
                        f"连续 {len(seg)} 字去声砸地（实字 {content_t4} 字，认知负荷 {cog_load}）",
                        "把中间一两个去声实词换为平声（一/二声）缓冲。",
                        track=cl_track, scale="local", cog_load=cog_load, familiarity_discounted=disc,
                    )
                r4 = e4
            else:
                r4 += 1

        # Transitions & OCP (Axis A/B quantitative telemetry)
        for k in range(n - 1):
            t1, t2 = toks[k], toks[k + 1]
            f0_up_sum += t2["upward_reset"]
            st1 = "5" if t1["tone"] == 0 else str(t1["tone"])
            st2 = "5" if t2["tone"] == 0 else str(t2["tone"])
            prob = tone_trans.get(st1, {}).get(st2, 0.05)
            tone_surp_sum += -math.log2(max(prob, 1e-4))
            tone_pairs += 1
            if t1["group"] != "zero" and t2["group"] != "zero":
                oe = ocp_oe.get(f"{t1['group']}->{t2['group']}", 1.0)
                ocp_sum += math.log2(max(oe, 0.1))
                ocp_pairs += 1

        # 3) Oral Dialogue / Broadcast Sibilant Tongue-Twister
        if cur_dialect == "broadcast":
            si = 0
            while si <= n - 4:
                win = toks[si : min(n, si + 6)]
                sibs = [t for t in win if t["group"] in ("retroflex", "dental_sib")]
                sw = sum(1 for j in range(1, len(sibs)) if sibs[j]["group"] != sibs[j - 1]["group"])
                if len(sibs) >= 4 and sw >= 2:
                    cog_load, _, disc = _compute_cognitive_load(sibs, 1.15, text)
                    axis_a_pen_cnt["tw"] += 1
                    add_issue(
                        "soft", "TONGUE_TWISTER",
                        sibs[0]["global_index"], sibs[-1]["global_index"] + 1,
                        f"对白/口播平翘舌连续折返 {sw} 次（负荷 {cog_load}）",
                        "人物台词或播音稿建议替换其中一个平/翘舌词，避免开口打结。",
                        track=cl_track, scale="local", cog_load=cog_load, familiarity_discounted=disc,
                    )
                    si += 5
                    continue
                si += 1

        # 3b) Audiobook / Voice-Over Studio Acoustic Checks (Plosive Popping & Sibilance Hiss)
        if prof.get("voiceover_checks"):
            vi = 0
            while vi <= n - 4:
                win5 = toks[vi : min(n, vi + 5)]
                plos = [t for t in win5 if t["initial"] in PLOSIVE_INITIALS]
                if len(plos) >= 4:
                    axis_a_pen_cnt["vo"] += 1
                    add_issue(
                        "soft", "PLOSIVE_POP_CLUSTER",
                        plos[0]["global_index"], plos[-1]["global_index"] + 1,
                        f"棚录喷麦风险：5 字窗内密集出现 {len(plos)} 个爆破音 ({'/'.join(t['initial'] for t in plos)})",
                        "有声书/配音建议换掉其中 1~2 个 p/t/k/b 声母词，减轻喷麦。",
                        track=cl_track, scale="local", cog_load=1.05,
                    )
                    vi += 4
                    continue
                frics = [t for t in win5 if t["initial"] in FRICATIVE_SIB_INITIALS]
                if len(frics) >= 4:
                    axis_a_pen_cnt["vo"] += 1
                    add_issue(
                        "soft", "FRICATIVE_HISS_CLUSTER",
                        frics[0]["global_index"], frics[-1]["global_index"] + 1,
                        f"棚录齿音嘶声簇：5 字窗内密集出现 {len(frics)} 个擦音/齿音",
                        "替换其中 1~2 个 s/sh/x/c/q 声母词，降低后期齿音刺耳感。",
                        track=cl_track, scale="local", cog_load=1.0,
                    )
                    vi += 4
                    continue
                vi += 1

        # 4) Pure Punctuation Dual-Track Breath Length
        br_soft = prof["breath_dlg_soft"] if cl_track == "dialogue" else prof["breath_narr_soft"]
        br_hard = prof["breath_dlg_hard"] if cl_track == "dialogue" else prof["breath_narr_hard"]
        if n > br_soft:
            is_hard = n > br_hard
            if is_hard:
                axis_a_pen_cnt["br"] += 1
            cog_load = round(1.0 + max(0, n - br_soft) * 0.08, 2)
            add_issue(
                "hard" if is_hard else "soft",
                "BREATH_EXTREME" if is_hard else "BREATH_LONG",
                cl["start"], cl["end"],
                f"{'对白' if cl_track == 'dialogue' else '叙述'}单句 {n} 字无标点气口（软限 {br_soft} / 硬限 {br_hard} 字）",
                f"在中间谓语或转折边界加逗号拆句，压到 {br_soft} 字以内。",
                track=cl_track, scale="local", cog_load=cog_load,
            )

        # 5) Pure Punctuation + Closed-Class LEFT_BRANCH_MODIFIER (respects '、' chunking)
        if cl_de >= 1 and not _is_parallel_enum_de(cl["text"]):
            de_idxs = [k for k in range(n - 1) if toks[k]["char"] == "的"]
            if de_idxs:
                last_de = de_idxs[-1]
                mod_start = 0
                for b in range(last_de - 1, -1, -1):
                    if toks[b]["char"] in "是有把被让使令成":
                        mod_start = b + 1
                        break
                while mod_start < last_de and toks[mod_start]["char"] in "在这那个于从向对与和及":
                    mod_start += 1
                raw_mod = text[toks[mod_start]["global_index"] : toks[last_de]["global_index"]] if mod_start < last_de else ""
                chunks = [len(HANZI_RE.findall(c)) for c in raw_mod.split("、")]
                span_len = max(chunks) if chunks else 0
                if span_len >= prof["left_mod_soft"]:
                    is_hard = span_len >= prof["left_mod_hard"]
                    if is_hard:
                        axis_a_pen_cnt["mod"] += 1
                    s_i = toks[mod_start]["global_index"]
                    e_i = toks[min(n - 1, last_de + 2)]["global_index"] + 1
                    cog_load = round(1.1 + max(0, span_len - prof["left_mod_soft"]) * 0.12, 2)
                    add_issue(
                        "hard" if is_hard else "soft",
                        "LEFT_BRANCH_MODIFIER",
                        s_i, e_i,
                        f"无停顿前置左分支定语跨度达 {span_len} 字（默读回视负荷 {cog_load}）",
                        "将“的”前长定语拆为前置短句或加顿号/逗号切块。",
                        track=cl_track, scale="local", cog_load=cog_load,
                    )

        # 6) Strictly Adjacent Heterotone Collision (Surprisal-weighted! Soft in silent, Hard in broadcast unless familiar)
        final_tones.append((toks[-1]["tone"], toks[-1], cl_track))
        for k in range(n):
            ti = toks[k]
            all_surp.append(ti["syl_surp"])
            for d in (1, 2):
                if k + d < n:
                    tj = toks[k + d]
                    if ti["char"] != tj["char"] and ti["atonal"] and ti["atonal"] == tj["atonal"] and ti["tone"] != tj["tone"]:
                        hetero_w2 += 1
                        if d == 1:
                            pair_str = ti["char"] + tj["char"]
                            if (
                                pair_str not in _PW_SET
                                and not (ti["is_locked"] and tj["is_locked"])
                                and ti["char"] not in CLOSED_HETERO_EXEMPT
                                and tj["char"] not in CLOSED_HETERO_EXEMPT
                                and ti["tone"] != 0 and tj["tone"] != 0
                            ):
                                s_i, e_i = _display_span(text, ti["global_index"], tj["global_index"] + 1)
                                cog_load, _, disc = _compute_cognitive_load([ti, tj], 1.25, text)
                                is_het_hard = (
                                    cur_dialect == "broadcast"
                                    and prof["dialect_narr"] == "broadcast"
                                    and not disc
                                )
                                if is_het_hard:
                                    axis_a_pen_cnt["het"] += 1
                                fam_note = "（高频熟语已按信息量折减负荷）" if disc else f"（惊异度负荷 {cog_load}）"
                                add_issue(
                                    "hard" if is_het_hard else "soft",
                                    "HETEROTONE_ADJ", s_i, e_i,
                                    f"相邻音节同音不同调：{ti['char']}({ti['atonal']}{ti['tone']}) ↔ {tj['char']}({tj['atonal']}{tj['tone']}){fam_note}",
                                    f"口播或精修时可错开 {ti['atonal']} 音；若属自然固定搭配可直接保留。",
                                    track=cl_track, scale="local", cog_load=cog_load, familiarity_discounted=disc,
                                )

        # 7) True IPA Vowel Assonance (>=4 distinct non-neutral chars sharing exact IPA nucleus)
        ra = 0
        while ra < n:
            f0 = toks[ra]["ipa_fin"]
            if f0 and toks[ra]["tone"] != 0:
                ea = ra + 1
                while ea < n and toks[ea]["ipa_fin"] == f0 and toks[ea]["tone"] != 0:
                    ea += 1
                sub = toks[ra:ea]
                chars = [t["char"] for t in sub]
                if len(sub) >= 4 and len(set(chars)) >= 4 and not all(t["is_locked"] for t in sub):
                    cog_load, _, disc = _compute_cognitive_load(sub, 1.05, text)
                    add_issue(
                        "soft", "ASSONANCE_IPA_CLUSTER",
                        sub[0]["global_index"], sub[-1]["global_index"] + 1,
                        f"连续 {len(sub)} 字真同韵母叠韵粘连（{''.join(chars)}，韵核 {f0}，负荷 {cog_load}）",
                        "替换其中一两字韵母拉开音色。",
                        track=cl_track, scale="local", cog_load=cog_load, familiarity_discounted=disc,
                    )
                ra = ea
            else:
                ra += 1

        # 8) Tonal Monotony (>=9 consecutive ping/ze, or >=5 distinct non-reduplicated T1 [55])
        rp = 0
        while rp < n:
            t0 = toks[rp]["tone"]
            if t0 in (1, 2, 3, 4):
                cls0 = "ping" if t0 in (1, 2) else "ze"
                ep = rp + 1
                while ep < n and toks[ep]["tone"] in ((1, 2) if cls0 == "ping" else (3, 4)):
                    ep += 1
                if (ep - rp) >= 9:
                    sub = toks[rp:ep]
                    cog_load, _, disc = _compute_cognitive_load(sub, 1.0, text)
                    add_issue(
                        "soft", "TONAL_MONOTONY",
                        sub[0]["global_index"], sub[-1]["global_index"] + 1,
                        f"连续 {ep - rp} 字全{'平' if cls0 == 'ping' else '仄'}声调死水（{''.join(t['char'] for t in sub)}）",
                        f"在中间插入一两个{'仄' if cls0 == 'ping' else '平'}声词恢复语调起伏。",
                        track=cl_track, scale="local", cog_load=cog_load, familiarity_discounted=disc,
                    )
                rp = ep
            else:
                rp += 1

        r1 = 0
        while r1 < n:
            if toks[r1]["tone"] == 1:
                e1 = r1 + 1
                while e1 < n and toks[e1]["tone"] == 1:
                    e1 += 1
                sub = toks[r1:e1]
                if len(sub) >= 5 and len({t["char"] for t in sub}) >= 4 and not any(t["is_locked"] for t in sub):
                    cog_load, _, disc = _compute_cognitive_load(sub, 1.05, text)
                    add_issue(
                        "soft", "TONAL_MONOTONY",
                        sub[0]["global_index"], sub[-1]["global_index"] + 1,
                        f"连续 {len(sub)} 字非叠词一声高平调（{''.join(t['char'] for t in sub)}）",
                        "将中间一字替换为曲折调（二/三/四声），打断高平刺耳感。",
                        track=cl_track, scale="local", cog_load=cog_load, familiarity_discounted=disc,
                    )
                r1 = e1
            else:
                r1 += 1

    # 9) Formal verb nominalization regex
    for m in NOM_RE.finditer(text):
        hit = m.group(0)
        is_hard = hit.startswith("正在") and hit.endswith("的")
        add_issue(
            "hard" if is_hard else "soft",
            "DE_TRANSLATIONESE" if is_hard else "DE_NOMINAL",
            m.start(), m.end(),
            f"形式动词/欧化包孕「{hit}」",
            "剥除形式动词壳或拆为短主谓句。",
            track="dialogue" if quote_mask[m.start()] else "narration",
            scale="local", cog_load=1.3 if is_hard else 0.9,
        )

    # 9b) Optional Erhua check for Cantonese/Wu regional protection profile
    if prof.get("check_erhua"):
        for m in ERHUA_RE.finditer(text):
            add_issue(
                "soft", "REGIONAL_ERHUA",
                m.start(), m.end(),
                f"粤/吴语区保护：检测到北方儿化词「{m.group(0)}」",
                f"可去“儿”字改为「{m.group(0)[:-1]}」，更贴合南方书面语感。",
                track="dialogue" if quote_mask[m.start()] else "narration",
                scale="local", cog_load=0.6,
            )

    # 10) Window-level Macro-Rhythm: MACRO_LONG_SUFFOCATION
    mi = 0
    while mi < len(clauses):
        if clauses[mi]["hanzi_count"] >= prof["macro_long_soft"]:
            mj = mi + 1
            while mj < len(clauses) and clauses[mj]["hanzi_count"] >= prof["macro_long_soft"]:
                mj += 1
            if (mj - mi) >= 3:
                run_lens = [clauses[x]["hanzi_count"] for x in range(mi, mj)]
                is_hard = all(x >= prof["macro_long_hard"] for x in run_lens)
                add_issue(
                    "hard" if is_hard else "soft",
                    "MACRO_LONG_SUFFOCATION",
                    clauses[mi]["start"], clauses[mj - 1]["end"],
                    f"连续 {mj - mi} 个长分句无短句泄压（{'/'.join(str(x) for x in run_lens)}字）",
                    "把中间一句压短至 6~10 字作为气口泄压，恢复流水句张弛感。",
                    track=clauses[mi]["track"], scale="window", cog_load=1.4 if is_hard else 1.0,
                )
            mi = mj
        else:
            mi += 1

    # 11) Window-level FINAL_TONE_REP
    f = 0
    while f < len(final_tones):
        ft0 = final_tones[f][0]
        if 1 <= ft0 <= 4:
            fe = f + 1
            while fe < len(final_tones) and final_tones[fe][0] == ft0:
                fe += 1
            req = prof["final_rep_t4_min"] if ft0 == 4 else prof["final_rep_min"]
            if (fe - f) >= req:
                last_t = final_tones[fe - 1][1]
                chars_str = "→".join(x[1]["char"] for x in final_tones[f:fe])
                add_issue(
                    "soft", "FINAL_TONE_REP",
                    last_t["global_index"], last_t["global_index"] + 1,
                    f"连续 {fe - f} 分句同调收尾（{chars_str}，均为 {ft0} 声）",
                    f"微调末句结尾字「{last_t['char']}」错开句尾声调。",
                    track=final_tones[fe - 1][2], scale="window", cog_load=0.85,
                )
            f = fe
        else:
            f += 1

    # 12) Window-level METRONOME
    m_min = prof["metronome_min"]
    if len(clauses) >= m_min:
        mi = 0
        while mi <= len(clauses) - m_min:
            win = clauses[mi : mi + m_min]
            lens_w = [c["hanzi_count"] for c in win]
            if min(lens_w) >= 6 and (max(lens_w) - min(lens_w)) <= 1:
                me = mi + m_min - 1
                while me + 1 < len(clauses) and abs(clauses[me + 1]["hanzi_count"] - win[0]["hanzi_count"]) <= 1:
                    me += 1
                add_issue(
                    "soft", "METRONOME",
                    clauses[mi]["start"], clauses[me]["end"],
                    f"连续 {me - mi + 1} 句等长节拍（{'/'.join(str(c['hanzi_count']) for c in clauses[mi:me+1])}字）",
                    "将其中一句压短至 4~6 字或合并相邻两句，打破等长感（有意排比可忽略）。",
                    track=clauses[mi]["track"], scale="window", cog_load=0.95,
                )
                mi = me + 1
            else:
                mi += 1

    # Quantitative Axis A + Axis B (Strictly Orthogonal — HC3 Paired 12-dim LR preserved verbatim)
    all_hanzi = [t for t in char_tokens if t["is_hanzi"]]
    total_hz = len(all_hanzi)
    narr_hz = sum(1 for t in all_hanzi if t["track"] == "narration")
    dlg_hz = total_hz - narr_hz
    tone_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    for t in all_hanzi:
        tone_counts[t["tone"]] = tone_counts.get(t["tone"], 0) + 1

    lens = [c["hanzi_count"] for c in clauses if c["hanzi_count"] > 0]
    m_cl = len(lens)
    avg_len = sum(lens) / m_cl if m_cl else 0.0
    max_len = max(lens) if m_cl else 0

    prior_cv, prior_npvi, prior_rep = lr["means"][0], lr["means"][1], lr["means"][10]
    cv_raw, cv_eff, npvi_eff = 0.0, prior_cv, prior_npvi
    w_shrink = 0.0
    if m_cl >= 2 and avg_len > 0:
        sd_unbiased = math.sqrt(sum((x - avg_len) ** 2 for x in lens) / (m_cl - 1))
        cv_raw = (1.0 + 1.0 / (4.0 * m_cl)) * (sd_unbiased / avg_len)
        npvi_raw = 100.0 * sum(abs(lens[k] - lens[k - 1]) / max(0.5 * (lens[k] + lens[k - 1]), 1e-6) for k in range(1, m_cl)) / (m_cl - 1)
        w_shrink = (m_cl - 1) / (m_cl - 1 + 4.0)
        cv_eff = w_shrink * cv_raw + (1.0 - w_shrink) * prior_cv
        npvi_eff = w_shrink * npvi_raw + (1.0 - w_shrink) * prior_npvi

    uid_std, uid_diff, mean_surp = 2.8495, 2.813, _SURP_REF_BITS
    if len(all_surp) >= 3:
        mean_surp = sum(all_surp) / len(all_surp)
        uid_std = math.sqrt(sum((v - mean_surp) ** 2 for v in all_surp) / len(all_surp))
        uid_diff = sum(abs(all_surp[u] - all_surp[u - 1]) for u in range(1, len(all_surp))) / (len(all_surp) - 1)

    focus_gain = 0.0
    if tail_surp_vals and body_surp_vals:
        focus_gain = round(statistics.mean(tail_surp_vals) - statistics.mean(body_surp_vals), 3)

    final_rep = prior_rep
    if len(final_tones) >= 2:
        same = sum(1 for k in range(1, len(final_tones)) if final_tones[k][0] == final_tones[k - 1][0])
        raw_rep = (same / (len(final_tones) - 1)) * 100.0
        final_rep = w_shrink * raw_rep + (1.0 - w_shrink) * prior_rep

    t5_pct = (tone_counts[0] / total_hz * 100.0) if total_hz else 0.0
    t4_pct = (tone_counts[4] / total_hz * 100.0) if total_hz else 0.0
    modal_p100 = (modal_cnt / total_hz * 100.0) if total_hz else 0.0
    de_p100 = (de_cnt / total_hz * 100.0) if total_hz else 0.0
    t3_p100 = (t3_clusters / total_hz * 100.0) if total_hz else 0.0
    hetero_p100 = (hetero_w2 / total_hz * 100.0) if total_hz else 0.0
    f0_up_mean = (f0_up_sum / tone_pairs) if tone_pairs else 0.0
    tone_surp_mean = (tone_surp_sum / tone_pairs) if tone_pairs else 2.0807
    ocp_mean = (ocp_sum / ocp_pairs) if ocp_pairs else 0.0

    norm = max(0.7, total_hz / 100.0)
    f0_pen = (f0_up_mean - 1.72) * 42.0 if f0_up_mean > 1.72 else 0.0
    ax_tone = max(15, round(100 - (axis_a_pen_cnt["t3"] * 18 + axis_a_pen_cnt["t4"] * 16) / norm - f0_pen)) if total_hz else 100
    ocp_pen = abs(ocp_mean + 0.025) * 200.0 if (prof["dialect_narr"] == "broadcast" and ocp_mean < -0.025) else 0.0
    ax_ini = max(15, round(100 - (axis_a_pen_cnt["tw"] * 15 + axis_a_pen_cnt["het"] * 18 + axis_a_pen_cnt["vo"] * 8) / norm - ocp_pen)) if total_hz else 100
    ax_fin = max(20, round(100 - axis_a_pen_cnt["mod"] * 16 / norm)) if total_hz else 100
    over_rate = sum(
        1 for c in clauses
        if c["hanzi_count"] > (prof["breath_dlg_soft"] if c["track"] == "dialogue" else prof["breath_narr_soft"])
    ) / m_cl if m_cl else 0.0
    ax_br = max(15, round(100 - axis_a_pen_cnt["br"] * 20 / norm - over_rate * 22)) if total_hz else 100
    fluency = round(ax_tone * 0.30 + ax_ini * 0.25 + ax_fin * 0.17 + ax_br * 0.28) if total_hz else 0

    eff_t5 = max(t5_pct, lr["means"][4]) if prof["southern_protect"] else t5_pct
    feat_map = {
        "cv_iph": cv_eff, "npvi_iph": npvi_eff, "mean_iph": avg_len or lr["means"][2],
        "de_per_100": de_p100, "t5_ratio": eff_t5, "modal_clitic_per_100": modal_p100,
        "uid_local_diff": uid_diff, "uid_surp_std": uid_std,
        "heterotone_syl_per_100": hetero_p100, "t3_cluster_per_100": t3_p100,
        "final_tone_rep": final_rep, "tone_surprisal": tone_surp_mean,
    }
    logit = float(lr["intercept"])
    feature_contribs: List[Dict[str, Any]] = []
    for i, fn in enumerate(lr["features"]):
        z = max(-3.2, min(3.2, (feat_map[fn] - lr["means"][i]) / lr["stds"][i]))
        c_logit = z * lr["betas"][i]
        logit += c_logit
        zh_label, hint = FEATURE_META_ZH.get(fn, (fn, "调整该项韵律分布"))
        feature_contribs.append({
            "feature": fn,
            "label": zh_label,
            "value": round(float(feat_map[fn]), 3),
            "baseline_mean": round(float(lr["means"][i]), 3),
            "z_score": round(float(z), 2),
            "beta": round(float(lr["betas"][i]), 4),
            "contrib_logit": round(float(c_logit), 3),
            "action_hint": hint,
        })
    feature_contribs.sort(key=lambda x: -x["contrib_logit"])
    ai_risk = round(100.0 / (1.0 + math.exp(-logit))) if total_hz else 0
    # Smooth sample-size uncertainty half-width (never claims fake ±0% on non-empty text)
    ci_hw = 0 if total_hz == 0 else max(3, round(18.0 / math.sqrt(max(1.0, m_cl / 2.0))))

    narr_lens = [c["hanzi_count"] for c in clauses if c["track"] == "narration" and c["hanzi_count"] > 0]
    dlg_lens = [c["hanzi_count"] for c in clauses if c["track"] == "dialogue" and c["hanzi_count"] > 0]

    # Sort issues within block by cognitive load descending
    hard_fails.sort(key=lambda x: -x.get("cog_load", 1.0))
    soft_warnings.sort(key=lambda x: -x.get("cog_load", 1.0))

    out: Dict[str, Any] = {
        "g2p_backend": active_g2p,
        "total_hanzi": total_hz,
        "narr_hanzi": narr_hz,
        "dlg_hanzi": dlg_hz,
        "clauses": m_cl,
        "avg_clause_len": round(avg_len, 1),
        "max_clause_len": max_len,
        "narr_avg_len": round(sum(narr_lens) / len(narr_lens), 1) if narr_lens else 0.0,
        "dlg_avg_len": round(sum(dlg_lens) / len(dlg_lens), 1) if dlg_lens else 0.0,
        "cv": round(cv_eff, 3),
        "npvi": round(npvi_eff, 1),
        "t5_pct": round(t5_pct, 1),
        "t4_pct": round(t4_pct, 1),
        "mean_surp": round(mean_surp, 2),
        "focus_gain": focus_gain,
        "fluency_score": fluency,
        "ai_risk": ai_risk,
        "ai_similarity": ai_risk,
        "ci_half_width": ci_hw,
        "feature_contributions": feature_contribs,
        "hard_fails": hard_fails,
        "soft_warnings": soft_warnings,
        "window_telemetry": window_telemetry,
    }
    if include_tokens:
        out["tokens"] = [
            {
                "c": t["char"],
                "h": bool(t["is_hanzi"]),
                "tr": t.get("track", "narration"),
                "py": t.get("py_raw", ""),
                "tn": t.get("tone", 0),
                "lt": t.get("lex_tone", 0),
                "sr": round(float(t.get("syl_surp", 8.5)), 1),
                "lk": bool(t.get("is_locked", False)),
                "fn": bool(t.get("is_func", False)),
            }
            for t in char_tokens
        ]
    return out


def _compute_trajectory(para_points: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Macro-Prosodic Trajectory across paragraphs (detects flatline conveyor-belt pacing)."""
    valid = [p for p in para_points if p["hanzi"] >= 25]
    if len(valid) < 3:
        return {
            "state": "short_sample",
            "valid_paragraphs": len(valid),
            "len_std": 0.0,
            "t4_std": 0.0,
            "peak_trough_len_delta": 0.0,
            "points": para_points,
        }
    lens = [p["avg_len"] for p in valid]
    t4s = [p["t4_pct"] for p in valid]
    len_std = round(statistics.pstdev(lens), 2)
    t4_std = round(statistics.pstdev(t4s), 2)
    delta = round(max(lens) - min(lens), 1)
    # Empirically calibrated on 11 published books (len_std in [1.48, 4.33], delta in [6.5, 32.0])
    # vs uniform multi-paragraph AI prose (len_std ~0.24, delta ~0.6): sentence-length waveform flatness
    # cleanly separates conveyor-belt pacing with 0/11 FPR on published literature.
    is_flat = (len(valid) >= 5 and len_std < 1.15 and delta < 3.5)
    return {
        "state": "flatline" if is_flat else "dynamic",
        "valid_paragraphs": len(valid),
        "len_std": len_std,
        "t4_std": t4_std,
        "peak_trough_len_delta": delta,
        "points": para_points,
    }


def audit_prosody(
    raw_text: str,
    profile: str = "novel",
    locked_terms: Optional[Sequence[str]] = None,
    strict: bool = False,
    scale_mode: str = "auto",
    project_json: Optional[str] = None,
    include_tokens: bool = False,
    engine: str = "fast",
    theta_override: Optional[Dict[str, Any]] = None,
    suggest_counterfactuals: bool = False,
    author_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    prof = PROFILES.get(profile, PROFILES["novel"])
    locked = list(locked_terms or [])
    if project_json:
        locked.extend(_extract_project_locked_terms(project_json))
    locked = sorted(set(x.strip() for x in locked if x.strip()))

    lr_override = None
    theta_name = "HC3-Paired-Default"
    if theta_override is not None:
        ok, msg = validate_theta_package(theta_override)
        if not ok:
            raise ValueError(msg)
        lr_override = theta_override
        theta_name = str(theta_override.get("name", "Custom-Paired-Theta"))

    paras = _strip_markdown_nonprose(raw_text)
    if not paras:
        return {
            "version": __version__, "engine": engine, "g2p_backend": "pypinyin",
            "theta_name": theta_name, "pass": True, "profile": profile, "profile_name": prof["name"],
            "total_hanzi": 0, "paragraphs_count": 0, "fluency_score": 100, "ai_risk": 0, "ai_similarity": 0,
            "focus_gain": 0.0,
            "subscores": {"phon_only_similarity": 0, "punct_rhythm_similarity": 0, "discourse_func_similarity": 0},
            "implicit_prosody": {"pph_count": 0, "pph_mean": 0.0, "pph_cv": 0.0, "pw_coverage": 0.0, "punct_pph_ratio": 1.0},
            "rhythm_isomorphism": {"narration_multi_clause_paras": 0, "para_dtw_mean": 0.0, "near_dup_ratio": 0.0, "isomorphic_clusters": []},
            "closures": {"narration_paragraphs": 0, "closure_distribution": {}, "simile_any_count": 0, "simile_any_p1k": 0.0, "simile_end_p1k": 0.0, "binary_count": 0, "binary_p1k": 0.0, "solo_short_ratio": 0.0},
            "author_deviation": None,
            "rewrite_targets": [],
            "ai_attribution": {"top_drivers": [], "top_protectors": [], "paragraph_hotspots": []},
            "trajectory": {"state": "short_sample", "valid_paragraphs": 0, "len_std": 0.0, "t4_std": 0.0, "peak_trough_len_delta": 0.0, "points": []},
            "scale_gate": {"mode": scale_mode, "window_active": False, "min_window_han": prof["min_window_han"]},
            "tracks": {"narration": {"hanzi": 0, "avg_len": 0.0}, "dialogue": {"hanzi": 0, "avg_len": 0.0}},
            "hard_fail_count": 0, "soft_warning_count": 0, "window_telemetry_count": 0,
            "hard_fails": [], "soft_warnings": [], "window_telemetry": [], "hotspot_paragraphs": [],
        }

    joined = "\n".join(p_txt for _, p_txt in paras)
    total_hanzi_est = len(HANZI_RE.findall(joined))
    if scale_mode == "window_force":
        window_active = True
    elif scale_mode == "beat_only":
        window_active = False
    else:
        window_active = total_hanzi_est >= prof["min_window_han"]

    global_res = _audit_block(
        joined, prof, locked, para_idx=0, line_no=1,
        window_active=window_active, include_tokens=False, engine=engine, lr_override=lr_override,
    )

    all_hard: List[Dict[str, Any]] = []
    all_soft: List[Dict[str, Any]] = []
    all_telemetry: List[Dict[str, Any]] = []
    hotspots: List[Dict[str, Any]] = []
    para_views: List[Dict[str, Any]] = []
    traj_points: List[Dict[str, Any]] = []
    para_ai_candidates: List[Dict[str, Any]] = []
    para_text_map: Dict[int, str] = {}

    for p_idx, (line_no, p_txt) in enumerate(paras, start=1):
        para_text_map[p_idx] = p_txt
        pr = _audit_block(
            p_txt, prof, locked, para_idx=p_idx, line_no=line_no,
            window_active=window_active, include_tokens=include_tokens, engine=engine, lr_override=lr_override,
        )
        all_hard.extend(pr["hard_fails"])
        all_soft.extend(pr["soft_warnings"])
        all_telemetry.extend(pr["window_telemetry"])

        p_top = pr["feature_contributions"][0] if pr.get("feature_contributions") else None
        if pr["total_hanzi"] >= 18:
            para_ai_candidates.append({
                "para": p_idx,
                "line": line_no,
                "hanzi": pr["total_hanzi"],
                "ai_similarity": pr["ai_risk"],
                "avg_len": pr["avg_clause_len"],
                "cv": pr["cv"],
                "t5_pct": pr["t5_pct"],
                "top_driver": p_top["label"] if p_top else "",
                "top_driver_logit": p_top["contrib_logit"] if p_top else 0.0,
                "action_hint": p_top["action_hint"] if p_top else "",
                "preview": p_txt[:34] + ("…" if len(p_txt) > 34 else ""),
            })

        traj_points.append({
            "para": p_idx,
            "hanzi": pr["total_hanzi"],
            "avg_len": pr["avg_clause_len"],
            "cv": pr["cv"],
            "t4_pct": pr["t4_pct"],
            "t5_pct": pr["t5_pct"],
            "fluency": pr["fluency_score"],
            "ai_risk": pr["ai_risk"],
            "focus_gain": pr["focus_gain"],
        })

        if pr["hard_fails"] or pr["fluency_score"] < 78:
            hotspots.append({
                "para": p_idx, "line": line_no, "hanzi": pr["total_hanzi"],
                "fluency_score": pr["fluency_score"], "ai_risk": pr["ai_risk"],
                "hard_fails": len(pr["hard_fails"]), "soft_warnings": len(pr["soft_warnings"]),
                "preview": p_txt[:34] + ("…" if len(p_txt) > 34 else ""),
            })
        if include_tokens:
            para_views.append({
                "para": p_idx, "line": line_no, "text": p_txt, "hanzi": pr["total_hanzi"],
                "fluency_score": pr["fluency_score"], "ai_risk": pr["ai_risk"],
                "hard_fails": pr["hard_fails"], "soft_warnings": pr["soft_warnings"],
                "window_telemetry": pr["window_telemetry"], "tokens": pr.get("tokens", []),
            })

    trajectory = _compute_trajectory(traj_points)
    if trajectory["state"] == "flatline":
        flat_item = {
            "severity": "soft" if window_active else "telemetry",
            "code": "MACRO_FLATLINE_TRAJECTORY",
            "track": "all",
            "scale": "window",
            "para": 0,
            "line": 1,
            "start": 0,
            "end": min(32, len(joined)),
            "snippet": joined[:32] + ("…" if len(joined) > 32 else ""),
            "reason": f"篇章宏观波形呈匀速直线（{trajectory['valid_paragraphs']} 段句均标准差仅 {trajectory['len_std']} 字，去声标准差 {trajectory['t4_std']}%）",
            "fix": "在叙事高潮段刻意压短句长加快节奏，在转场/抒情段放长舒展，拉开段间波形落差。",
            "cog_load": 1.1,
            "familiarity_discounted": False,
        }
        if window_active:
            all_soft.append(flat_item)
        else:
            all_telemetry.append(flat_item)

    top_drivers = [x for x in global_res["feature_contributions"] if x["contrib_logit"] > 0.05][:4]
    top_protectors = sorted(
        [x for x in global_res["feature_contributions"] if x["contrib_logit"] < -0.05],
        key=lambda x: x["contrib_logit"],
    )[:3]
    para_ai_candidates.sort(key=lambda x: (-x["ai_similarity"], -x["top_driver_logit"]))
    ai_attribution = {
        "top_drivers": top_drivers,
        "top_protectors": top_protectors,
        "paragraph_hotspots": para_ai_candidates[:5],
    }

    if global_res["ai_risk"] >= prof["ai_window_warn"]:
        drv_str = "、".join(f"{d['label']}({d['contrib_logit']:+.2f})" for d in top_drivers[:2]) or "节律整体均匀"
        hot_p_str = " / ".join(f"P{h['para']}(L{h['line']}, {h['ai_similarity']}%)" for h in para_ai_candidates[:3])
        fix_str = top_drivers[0]["action_hint"] if top_drivers else "拉大长短句落差、减少等长排比"
        ai_item = {
            "severity": "soft" if window_active else "telemetry",
            "code": "HIGH_AI_RHYTHM_WINDOW",
            "track": "all",
            "scale": "window",
            "para": para_ai_candidates[0]["para"] if para_ai_candidates else 0,
            "line": para_ai_candidates[0]["line"] if para_ai_candidates else 1,
            "start": 0,
            "end": min(32, len(para_text_map.get(para_ai_candidates[0]["para"], joined)) if para_ai_candidates else len(joined)),
            "snippet": (para_text_map[para_ai_candidates[0]["para"]][:32] + "…") if para_ai_candidates else (joined[:32] + ("…" if len(joined) > 32 else "")),
            "hotspot_paras": [h["para"] for h in para_ai_candidates[:3]],
            "reason": f"整窗 AI 节律相似度偏高 ({global_res['ai_risk']}%±{global_res['ci_half_width']}%)；主推手：{drv_str}" + (f"；优先排查段落：{hot_p_str}" if hot_p_str else ""),
            "fix": f"优先从 {hot_p_str or '高相似度段落'} 入手：{fix_str}。",
            "cog_load": 1.15,
            "familiarity_discounted": False,
        }
        if window_active:
            all_soft.append(ai_item)
        else:
            all_telemetry.append(ai_item)

    # v7.2 Engineering Fix: merge cross-paragraph MACRO_LONG_SUFFOCATION from global stream
    # so inserting newlines between consecutive 18+ char sentences cannot bypass window suffocation gate!
    has_para_macro = any(x["code"] == "MACRO_LONG_SUFFOCATION" for x in all_hard + all_soft)
    if not has_para_macro:
        for gx in global_res["hard_fails"]:
            if gx["code"] == "MACRO_LONG_SUFFOCATION":
                all_hard.append(gx)
        for gx in global_res["soft_warnings"]:
            if gx["code"] == "MACRO_LONG_SUFFOCATION":
                all_soft.append(gx)
        for gx in global_res["window_telemetry"]:
            if gx["code"] == "MACRO_LONG_SUFFOCATION":
                all_telemetry.append(gx)

    # v7.2 Decoupled Truly Punctuation-Free Pure Phonology Pass + Implicit #2 PPh + Full-Text DTW + Closures
    import tingfeng_rhythm_v7 as rv7  # type: ignore

    active_lr = lr_override if lr_override is not None else _ensure_bundle()["PROSODIC_LR_MODEL"]
    raw_hanzi_stream = "".join(HANZI_RE.findall(joined))
    raw_phon_res = _audit_block(
        raw_hanzi_stream, prof, locked, para_idx=0, line_no=1,
        window_active=False, include_tokens=False, engine=engine, lr_override=lr_override,
    )
    subscores = rv7.compute_decoupled_subscores(
        global_res["feature_contributions"],
        float(active_lr["intercept"]),
        raw_phon_contributions=raw_phon_res["feature_contributions"],
    )
    para_items_v7 = [(i, ln, p_txt) for i, (ln, p_txt) in enumerate(paras, start=1)]
    narr_only_txt = "\n".join(
        p_txt for _, _, p_txt in para_items_v7
        if not (p_txt.startswith("“") and p_txt.endswith("”")) and not (p_txt.startswith("「") and p_txt.endswith("」"))
    )
    implicit_prosody = rv7.analyze_implicit_prosody(narr_only_txt or joined, _PW_SET)
    rhythm_isomorphism = rv7.detect_rhythm_isomorphism(para_items_v7)
    closures = rv7.analyze_closures(para_items_v7, global_res["total_hanzi"])

    # Emit pinpointable v7.0 structural rhythm warnings
    for clu in rhythm_isomorphism.get("isomorphic_clusters", [])[:1]:
        p_list = "/".join(f"P{p}" for p in clu["paras"][:5])
        cad_ex = "｜".join(clu["sample_cadences"][:3])
        p0 = clu["paras"][0]
        iso_item = {
            "severity": "soft" if window_active else "telemetry",
            "code": "CROSS_PARA_RHYTHM_ISO",
            "track": "narration",
            "scale": "window",
            "para": p0,
            "line": clu["lines"][0],
            "start": 0,
            "end": min(32, len(para_text_map.get(p0, ""))),
            "snippet": (para_text_map.get(p0, "")[:32] + "…") if para_text_map.get(p0) else "",
            "hotspot_paras": clu["paras"][:5],
            "reason": f"跨段落节奏轮廓高度同构：{p_list} 共 {clu['count']} 段虽内容不同，但采用了近乎一致的分句长短节拍（{cad_ex}字）",
            "fix": f"挑出 {p_list} 中的一两段合并短句或拆长句，打破跨段固定节拍模板。",
            "cog_load": 1.12,
            "familiarity_discounted": False,
        }
        if window_active:
            all_soft.append(iso_item)
        else:
            all_telemetry.append(iso_item)

    if closures["simile_any_p1k"] >= 1.20 and closures["simile_any_count"] >= 3:
        first_hit = closures["simile_hits"][0]
        p_tags = "/".join(f"P{h['para']}" for h in closures["simile_hits"][:4])
        sim_item = {
            "severity": "soft" if window_active else "telemetry",
            "code": "AI_SIMILE_OVERCLOSURE",
            "track": "narration",
            "scale": "window",
            "para": first_hit["para"],
            "line": first_hit["line"],
            "start": first_hit["start"],
            "end": first_hit["end"],
            "snippet": first_hit["snippet"],
            "hotspot_paras": sorted({h["para"] for h in closures["simile_hits"][:5]}),
            "reason": f"比喻/拟物收束过密（{closures['simile_any_count']} 处，{closures['simile_any_p1k']}/千字，段尾比喻 {closures['simile_end_p1k']}/千字；分布：{p_tags}）",
            "fix": "删去半数“像某种/像一块/像是一枚……”式装饰比喻，直接落回具体动作或感官事实。",
            "cog_load": 1.18,
            "familiarity_discounted": False,
        }
        if window_active:
            all_soft.append(sim_item)
        else:
            all_telemetry.append(sim_item)

    if closures["binary_count"] >= 2 and closures["binary_p1k"] >= 0.35:
        b0 = closures["binary_hits"][0]
        bin_item = {
            "severity": "soft" if window_active else "telemetry",
            "code": "AI_BINARY_ANTITHESIS",
            "track": "narration",
            "scale": "window",
            "para": b0["para"],
            "line": b0["line"],
            "start": b0["start"],
            "end": b0["end"],
            "snippet": b0["snippet"],
            "reason": f"二元对立修辞骨架偏密（{closures['binary_count']} 处，{closures['binary_p1k']}/千字，如「{b0['snippet']}」）",
            "fix": "改用直接陈述替代“不是A，而是/更像是B”或“说不上A，但B”式对称收束。",
            "cog_load": 1.05,
            "familiarity_discounted": False,
        }
        if window_active:
            all_soft.append(bin_item)
        else:
            all_telemetry.append(bin_item)

    author_deviation = None
    if author_profile is not None:
        import tingfeng_author as ta  # type: ignore
        author_deviation = ta.compare_to_author(joined, author_profile)

    # v7.1 Local AI-ness Pinpointing (Top-6 highest-leverage paragraphs) + safe trailing-simile trim candidates
    import tingfeng_v7_rewriter as trw  # type: ignore

    para_line_map = {p_idx: ln for p_idx, (ln, _) in enumerate(paras, start=1)}
    partial_for_loc = {
        "ai_similarity": global_res["ai_risk"],
        "closures": closures,
        "rhythm_isomorphism": rhythm_isomorphism,
        "ai_attribution": ai_attribution,
    }
    rewrite_targets = trw.localize_ai_targets(
        partial_for_loc, para_text_map, para_line_map, locked_terms=locked, profile=profile
    )

    # Attach conservative rhetorical-compression suggestion (explicitly marked needs_human_confirm=True!)
    if suggest_counterfactuals:
        for tg_it in rewrite_targets:
            if tg_it.get("rhetorical_trim_suggestions"):
                se0 = tg_it["rhetorical_trim_suggestions"][0]
                for it in all_soft:
                    if it["code"] == "AI_SIMILE_OVERCLOSURE" and not it.get("suggestions"):
                        it["para"] = tg_it["para"]
                        it["line"] = tg_it["line"]
                        it["start"] = se0["start"]
                        it["end"] = se0["end"]
                        it["snippet"] = se0["snippet"]
                        it["suggestions"] = [{
                            "replacement": "",
                            "note": se0["note"],
                            "delta_load": -1.18,
                            "delta_ai": 0,
                            "new_hard_count": len(all_hard),
                            "needs_human_confirm": True,
                            "verified": False,
                        }]
                        break
                break

    # Optional Counterfactual Minimal-Edit Candidate Search (actually re-scored & verified in-memory!)
    if suggest_counterfactuals:
        try:
            import tingfeng_counterfactual as tcf  # type: ignore
            tcf.attach_suggestions(all_hard + all_soft, para_text_map, profile=profile, locked_terms=locked)
        except Exception:
            pass

    all_hard.sort(key=lambda x: -x.get("cog_load", 1.0))
    all_soft.sort(key=lambda x: -x.get("cog_load", 1.0))

    passed = (len(all_hard) == 0) and (not strict or len(all_soft) == 0)
    res: Dict[str, Any] = {
        "version": __version__,
        "engine": engine,
        "g2p_backend": global_res["g2p_backend"],
        "theta_name": theta_name,
        "pass": passed,
        "profile": profile,
        "profile_name": prof["name"],
        "total_hanzi": global_res["total_hanzi"],
        "paragraphs_count": len(paras),
        "clauses": global_res["clauses"],
        "avg_clause_len": global_res["avg_clause_len"],
        "max_clause_len": global_res["max_clause_len"],
        "cv": global_res["cv"],
        "npvi": global_res["npvi"],
        "t5_pct": global_res["t5_pct"],
        "t4_pct": global_res["t4_pct"],
        "mean_surp": global_res["mean_surp"],
        "focus_gain": global_res["focus_gain"],
        "fluency_score": global_res["fluency_score"],
        "ai_risk": global_res["ai_risk"],
        "ai_similarity": global_res["ai_risk"],
        "ci_half_width": global_res["ci_half_width"],
        "subscores": subscores,
        "implicit_prosody": implicit_prosody,
        "rhythm_isomorphism": rhythm_isomorphism,
        "closures": closures,
        "author_deviation": author_deviation,
        "rewrite_targets": rewrite_targets,
        "ai_attribution": ai_attribution,
        "trajectory": trajectory,
        "scale_gate": {
            "mode": scale_mode,
            "window_active": window_active,
            "min_window_han": prof["min_window_han"],
            "note": (
                f"已达 {prof['min_window_han']} 字主统计窗口：局部铁律 + 篇章窗口统计双启用"
                if window_active
                else f"当前 {global_res['total_hanzi']} 字 < {prof['min_window_han']} 字：仅局部铁律拦门，篇章统计降为软遥测"
            ),
        },
        "tracks": {
            "narration": {"hanzi": global_res["narr_hanzi"], "avg_len": global_res["narr_avg_len"]},
            "dialogue": {"hanzi": global_res["dlg_hanzi"], "avg_len": global_res["dlg_avg_len"]},
        },
        "hard_fail_count": len(all_hard),
        "soft_warning_count": len(all_soft),
        "window_telemetry_count": len(all_telemetry),
        "hard_fails": all_hard,
        "soft_warnings": all_soft,
        "window_telemetry": all_telemetry,
        "hotspot_paragraphs": hotspots,
    }
    if include_tokens:
        res["paragraphs"] = para_views
    return res


def format_markdown(res: Dict[str, Any], source_label: str = "") -> str:
    badge = "✅ PASS" if res["pass"] else "❌ FAIL"
    ci = f"±{res['ci_half_width']}%" if res.get("ci_half_width") else ""
    sg = res.get("scale_gate", {})
    tr = res.get("tracks", {})
    traj = res.get("trajectory", {})
    sub = res.get("subscores", {})
    imp = res.get("implicit_prosody", {})
    clo = res.get("closures", {})
    ad = res.get("author_deviation")
    author_str = f" · 作者声纹偏离 **{ad['deviation_sigma']:.2f}σ ({ad['verdict_zh']})**" if ad else ""
    lines = [
        f"# 听风 v{res.get('version', __version__)} 声韵与计算文体审校报告 {badge}" + (f" · `{source_label}`" if source_label else ""),
        f"- **档位**：{res.get('profile_name', res['profile'])} · **G2P**：`{res.get('g2p_backend', 'pypinyin')}` · **体量**：{res['total_hanzi']} 字 / {res['paragraphs_count']} 段（叙述 {tr.get('narration',{}).get('hanzi',0)} 字均 {tr.get('narration',{}).get('avg_len',0)}｜对白 {tr.get('dialogue',{}).get('hanzi',0)} 字均 {tr.get('dialogue',{}).get('avg_len',0)}）",
        f"- **尺度门禁**：{sg.get('note', '')}",
        f"- **三轴总指标**：顺口度 **{res['fluency_score']}/100** · AI 节律相似度 **{res['ai_risk']}%{ci}**（纯音系无标点 `{sub.get('phon_only_similarity',0)}%`｜标点断句 `{sub.get('punct_rhythm_similarity',0)}%`）{author_str}",
        f"- **v7 结构指标**：去标点隐性 `#2 PPh` 均长 `{imp.get('pph_mean',0)}`字 (CV=`{imp.get('pph_cv',0)}`) · 跨段 DTW=`{res.get('rhythm_isomorphism',{}).get('para_dtw_mean',0)}` · 比喻密度 `{clo.get('simile_any_p1k',0)}/千字` · 篇章波形 `{traj.get('state','short_sample')}` (σ_len={traj.get('len_std',0)})",
        f"- **门禁结果**：硬伤 **{res['hard_fail_count']}** 处 · 软提示 **{res['soft_warning_count']}** 处 · 窗口遥测 **{res.get('window_telemetry_count', 0)}** 处",
    ]
    if res["hard_fails"]:
        lines.append("\n## ❌ 必须修的硬伤 (Hard Fails，按认知负荷排序)")
        for i, it in enumerate(res["hard_fails"], 1):
            tk = "对白" if it.get("track") == "dialogue" else "叙述"
            lines.append(f"{i}. **L{it['line']} (P{it['para']}) [{it['code']} · {tk} · 负荷 {it.get('cog_load',1.0)}]** 「{it['snippet']}」")
            lines.append(f"   - 诊断：{it['reason']}")
            lines.append(f"   - 怎么修：{it['fix']}")
            if it.get("suggestions"):
                sug_s = " / ".join(f"「{s['replacement']}」(已验算 Δ负荷={s['delta_load']:+.2f})" for s in it["suggestions"][:3])
                lines.append(f"   - 反事实已验算候选：{sug_s}")
    if res["soft_warnings"]:
        lines.append("\n## ⚠️ 可选打磨项 (Soft Warnings，展示前 12 条)")
        for i, it in enumerate(res["soft_warnings"][:12], 1):
            tk = "对白" if it.get("track") == "dialogue" else ("全窗" if it.get("track") == "all" else "叙述")
            extra = ""
            if it.get("suggestions"):
                extra = " · 可改：" + "/".join(f"「{s['replacement']}」" for s in it["suggestions"][:2])
            lines.append(f"{i}. **L{it['line']} (P{it['para']}) [{it['code']} · {tk}]** 「{it['snippet']}」→ {it['fix']}{extra}")
    return "\n".join(lines)


def format_repair_prompt(res: Dict[str, Any], locked_terms: Sequence[str] = ()) -> str:
    if res.get("rewrite_targets") or res.get("author_deviation"):
        try:
            import tingfeng_v7_rewriter as trw  # type: ignore
            return trw.format_v71_targeted_prompt(res, locked_terms=locked_terms)
        except Exception:
            pass
    items = res["hard_fails"] + res["soft_warnings"][:6]
    if not items:
        return "当前文本听风 v7.1 声韵门禁全绿，无需声韵返修。"
    bullets = []
    for i, it in enumerate(items, 1):
        sug = ""
        if it.get("suggestions"):
            sug = f"（已验算参考替换：{' / '.join(s['replacement'] for s in it['suggestions'][:2])}）"
        bullets.append(
            f"{i}. [L{it['line']} P{it['para']} {it['code']} ({'对白' if it.get('track') == 'dialogue' else '叙述'})] 原文「{it['snippet']}」→ {it['fix']}{sug}"
        )
    return (
        "请仅对下方听风 v7.1 机械声韵门禁标出的具体句段做最小侵入微调"
        "（严格保留全部剧情、人名、《书名/术语》、事实锚点与角色对白声纹，其余段落一字不动）：\n\n"
        + "\n".join(bullets)
        + "\n"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="听风 v6.0 单源音系与默读韵律审校门禁")
    parser.add_argument("input", help="待审校文件路径 (.md / .txt)，传 - 则从 stdin 读取")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="novel", help="文体档位")
    parser.add_argument("--engine", choices=["fast", "neural"], default="fast", help="G2P 引擎 (默认 fast 零重依赖；neural 启用上下文神经多音字)")
    parser.add_argument("--suggest", action="store_true", help="启用反事实最小替换候选搜索（内存重算验证无新冲突）")
    parser.add_argument("--locked", default="", help="逗号分隔的专名/人名/术语白名单（《书名》自动锁定）")
    parser.add_argument("--project-json", default="", help="可选：只读读取外部 JSON 中的显式角色/专名白名单")
    parser.add_argument("--theta-json", default="", help="可选：加载符合 paired_protocol=true 的 12 维 θ_genre 参数包")
    parser.add_argument("--author-profile", default="", help="可选：加载 tingfeng_author.py 生成的个人声纹 JSON 计算风格偏离度")
    parser.add_argument("--scale-mode", choices=["auto", "beat_only", "window_force"], default="auto", help="多尺度门禁模式")
    parser.add_argument("--format", choices=["json", "md", "prompt"], default="md", help="输出格式 (json/md/prompt)")
    parser.add_argument("--strict", action="store_true", help="严格模式：存在 soft_warnings 也返回非零退出码")
    parser.add_argument("--out", default="", help="可选：将结果写入指定文件")
    args = parser.parse_args(argv)

    if args.input == "-":
        raw = sys.stdin.read()
        label = "stdin"
    else:
        p = pathlib.Path(args.input)
        raw = p.read_text(encoding="utf-8")
        label = p.name

    locked_terms = [x.strip() for x in re.split(r"[,，]", args.locked) if x.strip()]
    theta_override = None
    if args.theta_json:
        theta_override = json.loads(pathlib.Path(args.theta_json).read_text(encoding="utf-8"))
    author_profile = None
    if args.author_profile:
        author_profile = json.loads(pathlib.Path(args.author_profile).read_text(encoding="utf-8"))

    res = audit_prosody(
        raw,
        profile=args.profile,
        locked_terms=locked_terms,
        strict=args.strict,
        scale_mode=args.scale_mode,
        project_json=args.project_json or None,
        engine=args.engine,
        theta_override=theta_override,
        suggest_counterfactuals=args.suggest,
        author_profile=author_profile,
    )

    if args.format == "json":
        out_str = json.dumps(res, ensure_ascii=False, indent=2)
    elif args.format == "prompt":
        out_str = format_repair_prompt(res)
    else:
        out_str = format_markdown(res, source_label=label)

    if args.out:
        pathlib.Path(args.out).write_text(out_str, encoding="utf-8")
    else:
        print(out_str)

    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
