#!/usr/bin/env python3
"""
听风 (TingFeng) v6.0 可选神经 G2P 与声学停顿分歧探针插件 (tingfeng_neural.py)

架构纪律：
  1. 严格可选插件：未安装重依赖时无缝回退至 pypinyin，默认 fast 模式零额外开销；
  2. 三级神经多音字 G2P 级联：
       Tier 1: g2pW (onnxruntime BERT-G2P, Interspeech 2022)
       Tier 2: g2pM (1.7MB 纯 NumPy 双向 LSTM, Interspeech 2020 — 零 PyTorch 依赖)
       Tier 3: pypinyin 静态兜底
  3. 声学停顿探针（严格 β=0 伴随诊断，严禁反向覆盖 Axis A/B 文本评分）：
     利用 edge-tts 词边界时间戳探测“无标点但声学停顿显著”的隐性 #2 PPh 气口错位。
"""
from __future__ import annotations

import asyncio
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

_G2PW_CONV = None
_G2PW_TRIED = False
_G2PM_MODEL = None
_G2PM_TRIED = False

HANZI_RE = re.compile(r"[\u4e00-\u9fa5]")


def _load_g2pw():
    global _G2PW_CONV, _G2PW_TRIED
    if _G2PW_TRIED:
        return _G2PW_CONV
    _G2PW_TRIED = True
    try:
        from g2pw import G2PWConverter  # type: ignore
        _G2PW_CONV = G2PWConverter(style="pinyin", enable_non_tradional_chinese=True)
    except Exception:
        _G2PW_CONV = None
    return _G2PW_CONV


def _load_g2pm():
    global _G2PM_MODEL, _G2PM_TRIED
    if _G2PM_TRIED:
        return _G2PM_MODEL
    _G2PM_TRIED = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            from g2pM import G2pM  # type: ignore
            _G2PM_MODEL = G2pM()
    except Exception:
        _G2PM_MODEL = None
    return _G2PM_MODEL


def _normalize_tone3(py: str) -> str:
    if not py:
        return ""
    s = str(py).strip().lower().replace("u:", "ü").replace("v", "ü")
    # Convert tone 5 (neutral) to 0 for internal consistency
    if s.endswith("5"):
        s = s[:-1] + "0"
    return s


def neural_status() -> Dict[str, Any]:
    g2pw_ok = _load_g2pw() is not None
    g2pm_ok = _load_g2pm() is not None
    try:
        import edge_tts  # type: ignore  # noqa: F401
        edge_ok = True
    except Exception:
        edge_ok = False
    active = "g2pw-onnx" if g2pw_ok else ("g2pm-bilstm" if g2pm_ok else "pypinyin-fallback")
    return {
        "active_g2p": active,
        "has_g2pw": g2pw_ok,
        "has_g2pm": g2pm_ok,
        "has_edge_tts": edge_ok,
    }


def _phrase_anchored_mask(run: str) -> List[bool]:
    """Mark characters covered by pypinyin's curated 40k multi-char phrase dictionary."""
    n = len(run)
    anchored = [False] * n
    try:
        from pypinyin.phrases_dict import phrases_dict  # type: ignore
    except Exception:
        return anchored
    i = 0
    while i < n:
        matched_len = 0
        for L in range(min(6, n - i), 1, -1):
            if run[i : i + L] in phrases_dict:
                matched_len = L
                break
        if matched_len >= 2:
            for k in range(i, i + matched_len):
                anchored[k] = True
            i += matched_len
        else:
            i += 1
    return anchored


def neural_g2p_run(run: str) -> Tuple[List[str], str]:
    """
    Contextual neural Mandarin G2P returning (list_of_tone3_pinyin, backend_name).
    Tier 1: g2pW (ONNX BERT)
    Tier 2: Phrase-Anchored Hybrid (pypinyin 40k phrase dict + g2pM Bi-LSTM ONLY on unanchored bare polyphones)
    Tier 3: pypinyin fallback
    """
    if not run:
        return [], "none"

    # Tier 1: g2pW (ONNX BERT)
    conv = _load_g2pw()
    if conv is not None:
        try:
            res = conv(run)
            if isinstance(res, list) and res and isinstance(res[0], list) and len(res[0]) == len(run):
                return [_normalize_tone3(x or "") for x in res[0]], "g2pw-onnx"
        except Exception:
            pass

    # Base pypinyin phrase-dict pass
    base_py: List[str] = []
    try:
        from pypinyin import Style, pinyin as pypinyin_fn  # type: ignore
        raw = pypinyin_fn(run, style=Style.TONE3, neutral_tone_with_five=False, errors=lambda x: [""] * len(x))
        base_py = [_normalize_tone3(item[0] if item else "") for item in raw]
    except Exception:
        base_py = [""] * len(run)

    # Tier 2: Phrase-Anchored Hybrid (use g2pM ONLY on unanchored standalone polyphones!)
    model = _load_g2pm()
    if model is not None and len(base_py) == len(run):
        try:
            g2pm_res = model(run, tone=True, char_split=False)
            if isinstance(g2pm_res, list) and len(g2pm_res) == len(run):
                anchored = _phrase_anchored_mask(run)
                hybrid = [
                    base_py[i] if anchored[i] else _normalize_tone3(g2pm_res[i] or base_py[i])
                    for i in range(len(run))
                ]
                return hybrid, "hybrid-phrase+g2pm"
        except Exception:
            pass

    return base_py, "pypinyin-fallback"


async def probe_acoustic_pause_alignment(text: str, voice: str = "zh-CN-XiaoxiaoNeural") -> Dict[str, Any]:
    """
    Companion β=0 Acoustic Pause Probe via edge-tts WordBoundary events:
    Measures inter-word duration gaps (ms) and flags unpunctuated implicit #2 PPh pauses
    where the neural TTS inserts a >=180ms prosodic break without text punctuation.
    """
    try:
        import edge_tts  # type: ignore
    except ImportError:
        return {"available": False, "reason": "未安装 edge-tts，无法运行声学停顿探针"}

    clean = text.strip()[:260]
    if not clean:
        return {"available": True, "implicit_pauses": [], "max_gap_ms": 0}

    comm = edge_tts.Communicate(clean, voice=voice)
    boundaries: List[Dict[str, Any]] = []
    async for chunk in comm.stream():
        if chunk.get("type") == "WordBoundary":
            off_ms = chunk.get("offset", 0) / 10000.0
            dur_ms = chunk.get("duration", 0) / 10000.0
            boundaries.append({
                "text": chunk.get("text", ""),
                "start_ms": round(off_ms, 1),
                "end_ms": round(off_ms + dur_ms, 1),
            })

    implicit_pauses: List[Dict[str, Any]] = []
    max_gap = 0.0
    for i in range(len(boundaries) - 1):
        a, b = boundaries[i], boundaries[i + 1]
        gap = round(max(0.0, b["start_ms"] - a["end_ms"]), 1)
        max_gap = max(max_gap, gap)
        if gap >= 180.0 and not re.search(r"[，。！？；：、——……]$", a["text"]):
            implicit_pauses.append({
                "before": a["text"],
                "after": b["text"],
                "gap_ms": gap,
                "note": "神经语音在此处插入隐性韵律停顿（建议检查是否缺逗号或存在强 #2 PPh 边界）",
            })

    return {
        "available": True,
        "voice": voice,
        "word_count": len(boundaries),
        "max_gap_ms": round(max_gap, 1),
        "implicit_pauses": implicit_pauses,
    }


def probe_acoustic_pause_sync(text: str, voice: str = "zh-CN-XiaoxiaoNeural") -> Dict[str, Any]:
    return asyncio.run(probe_acoustic_pause_alignment(text, voice=voice))
