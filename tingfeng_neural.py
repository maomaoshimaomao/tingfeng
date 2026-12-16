#!/usr/bin/env python3
"""
听风 (TingFeng) v6.1 可选神经 G2P 钩子与声学停顿探针插件 (tingfeng_neural.py)

架构与实证纪律：
  1. 严格可选插件：默认 fast 模式零重依赖（pypinyin ~54ms/千字）；
  2. 神经多音字 G2P 钩子：
       - Tier 1: g2pW (Interspeech 2022 BERT-ONNX，需用户环境自行具备 g2pw + torch)
       - Tier 2: pypinyin 静态兜底
     （注：经 50 句独立多音字评测集实测，1.7MB g2pM Bi-LSTM 准确率 64% 低于 pypinyin 70% 且慢 5.5 倍，
       已按实证门禁彻底移除，绝不引入负优化。）
  3. 声学停顿探针（严格 β=0 伴随诊断，严禁反向覆盖 Axis A/B 文本评分）：
     显式启用 edge-tts `boundary="WordBoundary"` 抓取词级时间戳，定位句内隐性 #2 PPh 声学停顿（>=85ms）。
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Tuple

_G2PW_CONV = None
_G2PW_TRIED = False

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


def _normalize_tone3(py: str) -> str:
    if not py:
        return ""
    s = str(py).strip().lower().replace("u:", "ü").replace("v", "ü")
    if s.endswith("5"):
        s = s[:-1] + "0"
    return s


def neural_status() -> Dict[str, Any]:
    g2pw_ok = _load_g2pw() is not None
    try:
        import edge_tts  # type: ignore  # noqa: F401
        edge_ok = True
    except Exception:
        edge_ok = False
    active = "g2pw-onnx" if g2pw_ok else "pypinyin-fallback"
    return {
        "active_g2p": active,
        "has_g2pw": g2pw_ok,
        "has_edge_tts": edge_ok,
    }


def neural_g2p_run(run: str) -> Tuple[List[str], str]:
    """
    Contextual neural Mandarin G2P returning (list_of_tone3_pinyin, backend_name).
    Tier 1: g2pW (if pre-installed with ONNX + PyTorch dataloader)
    Tier 2: pypinyin fallback
    """
    if not run:
        return [], "none"

    base_py: List[str] = []
    try:
        from pypinyin import Style, pinyin as pypinyin_fn  # type: ignore
        raw = pypinyin_fn(run, style=Style.TONE3, neutral_tone_with_five=False, errors=lambda x: [""] * len(x))
        base_py = [_normalize_tone3(item[0] if item else "") for item in raw]
    except Exception:
        base_py = [""] * len(run)

    conv = _load_g2pw()
    if conv is not None:
        try:
            res = conv(run)
            if isinstance(res, list) and res and isinstance(res[0], list) and len(res[0]) == len(run):
                merged = [
                    _normalize_tone3(res[0][i]) if res[0][i] else base_py[i]
                    for i in range(len(run))
                ]
                return merged, "g2pw-onnx"
        except Exception:
            pass

    return base_py, "pypinyin-fallback"


async def probe_acoustic_pause_alignment(
    text: str,
    voice: str = "zh-CN-XiaoxiaoNeural",
    pause_threshold_ms: float = 85.0,
) -> Dict[str, Any]:
    """
    Strictly β=0 companion acoustic probe (NEVER feeds into Axis A/B scoring).
    Uses edge-tts with explicit boundary='WordBoundary' to locate implicit #2 PPh pauses
    (real edge-tts intra-clause PPh gaps cluster around 100-125ms).
    """
    try:
        import edge_tts  # type: ignore
    except ImportError:
        return {"available": False, "error": "edge-tts not installed", "implicit_pauses": []}

    clean = re.sub(r"\s+", "", text)[:300]
    if len(HANZI_RE.findall(clean)) < 6:
        return {"available": True, "voice": voice, "word_chunks": 0, "implicit_pauses": [], "punct_pauses": []}

    comm = edge_tts.Communicate(clean, voice, boundary="WordBoundary")
    words: List[Dict[str, Any]] = []
    try:
        async for chunk in comm.stream():
            if chunk.get("type") == "WordBoundary":
                words.append({
                    "text": chunk.get("text", ""),
                    "offset_ms": round(chunk.get("offset", 0) / 10000.0, 1),
                    "duration_ms": round(chunk.get("duration", 0) / 10000.0, 1),
                })
    except Exception as exc:
        return {"available": False, "error": str(exc), "implicit_pauses": []}

    implicit_pauses: List[Dict[str, Any]] = []
    punct_pauses: List[Dict[str, Any]] = []
    for i in range(1, len(words)):
        prev = words[i - 1]
        cur = words[i]
        gap = round(cur["offset_ms"] - (prev["offset_ms"] + prev["duration_ms"]), 1)
        if gap >= pause_threshold_ms:
            prev_txt = prev["text"]
            rec = {
                "after_word": prev_txt,
                "before_word": cur["text"],
                "gap_ms": gap,
                "at_ms": cur["offset_ms"],
            }
            if prev_txt and prev_txt[-1] in "，。！？；：、":
                punct_pauses.append(rec)
            else:
                implicit_pauses.append(rec)

    return {
        "available": True,
        "voice": voice,
        "pause_threshold_ms": pause_threshold_ms,
        "word_chunks": len(words),
        "implicit_pause_count": len(implicit_pauses),
        "punct_pause_count": len(punct_pauses),
        "implicit_pauses": implicit_pauses[:15],
        "punct_pauses": punct_pauses[:15],
        "note": "声学停顿探针严格 β=0，仅定位句内隐性 #2 PPh 气口位置（不用于区分翻译腔句法，也不修改 Axis A/B 分数）。",
    }


def probe_acoustic_pause_sync(text: str, voice: str = "zh-CN-XiaoxiaoNeural") -> Dict[str, Any]:
    return asyncio.run(probe_acoustic_pause_alignment(text, voice=voice))
