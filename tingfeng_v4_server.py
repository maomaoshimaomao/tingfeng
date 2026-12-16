#!/usr/bin/env python3
"""
听风 (TingFeng) v4.0 本地伴随分析后端 (tingfeng_v4_server.py)

架构纪律：
1. 伴随声学探针严禁反向覆盖轴A/B文本评分，只做两件事：
   - POST /api/tts-pause-divergence : 多语速微扰动 edge-tts 停顿预测分歧度（探测句法-韵律破句错位）
   - POST /api/dtw-residual         : 真人实录 vs 参考 TTS DTW 对齐残差（定位 80~380ms 异常微犹豫与 HNR 骤降字位）
2. 支柱1句法探针：
   - POST /api/syntax-probe         : 中心语前置修饰跨度 & ≥7σ复合名词堆叠 & 左右分支三连上（Stanza优先，无Stanza时降级为词表规则探针，严格 β=0）
3. 静态托管：
   - 直接托管同目录 index.html / aishell_hc3_bundle.js / tingfeng_v4_engine.js，启动后浏览器访问 http://127.0.0.1:8765/ 即可使用。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import pathlib
import re
import shutil
import subprocess
import tempfile
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from aiohttp import web

# Optional scientific/NLP/speech dependencies (graceful capability detection)
try:
    import edge_tts  # type: ignore
    HAS_EDGE_TTS = True
except ImportError:
    edge_tts = None
    HAS_EDGE_TTS = False

try:
    import parselmouth  # type: ignore
    HAS_PARSELMOUTH = True
except ImportError:
    parselmouth = None
    HAS_PARSELMOUTH = False

try:
    import stanza  # type: ignore
    HAS_STANZA = True
except ImportError:
    stanza = None
    HAS_STANZA = False

try:
    from pypinyin import Style, pinyin as pypinyin_fn  # type: ignore
    HAS_PYPINYIN = True
except ImportError:
    pypinyin_fn = None
    Style = None
    HAS_PYPINYIN = False

FFMPEG_BIN = shutil.which("ffmpeg")
HAS_FFMPEG = bool(FFMPEG_BIN)

ROOT_DIR = pathlib.Path(__file__).resolve().parent
BUNDLE_JSON_PATH = ROOT_DIR / "aishell_hc3_bundle.json"

import sys as _sys
if str(ROOT_DIR) not in _sys.path:
    _sys.path.insert(0, str(ROOT_DIR))
try:
    import tingfeng_gate as tg  # type: ignore
    HAS_V5_GATE = True
except Exception:
    tg = None
    HAS_V5_GATE = False

try:
    import tingfeng_triage as tt  # type: ignore
    HAS_TRIAGE = True
except Exception:
    tt = None
    HAS_TRIAGE = False

try:
    import tingfeng_neural as tn  # type: ignore
    HAS_NEURAL = True
except Exception:
    tn = None
    HAS_NEURAL = False

HANZI_RE = re.compile(r"[\u4e00-\u9fa5]")
FUNC_CHARS = set("的了着过在从把被向对与和及或而但又也都很更最太只已正刚将能会可要让给为以于之其这那你我他她它")
LEFT_BRANCH_SUFFIXES = set("者馆法品感度率员家师生手方界层面点线区群潮热风化性式型级版端侧稿体舞水室店局院场派")
RIGHT_BRANCH_PROCLITICS = set("很也只更最太好真已正刚才都全总仅又再还常多少难易可能会想要敢肯愿请让叫使派劝帮替给把被向往对从在比连买卖找选讲写演管养种采取用造办打搞有没无小老")

_STANZA_NLP = None
_BUNDLE_CACHE: Dict[str, Any] = {}


def load_bundle() -> Dict[str, Any]:
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE:
        return _BUNDLE_CACHE
    if BUNDLE_JSON_PATH.exists():
        _BUNDLE_CACHE = json.loads(BUNDLE_JSON_PATH.read_text(encoding="utf-8"))
    else:
        _BUNDLE_CACHE = {}
    return _BUNDLE_CACHE


# =============================================================================
# Audio Decoding & Boersma (1993) / Praat Acoustic Frame Extractor
# =============================================================================
def decode_audio_to_16k_mono(input_path: pathlib.Path, out_wav: pathlib.Path) -> Tuple[np.ndarray, int]:
    if not FFMPEG_BIN:
        raise RuntimeError("未检测到 ffmpeg，无法解码音频文件")
    cmd = [
        FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_path),
        "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 解码失败: {proc.stderr.strip()}")
    with wave.open(str(out_wav), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sr


def extract_acoustic_frames(wav_path: pathlib.Path, pcm: np.ndarray, sr: int) -> Dict[str, Any]:
    """Extract 10ms-hop F0 (Hz), HNR (dB), RMS (dB), and voiced mask.
    Prefers praat-parselmouth when installed; otherwise exact Boersma (1993) FFT windowed autocorrelation."""
    hop_s = 0.010
    win_len = int(0.040 * sr)
    hop_len = int(hop_s * sr)
    n_frames = max(1, (len(pcm) - win_len) // hop_len)

    # RMS intensity in dB (relative to peak)
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = pcm[i * hop_len : i * hop_len + win_len]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    peak_rms = float(np.max(rms)) if len(rms) else 1e-6
    db = 20.0 * np.log10(np.maximum(rms, 1e-6) / max(peak_rms, 1e-6)) + 60.0
    sil_thr = max(peak_rms * (10.0 ** (-34.0 / 20.0)), 1e-5)

    if HAS_PARSELMOUTH and parselmouth is not None:
        snd = parselmouth.Sound(str(wav_path))
        pitch = snd.to_pitch(time_step=hop_s, pitch_floor=75.0, pitch_ceiling=480.0)
        harm = snd.to_harmonicity_cc(time_step=hop_s, minimum_pitch=75.0)
        f0 = np.zeros(n_frames, dtype=np.float32)
        hnr = np.full(n_frames, np.nan, dtype=np.float32)
        voiced = np.zeros(n_frames, dtype=bool)
        for i in range(n_frames):
            t = (i + 0.5) * hop_s
            val_f0 = pitch.get_value_at_time(t)
            val_h = harm.get_value(t)
            if val_f0 and not math.isnan(val_f0) and val_f0 > 0 and rms[i] >= sil_thr:
                f0[i] = float(val_f0)
                voiced[i] = True
                if val_h is not None and not math.isnan(val_h) and val_h > -50:
                    hnr[i] = float(val_h)
        engine = "praat-parselmouth"
    else:
        # Exact Boersma (1993) windowed autocorrelation (FFT-accelerated)
        hann = np.hanning(win_len).astype(np.float32)
        n_fft = 1 << (2 * win_len - 1).bit_length()
        rw_full = np.fft.irfft(np.abs(np.fft.rfft(hann, n_fft)) ** 2, n_fft)[:win_len]
        rw = np.maximum(rw_full / max(float(rw_full[0]), 1e-12), 0.15)
        min_lag = max(2, int(sr / 480))
        max_lag = min(win_len - 3, int(sr / 75))

        f0 = np.zeros(n_frames, dtype=np.float32)
        hnr = np.full(n_frames, np.nan, dtype=np.float32)
        voiced = np.zeros(n_frames, dtype=bool)
        for i in range(n_frames):
            if rms[i] < sil_thr:
                continue
            seg = pcm[i * hop_len : i * hop_len + win_len]
            xw = (seg - float(np.mean(seg))) * hann
            e0 = float(np.dot(xw, xw))
            if e0 < 1e-9:
                continue
            ac = np.fft.irfft(np.abs(np.fft.rfft(xw, n_fft)) ** 2, n_fft)[: max_lag + 1]
            rc = (ac[min_lag : max_lag + 1] / e0) / rw[min_lag : max_lag + 1]
            best_idx = int(np.argmax(rc))
            best_r = float(rc[best_idx])
            if best_r >= 0.43:
                best_lag = min_lag + best_idx
                f0[i] = float(sr / best_lag)
                rc_clip = min(0.995, max(0.05, best_r))
                hnr[i] = float(10.0 * math.log10(rc_clip / (1.0 - rc_clip)))
                voiced[i] = True
        engine = "numpy-boersma1993"

    # Summary metrics (median F0, pitch slope st/s, vocalic nPVI-V, mean HNR)
    valid_f0 = f0[voiced & (f0 > 0)]
    median_f0 = float(np.median(valid_f0)) if len(valid_f0) else 0.0
    slopes: List[float] = []
    for i in range(1, n_frames):
        if voiced[i] and voiced[i - 1] and f0[i] > 0 and f0[i - 1] > 0:
            st_diff = abs(12.0 * math.log2(float(f0[i]) / float(f0[i - 1])))
            if st_diff < 3.5:
                slopes.append(st_diff / hop_s)
    pitch_slope = float(np.mean(slopes)) if slopes else 0.0

    # Vocalic nuclei durations & raw silent gaps
    v_durs: List[float] = []
    sil_spans: List[Tuple[int, int]] = []  # (start_frame, end_frame)
    cur_v = 0
    sil_start = -1
    started = False
    for i, vf in enumerate(voiced):
        if vf:
            if started and sil_start >= 0:
                sil_spans.append((sil_start, i))
                sil_start = -1
            started = True
            cur_v += 1
        else:
            if cur_v >= 5:
                v_durs.append(cur_v * 10.0)
            cur_v = 0
            if started and sil_start < 0:
                sil_start = i
    if cur_v >= 5:
        v_durs.append(cur_v * 10.0)

    npvi_v = 0.0
    if len(v_durs) >= 2:
        pvi = [
            abs(v_durs[i] - v_durs[i - 1]) / max(0.5 * (v_durs[i] + v_durs[i - 1]), 1e-6)
            for i in range(1, len(v_durs))
        ]
        npvi_v = float(100.0 * np.mean(pvi))

    valid_hnr = hnr[~np.isnan(hnr)]
    mean_hnr = float(np.mean(valid_hnr)) if len(valid_hnr) else 0.0

    return {
        "engine": engine,
        "hop_s": hop_s,
        "n_frames": n_frames,
        "duration_s": n_frames * hop_s,
        "f0": f0,
        "hnr": hnr,
        "db": db,
        "voiced": voiced,
        "sil_spans": sil_spans,
        "metrics": {
            "median_f0_hz": round(median_f0, 1),
            "pitch_slope_st_s": round(pitch_slope, 2),
            "npvi_v": round(npvi_v, 1),
            "mean_hnr_db": round(mean_hnr, 1),
            "voiced_nuclei": len(v_durs),
        },
    }


# =============================================================================
# edge-tts Synthesis with WordBoundary Extraction
# =============================================================================
async def synthesize_edge_tts_with_boundaries(
    text: str,
    voice: str = "zh-CN-XiaoxiaoNeural",
    rate: str = "+0%",
    out_mp3: Optional[pathlib.Path] = None,
) -> Tuple[List[Dict[str, Any]], bytes]:
    if not HAS_EDGE_TTS or edge_tts is None:
        raise RuntimeError("未安装 edge-tts，请运行 pip install edge-tts")
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, boundary="WordBoundary")
    audio_chunks: List[bytes] = []
    boundaries: List[Dict[str, Any]] = []
    async for chunk in comm.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_chunks.append(chunk["data"])
        elif ctype in ("WordBoundary", "SentenceBoundary"):
            # edge-tts offset/duration are in 100-nanosecond ticks (1e-7 s)
            offset_s = float(chunk.get("offset", 0)) / 1e7
            dur_s = float(chunk.get("duration", 0)) / 1e7
            boundaries.append({
                "type": ctype,
                "text": str(chunk.get("text", "")),
                "start_s": offset_s,
                "end_s": offset_s + dur_s,
                "duration_s": dur_s,
            })
    raw_bytes = b"".join(audio_chunks)
    if out_mp3 is not None:
        out_mp3.write_bytes(raw_bytes)
    return boundaries, raw_bytes


def map_boundaries_to_char_offsets(text: str, boundaries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cursor = 0
    mapped: List[Dict[str, Any]] = []
    for b in boundaries:
        tok = b["text"].strip()
        if not tok:
            continue
        pos = text.find(tok, cursor)
        if pos == -1:
            pos = cursor
        else:
            cursor = pos + len(tok)
        mapped.append({**b, "char_start": pos, "char_end": min(len(text), pos + len(tok))})
    return mapped


# =============================================================================
# Pillar 2a: Multi-Rate TTS Pause Prediction Divergence
# =============================================================================
async def compute_tts_pause_divergence(text: str, voice: str = "zh-CN-XiaoxiaoNeural") -> Dict[str, Any]:
    rates = ["-12%", "+0%", "+15%"]
    rate_pauses: List[Dict[int, float]] = []
    total_boundaries = 0

    for rate in rates:
        bounds, _ = await synthesize_edge_tts_with_boundaries(text, voice=voice, rate=rate)
        word_bounds = [b for b in bounds if b["type"] == "WordBoundary"]
        if not word_bounds:
            word_bounds = bounds
        mapped = map_boundaries_to_char_offsets(text, word_bounds)
        total_boundaries = max(total_boundaries, len(mapped))
        total_dur = max(mapped[-1]["end_s"] if mapped else 1.0, 0.5)

        # Inter-word pause gaps normalized to 1.0x reference pace (ms)
        pauses_at_char: Dict[int, float] = {}
        for i in range(len(mapped) - 1):
            gap_ms = max(0.0, (mapped[i + 1]["start_s"] - mapped[i]["end_s"]) * 1000.0)
            # Normalize by total utterance duration ratio so pure uniform speed scaling doesn't look like divergence
            norm_gap_ms = gap_ms / total_dur * 5.0
            char_idx = mapped[i]["char_end"]
            pauses_at_char[char_idx] = norm_gap_ms
        rate_pauses.append(pauses_at_char)

    # Compare pause predictions across all 3 speaking rates at every candidate boundary
    all_positions = sorted(set().union(*[set(d.keys()) for d in rate_pauses]))
    loci: List[Dict[str, Any]] = []
    instability_scores: List[float] = []

    for pos in all_positions:
        vals = [d.get(pos, 0.0) for d in rate_pauses]
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        # Presence disagreement (paused >45ms in one rate, <15ms in another)
        has_pause = [v >= 45.0 for v in vals]
        disagree = len(set(has_pause)) > 1
        if mean_v > 10.0 or disagree:
            cv_local = std_v / max(mean_v, 25.0)
            instability_scores.append(min(1.0, cv_local + (0.25 if disagree else 0.0)))
        if std_v >= 28.0 or disagree:
            ctx = text[max(0, pos - 4) : min(len(text), pos + 4)]
            loci.append({
                "char_index": pos,
                "context": ctx,
                "pause_std_ms": round(std_v, 1),
                "rate_gaps_ms": [round(v, 1) for v in vals],
                "note": "语速微扰触发停顿切分翻转（疑似句法-韵律破句错位）" if disagree else "跨语速停顿时长波动显著",
            })

    loci.sort(key=lambda x: x["pause_std_ms"], reverse=True)
    div_score = float(np.mean(instability_scores)) if instability_scores else 0.0
    return {
        "engine": f"edge-tts ({voice}) × 3 rates ({', '.join(rates)})",
        "divergence_score": round(min(1.0, div_score), 4),
        "boundary_count": total_boundaries,
        "divergent_loci": loci[:10],
        "summary": (
            f"在 {', '.join(rates)} 三档语速微扰动下对齐 {total_boundaries} 个词边界，"
            f"检出 {len(loci)} 处停顿预测分歧热点（仅作伴随句法-韵律错位探针，严禁覆盖轴A/B文本评分）。"
        ),
    }


# =============================================================================
# Pillar 2b: Human Recording vs Reference TTS DTW Alignment Residual
# =============================================================================
def band_dtw(seq_a: np.ndarray, seq_b: np.ndarray, band_ratio: float = 0.25) -> Tuple[float, List[Tuple[int, int]]]:
    """Sakoe-Chiba band-constrained DTW on 2D frame features (N x D, M x D)."""
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 0.0, []
    band = max(abs(n - m) + 10, int(max(n, m) * band_ratio))
    inf = 1e12
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        j_center = int(round(i * m / n))
        j_lo = max(1, j_center - band)
        j_hi = min(m, j_center + band)
        a_i = seq_a[i - 1]
        for j in range(j_lo, j_hi + 1):
            cost = float(np.linalg.norm(a_i - seq_b[j - 1]))
            c_diag = dp[i - 1, j - 1]
            c_up = dp[i - 1, j]
            c_left = dp[i, j - 1]
            if c_diag <= c_up and c_diag <= c_left:
                dp[i, j] = cost + c_diag
                ptr[i, j] = 1
            elif c_up <= c_left:
                dp[i, j] = cost + c_up
                ptr[i, j] = 2
            else:
                dp[i, j] = cost + c_left
                ptr[i, j] = 3

    path: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = int(ptr[i, j])
        if step == 1:
            i -= 1
            j -= 1
        elif step == 2:
            i -= 1
        else:
            j -= 1
    path.reverse()
    mean_cost = float(dp[n, m] / max(1, len(path)))
    return mean_cost, path


def lookup_text_at_ref_time(ref_t: float, mapped_bounds: List[Dict[str, Any]], full_text: str) -> str:
    if not mapped_bounds:
        return full_text[:8]
    best = min(mapped_bounds, key=lambda b: abs(0.5 * (b["start_s"] + b["end_s"]) - ref_t))
    c0 = max(0, best["char_start"] - 2)
    c1 = min(len(full_text), best["char_end"] + 2)
    return full_text[c0:c1]


async def compute_dtw_residual(text: str, human_audio_bytes: bytes, filename: str, voice: str = "zh-CN-XiaoxiaoNeural") -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="tingfeng_dtw_") as td:
        tmp = pathlib.Path(td)
        ext = pathlib.Path(filename).suffix or ".webm"
        human_in = tmp / f"human{ext}"
        human_wav = tmp / "human_16k.wav"
        ref_mp3 = tmp / "ref_tts.mp3"
        ref_wav = tmp / "ref_16k.wav"

        human_in.write_bytes(human_audio_bytes)
        bounds, _ = await synthesize_edge_tts_with_boundaries(text, voice=voice, rate="+0%", out_mp3=ref_mp3)
        word_bounds = [b for b in bounds if b["type"] == "WordBoundary"] or bounds
        mapped_bounds = map_boundaries_to_char_offsets(text, word_bounds)

        h_pcm, h_sr = decode_audio_to_16k_mono(human_in, human_wav)
        r_pcm, r_sr = decode_audio_to_16k_mono(ref_mp3, ref_wav)

        h_feat = extract_acoustic_frames(human_wav, h_pcm, h_sr)
        r_feat = extract_acoustic_frames(ref_wav, r_pcm, r_sr)

        # Downsample 2x (20ms frames) for fast, crisp DTW alignment
        def build_dtw_seq(feat: Dict[str, Any]) -> np.ndarray:
            db = feat["db"][::2]
            v = feat["voiced"][::2].astype(np.float32)
            f0 = feat["f0"][::2]
            med = float(np.median(f0[f0 > 0])) if np.any(f0 > 0) else 150.0
            f0_st = np.where(f0 > 0, np.clip(12.0 * np.log2(np.maximum(f0, 1.0) / med) / 12.0, -1.5, 1.5), 0.0)
            db_norm = (db - float(np.mean(db))) / max(float(np.std(db)), 1.0)
            return np.stack([db_norm, v * 1.2, f0_st * 0.6], axis=1)

        seq_h = build_dtw_seq(h_feat)
        seq_r = build_dtw_seq(r_feat)
        dtw_cost, path = band_dtw(seq_h, seq_r, band_ratio=0.30)

        # Build human-frame -> ref-time lookup (hop=10ms, downsampled by 2 => 20ms)
        h_to_r: Dict[int, int] = {}
        for hi, ri in path:
            h_to_r[hi] = ri

        def ref_time_for_human_frame(h_frame_10ms: int) -> float:
            ri = h_to_r.get(h_frame_10ms // 2, int(round((h_frame_10ms / max(1, h_feat["n_frames"])) * len(seq_r))))
            return ri * 0.020

        # 1. Detect human 80~380ms abnormal micro-hesitations absent in reference TTS
        hesitations: List[Dict[str, Any]] = []
        for s_f, e_f in h_feat["sil_spans"]:
            dur_ms = (e_f - s_f) * 10.0
            if 80.0 <= dur_ms <= 380.0:
                mid_f = (s_f + e_f) // 2
                ref_t = ref_time_for_human_frame(mid_f)
                ref_idx = min(r_feat["n_frames"] - 1, max(0, int(round(ref_t / 0.010))))
                # Check if reference TTS is speaking (not pausing >=60ms) around this aligned locus
                ref_win = r_feat["voiced"][max(0, ref_idx - 3) : min(r_feat["n_frames"], ref_idx + 4)]
                if len(ref_win) == 0 or float(np.mean(ref_win)) >= 0.35:
                    hesitations.append({
                        "time_s": round(s_f * 0.010, 2),
                        "duration_ms": round(dur_ms, 0),
                        "ref_time_s": round(ref_t, 2),
                        "mapped_text": lookup_text_at_ref_time(ref_t, mapped_bounds, text),
                    })

        # 2. Detect sharp HNR drops (>=6 dB below speaker voiced median and <8 dB)
        h_hnr = h_feat["hnr"]
        valid_h = h_hnr[~np.isnan(h_hnr)]
        hnr_med = float(np.median(valid_h)) if len(valid_h) else 12.0
        hnr_drops: List[Dict[str, Any]] = []
        last_drop_f = -25
        for f_idx in range(h_feat["n_frames"]):
            val = h_hnr[f_idx]
            if not math.isnan(val) and (hnr_med - val) >= 6.0 and val < 8.5 and (f_idx - last_drop_f) >= 20:
                ref_t = ref_time_for_human_frame(f_idx)
                hnr_drops.append({
                    "time_s": round(f_idx * 0.010, 2),
                    "hnr_db": round(float(val), 1),
                    "drop_db": round(float(hnr_med - val), 1),
                    "mapped_text": lookup_text_at_ref_time(ref_t, mapped_bounds, text),
                })
                last_drop_f = f_idx

        return {
            "engine": f"{h_feat['engine']} + DTW vs edge-tts ({voice})",
            "dtw_mean_cost": round(dtw_cost, 4),
            "human_metrics": h_feat["metrics"],
            "ref_metrics": r_feat["metrics"],
            "hesitation_anomalies": hesitations[:15],
            "hnr_drops": hnr_drops[:15],
            "summary": (
                f"真人实录 ({h_feat['duration_s']:.2f}s) 与参考 TTS ({r_feat['duration_s']:.2f}s) DTW 对齐完成："
                f"抓出 {len(hesitations)} 处参考朗读中不存在的 80~380ms 微犹豫停顿，以及 {len(hnr_drops)} 处 HNR 骤降字位。"
            ),
        }


# =============================================================================
# Pillar 1: Syntactic Pre-Nominal Modifier Span & Heavy Compound Probe (β=0)
# =============================================================================
def run_syntax_probe(text: str, locked_terms: Optional[List[str]] = None) -> Dict[str, Any]:
    locked_terms = locked_terms or []
    locked_mask = [False] * len(text)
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
                locked_mask[k] = True
            pos += len(t)

    # 1. Heavy compound noun stacking (>=7σ continuous function-word-free run)
    heavy_compounds: List[Dict[str, Any]] = []
    i = 0
    n = len(text)
    while i < n:
        if HANZI_RE.match(text[i]) and text[i] not in FUNC_CHARS:
            j = i + 1
            while j < n and HANZI_RE.match(text[j]) and text[j] not in FUNC_CHARS:
                j += 1
            unlocked = sum(1 for k in range(i, j) if not locked_mask[k])
            if (j - i) >= 7 and unlocked >= 5:
                heavy_compounds.append({
                    "start": i,
                    "end": j,
                    "span_syllables": j - i,
                    "snippet": text[i:j],
                })
            i = j
        else:
            i += 1

    # 2. Pre-nominal modifier span (Stanza dependency tree if available; else deterministic '的'/head-noun span probe)
    long_spans: List[Dict[str, Any]] = []
    engine = "lexicon_fallback"
    global _STANZA_NLP
    if HAS_STANZA and stanza is not None:
        try:
            if _STANZA_NLP is None:
                _STANZA_NLP = stanza.Pipeline("zh-hans", processors="tokenize,pos,lemma,depparse", verbose=False, download_method=None)
            doc = _STANZA_NLP(text)
            engine = "stanza-zh-hans"
            for sent in doc.sentences:
                words = sent.words
                for w in words:
                    if w.upos in ("NOUN", "PROPN"):
                        deps = [
                            d for d in words
                            if d.head == w.id and d.id < w.id and d.deprel in ("nmod", "amod", "acl", "compound", "det", "clf")
                        ]
                        if deps:
                            earliest = min(d.id for d in deps)
                            span_txt = "".join(x.text for x in words[earliest - 1 : w.id])
                            syl_cnt = len(HANZI_RE.findall(span_txt))
                            if syl_cnt >= 7:
                                long_spans.append({"span_syllables": syl_cnt, "head": w.text, "snippet": span_txt})
        except Exception:
            engine = "lexicon_fallback"

    if engine == "lexicon_fallback":
        # Deterministic pre-nominal modifier span preceding '的' + noun head
        for m in re.finditer(r"([\u4e00-\u9fa5]{5,24}的[\u4e00-\u9fa5]{2,8})", text):
            seg = m.group(1)
            syl_cnt = len(HANZI_RE.findall(seg))
            if syl_cnt >= 8:
                long_spans.append({"span_syllables": syl_cnt, "head": seg[-2:], "snippet": seg})

    long_spans.sort(key=lambda x: x["span_syllables"], reverse=True)
    max_span = max(
        [s["span_syllables"] for s in long_spans] + [c["span_syllables"] for c in heavy_compounds] + [0]
    )

    return {
        "engine": engine,
        "beta_weight": 0.0,
        "max_prenominal_span": max_span,
        "heavy_compounds": heavy_compounds,
        "long_prenominal_spans": long_spans[:10],
        "note": (
            "已废除在现代 LLM 中基率≈0 的裸 [1+2]/[2+1] 判据假设；"
            "当前仅输出多音步复合名词超长堆叠(≥7σ)与中心语前置修饰跨度作为伴随探针 (β=0)，"
            "未经同题配对 5-Fold ΔAUC > +0.005 (p < 0.01) 验证前严禁混入轴B回归权重。"
        ),
    }


# =============================================================================
# Offline MRE Verification Utility (Paired 5-Fold ΔAUC Gate)
# =============================================================================
def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fit_l2_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 200, lr: float = 0.2) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        grad_w = (X.T @ err) / n + (l2 / n) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def verify_paired_delta_auc(
    base_X: np.ndarray,
    aug_X: np.ndarray,
    y: np.ndarray,
    pair_ids: np.ndarray,
    k_folds: int = 5,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """Paired 5-Fold Group CV gate: passes ONLY if ΔAUC > +0.005 and paired bootstrap p < 0.01."""
    uniq_pairs = np.unique(pair_ids)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq_pairs)
    folds = np.array_split(perm, k_folds)

    oof_base = np.zeros(len(y), dtype=np.float64)
    oof_aug = np.zeros(len(y), dtype=np.float64)
    for fold_pairs in folds:
        val_mask = np.isin(pair_ids, fold_pairs)
        tr_mask = ~val_mask
        for X_mat, oof in ((base_X, oof_base), (aug_X, oof_aug)):
            mu = np.mean(X_mat[tr_mask], axis=0)
            sd = np.maximum(np.std(X_mat[tr_mask], axis=0), 1e-6)
            X_tr = np.clip((X_mat[tr_mask] - mu) / sd, -3.2, 3.2)
            X_va = np.clip((X_mat[val_mask] - mu) / sd, -3.2, 3.2)
            w, b = _fit_l2_logreg(X_tr, y[tr_mask])
            oof[val_mask] = 1.0 / (1.0 + np.exp(-np.clip(X_va @ w + b, -30.0, 30.0)))

    auc_base = _roc_auc(y, oof_base)
    auc_aug = _roc_auc(y, oof_aug)
    delta_auc = auc_aug - auc_base

    # Paired bootstrap over pair_ids for p-value of H0: ΔAUC <= 0
    boot_deltas = np.zeros(n_boot, dtype=np.float64)
    pair_to_idx = {pid: np.where(pair_ids == pid)[0] for pid in uniq_pairs}
    for b_i in range(n_boot):
        sampled = rng.choice(uniq_pairs, size=len(uniq_pairs), replace=True)
        idx = np.concatenate([pair_to_idx[p] for p in sampled])
        boot_deltas[b_i] = _roc_auc(y[idx], oof_aug[idx]) - _roc_auc(y[idx], oof_base[idx])
    p_val = float(np.mean(boot_deltas <= 0.0))
    passed = bool(delta_auc > 0.005 and p_val < 0.01)
    return {
        "auc_base": round(auc_base, 4),
        "auc_aug": round(auc_aug, 4),
        "delta_auc": round(delta_auc, 4),
        "p_value": round(p_val, 4),
        "passed_gate": passed,
    }


# =============================================================================
# HTTP Middleware & Endpoints
# =============================================================================
@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        resp = web.Response(status=204)
    else:
        try:
            resp = await handler(request)
        except web.HTTPException as ex:
            resp = ex
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return resp


async def handle_health(request: web.Request) -> web.Response:
    bundle = load_bundle()
    return web.json_response({
        "status": "ok",
        "service": "tingfeng_v4_server",
        "version": "4.0",
        "capabilities": {
            "edge_tts": HAS_EDGE_TTS,
            "parselmouth": HAS_PARSELMOUTH,
            "stanza": HAS_STANZA,
            "pypinyin": HAS_PYPINYIN,
            "ffmpeg": HAS_FFMPEG,
            "numpy": True,
        },
        "bundle_syllables": len(bundle.get("AISHELL_SYL_SURP", {})),
        "bundle_pw_words": len(bundle.get("DISYLLABIC_PW_LIST", [])),
    })


async def handle_syntax_probe(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        text = str(payload.get("text", "")).strip()
        locked = payload.get("locked_terms") or []
        if not text:
            return web.json_response({"error": "文本不能为空"}, status=400)
        return web.json_response(run_syntax_probe(text, locked))
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_tts_pause_divergence(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        text = str(payload.get("text", "")).strip()[:260]
        voice = str(payload.get("voice", "zh-CN-XiaoxiaoNeural"))
        if not text:
            return web.json_response({"error": "文本不能为空"}, status=400)
        res = await compute_tts_pause_divergence(text, voice=voice)
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_dtw_residual(request: web.Request) -> web.Response:
    try:
        reader = await request.multipart()
        text = ""
        audio_bytes = b""
        filename = "recording.webm"
        voice = "zh-CN-XiaoxiaoNeural"
        async for part in reader:
            if part.name == "text":
                text = (await part.text()).strip()[:260]
            elif part.name == "voice":
                voice = (await part.text()).strip() or voice
            elif part.name == "audio":
                filename = part.filename or filename
                audio_bytes = await part.read()
        if not text or not audio_bytes:
            return web.json_response({"error": "请同时提供待测文本 (text) 与实录音频 (audio)"}, status=400)
        res = await compute_dtw_residual(text, audio_bytes, filename, voice=voice)
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_validate_theta(request: web.Request) -> web.Response:
    try:
        j = await request.json()
        ok_dims = (
            isinstance(j.get("means"), list)
            and isinstance(j.get("stds"), list)
            and isinstance(j.get("betas"), list)
            and len(j["means"]) == 12
            and len(j["stds"]) == 12
            and len(j["betas"]) == 12
        )
        paired = j.get("paired_protocol") is True
        return web.json_response({
            "valid": bool(ok_dims and paired),
            "reason": "符合同年代同题 1:1 配对协议" if (ok_dims and paired) else "缺少 paired_protocol=true 或维度不为 12",
        })
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def handle_audit_v5(request: web.Request) -> web.Response:
    if not HAS_V5_GATE or tg is None:
        return web.json_response({"error": "tingfeng_gate v6.0 未就绪"}, status=503)
    try:
        payload = await request.json()
        text = str(payload.get("text", ""))
        profile = str(payload.get("profile", "novel"))
        if profile not in tg.PROFILES:
            profile = "novel"
        locked_raw = payload.get("locked_terms", [])
        if isinstance(locked_raw, str):
            locked_terms = [x.strip() for x in re.split(r"[,，]", locked_raw) if x.strip()]
        elif isinstance(locked_raw, list):
            locked_terms = [str(x).strip() for x in locked_raw if str(x).strip()]
        else:
            locked_terms = []
        scale_mode = str(payload.get("scale_mode", "auto"))
        if scale_mode not in ("auto", "beat_only", "window_force"):
            scale_mode = "auto"
        engine = str(payload.get("engine", "fast"))
        if engine not in ("fast", "neural"):
            engine = "fast"
        suggest = bool(payload.get("suggest", True))
        include_tokens = bool(payload.get("include_tokens", False))
        theta_override = payload.get("theta_override")
        if theta_override is not None and not isinstance(theta_override, dict):
            theta_override = None
        author_profile = payload.get("author_profile")
        if author_profile is not None and not isinstance(author_profile, dict):
            author_profile = None
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            None,
            lambda: tg.audit_prosody(
                text,
                profile=profile,
                locked_terms=locked_terms,
                scale_mode=scale_mode,
                include_tokens=include_tokens,
                engine=engine,
                theta_override=theta_override,
                suggest_counterfactuals=suggest,
                author_profile=author_profile,
            ),
        )
        res["repair_prompt"] = tg.format_repair_prompt(res)
        res["markdown_report"] = tg.format_markdown(res, source_label="web-ui")
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_triage_comments(request: web.Request) -> web.Response:
    if not HAS_TRIAGE or tt is None:
        return web.json_response({"error": "tingfeng_triage 未就绪"}, status=503)
    try:
        payload = await request.json()
        mode = str(payload.get("mode", "timeline"))
        text = str(payload.get("text", "")).strip()
        posts = payload.get("posts")
        loop = asyncio.get_running_loop()
        if mode == "single" or (not posts and "\n" not in text):
            res = await loop.run_in_executor(None, lambda: tt.triage_single_comment(text))
        else:
            plist = posts if isinstance(posts, list) else [ln.strip() for ln in text.splitlines() if ln.strip()]
            res = await loop.run_in_executor(None, lambda: tt.triage_account_timeline([str(x) for x in plist]))
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_acoustic_pause(request: web.Request) -> web.Response:
    if not HAS_NEURAL or tn is None:
        return web.json_response({"error": "tingfeng_neural 未就绪"}, status=503)
    try:
        payload = await request.json()
        text = str(payload.get("text", "")).strip()
        voice = str(payload.get("voice", "zh-CN-XiaoxiaoNeural"))
        res = await tn.probe_acoustic_pause_alignment(text, voice=voice)
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_author_build(request: web.Request) -> web.Response:
    try:
        import tingfeng_author as ta  # type: ignore
        payload = await request.json()
        texts = payload.get("texts")
        if not isinstance(texts, list):
            raw = str(payload.get("raw", ""))
            texts = [x.strip() for x in re.split(r"\r?\n\s*={3,}\s*\r?\n", raw) if x.strip()]
        name = str(payload.get("author_name", "MyVoice")).strip() or "MyVoice"
        profile = str(payload.get("profile", "novel"))
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, lambda: ta.build_author_profile(texts, author_name=name, profile=profile))
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def handle_author_compare(request: web.Request) -> web.Response:
    try:
        import tingfeng_author as ta  # type: ignore
        payload = await request.json()
        text = str(payload.get("text", ""))
        ap = payload.get("author_profile")
        if not isinstance(ap, dict):
            return web.json_response({"error": "缺少 author_profile JSON 对象"}, status=400)
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, lambda: ta.compare_to_author(text, ap))
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def handle_rerank_v71(request: web.Request) -> web.Response:
    try:
        import tingfeng_v7_rewriter as trw  # type: ignore
        payload = await request.json()
        orig_text = str(payload.get("orig_text", ""))
        candidates = payload.get("candidates", [])
        if not isinstance(candidates, list) or not candidates:
            return web.json_response({"error": "candidates 必须为非空字符串列表"}, status=400)
        profile = str(payload.get("profile", "novel"))
        if profile not in tg.PROFILES:
            profile = "novel"
        locked_raw = payload.get("locked_terms", [])
        locked_terms = (
            [str(x).strip() for x in locked_raw if str(x).strip()]
            if isinstance(locked_raw, list)
            else [x.strip() for x in re.split(r"[,，]", str(locked_raw)) if x.strip()]
        )
        ap = payload.get("author_profile")
        if ap is not None and not isinstance(ap, dict):
            ap = None
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            None,
            lambda: trw.rerank_candidates_v71(
                orig_text, [str(c) for c in candidates], profile=profile, locked_terms=locked_terms, author_profile=ap
            ),
        )
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_index(request: web.Request) -> web.StreamResponse:
    idx_path = ROOT_DIR / "index.html"
    if not idx_path.exists():
        return web.Response(text="index.html not found", status=404)
    return web.FileResponse(idx_path)


def create_app() -> web.Application:
    app = web.Application(middlewares=[cors_middleware], client_max_size=30 * 1024 * 1024)
    app.router.add_get("/", handle_index)
    app.router.add_get("/health", handle_health)
    app.router.add_post("/api/audit-v5", handle_audit_v5)
    app.router.add_post("/api/audit-v6", handle_audit_v5)
    app.router.add_post("/api/audit-v7", handle_audit_v5)
    app.router.add_post("/api/author-profile/build", handle_author_build)
    app.router.add_post("/api/author-profile/compare", handle_author_compare)
    app.router.add_post("/api/rerank-v71", handle_rerank_v71)
    app.router.add_post("/api/triage-comments", handle_triage_comments)
    app.router.add_post("/api/acoustic-pause", handle_acoustic_pause)
    app.router.add_post("/api/syntax-probe", handle_syntax_probe)
    app.router.add_post("/api/tts-pause-divergence", handle_tts_pause_divergence)
    app.router.add_post("/api/dtw-residual", handle_dtw_residual)
    app.router.add_post("/api/validate-theta", handle_validate_theta)
    app.router.add_static("/", path=str(ROOT_DIR), show_index=False)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="听风 v4.0 本地伴随分析后端与 Web 服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="监听端口 (默认 8765)")
    args = parser.parse_args()

    bundle = load_bundle()
    print(f"[TingFeng v4.0] Root: {ROOT_DIR}")
    print(
        f"[TingFeng v4.0] Bundle loaded: {len(bundle.get('AISHELL_SYL_SURP', {}))} syllables, "
        f"{len(bundle.get('DISYLLABIC_PW_LIST', []))} PW words"
    )
    print(
        f"[TingFeng v4.0] Capabilities: edge_tts={HAS_EDGE_TTS}, ffmpeg={HAS_FFMPEG}, "
        f"parselmouth={HAS_PARSELMOUTH}, stanza={HAS_STANZA}, pypinyin={HAS_PYPINYIN}"
    )
    print(f"[TingFeng v4.0] Serving UI & API at http://{args.host}:{args.port}/")
    web.run_app(create_app(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
