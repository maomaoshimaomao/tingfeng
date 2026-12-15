#!/usr/bin/env python3
"""Self-contained regression tests for TingFeng v5.1 (zero external private corpus required)."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tingfeng_gate as tg  # noqa: E402


class TestTingFengV51(unittest.TestCase):
    def test_context_anchored_particles(self) -> None:
        # "拿了解药" keeps aspectual neutral 了 (le0)
        r1 = tg.audit_prosody("他拿了解药。", profile="novel", include_tokens=True)
        toks1 = r1["paragraphs"][0]["tokens"]
        self.assertEqual(r1["hard_fail_count"], 0)
        self.assertTrue(any(t["c"] == "了" and t["tn"] == 0 for t in toks1))

        # "了解其他人的着装" keeps lexical 了 (liao3->2) and 着 (zhuo2)
        r2 = tg.audit_prosody("他了解其他人的着装。", profile="novel", include_tokens=True)
        toks2 = r2["paragraphs"][0]["tokens"]
        self.assertEqual(r2["hard_fail_count"], 0)
        self.assertTrue(any(t["c"] == "了" and t["lt"] == 3 for t in toks2))
        self.assertTrue(any(t["c"] == "着" and t["tn"] == 2 for t in toks2))

    def test_adverbial_di_and_locative_li_no_false_alarm(self) -> None:
        r = tg.audit_prosody("他猛地低下头，左眼里泛起微光，老人坐在炕上睡觉。", profile="novel")
        self.assertEqual(r["hard_fail_count"], 0)

    def test_title_auto_lock(self) -> None:
        r = tg.audit_prosody("他翻开《青冥吐纳导引诀》，一页页细读。", profile="novel")
        self.assertEqual(r["hard_fail_count"], 0)

    def test_dual_track_breath_and_dialogue_soft_twister(self) -> None:
        txt = "他沉声道：“依我看按旧例这批账册尚难定论只怕还需核对底根。”"
        r = tg.audit_prosody(txt, profile="novel")
        # 22-char analytical dialogue stays soft (<26 hard cap)
        self.assertFalse(any(x["code"] == "BREATH_EXTREME" for x in r["hard_fails"]))
        self.assertTrue(any(x["code"] == "BREATH_LONG" and x["track"] == "dialogue" for x in r["soft_warnings"]))

    def test_heterotone_soft_in_novel_hard_in_speech(self) -> None:
        txt = "这家科技基金投了不少项目。"
        r_novel = tg.audit_prosody(txt, profile="novel")
        r_speech = tg.audit_prosody(txt, profile="speech")
        self.assertEqual(r_novel["hard_fail_count"], 0)
        self.assertTrue(any(x["code"] == "HETEROTONE_ADJ" for x in r_novel["soft_warnings"]))
        self.assertTrue(any(x["code"] == "HETEROTONE_ADJ" for x in r_speech["hard_fails"]))

    def test_left_branch_modifier_chunked_vs_unchunked(self) -> None:
        # Cleanly chunked by '、' -> no false alarm
        r_ok = tg.audit_prosody("在这三百石柱矗立、刚落过细雨的旧庭院，脚步声格外清脆。", profile="novel")
        self.assertFalse(any(x["code"] == "LEFT_BRANCH_MODIFIER" for x in r_ok["hard_fails"] + r_ok["soft_warnings"]))

        # Long unchunked translationese modifier (>=19 Hanzi before '的') -> hard fail
        r_bad = tg.audit_prosody("那个在漆黑冬夜里一直沿着荒废运河石阶缓慢艰难独行的穿灰袍老者停住脚步。", profile="novel")
        self.assertTrue(any(x["code"] == "LEFT_BRANCH_MODIFIER" for x in r_bad["hard_fails"]))

    def test_extreme_tone4_hammer_and_monotony(self) -> None:
        r = tg.audit_prosody("众人立刻迅速彻底放弃对抗大帝。", profile="novel")
        self.assertTrue(any(x["code"] == "TONE4_HAMMER" for x in r["hard_fails"]))

    def test_multiscale_window_gate(self) -> None:
        short_r = tg.audit_prosody("夜风吹过窗棂。灯火轻轻晃动。", profile="novel", scale_mode="auto")
        self.assertFalse(short_r["scale_gate"]["window_active"])
        force_r = tg.audit_prosody("夜风吹过窗棂。灯火轻轻晃动。", profile="novel", scale_mode="window_force")
        self.assertTrue(force_r["scale_gate"]["window_active"])


if __name__ == "__main__":
    unittest.main()
