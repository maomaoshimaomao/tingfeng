#!/usr/bin/env python3
"""Self-contained regression tests for TingFeng v6.0 (zero external private corpus required)."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tingfeng_gate as tg  # noqa: E402
import tingfeng_triage as tt  # noqa: E402
import tingfeng_neural as tn  # noqa: E402


class TestTingFengCore(unittest.TestCase):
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

    def test_heterotone_soft_in_novel_hard_in_speech_and_familiarity_discount(self) -> None:
        # High-surprisal rare collision: soft in silent novel, hard in broadcast speech
        txt_rare = "古刹废墟间留下奇技羁绊。"
        r_novel = tg.audit_prosody(txt_rare, profile="novel")
        r_speech = tg.audit_prosody(txt_rare, profile="speech")
        self.assertEqual(r_novel["hard_fail_count"], 0)
        self.assertTrue(any(x["code"] == "HETEROTONE_ADJ" for x in r_novel["soft_warnings"]))
        self.assertTrue(any(x["code"] == "HETEROTONE_ADJ" for x in r_speech["hard_fails"]))

        # High-familiarity everyday compound ("科技基金"): familiarity-discounted to soft even in speech
        r_fam = tg.audit_prosody("这家科技基金投了不少项目。", profile="speech")
        self.assertEqual(r_fam["hard_fail_count"], 0)
        fam_hits = [x for x in r_fam["soft_warnings"] if x["code"] == "HETEROTONE_ADJ"]
        self.assertTrue(fam_hits and fam_hits[0]["familiarity_discounted"])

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


class TestTingFengV6(unittest.TestCase):
    def test_surprisal_familiarity_discount_and_cog_load(self) -> None:
        # High-familiarity everyday phrase "现实世界" should be discounted relative to rare T4 collision
        r_fam = tg.audit_prosody("回到现实世界之后，他继续读书。", profile="speech")
        r_rare = tg.audit_prosody("众人立刻迅速彻底放弃对抗大帝。", profile="speech")
        self.assertGreater(r_rare["hard_fail_count"], 0)
        rare_load = r_rare["hard_fails"][0]["cog_load"]
        self.assertGreater(rare_load, 1.0)
        self.assertEqual(r_fam["hard_fail_count"], 0)

    def test_focus_prosody_tail_weak_and_gain(self) -> None:
        r = tg.audit_prosody("我们在复盘整个季度研发进度时，认真讨论了项目延期的情况。", profile="essay")
        self.assertIn("focus_gain", r)
        self.assertTrue(any(x["code"] == "TAIL_FOCUS_WEAK" for x in r["soft_warnings"]))

    def test_macro_prosodic_trajectory_flatline_vs_dynamic(self) -> None:
        # 6 identical-cadence paragraphs -> flatline
        flat_para = "清晨薄雾慢慢散开，河岸石桥格外安静，远山轮廓渐渐清楚，渡口老船微微晃动。"
        flat_txt = "\n".join([flat_para] * 6)
        r_flat = tg.audit_prosody(flat_txt, profile="novel", scale_mode="window_force")
        self.assertEqual(r_flat["trajectory"]["state"], "flatline")
        self.assertTrue(any(x["code"] == "MACRO_FLATLINE_TRAJECTORY" for x in r_flat["soft_warnings"]))

        # Varied cadence paragraphs -> dynamic
        dyn_txt = "\n".join([
            "门开了。风猛地灌进来，灯晃了一下，灭了。",
            "院子里那棵老槐树在雨后垂下沉甸甸的湿枝，沿着青石台阶一路滴水，把廊下的旧木凳浸得发暗。",
            "他停住脚。回头。廊柱后面空空荡荡，只有一只被风吹翻的竹筛滚过天井。",
            "等到天色彻底沉下去之后，街口卖豆腐的梆子才慢悠悠地敲了三声，听起来像从很远的老城墙外飘过来。",
            "别动。听见了吗？瓦片响了。",
        ])
        r_dyn = tg.audit_prosody(dyn_txt, profile="novel", scale_mode="window_force")
        self.assertEqual(r_dyn["trajectory"]["state"], "dynamic")

    def test_audiobook_and_cantonese_wu_profiles(self) -> None:
        r_ab = tg.audit_prosody("破旧木牌砰砰拍破皮包，四十三只石狮子在湿沙上嘶嘶发声。", profile="audiobook")
        codes_ab = {x["code"] for x in r_ab["hard_fails"] + r_ab["soft_warnings"]}
        self.assertIn("PLOSIVE_POP_CLUSTER", codes_ab)
        self.assertIn("FRICATIVE_HISS_CLUSTER", codes_ab)

        r_cw = tg.audit_prosody("这点儿小事儿别往心里去，大家一起聊聊天儿。", profile="cantonese_wu")
        codes_cw = {x["code"] for x in r_cw["hard_fails"] + r_cw["soft_warnings"]}
        self.assertIn("REGIONAL_ERHUA", codes_cw)

    def test_paired_theta_package_validation(self) -> None:
        bundle = tg._ensure_bundle()
        base = dict(bundle["PROSODIC_LR_MODEL"])

        # Reject unpaired, empty features, zero stds, missing cv_folds, contradictory cv_auc/delta_auc
        bad_cases = [
            {"paired_protocol": False, "intercept": 0.0, "features": base["features"], "means": base["means"], "stds": base["stds"], "betas": base["betas"], "cv_folds": 5, "baseline_auc": 0.70, "cv_auc": 0.72, "delta_auc": 0.02},
            {"paired_protocol": True, "intercept": 0.0, "features": [], "means": base["means"], "stds": base["stds"], "betas": base["betas"], "cv_folds": 5, "baseline_auc": 0.70, "cv_auc": 0.72, "delta_auc": 0.02},
            {"paired_protocol": True, "intercept": 0.0, "features": base["features"], "means": base["means"], "stds": [0.0] * 12, "betas": base["betas"], "cv_folds": 5, "baseline_auc": 0.70, "cv_auc": 0.72, "delta_auc": 0.02},
            {"paired_protocol": True, "intercept": 0.0, "features": base["features"], "means": base["means"], "stds": base["stds"], "betas": base["betas"], "cv_folds": 5, "baseline_auc": 0.70, "cv_auc": 0.70, "delta_auc": 0.0},
            {"paired_protocol": True, "intercept": 0.0, "features": base["features"], "means": base["means"], "stds": base["stds"], "betas": base["betas"], "cv_folds": 3, "baseline_auc": 0.70, "cv_auc": 0.72, "delta_auc": 0.02},
            {"paired_protocol": True, "intercept": 0.0, "features": base["features"], "means": base["means"], "stds": base["stds"], "betas": base["betas"], "cv_folds": 5, "baseline_auc": 0.70, "cv_auc": 0.0, "delta_auc": 0.01},
        ]
        for bad_pkg in bad_cases:
            ok, _ = tg.validate_theta_package(bad_pkg)
            self.assertFalse(ok)
            with self.assertRaises(ValueError):
                tg.audit_prosody("夜风吹过窗棂。", theta_override=bad_pkg)

        # Accept valid paired_protocol=True package with consistent baseline_auc/cv_auc/delta_auc
        good_pkg = dict(base)
        good_pkg.update({"paired_protocol": True, "cv_folds": 5, "baseline_auc": 0.707, "cv_auc": 0.719, "delta_auc": 0.012, "name": "Test-Paired-Theta"})
        ok2, _ = tg.validate_theta_package(good_pkg)
        self.assertTrue(ok2)
        r_ok = tg.audit_prosody("夜风吹过窗棂，灯火微微一晃。", theta_override=good_pkg)
        self.assertEqual(r_ok["theta_name"], "Test-Paired-Theta")
        self.assertGreater(r_ok["ci_half_width"], 0)

    def test_counterfactual_verified_suggestions_and_grammar_safety(self) -> None:
        txt = "众人立刻迅速彻底放弃对抗大帝。团队昨天进行了全面分析，不过是权宜之计而已。"
        r = tg.audit_prosody(txt, profile="novel", suggest_counterfactuals=True)
        t4_issues = [x for x in r["hard_fails"] if x["code"] == "TONE4_HAMMER"]
        self.assertTrue(t4_issues and t4_issues[0].get("suggestions"))
        self.assertLess(t4_issues[0]["suggestions"][0]["delta_load"], 0)
        self.assertTrue(t4_issues[0]["suggestions"][0]["verified"])

        # Safe deletion allowed for standalone trailing particle "而已"
        tail_ok = [x for x in r["soft_warnings"] if x["code"] == "TAIL_FOCUS_WEAK"]
        self.assertTrue(tail_ok and tail_ok[0].get("suggestions"))

        # P0-1 regression: NEVER blindly strip light verbs (作出/进行/予以) into verbless fragments!
        p01_sentences = [
            "他作出了一个艰难的决定。",
            "专家进行了深入的分析。",
            "他正在进行的研究还没有结束。",
            "法院作出了判决。",
            "警方对现场进行了一次检查。",
            "他对这个方案作出了明确的回应。",
        ]
        for sent in p01_sentences:
            r_p01 = tg.audit_prosody(sent, profile="novel", suggest_counterfactuals=True)
            for it in r_p01["hard_fails"] + r_p01["soft_warnings"]:
                self.assertFalse(it.get("suggestions"), f"Unexpected unsafe suggestion on '{sent}': {it}")

        # P0-4 regression: 《book titles》 and custom locked terms must NEVER emit lexical issues or suggestions
        r_lock1 = tg.audit_prosody("《作出决定》今年再版了。", profile="novel", suggest_counterfactuals=True)
        self.assertEqual(r_lock1["hard_fail_count"], 0)
        self.assertEqual(r_lock1["soft_warning_count"], 0)

        r_lock2 = tg.audit_prosody(
            "他作出了一个艰难的决定。",
            profile="novel",
            locked_terms=["作出了一个艰难的决定"],
            suggest_counterfactuals=True,
        )
        self.assertEqual(r_lock2["hard_fail_count"], 0)
        self.assertEqual(r_lock2["soft_warning_count"], 0)

    def test_p02_ai_attribution_links_window_warning_to_paragraphs(self) -> None:
        unit = "我们要持续优化服务流程，不断提升服务质量，切实增强服务意识，全面推动高质量发展。"
        txt = "\n".join([unit] * 55)
        r = tg.audit_prosody(txt, profile="novel", suggest_counterfactuals=True)
        self.assertGreaterEqual(r["ai_similarity"], 62)
        self.assertTrue(r["ai_attribution"]["top_drivers"])
        self.assertTrue(r["ai_attribution"]["paragraph_hotspots"])
        win_warns = [x for x in r["soft_warnings"] if x["code"] == "HIGH_AI_RHYTHM_WINDOW"]
        self.assertTrue(win_warns)
        self.assertGreater(win_warns[0]["para"], 0)
        self.assertTrue(win_warns[0].get("hotspot_paras"))

    def test_three_layer_comment_triage_and_timeline(self) -> None:
        # Short comment must be honestly declined as SHORT_UNCERTAIN
        r_short = tt.triage_single_comment("确实不错，顶一下楼主。")
        self.assertEqual(r_short["label"], "SHORT_UNCERTAIN")

        # E-commerce style rigid template comment
        r_tpl = tt.triage_single_comment(
            "宝贝收到质量很好，包装严实物流很快，做工精致颜色正宗，性价比高非常满意，"
            "卖家服务态度热情，下次还会继续回购，真心推荐大家下单，好评必须五星支持。"
        )
        self.assertEqual(r_tpl["label"], "TEMPLATE")

        # L2 account timeline catches persona-prompted short bot via cross-post anchor repetition
        bot_posts = [
            "银月老猫今天又在窗台发呆，你们打工人还在加班干嘛呢？",
            "银月老猫刚喝完半碗温奶，这群社畜怎么还不下班干嘛呢？",
            "银月老猫觉得今晚风挺凉快，各位熬夜党都醒着吗？",
            "银月老猫蹲在键盘上看着你们敲代码，你们今天摸鱼了吗干嘛呢？",
            "银月老猫表示这顿罐头还算凑合，大家晚饭吃啥了醒着吗？",
        ]
        tl = tt.triage_account_timeline(bot_posts)
        self.assertEqual(tl["account_verdict"], "LIKELY_AI_OR_PERSONA_BOT")
        self.assertGreaterEqual(tl["l2_cross_post"]["max_anchor_ratio"], 0.8)

    def test_neural_g2p_hook_and_clean_fallback(self) -> None:
        pys, backend = tn.neural_g2p_run("银行行长说这事行不行，音乐令人快乐。")
        self.assertEqual(len(pys), 18)
        self.assertTrue(pys[2].startswith("hang"))
        self.assertTrue(pys[12].startswith("yue"))
        self.assertTrue(pys[16].startswith("le"))
        self.assertIn(backend, ("g2pw-onnx", "pypinyin-fallback"))
        r = tg.audit_prosody("银行行长说这事行不行，音乐令人快乐。", profile="novel", engine="neural")
        self.assertEqual(r["engine"], "neural")
        self.assertIn(r["g2p_backend"], ("g2pw-onnx", "pypinyin-fallback"))


class TestTingFengV7(unittest.TestCase):
    def test_v7_decoupled_phon_only_punctuation_invariance(self) -> None:
        txt = "清晨薄雾散去，老人提着灯笼走出巷口，石阶上还留着昨夜细雨的湿痕，远处钟声缓缓传来。"
        no_punct = txt.replace("，", "").replace("。", "")
        r1 = tg.audit_prosody(txt, profile="novel", scale_mode="window_force")
        r2 = tg.audit_prosody(no_punct, profile="novel", scale_mode="window_force")
        self.assertIn("subscores", r1)
        self.assertLess(abs(r1["subscores"]["phon_only_logit"] - r2["subscores"]["phon_only_logit"]), 0.08)

    def test_v7_implicit_pph_without_punctuation(self) -> None:
        raw = "他把昨天从旧书摊上买回来的那本泛黄旧书轻轻放在了靠窗的木桌上然后转身倒了一杯温水"
        r = tg.audit_prosody(raw, profile="novel")
        imp = r["implicit_prosody"]
        self.assertGreaterEqual(imp["pph_count"], 4)
        self.assertGreater(imp["pph_mean"], 4.0)

    def test_v7_cross_para_dtw_isomorphism(self) -> None:
        iso_txt = "\n".join([
            "风停在门口，走廊里亮起昏黄的灯，他把那本沾满灰尘的旧笔记放回抽屉里，转身走向窗口。",
            "雨落在檐下，屋子里浮起潮湿的气，她将那封写满批注的来信折进牛皮袋里，顺手关了台灯。",
            "雾漫过院墙，石阶上积满湿冷的叶，我从那排积着薄灰的书架间抽出卷宗，低头翻到末页。",
            "夜沉入河面，桥墩旁飘过微弱的光，人影沿着那段空荡荡的碎石坡慢慢下行，消失在巷口。",
        ])
        r = tg.audit_prosody(iso_txt, profile="novel", scale_mode="window_force")
        self.assertTrue(r["rhythm_isomorphism"]["isomorphic_clusters"])
        self.assertTrue(any(x["code"] == "CROSS_PARA_RHYTHM_ISO" for x in r["soft_warnings"]))

    def test_v7_closure_simile_and_binary_antithesis(self) -> None:
        ai_like = "\n".join([
            "夕阳沉下去，天色像一块被水洗旧的绒布。",
            "雨滴敲打石阶，啪嗒啪嗒，像某种不肯结束的节拍。",
            "他站在门廊下，不是害怕，更像是一种不需要解释的迟疑。",
            "走廊灯光落在地板上，像是一枚被时间收拢的硬币。",
            "空气里浮起微尘，说不上难闻，但让人本能地放轻呼吸。",
        ])
        r = tg.audit_prosody(ai_like, profile="novel", scale_mode="window_force")
        codes = {x["code"] for x in r["soft_warnings"]}
        self.assertIn("AI_SIMILE_OVERCLOSURE", codes)
        self.assertIn("AI_BINARY_ANTITHESIS", codes)

    def test_v7_author_profile_build_and_compare(self) -> None:
        import tingfeng_author as ta  # noqa: E402

        p_a = "早晨出门的时候巷口还没多少人，早点摊支起蓝布棚子，油锅刚烧热就飘出一股葱花焦香。他顺手买了两个烧饼揣进怀里，踩着潮湿的石板路往车站走，沿途路过老邮局的红砖墙，墙根底下几只灰雀扑棱着翅膀飞上电线。"
        p_b = "车厢里人不多，靠窗的木椅子还有些凉。他把书包搁在膝盖上，听着报站器沙哑地念出一个个熟悉站名，顺便把昨晚没看完的那页笔记翻出来核对了两行数字，窗外电线杆一根接一根往后退去，阳光斜斜切过玻璃。"
        p_c = "中午下课铃响得比平时晚了半分钟，走廊里瞬间挤满端着饭盒往食堂冲的学生，脚步声杂乱地撞在白墙上。他没急着往前凑，先整理好桌角那叠草稿纸，才慢悠悠顺着楼梯扶手踱到一楼天井。"
        p_d = "傍晚回家的路灯刚亮起头几盏，修车铺门口堆着两只漏气的旧轮胎，老板正弯腰拿扳手拧车轴。街角小卖部的收音机里传出模糊的天气预报，说明天午后可能有阵雨，他低头紧了紧帆布鞋带继续往巷子深处走。"
        ref1 = "\n".join([p_a, p_b, p_c, p_d])
        ref2 = "\n".join([p_b, p_c, p_d, p_a])
        ref3 = "\n".join([p_c, p_d, p_a, p_b])

        ap = ta.build_author_profile([ref1, ref2, ref3], author_name="SyntheticAuthor")
        self.assertEqual(ap["schema"], "tingfeng_author_profile_v1")

        r_same = tg.audit_prosody(ref1, profile="novel", author_profile=ap)
        self.assertLessEqual(r_same["author_deviation"]["deviation_sigma"], 1.65)

        drifted = "\n".join([
            "暮色缓缓垂落，天幕像一块被岁月洗旧的深紫绒布，远处的灯火亮起来，像是某种不肯停歇的鼓点。他站在长街尽头，不是犹豫，更像是一种不需要解释的静默。",
            "晚风掠过檐角，落叶打着旋儿贴住石阶，像是一枚被夜色收拢的硬币。街道空荡荡的，说不上冷清，但让人本能地放轻了脚步，像一块移动的调色盘。",
            "橱窗玻璃映出模糊轮廓，像一层流动的玻璃罩住了整条小巷。时间仿佛在指尖缓慢凝固，不是遗憾，而是某种早已注定的回声，像三根被拧弯的软糖。",
        ])
        r_drift = tg.audit_prosody(drifted, profile="novel", author_profile=ap)
        self.assertGreater(r_drift["author_deviation"]["deviation_sigma"], 2.0)

    def test_v71_localization_and_safe_simile_trim(self) -> None:
        txt = "\n".join([
            "太阳沉到屋顶线以下，天色从橙红过渡成一层深紫，像一块被水洗旧了的绒布。",
            "雨滴顺着屋檐滴下来，砸在青石地面上，啪嗒啪嗒，像某种不肯结束的节拍。",
            "走廊灯光落在地板上，不是冷清，更像是一种不需要解释的迟疑。",
            "她的头发湿漉漉贴在脸颊两侧，像两条黑色的绶带。",
        ])
        r = tg.audit_prosody(txt, profile="novel", scale_mode="window_force", suggest_counterfactuals=True)
        self.assertTrue(r["rewrite_targets"])
        self.assertTrue(any(t["safe_local_edits"] for t in r["rewrite_targets"]))
        # Must attach verified trailing-simile trim to AI_SIMILE_OVERCLOSURE
        sim_issues = [x for x in r["soft_warnings"] if x["code"] == "AI_SIMILE_OVERCLOSURE"]
        self.assertTrue(sim_issues and sim_issues[0].get("suggestions"))
        self.assertEqual(sim_issues[0]["suggestions"][0]["replacement"], "")

    def test_v71_multiobj_reranker_4_hard_constraints_and_pareto(self) -> None:
        import tingfeng_v7_rewriter as trw  # noqa: E402

        orig = (
            "他在书桌前翻开《旧城纪事》，窗外太阳沉到屋顶线以下，天色从橙红过渡成一层深紫，像一块被水洗旧了的绒布。\n"
            "雨滴顺着屋檐落下来，砸在石板上啪嗒作响，像某种不肯结束的节拍。\n"
            "他站在廊下，不是害怕，更像是一种不需要解释的迟疑，手里还攥着那把老铜钥匙。"
        )
        # 6 adversarial candidates testing all 4 hard constraints + Pareto selection
        cand_break_lock = orig.replace("《旧城纪事》", "那本旧书")
        cand_truncate = "他在书桌前翻开《旧城纪事》，关上了灯。"
        cand_new_hard = orig.replace("雨滴顺着屋檐落下来", "众人立刻迅速彻底放弃对抗大帝")
        cand_bad_punct = orig.replace("绒布。", "绒布，。").replace("《旧城纪事》", "《旧城纪事》“")
        cand_surgical = (
            "他在书桌前翻开《旧城纪事》，窗外太阳沉到屋顶线以下，天色从橙红过渡成一层深紫，远处的楼影渐渐暗了。\n"
            "雨滴顺着屋檐落下来，砸在石板上啪嗒作响，水花溅湿了阶前的青苔。\n"
            "他站在廊下停了半秒，没急着推门进屋，手里还攥着那把老铜钥匙。"
        )
        cand_heavy_paraphrase = (
            "天快黑了，他回到屋里坐下，随手拿过桌上的《旧城纪事》翻了几页，外面云层颜色压得很低。\n"
            "檐角积水一滴一滴摔在青砖上，声音闷闷的，院子里早就安静下来了。\n"
            "他在门边站了一会儿没动，掌心还紧紧握着那把发凉的老铜钥匙。"
        )

        rr = trw.rerank_candidates_v71(
            orig,
            [cand_break_lock, cand_truncate, cand_new_hard, cand_bad_punct, cand_surgical, cand_heavy_paraphrase],
            profile="novel",
            locked_terms=["老铜钥匙"],
        )
        by_idx = {c["index"]: c for c in rr["candidates"]}
        # First 4 MUST be rejected as infeasible!
        self.assertFalse(by_idx[1]["feasible"])
        self.assertFalse(by_idx[2]["feasible"])
        self.assertFalse(by_idx[3]["feasible"])
        self.assertFalse(by_idx[4]["feasible"])
        # Last 2 MUST pass all 4 hard constraints!
        self.assertTrue(by_idx[5]["feasible"])
        self.assertTrue(by_idx[6]["feasible"])
        self.assertEqual(rr["feasible_count"], 2)
        # Cand 5 (minimal surgical edit) must win minimal_edit pick!
        self.assertEqual(rr["picks"]["minimal_edit"], 5)

        # If ALL candidates fail hard constraints -> honest diagnostic-only fallback
        rr_none = trw.rerank_candidates_v71(orig, [cand_break_lock, cand_truncate], profile="novel")
        self.assertEqual(rr_none["status"], "no_feasible_candidate")
        self.assertEqual(rr_none["feasible_count"], 0)

    def test_v72_round2_adversarial_p0_regressions(self) -> None:
        import tingfeng_v7_rewriter as trw  # noqa: E402

        # P0-1a: Deleting negation ("没有") must be rejected
        r_neg = trw.rerank_candidates_v71("他没有把钥匙交给小王。", ["他把钥匙交给小王。"], profile="novel")
        self.assertFalse(r_neg["candidates"][0]["feasible"])

        # P0-1b: Swapping subject & object ("小王救了小李" -> "小李救了小王") must be rejected
        r_swap = trw.rerank_candidates_v71("小王救了小李。", ["小李救了小王。"], profile="novel", locked_terms=["小王", "小李"])
        self.assertFalse(r_swap["candidates"][0]["feasible"])

        # P0-1c: Verbless truncation ("他一个艰难的决定。") must be rejected
        r_verb = trw.rerank_candidates_v71("天色已经很晚了，他作出了一个艰难的决定。", ["天色已经很晚了，他一个艰难的决定。"], profile="novel")
        self.assertFalse(r_verb["candidates"][0]["feasible"])

        # P0-1d: Reversed quote order (”我回来了。“) must be rejected
        r_qord = trw.rerank_candidates_v71("“我回来了。”", ["”我回来了。“"], profile="novel")
        self.assertFalse(r_qord["candidates"][0]["feasible"])

        # P0-2: Identity/clue/predicate "像是..." must NEVER trigger simile-trim suggestion
        clue_paras = [
            "在监控画面的最左边出现的那个人，像是失踪多年的哥哥。",
            "昏暗走廊的门口站着一个人，像是父亲。",
            "客厅冰冷的地板上有一摊液体，像是血。",
            "她低着头坐在长椅角落里，像是在哭。",
        ]
        for p in clue_paras:
            trims = trw.extract_rhetorical_simile_suggestions(p, [False] * len(p), [False] * len(p))
            self.assertEqual(trims, [], f"Unsafe simile trim on identity/clue sentence: {p}")

        # P0-3: Original x_0 competes on Pareto front -> strictly worse candidate MUST return KEEP_ORIGINAL!
        orig_clean = "他站在门口等了一会儿。母亲已经把饭菜端上了桌。父亲还在屋外等人。"
        worse_cand = "他站在门口等了一会儿，像是一场梦。母亲已经把饭菜端上了桌。父亲还在屋外等人。"
        r_keep = trw.rerank_candidates_v71(orig_clean, [worse_cand], profile="novel")
        self.assertEqual(r_keep["verdict"], "KEEP_ORIGINAL")
        self.assertTrue(r_keep["keep_original_recommended"])
        self.assertTrue(all(v is None for v in r_keep["picks"].values()))

        # P0-4: True bit-for-bit punctuation invariance on sandhi boundary stress test!
        s_with = "\n".join(["你好，我想问个问题。"] * 40)
        s_without = "\n".join(["你好我想问个问题。"] * 40)
        r_w = tg.audit_prosody(s_with, profile="novel")
        r_wo = tg.audit_prosody(s_without, profile="novel")
        self.assertEqual(r_w["subscores"]["phon_only_similarity"], r_wo["subscores"]["phon_only_similarity"])
        self.assertEqual(r_w["subscores"]["phon_only_logit"], r_wo["subscores"]["phon_only_logit"])

        # P0-5: Relocated hard fail (fixes old T4 hammer while introducing a DIFFERENT T4 hammer) must be rejected!
        r_reloc = trw.rerank_candidates_v71(
            "他立刻放弃对抗。母亲决定马上放弃上诉。",
            ["他马上放弃对抗。母亲决定立刻放弃上诉。"],
            profile="speech",
        )
        self.assertFalse(r_reloc["candidates"][0]["feasible"])

        # Engineering Fix 1: Splitting consecutive 18-char sentences across newlines cannot bypass MACRO_LONG_SUFFOCATION!
        nl_txt = "\n".join(["晚上九点父亲终于提着两袋苹果回到了家。"] * 90)
        r_nl = tg.audit_prosody(nl_txt, profile="novel")
        self.assertTrue(any(x["code"] == "MACRO_LONG_SUFFOCATION" for x in r_nl["hard_fails"]))


if __name__ == "__main__":
    unittest.main()
