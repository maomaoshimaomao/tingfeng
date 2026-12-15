# 听风 (TingFeng) v5.1 — 中文声韵与默读韵律诊断台 / 轻量机械门禁

**听风 (TingFeng)** 是一套零 LLM、毫秒级（~54 ms / 千字）、基于实验语音学与心理语言学实证数据的中文声韵与默读节奏审校工具，提供 **Python CLI / 模块门禁** 与 **本地单源 Web 诊断台（结果 → 诊断 → 怎么修）**。

---

## 核心设计原则

1. **零分词依赖、反局部雕花（Tokenizer-Invariant Core）**：
   - 不依赖静态词典分词器，不堆砌题材专名补丁；所有诊断规则均建立在**纯字音、真 IPA 元音韵核、纯标点气口与封闭类虚词**之上，避免半截切词带来的高频误报。
2. **双轴严格正交（Axis A ⊥ Axis B）**：
   - **Axis A（生理/默读顺口度 `0–100`）**：衡量憋气、极端同调拥堵、左分支定语回视负荷、对白绕口令等；顺口度低不代表是 AI。
   - **Axis B（AI 节律后验概率 `%`）**：复用 AISHELL-3 全量实测词表（1,672 音节 surprisal、1,500 韵律词、601 口语多音二元组、36 向 OCP 避同位表、5×5 声调转移矩阵）与 HC3 同题配对 12 维逻辑回归（`N=4,000, AUC=0.7072`）+ Haldane / 经验贝叶斯小样本收缩。严禁将平翘舌、叠韵等音段指标混入 Axis B。
3. **引号内外双轨分流（Narration vs. Dialogue Dual-Track）**：
   - 自动分离引号外**叙述轨**与引号内**对白轨**：叙述轨气口软/硬上限 `20 / 28` 字、免除口语平翘舌告警；对白轨气口 `16 / 26` 字（兼容审慎分析型长对白）并启用口语平翘舌软检。
4. **多尺度统计门禁（Multi-Scale Gate）**：
   - `< 1,500` 字单节：仅对局部客观硬伤拦门，篇章级分布指标降为软遥测，防止小样本波动误杀。
   - `≥ 1,500` 字整章/滑动窗口：同步激活连续长句窒息、连续同调收尾、等长排比与整窗 Axis B 告警。
5. **真 IPA 舌尖/齐齿元音拆分**：
   - 修正汉语拼音字母 `i` 的三元音混并，严格区分舌尖前 `[ɿ]`（`z/c/s`）、舌尖后 `[ʅ]`（`zh/ch/sh/r`）与齐齿呼 `[i]`，准确识别真四连同韵母叠韵。

---

## 规则一览（`novel` 默认档）

| 级别 | 规则代码 | 作用范围 | 触发条件 |
|---|---|---|---|
| **硬伤 (Hard)** | `BREATH_EXTREME` | 局部 | 无标点气口超限（叙述 `>28` 字 / 对白 `>26` 字） |
| **硬伤 (Hard)** | `LEFT_BRANCH_MODIFIER` | 局部 | 剥离前导介代词并按 `、` 分块后，最长连续前置“的”定语 `≥19` 字（`≥14` 字为软提示） |
| **硬伤 (Hard)** | `TONE4_HAMMER` / `TONE3_RIGHT_JAM` | 局部 | 极端同调拥堵：连续 `≥6` 去声（实字 `≥5`）或连续 `≥5` 上声（实字 `≥4`） |
| **硬伤 (Hard)** | `MACRO_LONG_SUFFOCATION` | 窗口 (`≥1500`字) | 连续 `≥3` 个 `≥18` 字长分句无短句泄压（`≥16` 字为软提示） |
| **软提示 (Soft)** | `HETEROTONE_ADJ` | 局部 | 相邻异字同音异调（默读档仅软提示；`speech` 口播档升为硬伤） |
| **软提示 (Soft)** | `ASSONANCE_IPA_CLUSTER` | 局部 | 连续 `≥4` 异字共享同一真 IPA 韵母 |
| **软提示 (Soft)** | `TONAL_MONOTONY` | 局部 | 连续 `≥9` 全平/全仄声调死水，或连续 `≥5` 非叠词一声高平调 |
| **软提示 (Soft)** | `TONGUE_TWISTER` | 局部（仅对白/口播） | 6 字窗内平翘舌密集折返 `≥2` 次 |
| **软提示 (Soft)** | `FINAL_TONE_REP` / `METRONOME` | 窗口 (`≥1500`字) | 连续 `≥4` 分句同调收尾（去声 `≥5`）；连续 `≥4` 句等长排比 |

> 所有《书名/术语》自动锁定免报；支持 `--locked` 或 `--project-json` 传入自定义白名单。

---

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 启动本地 Web 诊断台（单源 Python v5.1 内核）
```bash
python tingfeng_v4_server.py --host 127.0.0.1 --port 8765
```
浏览器打开 `http://127.0.0.1:8765/`，粘贴文本即可实时查看 **结果 → 诊断（含叙述轨/对白轨与硬伤/软提示分级）→ 一键生成修改指令与红绿 Diff 验算**。

### 3. CLI 命令行与自动化门禁
```bash
# 输出 Markdown 审校报告（有硬伤时返回退出码 1）
python tingfeng_gate.py chapter01.md --profile novel --format md

# 输出 JSON 供上游流水线集成
python tingfeng_gate.py chapter01.md --profile xianxia --locked "主角名,专有名词" --format json

# 直接生成最小侵入返修 Prompt
python tingfeng_gate.py chapter01.md --profile novel --format prompt
```

### 4. 运行单元测试
```bash
python -m unittest discover -s tests -v
```

---

## 实证校准与诚实边界

- **中立现代文学基准复验**：在 11 部公开简体现代中文作品（含纯文学名家、类型经典与现代长篇，共 ~7.7 万汉字）与 2 部译作对照组（~1.5 万汉字）上，5 位纯文学名家硬伤基线压至 **0.75 次/千字**，译作翻译腔对照组为 **6.39 次/千字**（分离度 **8.5×**）。
- **关于短评与对抗式 AI 伪装的诚实边界**：
  - Axis B 在未伪装的长文本与电商/水军模板评论上具有稳定区分度（模板 vs 真人长评 `AUC ≈ 0.89`，分析型长评 AI vs 真人长评 `AUC ≈ 0.73`）；
  - **不适用于 `<60` 字的口语短评**（统计自由度不足，`AUC ≈ 0.52`），也**无法单靠单条音系识别专门经贴吧黑话/去标点/短句对抗调教的 AI Bot**（此类场景需结合跨帖账号级复读与修辞骨骼信号）。

---

## 目录结构

```text
.
├── tingfeng_gate.py          # v5.1 单源音系与默读韵律引擎（CLI + Python 模块）
├── tingfeng_v4_server.py     # aiohttp 本地服务端（托管 UI + /api/audit-v5 单源接口）
├── index.html                # 本地 Web 诊断台（结果 → 诊断 → 怎么修）
├── tingfeng_v4_engine.js     # 前端交互、高亮、红绿 Diff 与离线回退引擎
├── aishell_hc3_bundle.json   # AISHELL-3 + HC3 实测声韵词表与回归参数（Python）
├── aishell_hc3_bundle.js     # 同源词表与回归参数（浏览器端）
├── tests/test_tingfeng.py    # 单元测试套件
├── requirements.txt
└── LICENSE                   # MIT
```

## License

MIT License
