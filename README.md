# 听风 (TingFeng) v6.1 — 中文声韵与默读韵律诊断台 / 轻量机械门禁

**听风 (TingFeng) v6.1** 是一套零 LLM、毫秒级（~54 ms / 千字）、基于实验语音学与心理语言学实证数据的中文声韵与默读节奏审校系统，提供 **Python CLI / 模块门禁**、**反事实最小替换搜索**、**可选 g2pW 神经多音字钩子 & 声学停顿探针**、**三层评论/时间线边界筛查** 与 **本地单源 Web 诊断台（结果 → 诊断 → 怎么修）**。

---

## v6.1 核心理论与实证放行项

1. **Aylett & Turk 流畅信号耦合模型（Surprisal-Weighted Cognitive Load）**：
   - 将冲突检测从“二值阶梯阈值”升级为信息量加权认知负荷 `cog_load`：依据 AISHELL-3 音节信息量与高频搭配熟识度自动折减常见日常词（如「科技基金」「现实世界」自动降软免误杀），同时放大生僻硬凑冲突的优先级排序，无需手写窄口径特例白名单。
2. **句尾卸力虚壳检测 (`TAIL_FOCUS_WEAK`)**：
   - 精准定位以空洞虚壳收尾、默读卸力发飘的句尾（如「……的情况 / 方面 / 之一 / 而已」）；纯文学名家误报率仅 `0.11 次/千字`，现代网文命中 `0.92 次/千字`（`8.4×` 分离）。注：句尾 2 字音节惊异差 `ΔS` 经实证发现 AI/译作反高于名家（书面罕见抽象名词收尾），已如实降级为**中性遥测**，不作好坏评判。
3. **篇章宏观韵律动力学（Macro-Prosodic Trajectory）**：
   - 沿段落序列追踪句均长度标准差与峰谷极差（`len_std < 1.15 且 delta < 3.5`），经 11 部出版名著实证零误报（`0/11`），精准识别缺乏快慢起伏的「通篇匀速履带」`MACRO_FLATLINE_TRAJECTORY`。
4. **6 档文体与声场自适应（含配音棚与粤/吴语区）**：
   - `novel`（现代白话小说双轨）、`xianxia`（仙侠/古风/文白双轨）、`speech`（口播/演讲）、`essay`（评论/长文）、`audiobook`（有声书/配音棚：新增爆破音喷麦 `PLOSIVE_POP_CLUSTER` 与齿擦音嘶声 `FRICATIVE_HISS_CLUSTER` 检测）、`cantonese_wu`（粤/吴语区语感：启用南方语气词保护与北方儿化音提示 `REGIONAL_ERHUA`）。
5. **反事实最小替换候选引擎（`tingfeng_counterfactual.py`）**：
   - 对高优先冲突生成语法安全的 1 处最小微调候选（同调错开、纯形式动词「进行/予以/作出」剥壳、独立虚尾词「而已/罢了」删除、完整双字连词处补逗号气口），并在内存中调用主引擎真实重算验算，**仅返回零新增硬伤且 `Δ负荷 < 0` 的候选**；Web UI 支持一键点击替换并即时复验。
6. **可选外部神经 G2P 钩子与声学停顿探针（`tingfeng_neural.py`）**：
   - 默认 `--engine fast` 零重依赖（~54 ms / 千字）；启用 `--engine neural` 时支持外部预装的 `g2pW ONNX` 钩子并无缝回退 `pypinyin`（已按 50 句独立实测移除准确率反降的 `g2pM`）。
   - 提供严格 `β=0` 的 `edge-tts`（显式 `boundary="WordBoundary"`）句内隐性 `#2 PPh` 声学停顿探针（`/api/acoustic-pause`，阈值 `>=85ms`），仅作气口可视化参考，绝不反向污染 Axis A/B 分数。
7. **可插拔同题配对 `θ_genre` 参数包校验（`--theta-json`）**：
   - 严守双轴正交纪律（Axis A ⊥ Axis B），支持按垂类加载 12 维 Axis B 回归参数包，机械强制校验 `paired_protocol == true` 与 12 维特征名严格对齐，且要求 5-Fold 实测 `ΔAUC > +0.005` 才准入（非配对评论数据重训实测 `ΔAUC = -0.0187`，已严格拒绝打包伪参数包）。
8. **独立三层评论/时间线来源边界筛查（`tingfeng_triage.py`）**：
   - 架构严格独立于 Axis A/B 主核，经实测帕累托校准并诚实标定边界：
     - **L0 单条韵律三象限**：电商/水军短等长模板 (`TEMPLATE`)、书面分析型长评 (`AI_ANALYTICAL`，技术长评误报压至 `5.0%`、AI 长评召回 `78.6%`)、自然人话 (`HUMAN`)、以及 `<55` 字诚实拒判 (`SHORT_UNCERTAIN`)；
     - **L1 修辞骨骼与标点洁癖探针**：识别对称二元对立与工整列举骨骼 (`AI_PERSONA_HINT`)；
     - **L2 账号级跨帖时间线聚合**：识别经黑话/短句/去标点对抗调教的人格型 Bot 的跨帖人设锚词高频复读率与固定结尾互动钩子率。

---

## 核心设计原则（零分词依赖底盘）

1. **Tokenizer-Invariant Core**：不依赖静态分词器，所有核心规则均建立在纯字音、真 IPA 元音韵核（严格拆分 `[ɿ]` / `[ʅ]` / `[i]`）、纯标点气口、封闭类虚词与信息量分布之上。
2. **双轴严格正交（Axis A ⊥ Axis B）**：Axis A 衡量顺口度（`0–100`），Axis B 衡量 AI 节律后验（`%`，基于 AISHELL-3 词表与 HC3 同题配对 12 维模型 `N=4,000, AUC=0.7072` + 经验贝叶斯收缩）。
3. **引号内外双轨分流 + 多尺度统计门禁**：自动隔离叙述轨与对白轨；`<1,500` 字仅拦局部硬伤，`≥1,500` 字同步激活篇章窗口统计与宏观轨迹检测。

---

## 规则一览（`novel` 默认档 + 扩展档位）

| 级别 | 规则代码 | 作用范围 | 触发条件 |
|---|---|---|---|
| **硬伤 (Hard)** | `BREATH_EXTREME` | 局部 | 无标点气口超限（叙述 `>28` 字 / 对白 `>26` 字） |
| **硬伤 (Hard)** | `LEFT_BRANCH_MODIFIER` | 局部 | 剥离前导介代词并按 `、` 分块后，最长连续前置“的”定语 `≥19` 字（`≥14` 字为软提示） |
| **硬伤 (Hard)** | `TONE4_HAMMER` / `TONE3_RIGHT_JAM` | 局部 | 极端同调拥堵：连续 `≥6` 去声（实字 `≥5`）或连续 `≥5` 上声（实字 `≥4`），高熟识度常规搭配自动折减降软 |
| **硬伤 (Hard)** | `MACRO_LONG_SUFFOCATION` | 窗口 (`≥1500`字) | 连续 `≥3` 个 `≥18` 字长分句无短句泄压 |
| **软提示 (Soft)** | `HETEROTONE_ADJ` | 局部 | 相邻异字同音异调（默读档软提示；`speech` 档高惊异度升为硬伤，高频熟语自动折减为软提示） |
| **软提示 (Soft)** | `TAIL_FOCUS_WEAK` | 局部 | 分句尾以空洞低信息量虚壳（如「……的情况/方面/之一/而已」）卸力收尾 |
| **软提示 (Soft)** | `ASSONANCE_IPA_CLUSTER` | 局部 | 连续 `≥4` 异字共享同一真 IPA 韵母 |
| **软提示 (Soft)** | `TONAL_MONOTONY` | 局部 | 连续 `≥9` 全平/全仄声调死水，或连续 `≥5` 非叠词一声高平调 |
| **软提示 (Soft)** | `TONGUE_TWISTER` | 局部（对白/口播） | 6 字窗内平翘舌密集折返 `≥2` 次 |
| **软提示 (Soft)** | `PLOSIVE_POP_CLUSTER` / `FRICATIVE_HISS_CLUSTER` | 局部（`audiobook`） | 录音棚爆破音密集喷麦 / 高频齿擦音嘶声堆积 |
| **软提示 (Soft)** | `REGIONAL_ERHUA` | 局部（`cantonese_wu`） | 北方儿化词在粤/吴语区受众中的异质感提示 |
| **软提示 (Soft)** | `MACRO_FLATLINE_TRAJECTORY` / `FINAL_TONE_REP` / `METRONOME` | 窗口 (`≥1500`字) | 篇章段间波形呈匀速直线 / 连续同调收尾 / 连续等长排比 |

> 所有《书名/术语》自动锁定免报；支持 `--locked` 或 `--project-json` 传入自定义白名单。

---

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 启动本地 Web 诊断台（单源 Python v6.0 内核）
```bash
python tingfeng_v4_server.py --host 127.0.0.1 --port 8765
```
浏览器打开 `http://127.0.0.1:8765/`，支持：
- 5 档模式快速切换 + **神经 G2P** 开关 + **篇章节奏波形 & 句尾焦点增益条**；
- **修改清单**内嵌**反事实已验算替换按钮**（一键点选直接替换原文并重新验算）；
- 独立 **「评论三层筛查 (L0/L1/L2)」** 标签页，批量粘贴单账号历史评论即可查看跨帖人设锚词复读与象限分布。

### 3. CLI 命令行与自动化门禁
```bash
# 基础审校 + 反事实最小替换建议（有硬伤时返回退出码 1）
python tingfeng_gate.py chapter01.md --profile novel --suggest --format md

# 启用神经 G2P + 配音棚档位 + 输出 JSON
python tingfeng_gate.py script.txt --profile audiobook --engine neural --suggest --format json

# 加载通过 paired_protocol=true 校验的垂类 θ_genre 参数包
python tingfeng_gate.py chapter01.md --profile novel --theta-json my_paired_theta.json --format json

# 直接生成最小侵入返修 Prompt
python tingfeng_gate.py chapter01.md --profile novel --suggest --format prompt

# 独立三层评论/账号时间线筛查
python tingfeng_triage.py comments.txt --mode timeline
```

### 4. 运行单元测试
```bash
python -m unittest discover -s tests -v
```

---

## 实证校准与严格门禁记录

- **中立现代文学基准复验（v6.1）**：在 11 部公开简体现代中文作品（含 5 位纯文学名家、2 部类型经典、4 部现代长篇，共 `77,559` 汉字）与 2 部译作对照组（`15,043` 汉字）上：
  - 纯文学名家硬伤基线：**0.74 次/千字**（`54.7 ms / 千字`，`TAIL_FOCUS_WEAK` 仅 `0.11/1k`，宏观轨迹 `11/11 dynamic` 零误报）；
  - 译作翻译腔对照组：**6.38 次/千字**（分离度 **8.6×**）。
- **经实证证伪并主动淘汰/降级的内容（绝不保留无效装饰）**：
  - ❌ **淘汰 `g2pM`（1.7 MB Bi-LSTM）**：在 50 句独立多音字评测集上，词典锚定 `g2pM` 准确率仅 `64.0%`，低于原生 `pypinyin` 的 `70.0%` 且慢 `5.5×`，已彻底移除；
  - ❌ **降级 `focus_gain`（句尾 2 字惊异差）**：实测 AI 长评（`+0.541`）与译作（`+0.530`）反而高于名家（`+0.320`）与真人长评（`+0.240`，反向 `AUC=0.3536`），已如实降为中性遥测，仅保留有效的 `TAIL_FOCUS_WEAK`；
  - ❌ **拒绝打包非配对评论 `θ_genre`**：在非同题配对评论数据上 5-Fold CV 重训后 `ΔAUC = -0.0187 < +0.005`，按铁律拒绝放行，维持 HC3 同题配对默认 `θ`。
- **关于短评与对抗式 AI 伪装的诚实边界**：
  - L0 单条韵律对电商/水军模板长评（`AUC ≈ 0.89`）与常规分析型 AI 长评（帕累托校准后技术长评误报 `5.0%`、AI 长评召回 `78.6%`）具稳定排序能力；
  - **严格拒绝单靠音系裁定 `<55` 字口语短评**（实测自由度不足 `AUC ≈ 0.52`，输出 `SHORT_UNCERTAIN`）；
  - 对专门经社区黑话/短句/去标点对抗调教的人格型 Bot，单条音系无法区分，必须依赖 `tingfeng_triage.py` 的 **L1 修辞骨骼 + L2 跨帖账号时间线复读率**综合研判，且所有筛查结果仅供排序与人工复核，不可作为绝对定罪依据。

---

## 目录结构

```text
.
├── tingfeng_gate.py           # v6.0 单源音系与默读韵律主引擎（CLI + Python 模块）
├── tingfeng_counterfactual.py # 反事实最小替换候选搜索与内存重算验证引擎
├── tingfeng_triage.py         # 独立三层评论/账号时间线来源边界诊断（L0/L1/L2）
├── tingfeng_neural.py         # 可选神经多音字 G2P（g2pW / 词典锚定 g2pM）与声学停顿探针
├── tingfeng_v4_server.py      # aiohttp 本地服务端（托管 UI + /api/audit-v6 /triage /acoustic-pause）
├── index.html                 # 本地 Web 诊断台（6 档位 + 波形条 + 反事实一键替换 + 评论三层筛查）
├── tingfeng_v4_engine.js      # 前端交互、高亮、红绿 Diff 与离线回退引擎
├── aishell_hc3_bundle.json    # AISHELL-3 + HC3 实测声韵词表与回归参数（Python）
├── aishell_hc3_bundle.js      # 同源词表与回归参数（浏览器端）
├── tests/test_tingfeng.py     # 16 项自包含单元测试套件
├── requirements.txt
└── LICENSE                    # MIT
```

## License

MIT License
