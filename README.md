# 听风 (TingFeng) v6.2 — 中文声韵与默读韵律诊断台 / 轻量机械门禁

**听风 (TingFeng) v6.2** 是一套零 LLM、毫秒级（~54 ms / 千字）、基于实验语音学与心理语言学实证数据的中文声韵与默读节奏审校系统，提供 **Python CLI / 模块门禁**、**Axis B 可解释特征与段落归因**、**语法安全反事实替换**、**可选 g2pW 神经多音字钩子 & 声学停顿探针**、**三层评论/时间线边界筛查** 与 **本地单源 Web 诊断台（结果 → 诊断 → 怎么修）**。

---

## v6.2 安全修复与核心能力

1. **全链路锁定保护 + 前端精确偏移替换（P0-4）**：
   - 在 `add_issue()` 层统一拦截命中《书名》或自定义 `--locked` 锁定区的词级/音系告警，杜绝锁定穿透；
   - 前端一键替换改用原文绝对偏移 `(absStart, absEnd)` + 文本版本号 + 原片段校验 + 锁定区二次拦截，杜绝误改全文首个同名片段。
2. **语法安全反事实替换（P0-1）**：
   - 取消对「进行 / 予以 / 作出」等形式动词的正则盲删（避免把「作出了一个艰难的决定」删成无谓语病句）；仅保留经语法安全约束的音系词项替换，并增加防 AI 节律相似度劣化约束。
3. **Axis B 可解释归因贯通（P0-2）**：
   - 将全篇 `AI 节律相似度` 按 12 维线性逻辑回归精确分解为 `ai_attribution.top_drivers`（主推手特征与 logit 贡献）与 `ai_attribution.paragraph_hotspots`（具体优先排查段落与改法），让 `HIGH_AI_RHYTHM_WINDOW` 直接指向具体段落而非停在 `para=0`。
4. **严格的 `θ_genre` 参数包校验与诚实表述（P0-5）**：
   - `validate_theta_package()` 机械强制校验 `paired_protocol == true`、12 维 `features` 严格顺序一致、`stds > 1e-6`（防除零）、`cv_folds >= 5` 及 `delta_auc >= 0.005`；
   - 修正 `ci_half_width` 不再在大样本下伪归零，并统一正名为**「AI 节律相似度」**（非已校准后验概率）。
5. **Aylett & Turk 熟识度加权 (`cog_load`) + 句尾虚壳 (`TAIL_FOCUS_WEAK`) + 宏观波形 (`MACRO_FLATLINE_TRAJECTORY`) + 6 档声场 + 可选 `edge-tts` WordBoundary `#2 PPh` 探针 + 独立三层评论筛查 (`tingfeng_triage.py`)**。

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

## 实证校准与消融实验记录（v6.2 / v6.3 实测）

- **中立现代文学基准复验**：在 11 部公开简体现代中文作品（`77,559` 字）与 2 部译作对照组（`15,043` 字）上，纯文学名家硬伤基线 **`0.74 次/千字`**（`54.7 ms/千字`，宏观轨迹 `11/11 dynamic` 零误报），译作对照组 **`6.38 次/千字`**（分离度 **8.6×**）。
- **7 组特征消融与标点敏感性实测（Zero-Shot HC3 参数，零重训）**：

| 特征子集 / 消融条件 | AI 长评 vs 真人长评 AUC | 电商模板 vs 真人长评 AUC | 译作 vs 纯文学名家 AUC |
|---|---:|---:|---:|
| 仅标点句长 (`CV/nPVI/MeanLen`) | `0.2589`（反向） | `0.8609` | `0.1333`（反向） |
| **仅声调序列 (`T5/T3/句尾调/调熵`)** | **`0.6571`** | **`0.7359`** | **`0.7972`** |
| **去全标点文本 + 纯音系子集** | **`0.6286`** | **`0.6859`** | **`0.7694`** |
| 去全标点文本 + 完整模型 | `0.7018` | `0.6219` | `0.9333` |
| 完整听风 12 维 | `0.6393` | `0.8375` | `0.8333` |

- **标点扰动敏感性与两轴实测正交性**：
  - 间隔删一半逗号（100% 汉字不变）：完整 Axis B 平均波动 `-9.93 分`（最大 `23.0 分`），而纯音系子集仅波动 `-0.0042 logit`（基本标点免疫）；
  - Axis A vs Axis B 相关性：在 78 段出版作品上 **`Pearson r = +0.0007`**（`Spearman ρ = -0.1144`，统计独立）；在 70 条评论上 `Pearson r = +0.3782`（反映电商模板与 AI 长评“过度流畅”的现象）。
- **经实证证伪并主动淘汰/降级的内容**：
  - ❌ 淘汰 `g2pM`（50 句多音字实测 `64.0% < pypinyin 70.0%` 且慢 `5.5×`）；
  - ❌ 降级 `focus_gain` 为中性遥测（AI/译作句尾罕见抽象词 surprisal 反高于名家）；
  - ❌ 拒绝非配对评论 `θ_genre`（5-Fold `ΔAUC = -0.0187 < +0.005`）。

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
