# 听风 (TingFeng) v7.1 — 中文声韵、多尺度韵律结构、作者声纹与受约束改写系统

**听风 (TingFeng) v7.1** 是一套零 LLM、毫秒级的中文计算文体学与受约束改写诊断系统，现已贯通 **检测 → 段落/句段定位 → 语法安全局部微调 → 四重硬约束帕累托多目标验算** 完整闭环，并形成三条独立主轴：
- **轴 1 · 生理/默读顺口度 (`0–100`)**：这段文字读起来是否自然、有无客观发声与回视硬伤？
- **轴 2 · AI 节律相似度与结构诊断 (`%` + 解耦子分)**：将**标点免疫纯音系子分**、**显性标点断句子分**、**去标点隐性 `#2 PPh` 韵律短语**、**跨段落 DTW 节奏同构**与**句尾/段落比喻与二元对立收束**拆层可解释呈现。
- **轴 3 · 作者个人声纹偏离度 (`σ`)**：支持从作者本人的历史章节建立 12 维韵律与结构声纹基线，独立回答“这段文字是否还像这位作者自己写的”。

---

## v7.0 核心架构升级

1. **标点免疫纯音系解耦 + 去标点隐性 `#1 PW / #2 PPh` 韵律边界**（[tingfeng_rhythm_v7.py](tingfeng_rhythm_v7.py)）：
   - 将 Axis B 明确解耦为 `phon_only_similarity`（标点免疫纯音系+声调+UID，删半数逗号几乎零漂移）、`punct_rhythm_similarity`（显性逗号句长）与 `discourse_func_similarity`（虚词语体）；
   - 在无标点纯汉字流上按词汇凝聚度 (`#1 PW`) 与封闭类语法枢纽估算隐性 `#2 PPh` 默读分组 (`pph_mean` / `pph_cv` / `punct_pph_ratio`)。
2. **多尺度跨段落节奏同构检测 (`CROSS_PARA_RHYTHM_ISO`)**：
   - 计算叙述段落归一化分句长度轮廓的成对 DTW 距离矩阵，采用无链式漂移的中心团簇聚类，精准指出“内容不同但共用同一套长短句节奏模板”的段落群（11 部出版作品误报率 `1/11`）。
3. **段落/句尾闭合与前沿 LLM 风格惯性分类**：
   - 专门捕捉现代前沿大模型在小说续写中“零声韵硬伤、过度流畅”却暴露机械感的深层结构特征：`AI_SIMILE_OVERCLOSURE`（密集装饰性比喻/拟物收束）与 `AI_BINARY_ANTITHESIS`（“不是A，更像是B / 说不上A，但B”对称二元对立骨架）。
4. **作者个人声纹基线与偏离度引擎**（[tingfeng_author.py](tingfeng_author.py)）：
   - 仅需 ≥2 篇作者历史章节即可建立 12 维个人声纹 JSON（叙述分句均长、CV、nPVI、轻声/去声、语气词、比喻密度、段尾比喻、二元对立、跨段 DTW、段间波形 σ、去标点隐性 `#2 PPh` 变异度），输出综合偏离度 `σ` 与 Top-4 漂移维度解释；Web 端提供独立 **「🧬 作者声纹」** 页签并持久化至浏览器本地。
5. **v7.1 局部定位与四重硬约束帕累托改写重排**（[tingfeng_v7_rewriter.py](tingfeng_v7_rewriter.py)）：
   - **高杠杆段落定位 (`rewrite_targets`)**：把比喻收束、二元对立、跨段 DTW 同构与 Axis B 主推手归拢到 Top-6 具体段落，生成只改指定段落的最小侵入改写指令；
   - **装饰比喻尾句安全剪枝 (`extract_safe_simile_trims`)**：仅当章节触发 `AI_SIMILE_OVERCLOSURE` 时启用，严格限定引号外、独立逗号后、前句 ≥10 字完整主谓，实测真实语料语法通顺率 `100%`；
   - **四重硬约束帕累托多目标重排 (`/api/rerank-v71`)**：强制校验 `锁定词/书名零破坏` + `零新增硬伤` + `篇幅漂移 <= 25%` + `引号与标点合法`，在可行解中沿「顺口度 / 去机械感 / 作者声纹贴合度 / 最小侵入编辑」计算 Pareto 前沿并给出 4 种取向推荐；全不合格时诚实降级为只诊断不强推。
6. **继承 v6.2 全部安全门禁与工程底座**：
   - 全链路锁定保护（《书名》与 `--locked` 零穿透）+ 前端绝对偏移 `(absStart, absEnd)` 精确替换 + 语法安全反事实替换 + Axis B 12 维特征与段落归因 + 严格 `validate_theta_package()` 参数包准入 + 可选 `edge-tts` WordBoundary 声学停顿探针 + 独立三层评论筛查。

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

# 建立个人作者声纹基线（传入 >=2 篇历史章节）
python tingfeng_author.py build ch01.txt ch02.txt ch03.txt --name MyVoice --out my_voice.json

# 挂载个人声纹进行全套 v7.0 审校（顺口度 + 解耦 AI 相似度 + 跨段 DTW + 作者声纹偏离度）
python tingfeng_gate.py draft.md --profile novel --author-profile my_voice.json --suggest --format md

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
├── tingfeng_gate.py           # v7.1 单源音系与计算文体学主引擎（CLI + Python 模块）
├── tingfeng_rhythm_v7.py      # v7.0 解耦纯音系、隐性 #2 PPh 边界、跨段 DTW 同构与收束分类
├── tingfeng_author.py         # v7.0 12 维作者个人声纹基线建模与偏离度引擎
├── tingfeng_v7_rewriter.py    # v7.1 高杠杆段落定位、安全比喻剪枝与四重硬约束帕累托多目标重排
├── tingfeng_counterfactual.py # 语法安全反事实最小替换搜索与内存复验引擎
├── tingfeng_triage.py         # 独立三层评论/账号时间线来源边界诊断（L0/L1/L2）
├── tingfeng_neural.py         # 可选 g2pW 神经多音字钩子与 edge-tts WordBoundary 停顿探针
├── tingfeng_v4_server.py      # aiohttp 本地服务端（/api/audit-v7 /rerank-v71 /author-profile /triage）
├── index.html                 # 本地 Web 诊断台（三轴指标 + 作者声纹页签 + 帕累托验算弹窗）
├── tingfeng_v4_engine.js      # 前端交互、精确偏移替换、高亮、帕累托多目标验算与离线回退引擎
├── aishell_hc3_bundle.json    # AISHELL-3 + HC3 实测声韵词表与回归参数（Python）
├── aishell_hc3_bundle.js      # 同源词表与回归参数（浏览器端）
├── tests/test_tingfeng.py     # 24 项自包含单元测试套件（覆盖 P0 防回归与 v7.0/v7.1 对抗测试）
├── requirements.txt
└── LICENSE                    # MIT
```

## License

MIT License
