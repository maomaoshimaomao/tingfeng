# 听风 (TingFeng) v7.2.1 — 中文纯音韵、多尺度韵律结构与受约束改写验证系统

**听风 (TingFeng) v7.2.1** 是一套零 LLM、毫秒级、**严格恪守 Tier-0 音韵与韵律边界**的中文声韵诊断与受约束改写验算引擎，围绕三条相互独立的主轴运转：
- **轴 1 · 生理/默读顺口度 (`0–100`)**：检测声调连读变调、音段冲突、气口过长与左分支回视负荷。
- **轴 2 · AI 节律相似度与纯音系解耦 (`%` + 子分)**：独立拆出**真无标点纯音系通道**（`Δ = 0.0` 严格标点免疫）、**标点—变调分歧度 (`punct_sandhi_divergence`)**、**二阶声调条件熵 (`h_tone_order2`)**、**去标点隐性 `#2 PPh` 韵律短语**与**全篇 100% 覆盖的跨段落 DTW 节奏同构**。
- **轴 3 · 纯音韵作者个人声纹偏离度 (`σ`)**：完全剥离修辞比喻词典，仅凭 12 维声调、音系、变调分歧与节拍特征即可建立个人声纹基线，回答“这段文字在语音节律上是否还像这位作者自己写的”。

---

## 职责边界声明（Tier-0 音韵/韵律，显式剔除越界项）

为防止音韵引擎滑向脆弱的“语义/语法正则补丁库”或“AI 修辞黑名单词典”，**v7.2.1 显式划定并代码化了 `scope_boundary` 边界**：

| 边界分类 | 具体覆盖内容 | 工程处理 |
|---|---|---|
| **✅ 本项目职责 (In-Scope · Tier-0 音韵/韵律)** | 声调连读变调、音段与真 IPA 韵核冲突、气口与隐性 `#1 PW / #2 PPh`、真无标点纯音系通道、标点—变调分歧度、高阶声调条件熵、全篇跨段 DTW 同构、12 维纯音韵作者声纹、锁定词/《书名》完整与顺序保护、多重集零新增声韵硬伤 `H_new = H(x') \ H(x)`、原文 `x_0` 参与帕累托竞争 | 内建全自动验算并写入输出报告 |
| **🚫 显式越界 (Out-of-Scope · 已剔除)** | 命题语义等价（否定极性、情态、施受逻辑与事实真值）、句法语法完整性判定（如无动词病句正则）、修辞比喻/二元对立词典与比喻尾句自动删减 | **已从代码与声纹向量中彻底剔除**，交由上游写作/审校层或人工复核 |

---

## v7.2.1 核心架构能力

1. **真正标点免疫的独立纯音系通道 + 标点—变调分歧 + 二阶声调熵**（[tingfeng_rhythm_v7.py](tingfeng_rhythm_v7.py)）：
   - `phon_only_similarity` 运行在**完全去除标点的独立纯汉字流通道**上（连读变调边界压测「你好，我想问个问题」vs「你好我想问个问题」实现 **`Δ = 0.0` 严格标点免疫**）；
   - 新增 **`punct_sandhi_divergence`**（显性标点通道 vs 纯汉字流通道的音系/变调分歧度）与 **`tone_dynamics`**（二阶声调条件熵 `h_tone_order2`、三连调集中度 `tri_rep_rate`、实际变调率 `sandhi_rate`）；
   - 在无标点纯汉字流上按词汇凝聚度 (`#1 PW`) 与封闭类语法枢纽做隐性 `#2 PPh` 韵律估计 (`pph_mean` / `pph_cv` / `punct_pph_ratio`)。
2. **全篇 100% 覆盖的跨段落节奏同构检测 (`CROSS_PARA_RHYTHM_ISO`)**：
   - 消除旧版前 60 段截断盲区：采用重叠滑动窗口（`win=30, stride=15`）+ 全文分层抽样实现 **100% 全篇覆盖**，同时约束归一化轮廓相似度（DTW `<= 0.065`）与绝对语速比（`<= 1.45`）。
3. **100% 纯音韵 12 维作者个人声纹基线引擎**（[tingfeng_author.py](tingfeng_author.py)）：
   - Schema 升级为 `tingfeng_author_profile_v2_prosody`（向后兼容 v1 档案），全部 12 维特征均为声调、纯音系、标点—变调分歧、隐性气口与多尺度节拍统计（零修辞比喻词典）；
   - **同小说跨章留出盲测（0 修辞词典）**：前 8 章建声纹 → 盲测后 4 章留出真人章 vs 3 章 AI 续写：4 篇真人留出章全部落于 **`0.55σ ~ 1.41σ`**，3 篇 AI 续写全部偏离 **`2.07σ ~ 2.61σ`**，**纯音韵留出 AUC = `1.0000`**（核心驱动项依次为 `punct_sandhi_div`、`para_dtw_mean`、`npvi`、`narr_avg`）。
4. **原文 `x_0` 参与帕累托竞争 + 多重集零新增声韵硬伤 + 留一段归因**（[tingfeng_v7_rewriter.py](tingfeng_v7_rewriter.py)）：
   - **原文 `x_0` 同场竞争**：帕累托前沿在 `{x_0, x_1, ..., x_n}` 上计算，显式输出 `IMPROVED / TRADEOFF / KEEP_ORIGINAL / NO_FEASIBLE`——全面劣于原文的候选被拦截并建议保留原文；
   - **纯音韵与机械安全护栏**：锁定词/《书名》完整性与相对顺序保护（拦锁定实体互换）、栈式引号/括号嵌套校验（拦 `”我回来了。“`）、篇幅防截断（`±25%`）、以及基于具体 `(code, snippet)` 多重集差集 `H_new = H(x') \ H(x)` 的真正零新增声韵硬伤检查（拦“消旧硬伤、生新硬伤”的位移漏洞）；
   - **真反事实段落全局贡献度 (`global_ai_contrib`)**：对 Top-6 候选段落实算留一段差值 `I_i = S(X) - S(X \ p_i)`，区分“局部异常”与“整章贡献”。
5. **工程安全加固**：
   - 修复跨换行切分绕过 `MACRO_LONG_SUFFOCATION`；
   - `validate_theta_package()` 增设 `baseline_auc / cv_auc / delta_auc` 算术一致性强制校验；
   - 全链路锁定保护（《书名》与 `--locked` 零穿透）+ 前端绝对偏移 `(absStart, absEnd)` 与文本版本号双锁 + 显式标明在线纯音韵后端验算 vs 离线降级状态 + 可选 `edge-tts` WordBoundary 声学停顿探针 + 独立三层评论筛查。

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
├── tingfeng_gate.py           # v7.2.1 纯音韵与默读韵律主引擎（CLI + Python 模块）
├── tingfeng_rhythm_v7.py      # v7.2.1 真无标点纯音系、二阶调熵、隐性 #2 PPh 与全篇跨段 DTW 同构
├── tingfeng_author.py         # v7.2.1 100% 纯音韵 12 维作者个人声纹基线与偏离度引擎
├── tingfeng_v7_rewriter.py    # v7.2.1 纯音韵段落定位、留一段归因与原文 x_0 帕累托多目标重排
├── tingfeng_counterfactual.py # 语法安全反事实最小替换搜索与内存复验引擎
├── tingfeng_triage.py         # 独立三层评论/账号时间线来源边界诊断（L0/L1/L2）
├── tingfeng_neural.py         # 可选 g2pW 神经多音字钩子与 edge-tts WordBoundary 停顿探针
├── tingfeng_v4_server.py      # aiohttp 本地服务端（/api/audit-v7 /rerank-v71 /author-profile /triage）
├── index.html                 # 本地 Web 诊断台（三轴纯音韵指标 + 作者声纹页签 + 帕累托验算弹窗）
├── tingfeng_v4_engine.js      # 前端交互、精确偏移替换、高亮、帕累托多目标验算与离线回退引擎
├── aishell_hc3_bundle.json    # AISHELL-3 + HC3 实测声韵词表与回归参数（Python）
├── aishell_hc3_bundle.js      # 同源词表与回归参数（浏览器端）
├── tests/test_tingfeng.py     # 25 项自包含单元测试套件（覆盖纯音韵边界、P0 防回归与对抗测试）
├── requirements.txt
└── LICENSE                    # MIT
```

## License

MIT License
