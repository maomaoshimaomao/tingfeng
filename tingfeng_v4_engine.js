/* ============================================================================
 * 听风 (TingFeng) v4.2 · 极简审修引擎（结果 → 诊断 → 怎么修）
 * 底层完整保留：AISHELL-3 (1672音节/1500韵律词/601多音二元组/1150离线字组)
 *               + HC3 同题配对 12 维回归 (AUC=0.7072) + Haldane/贝叶斯收缩
 *               + 三级标点 + 左右分支三连上 + 专名锁定 + 事实锚点 K=5 验算 + 手动纠音
 * ============================================================================ */

(function (global) {
  "use strict";

  const BUNDLE = global.AISHELL_BUNDLE || {};

  // ===========================================================================
  // 1. Sample Texts & Mode Presets
  // ===========================================================================
  const SAMPLES = {
    aishell_speech:
      "中远期电子交易就可以帮助农产品合理流动。实际则是在异国他乡释放此前的重压。参加表演助兴的京东锣鼓也是特点十足，讲述他在那里的见闻趣事。",
    hc3_human:
      "客户端（Client）或称为用户端，是指与服务器相对应，为客户提供本地服务的程序。除了一些只在本地运行的应用程序之外，一般安装在普通的客户机上，需要与服务端互相配合运行。因特网发展以后，较常用的用户端包括了如万维网使用的网页浏览器，收寄电子邮件时的电子邮件客户端，以及即时通讯的客户端软件等。对于这一类应用程序，需要网络中有相应的服务器和服务程序来提供相应的服务，如数据库服务，电子邮件服务等等，这样在客户机和服务器端，需要建立特定的通信连接，来保证应用程序的正常运行。",
    hc3_ai:
      "客户端（Client）是指在计算机网络中用于向服务器发出请求并获取数据的计算机或程序。客户端通常用于向服务器发出获取数据或服务的请求，服务器则提供这些数据或服务。客户端和服务器之间通过网络进行通信。\n例如，在浏览网页的情况下，浏览器就是客户端，它向服务器发出请求获取网页，服务器则将网页发送给客户端，客户端再将网页显示给用户。客户端还可以是用于连接到远程计算机的软件，例如远程桌面软件。",
    deepseek_2026:
      "“估值十亿美元的独角兽企业创始人名单里，我几乎找不到一个‘小镇做题家’。”2023年初春，在旧金山South Park的一家科技风投咖啡馆里，年轻的华裔风险投资人李维兴奋地挥舞着平板电脑，屏幕上闪烁着人工智能、量子计算、太空采矿等赛道的投资图谱。这位年仅二十八岁，管理着五亿美元科技基金的狂热投资者，刚刚从一场关于“中国创新人才结构”的数据分析会议中抽身。他抿了一口冷萃咖啡，眼神灼灼：“这不是个人努力的问题，而是一个系统性的脱节——我们的教育选拔机制，正在大规模地生产与未来成功路径错配的顶尖人才。”",
    southern_prose:
      "秋夜微凉，巷口那盏旧路灯晃着昏黄的光。阿婆收起竹椅，顺手拢了拢衣襟，笑着叹道：“雨怕是要落下来咯，早些回屋歇着啵。”风过檐角，桂花簌簌落满青石阶，倒也不觉得冷清。"
  };

  const MODE_DEFAULTS = {
    novel: { breathLimit: 20, tone4Limit: 6, deLimit: 3, checkCliche: false, checkMetronome: true },
    speech: { breathLimit: 16, tone4Limit: 5, deLimit: 2, checkCliche: false, checkMetronome: true },
    audiobook: { breathLimit: 16, tone4Limit: 5, deLimit: 2, checkCliche: false, checkMetronome: true },
    cantonese_wu: { breathLimit: 20, tone4Limit: 6, deLimit: 3, checkCliche: false, checkMetronome: true },
    essay: { breathLimit: 22, tone4Limit: 6, deLimit: 3, checkCliche: false, checkMetronome: true }
  };

  // ===========================================================================
  // 2. Lossless AISHELL-3 + HC3 Empirical Tables (from aishell_hc3_bundle.js)
  // ===========================================================================
  const AISHELL_OCP_OE = Object.assign({}, BUNDLE.AISHELL_OCP_OE || {});
  const AISHELL_TONE_TRANS = Object.assign({}, BUNDLE.AISHELL_TONE_TRANS || {});
  const AISHELL_SYL_SURP = Object.assign({}, BUNDLE.AISHELL_SYL_SURP || {});
  const AISHELL_DEFAULT_SURP = typeof BUNDLE.AISHELL_DEFAULT_SURP === "number" ? BUNDLE.AISHELL_DEFAULT_SURP : 19.493;

  const DEFAULT_LR_MODEL = Object.assign(
    {
      name: "HC3_Paired_4000",
      paired_protocol: true,
      features: [
        "cv_iph",
        "npvi_iph",
        "mean_iph",
        "de_per_100",
        "t5_ratio",
        "modal_clitic_per_100",
        "uid_local_diff",
        "uid_surp_std",
        "heterotone_syl_per_100",
        "t3_cluster_per_100",
        "final_tone_rep",
        "tone_surprisal"
      ],
      means: [0.5359, 61.2473, 12.0953, 4.3153, 5.6064, 1.0326, 2.813, 2.8495, 0.9765, 0.5744, 31.6301, 2.0807],
      stds: [0.1611, 18.4555, 3.8063, 1.7833, 2.4382, 1.2027, 0.5151, 0.4889, 1.3023, 0.864, 16.615, 0.0702],
      betas: [-0.8832, 0.4531, -0.338, 0.2516, -0.4151, -0.303, -0.358, 0.3441, 0.2609, 0.2309, 0.0495, 0.0787],
      intercept: -0.0476,
      cv_auc: 0.7072,
      cv_std: 0.0123
    },
    BUNDLE.PROSODIC_LR_MODEL || {}
  );

  const DISYLLABIC_PW_SET = new Set([
    ...(BUNDLE.DISYLLABIC_PW_LIST || []),
    ...(BUNDLE.V4_EXTRA_PW_LIST || [])
  ]);

  const BUILTIN_SYL_GROUPS = Object.assign({}, BUNDLE.BUILTIN_SYL_GROUPS || {});
  const BUILTIN_CHAR_MAP = Object.create(null);
  Object.keys(BUILTIN_SYL_GROUPS).forEach((syl) => {
    const chars = BUILTIN_SYL_GROUPS[syl];
    for (let i = 0; i < chars.length; i++) BUILTIN_CHAR_MAP[chars[i]] = syl;
  });

  const BIGRAM_OVERRIDE_MAP = Object.create(null);
  (BUNDLE.POLYPHONE_PHRASES || []).forEach(([bg, pair]) => {
    if (bg && Array.isArray(pair) && pair.length === 2) BIGRAM_OVERRIDE_MAP[bg] = pair;
  });

  const BIGRAM_NEUTRAL_MAP = Object.assign({}, BUNDLE.BIGRAM_NEUTRAL_MAP || {});

  const LEFT_BRANCH_SUFFIXES = new Set(
    "者馆法品感度率员家师生手方界层面点线区群潮热风化性式型级版端侧稿体舞水室店局院场派"
  );
  const RIGHT_BRANCH_PROCLITICS = new Set(
    "很也只更最太好真已正刚才都全总仅又再还常多少难易可能会想要敢肯愿请让叫使派劝帮替给把被向往对从在比连买卖找选讲写演管养种采取用造办打搞有没无小老"
  );
  const SOUTHERN_MODAL_CLITICS = new Set("咧咯啵呐嘛嘞噻喔嘢咩喽哇哟哩");
  const STANDARD_MODAL_CLITICS = new Set("了着过吗呢吧啊呀哇嘛呗");
  const UNAMBIGUOUS_NEUTRAL_PARTICLES = new Set("的了吗呢吧嘛呗啦咯啵咧嘞");
  const NON_ASPECT_ZHE_GUO_WORDS = new Set([
    "通过", "经过", "过去", "过程", "超过", "不过", "过度", "过错", "过敏", "过失", "过分", "过剩", "过境", "过渡", "过往", "过滤",
    "着力", "着急", "着陆", "着落", "着手", "着眼", "着重", "着想", "着迷", "着凉", "著名", "著作", "显著", "执着", "沉着", "衣着"
  ]);

  // Productive suffixes/prefixes, V+complement pairs, & compound dictionary for accurate Chinese word segmentation
  const WORD_SUFFIX_MERGE = new Set("端器机人者家员师馆法率度化性型式版侧库网谱诀经阵印剑刀符丹阁宗门派府殿");
  const WORD_PREFIX_MERGE = new Set("农副总超微多单双反非准伪亚新老大小");
  const VERB_COMPLEMENT_CHARS = new Set("出入起落开散透尽住断碎定稳成");
  const NON_VERB_LEFT_CHARS = new Set("的了着过在从把被向对与和及或而但又也都很更最太只已正刚将能会可要让给为以于之其这那你我他她它未既非无不没");
  const COMPOUND_LEXICON = new Set([
    "客户端", "服务端", "用户端", "服务器", "浏览器", "计算机", "客户机", "数据库", "互联网", "因特网",
    "人工智能", "量子计算", "太空采矿", "独角兽", "做题家", "小镇做题家", "咖啡馆", "投资人", "风险投资", "风险投资人",
    "创始人", "农产品", "应用程序", "电子邮件", "即时通讯", "远程桌面", "平板电脑", "冷萃咖啡", "数据分析", "选拔机制",
    "通信连接", "正常运行", "中远期", "电子交易", "异国他乡", "京东锣鼓", "见闻趣事", "万维网", "大规模", "系统性"
  ]);
  // Common verbs/adverbs/pronouns/numerals/connectors that BREAK a noun-compound chain (prevents false HEAVY_COMPOUND)
  const NON_NOUN_BREAK_WORDS = new Set([
    "是", "就是", "不是", "也是", "都是", "则是", "是在", "称为", "叫做", "属于", "包括", "提供", "发出", "获取", "显示", "发送",
    "运行", "安装", "配合", "建立", "保证", "连接", "使用", "通过", "经过", "帮助", "流动", "释放", "参加", "表演", "讲述",
    "找到", "找不到", "挥舞", "闪烁", "管理", "抽身", "生产", "错配", "收起", "拢", "笑", "叹", "落", "觉得", "可以", "能够",
    "应该", "必须", "需要", "用于", "用来", "对应", "相对", "相对应", "互相", "一般", "通常", "几乎", "刚刚", "正在", "已经",
    "曾经", "依然", "仍然", "似乎", "大概", "年仅", "只是", "只有", "不仅", "而且", "并且", "或者", "以及", "同时", "另外",
    "因此", "所以", "因为", "虽然", "但是", "然而", "如果", "除了", "之外", "之后", "之前", "以后", "以前", "例如", "比如",
    "这样", "那样", "这种", "那种", "这些", "那些", "这个", "那个", "这位", "一位", "一个", "一些", "一定", "一直", "一起",
    "没有", "不会", "不能", "不要", "不断", "不够", "不再", "兴奋", "狂热", "灼灼", "微凉", "昏黄", "冷清", "合理", "十足",
    "非常", "十分", "极其", "特别", "相当", "比较", "更加", "尤其", "格外", "极其", "起来", "下去", "出来", "进去", "过来", "上去", "下来",
    "实施", "证明", "开展", "推进", "落实", "提升", "加强", "解决", "发现", "出现", "发生", "存在", "形成", "达到", "成为", "认为", "表示", "指出", "说明", "介绍", "积极", "明显", "显著", "主要", "重要", "严重", "迅速", "逐步", "全面", "深入",
    "个人", "我们", "你们", "他们", "她们", "它们", "自己", "什么", "怎么", "如何", "多少", "二十八岁", "十亿美元", "五亿美元"
  ]);
  const T4_SOFT_FUNC_WORDS = new Set(["就是", "不是", "但是", "这样", "那样", "是在", "不会", "不再", "怕是", "是要", "要在", "在用", "对这", "为这", "现在", "目前"]);

  const zhWordSegmenter =
    typeof Intl !== "undefined" && typeof Intl.Segmenter === "function"
      ? new Intl.Segmenter("zh-CN", { granularity: "word" })
      : null;

  function segmentHanziRun(runStr) {
    const n = runStr.length;
    if (!n) return [];

    // Step 1: Base segmentation via browser/Node native ICU Intl.Segmenter (tens of thousands of Chinese words)
    let rawSegs = [];
    if (zhWordSegmenter) {
      for (const s of zhWordSegmenter.segment(runStr)) {
        if (s.segment) rawSegs.push(s.segment);
      }
    } else {
      // Fallback: greedy longest match over COMPOUND_LEXICON + DISYLLABIC_PW_SET
      let i = 0;
      while (i < n) {
        let matched = "";
        for (let len = Math.min(5, n - i); len >= 2; len--) {
          const sub = runStr.slice(i, i + len);
          if (COMPOUND_LEXICON.has(sub) || (len === 2 && DISYLLABIC_PW_SET.has(sub))) {
            matched = sub;
            break;
          }
        }
        if (matched) {
          rawSegs.push(matched);
          i += matched.length;
        } else {
          rawSegs.push(runStr[i]);
          i++;
        }
      }
    }

    // Step 2: Merge locked terms & compound lexicon spans that Intl.Segmenter split apart (e.g. 客户|端 -> 客户端)
    const priorityLex = new Set([...COMPOUND_LEXICON, ...state.lockedTerms.filter((t) => t.length >= 2)]);
    const merged = [];
    let idx = 0;
    while (idx < rawSegs.length) {
      let bestK = 1;
      let acc = rawSegs[idx];
      for (let k = 2; k <= 4 && idx + k <= rawSegs.length; k++) {
        acc += rawSegs[idx + k - 1];
        if (priorityLex.has(acc)) bestK = k;
      }
      if (bestK > 1) {
        merged.push(rawSegs.slice(idx, idx + bestK).join(""));
        idx += bestK;
        continue;
      }
      const cur = rawSegs[idx];
      const nxt = rawSegs[idx + 1];
      // Merge productive suffix onto 2-char stem (e.g. 创始+人 -> 创始人, 投资+人 -> 投资人, 咖啡+馆 -> 咖啡馆)
      if (nxt && nxt.length === 1 && cur.length === 2 && WORD_SUFFIX_MERGE.has(nxt) && !priorityLex.has(cur + nxt)) {
        merged.push(cur + nxt);
        idx += 2;
        continue;
      }
      // Merge productive single-char prefix onto 2-char stem (e.g. 农+产品 -> 农产品, 超+大型 -> 超大型)
      if (nxt && cur.length === 1 && nxt.length === 2 && WORD_PREFIX_MERGE.has(cur) && !RIGHT_BRANCH_PROCLITICS.has(cur)) {
        merged.push(cur + nxt);
        idx += 2;
        continue;
      }
      // Merge two single chars if they form a known DISYLLABIC_PW_SET word or V+complement (e.g. 激+出 -> 激出, 涌+入 -> 涌入)
      if (
        nxt &&
        cur.length === 1 &&
        nxt.length === 1 &&
        (DISYLLABIC_PW_SET.has(cur + nxt) ||
          (VERB_COMPLEMENT_CHARS.has(nxt) && !NON_VERB_LEFT_CHARS.has(cur)))
      ) {
        merged.push(cur + nxt);
        idx += 2;
        continue;
      }
      merged.push(cur);
      idx++;
    }
    return merged;
  }

  const AI_PATTERNS = [
    {
      re: /不可否认的是|值得注意的是|不难发现|在某种程度上|从某种意义上(?:讲|说)|显而易见的是|毋庸置疑的是/g,
      modes: ["novel", "speech", "essay"],
      reason: "句首套话壳词，拖长废话前缀。",
      fix: "直接删掉这几个字，让后面的主句直接出场。"
    },
    {
      re: /折射出|编织出(?:一幅)?|交织(?:成|着)|勾勒出(?:一幅)?|赋能|场域|底层逻辑|价值闭环|宏大叙事|藩篱|维度/g,
      modes: ["novel", "speech", "essay"],
      reason: "高频抽象套词，读起来像模板公文。",
      fix: "换成具体动作词或直白说法（例如“折射出”→“显出/说明”，“赋能”→“帮/带动”）。"
    },
    {
      re: /骤然|猛地|瞬间|顿时|霎时间|不由得|下意识地|情不自禁地/g,
      modes: ["novel", "speech"],
      reason: "AI 叙事高频瞬时副词。",
      fix: "删掉副词，用具体动作或细节直接表现突然感。"
    }
  ];

  const REWRITE_PROFILES = {
    surgical: {
      name: "最小微调",
      maxIph: 20,
      minT5: 2.5,
      minUidDiff: 2.3,
      maxEditRatio: 0.18,
      forbidColloquial: false,
      forbidErhua: false,
      desc: "改动≤18% · 只定点修掉同音异调、三连上与句尾顺拐，保留 82%+ 原文",
      rule: "保留原文 82%~92% 以上的字词与句式不动，只定点替换触发同音异调、三连上或句尾顺拐的那几处词。"
    },
    formal: {
      name: "庄重评论/商业风",
      maxIph: 22,
      minT5: 3.5,
      minUidDiff: 2.45,
      maxEditRatio: 0.6,
      forbidColloquial: true,
      forbidErhua: false,
      desc: "严禁口语词(吧/呢/嘛) · 单句≤22字 · 拆掉多层“的”和“进行/实现”形式动词",
      rule: "严禁添加“吧、呢、嘛、啦、咯、呗”等口语词或儿化音，保持严谨庄重；删去“进行/实现”形式动词壳，拆短多层“的”字定语，打破等长排比。"
    },
    narrative: {
      name: "小说白描叙事风",
      maxIph: 18,
      minT5: 5.5,
      minUidDiff: 2.65,
      minCv: 0.45,
      maxEditRatio: 0.65,
      forbidColloquial: false,
      forbidErhua: false,
      desc: "长短句错落(CV≥0.45) · 单句≤18字 · 具象动词配自然轻声缓冲",
      rule: "用单双音节交替的具体动作词替代抽象书面套语，自然融入轻声（着/了/过）缓冲，长句铺陈后接 3~5 字短句收尾拉开长短句节奏。"
    },
    broadcast: {
      name: "脱稿口播/演讲风",
      maxIph: 16,
      minT5: 6.5,
      minUidDiff: 2.6,
      minFluency: 88,
      maxEditRatio: 0.7,
      forbidColloquial: false,
      forbidErhua: false,
      desc: "单句≤16字 · 顺口度≥88 · 零绕口与连四声轰炸",
      rule: "每句严格不超过 16 字留足换气口，彻底去掉平翘绕口、连续四声和同音异调，多用短主谓句直白陈述。"
    },
    southern: {
      name: "南方/港台/雅言风",
      maxIph: 18,
      minT5: 0.0,
      minUidDiff: 2.65,
      maxEditRatio: 0.65,
      forbidColloquial: false,
      forbidErhua: true,
      desc: "零儿化 · 不强塞京味轻声 · 4~10字短句疏朗顿挫",
      rule: "严禁儿化音和北方俚语，不硬塞京味轻声词尾；多用清朗单音节动词与 4~10 字短分句错落顿挫。"
    }
  };

  // Plain-language issue types with explicit fix priority (1 = highest impact)
  const ISSUE_TYPES = {
    HETEROTONE_SYL: {
      axis: "B",
      priority: 1,
      axisTag: "易嘴瓢·AI高频",
      label: "同音不同调打架",
      short: "同音异调",
      cls: "hl-HETEROTONE_SYL",
      pillCls: "bg-fuchsia-50 text-fuchsia-900 border-fuchsia-300"
    },
    TONE3_JAM: {
      axis: "A",
      priority: 1,
      axisTag: "读着拗口",
      label: "三声连读折返",
      short: "三连上",
      cls: "hl-TONE3_JAM",
      pillCls: "bg-purple-50 text-purple-800 border-purple-200"
    },
    BREATH_LONG: {
      axis: "A",
      priority: 2,
      axisTag: "长句憋气",
      label: "单句过长缺气口",
      short: "憋气长句",
      cls: "hl-BREATH_LONG",
      pillCls: "bg-sky-50 text-sky-800 border-sky-200"
    },
    TONE4_BOMB: {
      axis: "A",
      priority: 2,
      axisTag: "读着发硬",
      label: "连续四声砸地",
      short: "连四声",
      cls: "hl-TONE4_BOMB",
      pillCls: "bg-rose-50 text-rose-800 border-rose-200"
    },
    TONGUE_TWISTER: {
      axis: "A",
      priority: 2,
      axisTag: "读着拗口",
      label: "声母密集绕口",
      short: "绕口",
      cls: "hl-TONGUE_TWISTER",
      pillCls: "bg-orange-50 text-orange-800 border-orange-200"
    },
    DE_NOMINAL: {
      axis: "B",
      priority: 3,
      axisTag: "翻译腔/AI味",
      label: "定语过长或形式动词套壳",
      short: "长定语/套壳",
      cls: "hl-DE_NOMINAL",
      pillCls: "bg-teal-50 text-teal-800 border-teal-200"
    },
    TROCHAIC_DEFICIT: {
      axis: "B",
      priority: 3,
      axisTag: "读着发闷·AI味",
      label: "整句硬词堆砌缺轻声",
      short: "缺轻声缓冲",
      cls: "hl-TROCHAIC_DEFICIT",
      pillCls: "bg-amber-50 text-amber-900 border-amber-300"
    },
    METRONOME: {
      axis: "B",
      priority: 3,
      axisTag: "节奏呆板·AI味",
      label: "连续等长句像节拍器",
      short: "等长排比",
      cls: "hl-METRONOME",
      pillCls: "bg-indigo-50 text-indigo-800 border-indigo-200"
    },
    HEAVY_COMPOUND: {
      axis: "S",
      priority: 4,
      axisTag: "长词堆叠",
      label: "多字硬名词连堆",
      short: "长词堆叠",
      cls: "hl-HEAVY_COMPOUND",
      pillCls: "bg-emerald-50 text-emerald-800 border-emerald-200"
    },
    FINAL_TONE_REP: {
      axis: "B",
      priority: 4,
      axisTag: "句尾顺拐",
      label: "连续分句同声调收尾",
      short: "句尾顺拐",
      cls: "hl-FINAL_TONE_REP",
      pillCls: "bg-violet-50 text-violet-900 border-violet-300"
    },
    RHYME_NASAL: {
      axis: "A",
      priority: 4,
      axisTag: "口播注意",
      label: "前后鼻音密集切换",
      short: "前后鼻切换",
      cls: "hl-RHYME_NASAL",
      pillCls: "bg-yellow-50 text-yellow-800 border-yellow-300"
    },
    UID_FLAT: {
      axis: "B",
      priority: 5,
      axisTag: "用词平淡·AI味",
      label: "整句用词太匀速平淡",
      short: "节奏平淡",
      cls: "hl-UID_FLAT",
      pillCls: "bg-cyan-50 text-cyan-900 border-cyan-300"
    },
    AI_CLICHE: {
      axis: "B",
      priority: 3,
      axisTag: "套话词",
      label: "高频 AI 套话",
      short: "套话",
      cls: "hl-AI_CLICHE",
      pillCls: "bg-pink-50 text-pink-900 border-pink-200"
    },
    LEFT_BRANCH_MODIFIER: {
      axis: "B",
      priority: 1,
      axisTag: "默读回视负荷",
      label: "超长前置左分支定语",
      short: "长左分支定语",
      cls: "hl-LEFT_BRANCH_MODIFIER",
      pillCls: "bg-teal-50 text-teal-900 border-teal-300"
    },
    MACRO_LONG_SUFFOCATION: {
      axis: "A",
      priority: 2,
      axisTag: "流水句缺泄压",
      label: "连续长句窒息",
      short: "连长句窒息",
      cls: "hl-MACRO_LONG_SUFFOCATION",
      pillCls: "bg-sky-50 text-sky-900 border-sky-300"
    },
    TONAL_MONOTONY: {
      axis: "A",
      priority: 3,
      axisTag: "声调单调",
      label: "平仄死水/高平一声台",
      short: "声调单调",
      cls: "hl-TONAL_MONOTONY",
      pillCls: "bg-violet-50 text-violet-900 border-violet-300"
    },
    ASSONANCE_IPA_CLUSTER: {
      axis: "A",
      priority: 3,
      axisTag: "同韵粘连",
      label: "真IPA同韵母叠韵",
      short: "叠韵粘连",
      cls: "hl-ASSONANCE_IPA_CLUSTER",
      pillCls: "bg-amber-50 text-amber-900 border-amber-300"
    },
    MODIFIER_ECHO: {
      axis: "B",
      priority: 4,
      axisTag: "笔癖回声",
      label: "近距修饰语/成语复现",
      short: "修饰词回声",
      cls: "hl-MODIFIER_ECHO",
      pillCls: "bg-orange-50 text-orange-900 border-orange-300"
    },
    TAIL_FOCUS_WEAK: {
      axis: "B",
      priority: 3,
      axisTag: "句尾卸力",
      label: "句尾焦点空壳",
      short: "句尾空壳",
      cls: "hl-TAIL_FOCUS_WEAK",
      pillCls: "bg-slate-100 text-slate-800 border-slate-300"
    },
    PLOSIVE_POP_CLUSTER: {
      axis: "A",
      priority: 3,
      axisTag: "棚录声学",
      label: "棚录爆破音/齿音密集",
      short: "喷麦/齿音",
      cls: "hl-PLOSIVE_POP_CLUSTER",
      pillCls: "bg-orange-50 text-orange-900 border-orange-300"
    },
    REGIONAL_ERHUA: {
      axis: "A",
      priority: 4,
      axisTag: "南方语风",
      label: "北方儿化词提示",
      short: "儿化提示",
      cls: "hl-REGIONAL_ERHUA",
      pillCls: "bg-amber-50 text-amber-800 border-amber-200"
    },
    CROSS_PARA_RHYTHM_ISO: {
      axis: "B",
      priority: 2,
      axisTag: "跨段同构",
      label: "跨段落节奏轮廓同构 (DTW)",
      short: "跨段同构",
      cls: "hl-METRONOME",
      pillCls: "bg-indigo-50 text-indigo-800 border-indigo-300"
    },
    AI_SIMILE_OVERCLOSURE: {
      axis: "B",
      priority: 2,
      axisTag: "比喻收束",
      label: "比喻/拟物收束过密",
      short: "比喻过密",
      cls: "hl-AI_CLICHE",
      pillCls: "bg-pink-50 text-pink-900 border-pink-300"
    },
    AI_BINARY_ANTITHESIS: {
      axis: "B",
      priority: 3,
      axisTag: "对立骨架",
      label: "二元对立修辞骨架偏密",
      short: "二元对立",
      cls: "hl-DE_NOMINAL",
      pillCls: "bg-teal-50 text-teal-900 border-teal-300"
    }
  };

  const V5_CODE_TO_UI_TYPE = {
    TONE3_RIGHT_JAM: "TONE3_JAM",
    TONE4_HAMMER: "TONE4_BOMB",
    TONE4_RUN: "TONE4_BOMB",
    HETEROTONE_ADJ: "HETEROTONE_SYL",
    HETEROTONE_DIST2: "HETEROTONE_SYL",
    BREATH_EXTREME: "BREATH_LONG",
    BREATH_LONG: "BREATH_LONG",
    TONGUE_TWISTER: "TONGUE_TWISTER",
    LEFT_BRANCH_MODIFIER: "LEFT_BRANCH_MODIFIER",
    DE_TRANSLATIONESE: "DE_NOMINAL",
    DE_NOMINAL: "DE_NOMINAL",
    HEAVY_COMPOUND: "HEAVY_COMPOUND",
    TONAL_MONOTONY: "TONAL_MONOTONY",
    ASSONANCE_IPA_CLUSTER: "ASSONANCE_IPA_CLUSTER",
    MACRO_LONG_SUFFOCATION: "MACRO_LONG_SUFFOCATION",
    MACRO_FLATLINE_TRAJECTORY: "METRONOME",
    MODIFIER_ECHO: "MODIFIER_ECHO",
    TAIL_FOCUS_WEAK: "TAIL_FOCUS_WEAK",
    PLOSIVE_POP_CLUSTER: "PLOSIVE_POP_CLUSTER",
    FRICATIVE_HISS_CLUSTER: "PLOSIVE_POP_CLUSTER",
    REGIONAL_ERHUA: "REGIONAL_ERHUA",
    FINAL_TONE_REP: "FINAL_TONE_REP",
    METRONOME: "METRONOME",
    CROSS_PARA_RHYTHM_ISO: "CROSS_PARA_RHYTHM_ISO",
    AI_SIMILE_OVERCLOSURE: "AI_SIMILE_OVERCLOSURE",
    AI_BINARY_ANTITHESIS: "AI_BINARY_ANTITHESIS",
    HIGH_AI_RHYTHM_WINDOW: "UID_FLAT"
  };

  // ===========================================================================
  // 3. Runtime State
  // ===========================================================================
  const state = {
    mode: "novel",
    dialectMode: "broadcast",
    southernProseProtect: false,
    breathLimit: 18,
    tone4Limit: 4,
    deLimit: 3,
    mergeEnumPause: true,
    useShrinkage: true,
    checkHeavyCompound: true,
    checkMetronome: true,
    checkCliche: false,
    lockedTerms: ["客户端", "服务器", "计算机", "电子邮件", "人工智能", "量子计算", "独角兽"],
    ignoredSigs: new Set(),
    userPronOverrides: { words: {}, chars: {} },
    editingPronTarget: null,
    focusedParaIndex: null,
    paragraphs: [],
    lrModel: JSON.parse(JSON.stringify(DEFAULT_LR_MODEL)),
    activeTab: "action",
    activeFilter: "ALL",
    selectedIssueId: null,
    analysis: null
  };

  // ===========================================================================
  // 4. Hybrid G2P & Bidirectional Prosodic Foot Tree + Cyclic Sandhi
  // ===========================================================================
  const TONE_MARKS = {
    a: ["a", "ā", "á", "ǎ", "à"],
    o: ["o", "ō", "ó", "ǒ", "ò"],
    e: ["e", "ē", "é", "ě", "è"],
    i: ["i", "ī", "í", "ǐ", "ì"],
    u: ["u", "ū", "ú", "ǔ", "ù"],
    v: ["ü", "ǖ", "ǘ", "ǚ", "ǜ"],
    ü: ["ü", "ǖ", "ǘ", "ǚ", "ǜ"]
  };

  function toPySym(py, tone) {
    if (!py) return "";
    const c = py.replace(/v/g, "ü");
    if (!tone || tone < 1 || tone > 4 || tone === 5) return c;
    for (const k of ["a", "o", "e"]) if (c.includes(k)) return c.replace(k, TONE_MARKS[k][tone]);
    if (c.includes("iu")) return c.replace("u", TONE_MARKS.u[tone]);
    if (c.includes("ui")) return c.replace("i", TONE_MARKS.i[tone]);
    for (const k of ["i", "u", "ü"]) if (c.includes(k)) return c.replace(k, TONE_MARKS[k][tone]);
    return c;
  }

  function parseSeg(py) {
    if (!py) return { initial: "", final: "", group: "zero", nasal: "open" };
    const s = py.toLowerCase().replace(/v/g, "ü");
    const inis = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"];
    let ini = "";
    for (let i = 0; i < inis.length; i++) {
      if (s.startsWith(inis[i])) {
        ini = inis[i];
        break;
      }
    }
    let fin = s.slice(ini.length);
    if ((ini === "j" || ini === "q" || ini === "x" || ini === "y") && fin.startsWith("u")) fin = "ü" + fin.slice(1);
    let group = "zero";
    if (["b", "p", "m", "f"].includes(ini)) group = "labial";
    else if (["d", "t", "n", "l"].includes(ini)) group = "alveolar";
    else if (["g", "k", "h"].includes(ini)) group = "velar";
    else if (["j", "q", "x"].includes(ini)) group = "palatal";
    else if (["zh", "ch", "sh", "r"].includes(ini)) group = "retroflex";
    else if (["z", "c", "s"].includes(ini)) group = "dental_sib";
    const nasal = fin.endsWith("ng") ? "velar_ng" : fin.endsWith("n") ? "alv_n" : "open";
    return { initial: ini, final: fin, group, nasal };
  }

  function isAspectCliticZheGuo(chars, idx) {
    const ch = chars[idx];
    if (ch !== "着" && ch !== "过") return false;
    const prevBg = idx > 0 ? chars[idx - 1] + ch : "";
    const nextBg = idx + 1 < chars.length ? ch + chars[idx + 1] : "";
    if (NON_ASPECT_ZHE_GUO_WORDS.has(prevBg) || NON_ASPECT_ZHE_GUO_WORDS.has(nextBg)) return false;
    return idx > 0;
  }

  function analyzeChineseRun(runStr) {
    const chars = Array.from(runStr);
    const n = chars.length;

    const sylArr = chars.map((ch) => BUILTIN_CHAR_MAP[ch] || "");
    let bk = 0;
    while (bk < n - 1) {
      const bg = chars[bk] + chars[bk + 1];
      if (BIGRAM_OVERRIDE_MAP[bg]) {
        sylArr[bk] = BIGRAM_OVERRIDE_MAP[bg][0];
        sylArr[bk + 1] = BIGRAM_OVERRIDE_MAP[bg][1];
        bk += 2;
      } else {
        bk++;
      }
    }

    const hasPinyinPro = Boolean(global.pinyinPro && typeof global.pinyinPro.pinyin === "function");
    const pyNones = hasPinyinPro ? global.pinyinPro.pinyin(runStr, { type: "array", toneType: "none" }) : null;
    const pyNums = hasPinyinPro ? global.pinyinPro.pinyin(runStr, { pattern: "num", type: "array" }) : null;

    const tokens = chars.map((ch, idx) => {
      let pyRaw = "";
      let lexTone = 0;

      if (hasPinyinPro) {
        pyRaw = (pyNones[idx] || "").replace(/v/g, "ü");
        lexTone = parseInt(pyNums[idx], 10);
        if (isNaN(lexTone)) lexTone = 0;
        if (sylArr[idx] && sylArr[idx].endsWith("0")) {
          lexTone = 0;
          pyRaw = sylArr[idx].slice(0, -1).replace(/v/g, "ü");
        }
      } else if (sylArr[idx]) {
        lexTone = parseInt(sylArr[idx].slice(-1), 10) || 0;
        pyRaw = sylArr[idx].slice(0, -1).replace(/v/g, "ü");
      }

      if (idx > 0) {
        const bg = chars[idx - 1] + ch;
        if (BIGRAM_NEUTRAL_MAP[bg]) {
          lexTone = 0;
          pyRaw = BIGRAM_NEUTRAL_MAP[bg].slice(0, -1).replace(/v/g, "ü");
        }
      }

      if (UNAMBIGUOUS_NEUTRAL_PARTICLES.has(ch) || isAspectCliticZheGuo(chars, idx)) {
        lexTone = 0;
      }

      // User manual pronunciation overrides
      let userOverridden = false;
      const wMap = state.userPronOverrides && state.userPronOverrides.words ? state.userPronOverrides.words : {};
      const cMap = state.userPronOverrides && state.userPronOverrides.chars ? state.userPronOverrides.chars : {};
      const prevBg = idx > 0 ? chars[idx - 1] + ch : "";
      const nextBg = idx + 1 < n ? ch + chars[idx + 1] : "";
      let ov = null;
      if (nextBg && wMap[`${nextBg}@0`]) ov = wMap[`${nextBg}@0`];
      else if (prevBg && wMap[`${prevBg}@1`]) ov = wMap[`${prevBg}@1`];
      else if (cMap[ch]) ov = cMap[ch];
      if (ov) {
        if (ov.py) pyRaw = String(ov.py).toLowerCase().replace(/v/g, "ü");
        if (typeof ov.tone === "number") lexTone = ov.tone;
        userOverridden = true;
      }

      const seg = parseSeg(pyRaw);
      return {
        char: ch,
        pyRaw,
        initial: seg.initial,
        final: seg.final,
        group: seg.group,
        nasal: seg.nasal,
        lexTone,
        tone: lexTone,
        sandhiNote: "",
        footId: idx,
        branchTag: "",
        userOverridden
      };
    });

    // Step 2: Word-aligned prosodic feet using real Chinese word segmentation (Intl.Segmenter + affix/compound merger)
    const segWords = segmentHanziRun(runStr);
    let wCursor = 0;
    let wid = 0;
    segWords.forEach((w) => {
      const wLen = Array.from(w).length;
      for (let k = 0; k < wLen && wCursor + k < n; k++) {
        tokens[wCursor + k].wordId = wid;
        tokens[wCursor + k].wordText = w;
        tokens[wCursor + k].wordStart = wCursor;
        tokens[wCursor + k].wordEnd = wCursor + wLen;
        tokens[wCursor + k].footId = wid;
      }
      wCursor += wLen;
      wid++;
    });

    // Refine prosodic foot tags (right-branching [σ [σ σ]], left-branching [[σ σ] σ], and clitic attachment)
    let i = 0;
    while (i < n) {
      const curW = tokens[i].wordText || tokens[i].char;
      const curLen = tokens[i].wordEnd - tokens[i].wordStart;
      // Right-branching proclitic (1 char) + disyllabic word: [σ [σ σ]] (e.g. 很 | 美好)
      if (curLen === 1 && RIGHT_BRANCH_PROCLITICS.has(curW) && i + 2 < n && tokens[i + 1].wordEnd - tokens[i + 1].wordStart === 2) {
        tokens[i].branchTag = "R_HEAD";
        tokens[i + 1].branchTag = "R_INNER";
        tokens[i + 2].branchTag = "R_INNER";
        i += 3;
        continue;
      }
      // Left-branching 3-char derived word: [[σ σ] σ] (e.g. 管理者, 展览馆)
      if (curLen === 3 && LEFT_BRANCH_SUFFIXES.has(tokens[i + 2].char)) {
        tokens[i].branchTag = "L_SUPER";
        tokens[i + 1].branchTag = "L_SUPER";
        tokens[i + 2].branchTag = "L_SUFFIX";
      }
      // Attach trailing neutral clitic (e.g. 了/着/过/的) to preceding host word's prosodic foot
      const endPos = tokens[i].wordEnd;
      if (endPos < n && tokens[endPos].wordEnd - tokens[endPos].wordStart === 1 && tokens[endPos].tone === 0) {
        tokens[endPos].footId = tokens[i].footId;
      }
      i = Math.max(i + 1, endPos);
    }

    // 一 / 不 sandhi
    const ord = new Set("第初十廿零唯统万千百");
    for (let k = 0; k < n; k++) {
      const cur = tokens[k];
      const nxt = tokens[k + 1];
      const prv = tokens[k - 1];
      if (cur.char === "不" && nxt) {
        if (prv && prv.char === nxt.char) {
          cur.tone = 0;
          cur.sandhiNote = "轻";
        } else if (nxt.tone === 4) {
          cur.tone = 2;
          cur.sandhiNote = "变2";
        }
      } else if (cur.char === "一" && nxt && !(prv && ord.has(prv.char))) {
        if (nxt.tone === 4 || nxt.char === "个") {
          cur.tone = 2;
          cur.sandhiNote = "变2";
        } else if (nxt.tone >= 1 && nxt.tone <= 3) {
          cur.tone = 4;
          cur.sandhiNote = "变4";
        }
      }
    }

    // Cyclic T3 sandhi
    for (let k = 0; k < n - 1; k++) {
      if (tokens[k].tone === 3 && tokens[k + 1].tone === 3 && tokens[k].footId === tokens[k + 1].footId) {
        tokens[k].tone = 2;
        tokens[k].sandhiNote = "词内2";
      }
    }
    for (let k = 0; k < n - 1; k++) {
      if (tokens[k].tone === 3 && tokens[k + 1].tone === 3) {
        tokens[k].tone = 2;
        tokens[k].sandhiNote = "跨步2";
      }
    }

    // Chao pitch targets + AISHELL-3 syllable surprisal
    for (let k = 0; k < n; k++) {
      const t = tokens[k];
      const prv = tokens[k - 1];
      const nxt = tokens[k + 1];
      t.pySymbol = toPySym(t.pyRaw, t.tone);
      const atonal = (t.pyRaw || "").toLowerCase().replace(/ü/g, "v");
      t.atonal = atonal;
      const st = t.tone === 5 ? 0 : t.tone;
      t.sylSurprisal = atonal ? AISHELL_SYL_SURP[atonal + String(st)] || AISHELL_DEFAULT_SURP : 8.5;

      if (t.tone === 1) {
        t.f0Onset = 5.0;
        t.f0Offset = 5.0;
      } else if (t.tone === 2) {
        t.f0Onset = 3.0;
        t.f0Offset = 5.0;
      } else if (t.tone === 3) {
        t.f0Onset = 2.0;
        t.f0Offset = nxt ? 1.1 : 3.6;
      } else if (t.tone === 4) {
        t.f0Onset = 5.0;
        t.f0Offset = 1.0;
      } else {
        if (prv && prv.lexTone === 3) {
          t.f0Onset = 3.2;
          t.f0Offset = 3.3;
        } else {
          t.f0Onset = 3.0;
          t.f0Offset = 2.0;
        }
      }
      t.upwardReset = prv ? Math.max(0, t.f0Onset - prv.f0Offset) : 0;
    }

    return tokens;
  }

  // ===========================================================================
  // 5. Locked Terms, Paragraphs & Core Analyzer
  // ===========================================================================
  function buildLockedMask(text) {
    const mask = new Array(text.length).fill(false);
    // 1. User-specified rigid terms whitelist
    state.lockedTerms.forEach((term) => {
      const clean = term.trim();
      if (clean.length < 2) return;
      let pos = 0;
      while ((pos = text.indexOf(clean, pos)) !== -1) {
        for (let k = pos; k < pos + clean.length; k++) mask[k] = true;
        pos += clean.length;
      }
    });
    // 2. Auto-lock proper titles inside 《...》 (book titles, cultivation techniques, sect manuals)
    const titleRe = /《([^》\r\n]{2,20})》/g;
    let tm;
    while ((tm = titleRe.exec(text)) !== null) {
      for (let k = tm.index; k < tm.index + tm[0].length; k++) mask[k] = true;
    }
    return mask;
  }

  const HANZI_RE = /[\u4e00-\u9fa5]/;
  const CLAUSE_SPLIT_MERGE_ENUM_RE = /([，。！？；：——……\n\r]+)/;
  const CLAUSE_SPLIT_LEGACY_RE = /([，。！？；：、——……\n\r]+)/;
  const FUNC_CHAR_SET = new Set("的了着过在从把被向对与和及或而但又也都很更最太只已正刚将能会可要让给为以于之其这那你我他她它");

  function splitParagraphs(rawText) {
    const text = rawText || "";
    const out = [];
    const re = /[^\r\n]+/g;
    let m;
    while ((m = re.exec(text)) !== null) {
      const seg = m[0];
      if (!seg.trim()) continue;
      const hz = (seg.match(/[\u4e00-\u9fa5]/g) || []).length;
      out.push({ index: out.length, text: seg, start: m.index, end: m.index + seg.length, hanziCount: hz });
    }
    return out;
  }

  function suggestSplitHint(cl) {
    const toks = cl.tokens || [];
    if (!toks.length) return `在中间动词或转折处加一个逗号，把每句压到 ${state.breathLimit} 字以内。`;
    // Build word list for this clause
    const words = [];
    let i = 0;
    while (i < toks.length) {
      const startTok = toks[i];
      let j = i + 1;
      while (j < toks.length && toks[j].wordGlobalStart === startTok.wordGlobalStart) j++;
      words.push({
        text: toks.slice(i, j).map((t) => t.char).join(""),
        charPos: i,
        len: j - i
      });
      i = j;
    }
    const cueWords = new Set(["但是", "而且", "并且", "因此", "所以", "同时", "正在", "为了", "通过", "以及", "关于", "对于", "用于", "用来", "能够", "需要"]);
    for (const w of words) {
      if (cueWords.has(w.text) && w.charPos >= 5 && w.charPos <= toks.length - 5) {
        return `建议在「${w.text}」前加逗号断开，分成两句短气群。`;
      }
    }
    // Pick a natural word boundary closest to midpoint, never splitting inside two consecutive 1-char tokens (e.g. person names 李|维)
    const mid = Math.floor(toks.length / 2);
    let bestIdx = -1;
    let bestDist = 999;
    for (let wi = 1; wi < words.length - 1; wi++) {
      const prevW = words[wi - 1];
      const curW = words[wi];
      if (prevW.len === 1 && curW.len === 1) continue;
      const d = Math.abs(curW.charPos - mid);
      if (d < bestDist && curW.charPos >= 5 && curW.charPos <= toks.length - 5) {
        bestDist = d;
        bestIdx = wi;
      }
    }
    if (bestIdx !== -1) {
      const prevW = words[bestIdx - 1];
      const curW = words[bestIdx];
      return `建议在「${prevW.text}」与「${curW.text}」之间加逗号或改拆两句，压到 ${state.breathLimit} 字以内。`;
    }
    return `在中间动词或转折处加一个逗号，把每句压到 ${state.breathLimit} 字以内。`;
  }

  function snapToWordBounds(firstTok, lastTok) {
    const s = typeof firstTok.wordGlobalStart === "number" ? firstTok.wordGlobalStart : firstTok.globalIndex;
    const e = typeof lastTok.wordGlobalEnd === "number" ? lastTok.wordGlobalEnd : lastTok.globalIndex + 1;
    return [s, e];
  }

  function analyzeFullText(rawText) {
    const text = rawText || "";
    const lockedMask = buildLockedMask(text);
    const charTokens = [];
    let idx = 0;

    while (idx < text.length) {
      if (HANZI_RE.test(text[idx])) {
        let end = idx + 1;
        while (end < text.length && HANZI_RE.test(text[end])) end++;
        const analyzed = analyzeChineseRun(text.slice(idx, end));
        for (let k = 0; k < analyzed.length; k++) {
          const a = analyzed[k];
          charTokens.push({
            ...a,
            isHanzi: true,
            globalIndex: idx + k,
            wordGlobalStart: idx + (typeof a.wordStart === "number" ? a.wordStart : k),
            wordGlobalEnd: idx + (typeof a.wordEnd === "number" ? a.wordEnd : k + 1),
            isLocked: lockedMask[idx + k]
          });
        }
        idx = end;
      } else {
        charTokens.push({ char: text[idx], isHanzi: false, globalIndex: idx, isLocked: false });
        idx++;
      }
    }

    const clauses = [];
    let cursor = 0;
    const splitRe = state.mergeEnumPause ? CLAUSE_SPLIT_MERGE_ENUM_RE : CLAUSE_SPLIT_LEGACY_RE;
    const parts = text.split(splitRe);
    for (let i = 0; i < parts.length; i += 2) {
      const content = parts[i] || "";
      const punct = parts[i + 1] || "";
      const start = cursor;
      const end = cursor + content.length;
      const fullEnd = end + punct.length;
      const toks = charTokens.slice(start, end).filter((t) => t.isHanzi);
      if (content.trim().length > 0 || toks.length > 0) {
        clauses.push({ id: clauses.length, text: content, punct, start, end, fullEnd, hanziCount: toks.length, tokens: toks });
      }
      cursor = fullEnd;
    }

    const issues = [];
    let nextId = 1;
    function pushIssue(type, start, end, snippet, phonetics, reason, fix, clauseId) {
      if (end <= start) return;
      const sig = `${type}:${snippet}`;
      const ignored = state.ignoredSigs.has(sig);
      issues.push({
        id: nextId++,
        sig,
        ignored,
        type,
        priority: ISSUE_TYPES[type].priority,
        start,
        end,
        snippet,
        phonetics,
        reason,
        fix,
        clauseId
      });
    }

    let t3TrigramClusters = 0;
    let f0UpJumpSum = 0;
    let toneSurprisalSum = 0;
    let tonePairCnt = 0;
    let ocpLogOeSum = 0;
    let ocpPairCnt = 0;
    let deCount = 0;
    let modalLightCount = 0;
    let heterotoneW2Count = 0;
    let pw1 = 0;
    let pw2 = 0;
    let pw3plus = 0;
    let heavyCompoundCount = 0;
    const allSylSurp = [];
    const clauseFinalTones = [];

    clauses.forEach((cl) => {
      const toks = cl.tokens;
      const n = toks.length;
      if (!n) return;

      let fIdx = 0;
      while (fIdx < n) {
        let fEnd = fIdx + 1;
        while (fEnd < n && toks[fEnd].footId === toks[fIdx].footId) fEnd++;
        const fLen = fEnd - fIdx;
        if (fLen === 1) pw1++;
        else if (fLen === 2) pw2++;
        else pw3plus++;
        fIdx = fEnd;
      }

      const clDe = toks.filter((t) => t.char === "的").length;
      deCount += clDe;
      toks.forEach((t) => {
        if (STANDARD_MODAL_CLITICS.has(t.char) || (state.southernProseProtect && SOUTHERN_MODAL_CLITICS.has(t.char))) {
          modalLightCount++;
        }
      });

      // 1) Right-branching / cross-foot >=3 T3 (disyllabic [3+3] = 0 err, left [[3 3] 3] = exempt)
      let r = 0;
      while (r < n) {
        if (toks[r].lexTone === 3) {
          let e = r + 1;
          while (e < n && toks[e].lexTone === 3) e++;
          const len = e - r;
          if (len >= 3) {
            t3TrigramClusters += len - 2;
            const seg = toks.slice(r, e);
            const isLeftBenign =
              len === 3 &&
              seg[0].footId === seg[1].footId &&
              (seg[2].footId === seg[1].footId || LEFT_BRANCH_SUFFIXES.has(seg[2].char));
            const unlockedT3 = seg.filter((t) => !t.isLocked).length;
            if (!isLeftBenign && unlockedT3 >= 2) {
              const [sIdx, eIdx] = snapToWordBounds(seg[0], seg[seg.length - 1]);
              const isRight = len === 3 && seg[0].footId !== seg[1].footId && seg[1].footId === seg[2].footId;
              pushIssue(
                "TONE3_JAM",
                sIdx,
                eIdx,
                text.slice(sIdx, eIdx),
                seg.map((t) => `${t.char}(${t.pySymbol})`).join(" "),
                isRight
                  ? `「${text.slice(sIdx, eIdx)}」是右分支三连三声，读起来要先压低再扬起再压低，容易发沉。`
                  : `连续 ${len} 个三声字挤在一起，读起来声调打架。`,
                `把「${seg[0].char}」或后半个词换成一/二声近义词（例如“很”改“极/真”，“也”改“还”），立刻就顺。`,
                cl.id
              );
            }
          }
          r = e;
        } else {
          r++;
        }
      }

      // 2) Consecutive T4 falling-tone hammer (exempts locked terminology & soft function-word chains; word-aligned)
      const T4_SOFT_CHARS = new Set("的是在就这那要会不去下到又也但");
      let r4 = 0;
      while (r4 < n) {
        if (toks[r4].tone === 4) {
          let e4 = r4 + 1;
          while (e4 < n && toks[e4].tone === 4) e4++;
          const seg = toks.slice(r4, e4);
          const contentT4 = seg.filter(
            (t) => !t.isLocked && !T4_SOFT_CHARS.has(t.char) && !T4_SOFT_FUNC_WORDS.has(t.wordText || "")
          ).length;
          if (e4 - r4 >= state.tone4Limit && contentT4 >= 3) {
            const [sIdx, eIdx] = snapToWordBounds(seg[0], seg[seg.length - 1]);
            pushIssue(
              "TONE4_BOMB",
              sIdx,
              eIdx,
              text.slice(sIdx, eIdx),
              seg.map((t) => `${t.char}(${t.pySymbol})`).join(" "),
              `连续 ${e4 - r4} 个四声实词连着砸下来，读感发硬、像敲木鱼。`,
              `把中间一两个四声词换成平声（一/二声）近义词，或拆开加个轻声词缓冲。`,
              cl.id
            );
          }
          r4 = e4;
        } else {
          r4++;
        }
      }

      // Transitions & OCP
      for (let k = 0; k < n - 1; k++) {
        const t1 = toks[k];
        const t2 = toks[k + 1];
        f0UpJumpSum += t2.upwardReset;
        const st1 = String(t1.tone === 0 ? 5 : t1.tone);
        const st2 = String(t2.tone === 0 ? 5 : t2.tone);
        const prob = (AISHELL_TONE_TRANS[st1] && AISHELL_TONE_TRANS[st1][st2]) || 0.05;
        toneSurprisalSum += -Math.log2(Math.max(prob, 1e-4));
        tonePairCnt++;
        if (t1.group !== "zero" && t2.group !== "zero") {
          const oe = AISHELL_OCP_OE[`${t1.group}->${t2.group}`] || 1.0;
          ocpLogOeSum += Math.log2(Math.max(oe, 0.1));
          ocpPairCnt++;
        }
      }

      // 3) Dialect-aware segmental checks (word-aligned snippets; stricter nasal check to avoid false alarms)
      if (state.dialectMode === "broadcast") {
        for (let si = 0; si <= n - 4; si++) {
          const win = toks.slice(si, Math.min(n, si + 6));
          const sibs = win.filter((t) => t.group === "retroflex" || t.group === "dental_sib");
          let sw = 0;
          for (let j = 1; j < sibs.length; j++) if (sibs[j].group !== sibs[j - 1].group) sw++;
          if (sibs.length >= 4 && sw >= 2) {
            const [sIdx, eIdx] = snapToWordBounds(sibs[0], sibs[sibs.length - 1]);
            pushIssue(
              "TONGUE_TWISTER",
              sIdx,
              eIdx,
              text.slice(sIdx, eIdx),
              sibs.map((t) => `${t.char}[${t.initial}]`).join(" "),
              `平翘舌（z/c/s 与 zh/ch/sh）来回切换 ${sw} 次，快读容易大舌头。`,
              `换掉其中一个平舌或翘舌词；如果不用于口播，可在偏好设置切为「纯书面默读」。`,
              cl.id
            );
            si += 4;
          }
        }
        // Strictly adjacent -n <-> -ng switches (no open/neutral syllable buffer) so natural prose like "灯晃着昏黄" won't misfire
        for (let ni = 0; ni <= n - 4; ni++) {
          const win = toks.slice(ni, Math.min(n, ni + 5));
          let adjSw = 0;
          let firstNas = null;
          let lastNas = null;
          for (let j = 1; j < win.length; j++) {
            const a = win[j - 1];
            const b = win[j];
            if (a.nasal !== "open" && b.nasal !== "open" && a.nasal !== b.nasal) {
              adjSw++;
              if (!firstNas) firstNas = a;
              lastNas = b;
            }
          }
          if (adjSw >= 2 && firstNas && lastNas) {
            const [sIdx, eIdx] = snapToWordBounds(firstNas, lastNas);
            pushIssue(
              "RHYME_NASAL",
              sIdx,
              eIdx,
              text.slice(sIdx, eIdx),
              win.filter((t) => t.nasal !== "open").map((t) => `${t.char}(-${t.final})`).join(" "),
              `相邻字前后鼻音（-n 与 -ng）紧贴着连续切换 ${adjSw} 次，口播容易发粘。`,
              `换掉其中一个鼻音词，中间穿插开尾音节字就清爽了。`,
              cl.id
            );
            ni += 3;
          }
        }
      } else if (state.dialectMode === "southern") {
        for (let si = 0; si <= n - 4; si++) {
          const win = toks.slice(si, Math.min(n, si + 6));
          const nl = win.filter((t) => t.initial === "n" || t.initial === "l");
          const fh = win.filter((t) => t.initial === "f" || t.initial === "h");
          let nlSw = 0;
          let fhSw = 0;
          for (let j = 1; j < nl.length; j++) if (nl[j].initial !== nl[j - 1].initial) nlSw++;
          for (let j = 1; j < fh.length; j++) if (fh[j].initial !== fh[j - 1].initial) fhSw++;
          if ((nl.length >= 3 && nlSw >= 2) || (fh.length >= 3 && fhSw >= 2)) {
            const grp = nlSw >= 2 ? nl : fh;
            const [sIdx, eIdx] = snapToWordBounds(grp[0], grp[grp.length - 1]);
            pushIssue(
              "TONGUE_TWISTER",
              sIdx,
              eIdx,
              text.slice(sIdx, eIdx),
              grp.map((t) => `${t.char}[${t.initial}]`).join(" "),
              nlSw >= 2 ? "n 和 l 声母密集交替，南方口音快读容易糊成一团。" : "f 和 h 声母密集交替，快读容易串音。",
              "把其中一个 n/l 或 f/h 开头的词换成别的声母近义词。",
              cl.id
            );
            si += 4;
          }
        }
      }

      // 4) Long breath clause (merged cleanly with trochaic-deficit note to prevent duplicate card spam on the same sentence)
      const nonDeLights = toks.filter(
        (t) => (t.tone === 0 && t.char !== "的") || (state.southernProseProtect && SOUTHERN_MODAL_CLITICS.has(t.char))
      ).length;
      const lacksTrochee = !state.southernProseProtect && nonDeLights === 0;

      if (n > state.breathLimit) {
        pushIssue(
          "BREATH_LONG",
          cl.start,
          cl.end,
          cl.text,
          `单句 ${n} 字（上限 ${state.breathLimit} 字）${lacksTrochee ? " · 且0轻声" : ""}`,
          lacksTrochee
            ? `这一句一口气写了 ${n} 个字没有逗号停顿，而且全句都是硬邦邦的满调词没有轻声透气。`
            : `这一句一口气写了 ${n} 个字没有逗号停顿，读起来发喘、抓不住重点。`,
          suggestSplitHint(cl),
          cl.id
        );
      } else if (lacksTrochee && n >= 20) {
        pushIssue(
          "TROCHAIC_DEFICIT",
          cl.start,
          cl.end,
          cl.text,
          `${n} 字全满调，0 轻声缓冲`,
          `整句 ${n} 个字全是重读满调词，没有一个轻声字透气，默读也觉得发紧发闷。`,
          `把一两个书面双字词换成带“了/着/过”的活词，或拆短句子；若写雅言/港台风格可在偏好开启「南方/雅言保护」。`,
          cl.id
        );
      }

      // 5) Word-level Heavy Compound Noun Stacking (>=3 consecutive noun-like words, >=9σ, zero verbs/numerals/function words)
      if (state.checkHeavyCompound) {
        const clWords = [];
        let wi = 0;
        while (wi < n) {
          let wj = wi + 1;
          while (wj < n && toks[wj].wordGlobalStart === toks[wi].wordGlobalStart) wj++;
          clWords.push({
            toks: toks.slice(wi, wj),
            text: toks.slice(wi, wj).map((t) => t.char).join("")
          });
          wi = wj;
        }
        const isNounLikeWord = (w) => {
          if (w.text.length < 2) return false; // Single-char words (里/中/位/一/来/去/说) break noun-compound stacks
          if (NON_NOUN_BREAK_WORDS.has(w.text)) return false;
          if (/[一二三四五六七八九十百千万亿两\d]/.test(w.text)) return false;
          if (w.toks.some((t) => FUNC_CHAR_SET.has(t.char) || t.tone === 0)) return false;
          return true;
        };
        let ws = 0;
        while (ws < clWords.length) {
          if (isNounLikeWord(clWords[ws])) {
            let we = ws + 1;
            while (
              we < clWords.length &&
              isNounLikeWord(clWords[we]) &&
              clWords[we].toks[0].globalIndex === clWords[we - 1].toks[clWords[we - 1].toks.length - 1].globalIndex + 1
            ) {
              we++;
            }
            const wordRun = clWords.slice(ws, we);
            const runToks = wordRun.flatMap((w) => w.toks);
            const unlocked = runToks.filter((t) => !t.isLocked).length;
            if (wordRun.length >= 3 && runToks.length >= 9 && unlocked >= 5) {
              heavyCompoundCount++;
              const sIdx = runToks[0].globalIndex;
              const eIdx = runToks[runToks.length - 1].globalIndex + 1;
              pushIssue(
                "HEAVY_COMPOUND",
                sIdx,
                eIdx,
                text.slice(sIdx, eIdx),
                `连续 ${wordRun.length} 个实词连堆 (${wordRun.map((w) => w.text).join(" / ")} · ${runToks.length}字)`,
                `连续 ${wordRun.length} 个名词性硬词直接拼成 ${runToks.length} 字长串，像翻译标题或公文堆料。`,
                `把「${wordRun.map((w) => w.text).join(" + ")}」拆开，加个简短动词或改为主谓短句松开节奏。`,
                cl.id
              );
            }
            ws = we;
          } else {
            ws++;
          }
        }
      }

      // 6) Multi-'的' left-branching lock
      if (clDe >= state.deLimit) {
        pushIssue(
          "DE_NOMINAL",
          cl.start,
          cl.end,
          cl.text,
          `单句含 ${clDe} 个“的”`,
          `一句里套了 ${clDe} 个“的”，定语一层压一层，典型的翻译腔/AI 长定语。`,
          `删掉多余的“的”，把最长的那段定语直接拆成前面独立的一小句。`,
          cl.id
        );
      }

      // 7) Cross-Word Proximate Heterotone Clash (excludes lexicalized intra-word pairs; deduplicates same-span collisions)
      clauseFinalTones.push({ tone: toks[n - 1].tone, tok: toks[n - 1], clauseId: cl.id });
      const clSurp = [];
      const seenHeteroSpans = new Set();
      for (let k = 0; k < n; k++) {
        const ti = toks[k];
        allSylSurp.push(ti.sylSurprisal);
        clSurp.push(ti.sylSurprisal);
        for (let d = 1; d <= 2; d++) {
          if (k + d < n) {
            const tj = toks[k + d];
            if (ti.char !== tj.char && ti.atonal && ti.atonal === tj.atonal && ti.tone !== tj.tone) {
              heterotoneW2Count++;
              const sameWord = ti.wordGlobalStart === tj.wordGlobalStart;
              if (!sameWord && !(ti.isLocked && tj.isLocked)) {
                const [sIdx, eIdx] = snapToWordBounds(ti, tj);
                const spanKey = `${sIdx}:${eIdx}`;
                if (!seenHeteroSpans.has(spanKey)) {
                  seenHeteroSpans.add(spanKey);
                  pushIssue(
                    "HETEROTONE_SYL",
                    sIdx,
                    eIdx,
                    text.slice(sIdx, eIdx),
                    `${ti.char}(${ti.pySymbol}) ↔ ${tj.char}(${tj.pySymbol})`,
                    `「${text.slice(sIdx, eIdx)}」里的「${ti.char}」和「${tj.char}」跨词撞音（同音不同调），读起来容易嘴瓢。`,
                    `把「${ti.wordText || ti.char}」或「${tj.wordText || tj.char}」换个不同读音的近义词（避开 [${ti.atonal}] 音）。`,
                    cl.id
                  );
                }
              }
            }
          }
        }
      }

      // 8) Flat UID (tightened threshold to avoid false alarms on natural human speech)
      if (n >= 16) {
        let step = 0;
        for (let u = 1; u < clSurp.length; u++) step += Math.abs(clSurp[u] - clSurp[u - 1]);
        const meanStep = step / (clSurp.length - 1);
        if (meanStep < 1.5) {
          pushIssue(
            "UID_FLAT",
            cl.start,
            cl.end,
            cl.text,
            `语音起伏 |ΔI|=${meanStep.toFixed(2)} bits`,
            `整句全在用最常见的通用抽象词匀速平推，读完没记忆点，AI 腔较重。`,
            `把泛泛的双字抽象词换成有画面感的具体名词或干脆的单字动词。`,
            cl.id
          );
        }
      }
    });

    // 9) Consecutive clause-final same tone
    for (let f = 0; f <= clauseFinalTones.length - 3; ) {
      const ft0 = clauseFinalTones[f].tone;
      if (ft0 >= 1 && ft0 <= 4) {
        let fe = f + 1;
        while (fe < clauseFinalTones.length && clauseFinalTones[fe].tone === ft0) fe++;
        if (fe - f >= 3) {
          const run = clauseFinalTones.slice(f, fe);
          const last = run[run.length - 1].tok;
          const [sIdx, eIdx] = snapToWordBounds(last, last);
          const toneName = ["", "一声", "二声", "三声", "四声"][ft0];
          pushIssue(
            "FINAL_TONE_REP",
            sIdx,
            eIdx,
            text.slice(sIdx, eIdx),
            `连续 ${run.length} 句末字同为${toneName}：${run.map((x) => x.tok.char).join("→")}`,
            `连续 ${run.length} 个分句全用${toneName}结尾（${run.map((x) => x.tok.char).join(" / ")}），句尾像顺拐一样发平。`,
            `把最后一句的结尾词「${text.slice(sIdx, eIdx)}」换个声调不同的词，或微调词序错开落调。`,
            run[run.length - 1].clauseId
          );
        }
        f = fe;
      } else {
        f++;
      }
    }

    // 10) Formal verb nominalization (word-aligned)
    const NOM_RE =
      /(?:进行|实现|完成|展开|作出|予以)了?(?:一次|一番|全面|深度|系统|有效|快速)?[\u4e00-\u9fa5]{2,4}|(?:建立|构建|置身)在[\u4e00-\u9fa5，、]{4,22}之上|(?:在|当)[\u4e00-\u9fa5]{3,16}的(?:进程|框架|语境|背景|视野|维度)(?:中|下)|正在[\u4e00-\u9fa5]{2,10}地[\u4e00-\u9fa5]{2,12}的/g;
    let nm;
    while ((nm = NOM_RE.exec(text)) !== null) {
      const mc = clauses.find((c) => nm.index >= c.start && nm.index < c.fullEnd);
      const startTok = charTokens[nm.index];
      const endTok = charTokens[Math.min(text.length - 1, nm.index + nm[0].length - 1)];
      const [sIdx, eIdx] = startTok && endTok && startTok.isHanzi && endTok.isHanzi ? snapToWordBounds(startTok, endTok) : [nm.index, nm.index + nm[0].length];
      const rawHit = text.slice(sIdx, eIdx);
      const stripped = rawHit.replace(/^(?:进行|实现|完成|展开|作出|予以)了?/, "");
      pushIssue(
        "DE_NOMINAL",
        sIdx,
        eIdx,
        rawHit,
        `套壳表达「${rawHit}」`,
        `「${rawHit}」用形式动词或欧化包孕把真正动作包起来了，啰嗦且像机器翻译。`,
        stripped !== rawHit ? `直接去掉前面虚壳，改成「${stripped}」或更直白的动词。` : `拆掉长包孕结构，直接用短主谓句把动作亮出来。`,
        mc ? mc.id : 0
      );
    }

    // 11) Isochronous metronome
    if (state.checkMetronome && clauses.length >= 3) {
      for (let m = 0; m <= clauses.length - 3; ) {
        const c1 = clauses[m];
        const c2 = clauses[m + 1];
        const c3 = clauses[m + 2];
        if (
          c1.hanziCount >= 6 &&
          c2.hanziCount >= 6 &&
          c3.hanziCount >= 6 &&
          Math.max(c1.hanziCount, c2.hanziCount, c3.hanziCount) -
            Math.min(c1.hanziCount, c2.hanziCount, c3.hanziCount) <=
            1
        ) {
          let me = m + 2;
          while (me + 1 < clauses.length && Math.abs(clauses[me + 1].hanziCount - c1.hanziCount) <= 1) me++;
          pushIssue(
            "METRONOME",
            c1.start,
            clauses[me].end,
            text.slice(c1.start, clauses[me].end),
            `连续 ${me - m + 1} 句等长 (${clauses.slice(m, me + 1).map((c) => c.hanziCount + "字").join(" / ")})`,
            `连续 ${me - m + 1} 句字数几乎一模一样，读起来像节拍器敲点（若是有意排比可点忽略）。`,
            `把其中一句压短到 4~6 字收尾，或者把相邻两句合并成一句长句，打破等长感。`,
            c1.id
          );
          m = me + 1;
        } else {
          m++;
        }
      }
    }

    // 12) Optional lexical clichés
    if (state.checkCliche) {
      AI_PATTERNS.forEach((pat) => {
        if (!pat.modes.includes(state.mode)) return;
        pat.re.lastIndex = 0;
        let cm;
        while ((cm = pat.re.exec(text)) !== null) {
          const mc = clauses.find((c) => cm.index >= c.start && cm.index < c.fullEnd);
          pushIssue("AI_CLICHE", cm.index, cm.index + cm[0].length, cm[0], `套话「${cm[0]}」`, pat.reason, pat.fix, mc ? mc.id : 0);
        }
      });
    }

    issues.sort((a, b) => a.start - b.start || b.end - b.start - (a.end - a.start));
    const activeIssues = issues.filter((it) => !it.ignored);

    // Statistics & Haldane unbiased + Empirical Bayes shrinkage
    const allHanzi = charTokens.filter((t) => t.isHanzi);
    const totalHanzi = allHanzi.length;
    const toneCounts = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0 };
    let unlockedHanzi = 0;
    let unlockedT4 = 0;
    allHanzi.forEach((t) => {
      toneCounts[t.tone] = (toneCounts[t.tone] || 0) + 1;
      if (!t.isLocked) {
        unlockedHanzi++;
        if (t.tone === 4) unlockedT4++;
      }
    });

    const lens = clauses.map((c) => c.hanziCount).filter((l) => l > 0);
    const mClauses = lens.length;
    const avgLen = mClauses ? lens.reduce((a, b) => a + b, 0) / mClauses : 0;
    const maxLen = mClauses ? Math.max(...lens) : 0;

    const priorCv = state.lrModel.means[0];
    const priorNpvi = state.lrModel.means[1];
    const priorFinalRep = state.lrModel.means[10] || 31.6301;

    let cvRaw = 0;
    let cvEffective = priorCv;
    let npviRaw = priorNpvi;
    let npviEffective = priorNpvi;
    let shrinkWeight = 0;

    if (mClauses >= 2 && avgLen > 0) {
      const sdUnbiased = Math.sqrt(lens.reduce((acc, l) => acc + Math.pow(l - avgLen, 2), 0) / (mClauses - 1));
      cvRaw = (1 + 1 / (4 * mClauses)) * (sdUnbiased / avgLen);
      let pviSum = 0;
      for (let k = 1; k < mClauses; k++) {
        pviSum += Math.abs(lens[k] - lens[k - 1]) / Math.max(0.5 * (lens[k] + lens[k - 1]), 1e-6);
      }
      npviRaw = (100 * pviSum) / (mClauses - 1);
      shrinkWeight = (mClauses - 1) / (mClauses - 1 + 4.0);
      if (state.useShrinkage) {
        cvEffective = shrinkWeight * cvRaw + (1 - shrinkWeight) * priorCv;
        npviEffective = shrinkWeight * npviRaw + (1 - shrinkWeight) * priorNpvi;
      } else {
        cvEffective = cvRaw;
        npviEffective = npviRaw;
      }
    }

    let uidStd = 2.8495;
    let uidDiff = 2.813;
    if (allSylSurp.length >= 3) {
      const sm = allSylSurp.reduce((a, b) => a + b, 0) / allSylSurp.length;
      uidStd = Math.sqrt(allSylSurp.reduce((a, v) => a + Math.pow(v - sm, 2), 0) / allSylSurp.length);
      let ds = 0;
      for (let u = 1; u < allSylSurp.length; u++) ds += Math.abs(allSylSurp[u] - allSylSurp[u - 1]);
      uidDiff = ds / (allSylSurp.length - 1);
    }

    let finalToneRep = priorFinalRep;
    if (clauseFinalTones.length >= 2) {
      let same = 0;
      for (let k = 1; k < clauseFinalTones.length; k++) {
        if (clauseFinalTones[k].tone === clauseFinalTones[k - 1].tone) same++;
      }
      const rawRep = (same / (clauseFinalTones.length - 1)) * 100;
      finalToneRep = state.useShrinkage ? shrinkWeight * rawRep + (1 - shrinkWeight) * priorFinalRep : rawRep;
    }

    const t5RatioPct = totalHanzi ? (toneCounts[0] / totalHanzi) * 100 : 0;
    const t4RatioPct = totalHanzi ? (toneCounts[4] / totalHanzi) * 100 : 0;
    const freeT4Pct = unlockedHanzi ? (unlockedT4 / unlockedHanzi) * 100 : t4RatioPct;
    const modalPer100 = totalHanzi ? (modalLightCount / totalHanzi) * 100 : 0;
    const dePer100 = totalHanzi ? (deCount / totalHanzi) * 100 : 0;
    const t3Per100 = totalHanzi ? (t3TrigramClusters / totalHanzi) * 100 : 0;
    const heteroPer100 = totalHanzi ? (heterotoneW2Count / totalHanzi) * 100 : 0;
    const f0UpMean = tonePairCnt ? f0UpJumpSum / tonePairCnt : 0;
    const toneSurpMean = tonePairCnt ? toneSurprisalSum / tonePairCnt : 2.0807;
    const ocpMean = ocpPairCnt ? ocpLogOeSum / ocpPairCnt : 0;

    const countByType = {};
    Object.keys(ISSUE_TYPES).forEach((k) => (countByType[k] = 0));
    activeIssues.forEach((it) => (countByType[it.type] = (countByType[it.type] || 0) + 1));

    const axisACount =
      countByType.TONE3_JAM +
      countByType.TONE4_BOMB +
      countByType.TONGUE_TWISTER +
      countByType.RHYME_NASAL +
      countByType.BREATH_LONG;
    const axisBCount =
      countByType.TROCHAIC_DEFICIT +
      countByType.HETEROTONE_SYL +
      countByType.UID_FLAT +
      countByType.FINAL_TONE_REP +
      countByType.DE_NOMINAL +
      countByType.METRONOME +
      countByType.AI_CLICHE;
    const probeSCount = countByType.HEAVY_COMPOUND;

    const norm = Math.max(0.7, totalHanzi / 100);
    const f0JumpPenalty = f0UpMean > 1.72 ? (f0UpMean - 1.72) * 42 : 0;
    const axisTone = totalHanzi
      ? Math.max(15, Math.round(100 - (countByType.TONE3_JAM * 14 + countByType.TONE4_BOMB * 12) / norm - f0JumpPenalty))
      : 100;
    const ocpPenalty = state.dialectMode === "broadcast" && ocpMean < -0.025 ? Math.abs(ocpMean + 0.025) * 200 : 0;
    const axisInitial = totalHanzi ? Math.max(15, Math.round(100 - (countByType.TONGUE_TWISTER * 17) / norm - ocpPenalty)) : 100;
    const axisFinal = totalHanzi ? Math.max(20, Math.round(100 - (countByType.RHYME_NASAL * 14) / norm)) : 100;
    const overBreathRate = mClauses > 0 ? clauses.filter((c) => c.hanziCount > state.breathLimit).length / mClauses : 0;
    const axisBreath = totalHanzi ? Math.max(15, Math.round(100 - (countByType.BREATH_LONG * 18) / norm - overBreathRate * 22)) : 100;
    const fluencyScore = totalHanzi ? Math.round(axisTone * 0.3 + axisInitial * 0.25 + axisFinal * 0.17 + axisBreath * 0.28) : 0;

    const t5Prior = state.lrModel.means[4] || 5.6064;
    const effectiveT5 = state.southernProseProtect && t5RatioPct < t5Prior ? t5Prior : t5RatioPct;
    const featMap = {
      cv_iph: mClauses >= 2 ? cvEffective : priorCv,
      npvi_iph: mClauses >= 2 ? npviEffective : priorNpvi,
      mean_iph: avgLen || state.lrModel.means[2],
      de_per_100: dePer100,
      t5_ratio: effectiveT5,
      modal_clitic_per_100: modalPer100,
      uid_local_diff: uidDiff,
      uid_surp_std: uidStd,
      heterotone_syl_per_100: heteroPer100,
      t3_cluster_per_100: t3Per100,
      final_tone_rep: finalToneRep,
      tone_surprisal: toneSurpMean
    };

    let logit = state.lrModel.intercept;
    const lrContribs = [];
    state.lrModel.features.forEach((fn, i) => {
      const val = featMap[fn];
      const mu = state.lrModel.means[i];
      const sd = state.lrModel.stds[i];
      const beta = state.lrModel.betas[i];
      const z = Math.max(-3.2, Math.min(3.2, (val - mu) / sd));
      const c = z * beta;
      logit += c;
      lrContribs.push({ fname: fn, val, mu, sd, z, beta, contrib: c });
    });
    if (state.checkCliche && countByType.AI_CLICHE > 0) {
      logit += Math.min(1.2, (countByType.AI_CLICHE / norm) * 0.35);
    }

    const aiRisk = totalHanzi ? Math.round((1 / (1 + Math.exp(-logit))) * 100) : 0;
    const ciHalfWidth =
      totalHanzi === 0 ? 0 : mClauses <= 5 || totalHanzi < 70 ? Math.round(18 / Math.sqrt(Math.max(1, mClauses / 2))) : 0;
    const pwTotal = Math.max(1, pw1 + pw2 + pw3plus);

    return {
      text,
      charTokens,
      clauses,
      issues,
      activeIssues,
      countByType,
      axisACount,
      axisBCount,
      probeSCount,
      heavyCompoundCount,
      totalHanzi,
      mClauses,
      toneCounts,
      avgLen,
      maxLen,
      cvRaw,
      cv: cvEffective,
      npviRaw,
      npvi: npviEffective,
      shrinkWeight,
      uidDiff,
      uidStd,
      finalToneRep,
      heteroPer100,
      t5RatioPct,
      t4RatioPct,
      freeT4Pct,
      modalPer100,
      lockedHanziCount: totalHanzi - unlockedHanzi,
      ocpMean,
      f0UpMean,
      lrContribs,
      logit,
      fluencyScore,
      aiRisk,
      ciHalfWidth,
      pw2Pct: Math.round((pw2 / pwTotal) * 100)
    };
  }

  // Plain-language one-sentence verdict for instant comprehension
  function buildPlainVerdict(res) {
    if (!res || !res.totalHanzi) return "粘贴或输入文本后，这里会立刻给出整体结论和优先修改顺序。";
    const c = res.countByType;
    const problems = [];
    if (c.HETEROTONE_SYL > 0) problems.push(`${c.HETEROTONE_SYL} 处同音不同调打架`);
    if (c.TONE3_JAM > 0) problems.push(`${c.TONE3_JAM} 处三声折返拗口`);
    if (c.BREATH_LONG > 0) problems.push(`${c.BREATH_LONG} 句超长憋气（最长 ${res.maxLen} 字）`);
    if (c.TONE4_BOMB > 0) problems.push(`${c.TONE4_BOMB} 处连四声发硬`);
    if (c.TONGUE_TWISTER > 0) problems.push(`${c.TONGUE_TWISTER} 处声母绕口`);
    if (c.DE_NOMINAL > 0) problems.push(`${c.DE_NOMINAL} 处长定语/形式动词套壳`);
    if (c.TROCHAIC_DEFICIT > 0) problems.push(`${c.TROCHAIC_DEFICIT} 句硬词堆砌缺轻声`);
    if (c.METRONOME > 0) problems.push(`${c.METRONOME} 处连续等长排比`);
    if (c.HEAVY_COMPOUND > 0) problems.push(`${c.HEAVY_COMPOUND} 处多字硬词连堆`);
    if (c.FINAL_TONE_REP > 0) problems.push(`${c.FINAL_TONE_REP} 处句尾同调顺拐`);

    const overall =
      res.fluencyScore >= 82 && res.aiRisk <= 28
        ? "整体很顺、真人感强。"
        : res.fluencyScore >= 75 && res.aiRisk <= 35
          ? "整体较顺，局部有几处小毛病可顺手修掉。"
          : res.fluencyScore >= 75 && res.aiRisk > 35
            ? "读着还算顺，但有明显的 AI 模板节奏感。"
            : res.fluencyScore < 75 && res.aiRisk <= 35
              ? "真人感不错，但局部读起来有点拗口或太长。"
              : "既有点拗口、AI 模板感也偏重，建议按下方清单从上往下修。";

    if (!problems.length) {
      return `${overall} 未发现明显硬伤，可以直接定稿。`;
    }
    const topStr = problems.slice(0, 3).join("、");
    return `${overall} 优先处理：${topStr}。`;
  }

  // ===========================================================================
  // 6. Five-Profile Verifier (Fact-Anchor Lock + Particle-Stuffing + LCS Diff)
  // ===========================================================================
  function charJaccardDiff(a, b) {
    const s1 = Array.from((a || "").replace(/\s+/g, ""));
    const s2 = Array.from((b || "").replace(/\s+/g, ""));
    if (!s1.length) return 1;
    const m = new Map();
    s1.forEach((c) => m.set(c, (m.get(c) || 0) + 1));
    let inter = 0;
    s2.forEach((c) => {
      if (m.get(c) > 0) {
        inter++;
        m.set(c, m.get(c) - 1);
      }
    });
    return 1 - (2 * inter) / (s1.length + s2.length);
  }

  function extractFactAnchors(origText) {
    const text = origText || "";
    const anchors = new Set();
    const numRe = /\d+(?:\.\d+)?%?/g;
    let m;
    while ((m = numRe.exec(text)) !== null) anchors.add(m[0]);
    const cnNumRe = /[一二三四五六七八九十百千万亿两]{2,}(?:亿|万|千|百|岁|年|月|日|美元|元|成|倍)?/g;
    while ((m = cnNumRe.exec(text)) !== null) anchors.add(m[0]);
    state.lockedTerms.forEach((t) => {
      const clean = t.trim();
      if (clean.length >= 2 && text.includes(clean)) anchors.add(clean);
    });
    const quoteRe = /[“「‘]([^”」’\r\n]{2,10})[”」’]/g;
    while ((m = quoteRe.exec(text)) !== null) anchors.add(m[1]);
    const enRe = /[A-Za-z][A-Za-z0-9._-]{1,}/g;
    while ((m = enRe.exec(text)) !== null) anchors.add(m[0]);
    return Array.from(anchors);
  }

  function detectParticleStuffing(origRes, candRes) {
    const stuffed = [];
    const targets = new Set("了着呢吧啊嘛呀呗");
    candRes.clauses.forEach((cl) => {
      const cnt = {};
      cl.tokens.forEach((t) => {
        if (targets.has(t.char)) cnt[t.char] = (cnt[t.char] || 0) + 1;
      });
      Object.entries(cnt).forEach(([ch, c]) => {
        if (c >= 3) stuffed.push(`${ch}×${c}`);
      });
    });
    const origModal = origRes.modalPer100 || 0;
    const candModal = candRes.modalPer100 || 0;
    const surge = candModal - origModal > 5.0 && candModal > 7.0;
    return {
      isStuffed: stuffed.length > 0 || surge,
      reason: stuffed.length ? `虚词刷分(${stuffed[0]})` : surge ? `语气词暴涨(+${(candModal - origModal).toFixed(1)}/百)` : ""
    };
  }

  function renderCharDiffHtml(origStr, candStr) {
    const a = Array.from(origStr || "");
    const b = Array.from(candStr || "");
    const escLocal = (s) =>
      String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    if (a.length * b.length > 360000) return escLocal(candStr || "");
    const n = a.length;
    const m = b.length;
    const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
        else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
    const ops = [];
    let i = 0;
    let j = 0;
    while (i < n && j < m) {
      if (a[i] === b[j]) {
        ops.push({ t: "=", ch: a[i] });
        i++;
        j++;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        ops.push({ t: "-", ch: a[i] });
        i++;
      } else {
        ops.push({ t: "+", ch: b[j] });
        j++;
      }
    }
    while (i < n) ops.push({ t: "-", ch: a[i++] });
    while (j < m) ops.push({ t: "+", ch: b[j++] });

    let html = "";
    let k = 0;
    while (k < ops.length) {
      const t = ops[k].t;
      let buf = "";
      while (k < ops.length && ops[k].t === t) {
        buf += ops[k].ch;
        k++;
      }
      const safe = escLocal(buf).replace(/\n/g, "<br/>");
      if (t === "=") html += safe;
      else if (t === "-") html += `<span class="diff-del">${safe}</span>`;
      else html += `<span class="diff-ins">${safe}</span>`;
    }
    return html;
  }

  function verifyAndRankCandidates(origRes, candidates, profileKey) {
    const prof = REWRITE_PROFILES[profileKey] || REWRITE_PROFILES.narrative;
    const anchors = extractFactAnchors(origRes.text);
    return candidates
      .map((candText, idx) => {
        const text = String(candText || "").trim();
        const res = analyzeFullText(text);
        const editRatio = charJaccardDiff(origRes.text, text);
        const hasBannedColloq = Boolean(prof.forbidColloquial && /[吧呢嘛啦咯啵咧呗]/.test(text));
        const hasBannedErhua = Boolean(prof.forbidErhua && /一点儿|这儿|那儿|哪儿|事儿|玩儿|歌儿|头儿|味儿/.test(text));

        const missingAnchors = anchors.filter((an) => !text.includes(an));
        const keptAnchors = anchors.length - missingAnchors.length;
        const anchorRatio = anchors.length ? keptAnchors / anchors.length : 1.0;
        const anchorOk = anchors.length === 0 || missingAnchors.length === 0 || (anchors.length >= 8 && anchorRatio >= 0.88);
        const stuff = detectParticleStuffing(origRes, res);

        const checks = [
          { ok: res.heteroPer100 === 0, tag: res.heteroPer100 === 0 ? "无同音异调" : `同音异调=${res.heteroPer100.toFixed(1)}` },
          { ok: res.maxLen <= prof.maxIph, tag: `最长句=${res.maxLen}字(≤${prof.maxIph})` },
          {
            ok: prof.minT5 === 0 ? true : res.t5RatioPct >= prof.minT5,
            tag: prof.minT5 === 0 ? `轻声=${res.t5RatioPct.toFixed(1)}%(雅言免罚)` : `轻声=${res.t5RatioPct.toFixed(1)}%(≥${prof.minT5}%)`
          },
          { ok: res.uidDiff >= prof.minUidDiff, tag: `起伏=${res.uidDiff.toFixed(2)}(≥${prof.minUidDiff})` }
        ];
        if (typeof prof.minCv === "number") {
          checks.push({ ok: res.cv >= prof.minCv, tag: `长短错落CV=${res.cv.toFixed(2)}(≥${prof.minCv})` });
        }
        if (typeof prof.minFluency === "number") {
          checks.push({ ok: res.fluencyScore >= prof.minFluency, tag: `顺口度=${res.fluencyScore}(≥${prof.minFluency})` });
        }
        if (anchors.length > 0) {
          checks.push({
            ok: anchorOk,
            tag: missingAnchors.length ? `事实锚点=${keptAnchors}/${anchors.length}(缺:${missingAnchors.slice(0, 2).join("/")})` : `事实锚点=${keptAnchors}/${anchors.length}`
          });
        }
        if (stuff.isStuffed) checks.push({ ok: false, tag: stuff.reason });

        const styleOk = editRatio <= prof.maxEditRatio && !hasBannedColloq && !hasBannedErhua;
        const styleTag = hasBannedColloq
          ? "违规含口语词"
          : hasBannedErhua
            ? "违规含儿化音"
            : `改动=${Math.round(editRatio * 100)}%(≤${Math.round(prof.maxEditRatio * 100)}%)`;
        checks.push({ ok: styleOk, tag: styleTag });

        const passCnt = checks.filter((c) => c.ok).length;
        const passFrac = passCnt / checks.length;
        const lenRatio = res.totalHanzi / Math.max(1, origRes.totalHanzi);
        const lenPen = lenRatio < 0.65 ? (0.65 - lenRatio) * 140 : 0;
        const anchorPen = (1 - anchorRatio) * 42;
        const stuffPen = stuff.isStuffed ? 28 : 0;
        const reward = passFrac * 110 + (100 - res.aiRisk) * 0.55 + res.fluencyScore * 0.45 - lenPen - anchorPen - stuffPen;

        return {
          idx: idx + 1,
          text,
          res,
          checks,
          passCnt,
          totalChecks: checks.length,
          missingAnchors,
          stuffed: stuff.isStuffed,
          reward: Number(reward.toFixed(1)),
          editRatio
        };
      })
      .sort((a, b) => b.reward - a.reward);
  }

  // Headless exports for Node.js verification
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      SAMPLES,
      MODE_DEFAULTS,
      REWRITE_PROFILES,
      ISSUE_TYPES,
      state,
      splitParagraphs,
      analyzeChineseRun,
      analyzeFullText,
      buildPlainVerdict,
      extractFactAnchors,
      detectParticleStuffing,
      renderCharDiffHtml,
      verifyAndRankCandidates,
      charJaccardDiff,
      AISHELL_SYL_SURP,
      DISYLLABIC_PW_SET,
      AISHELL_OCP_OE,
      AISHELL_TONE_TRANS,
      DEFAULT_LR_MODEL,
      BUILTIN_CHAR_MAP,
      BIGRAM_OVERRIDE_MAP,
      BIGRAM_NEUTRAL_MAP
    };
  }

  if (typeof document === "undefined") return;

  // ===========================================================================
  // 7. UI Helpers, Prompts & Clipboard
  // ===========================================================================
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function showToast(msg) {
    const b = document.getElementById("toastBox");
    if (!b) return;
    document.getElementById("toastMsg").textContent = msg;
    b.classList.remove("opacity-0", "translate-y-2");
    b.classList.add("opacity-100", "translate-y-0");
    clearTimeout(global.__tt);
    global.__tt = setTimeout(() => {
      b.classList.add("opacity-0", "translate-y-2");
      b.classList.remove("opacity-100", "translate-y-0");
    }, 2200);
  }

  function copyTextSafe(text, okMsg) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => showToast(okMsg)).catch(() => fallbackCopy(text, okMsg));
    } else {
      fallbackCopy(text, okMsg);
    }
  }

  function fallbackCopy(text, okMsg) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      showToast(okMsg);
    } catch (e) {
      showToast("请手动全选复制");
    }
    document.body.removeChild(ta);
  }

  function defaultProfileForMode() {
    if (state.southernProseProtect) return "southern";
    if (state.mode === "speech") return "broadcast";
    if (state.mode === "essay") return "formal";
    return "narrative";
  }

  function sortedActiveIssues(res) {
    return [...res.activeIssues].sort((a, b) => a.priority - b.priority || a.start - b.start);
  }

  function buildMarkdownReport(r) {
    const ordered = sortedActiveIssues(r);
    const lines = [
      `# 听风 · 文本诊断与修改清单`,
      `- **结果**：顺口度 ${r.fluencyScore}/100 · AI节律感 ${r.aiRisk}%${r.ciHalfWidth ? ` (±${r.ciHalfWidth}%)` : ""} · 待修 ${ordered.length} 处`,
      `- **总评**：${buildPlainVerdict(r)}`,
      ``,
      `## 逐条修改清单（按优先级排序）`
    ];
    if (!ordered.length) {
      lines.push(`- 未发现明显问题，可直接定稿。`);
    } else {
      ordered.forEach((it, i) => {
        const m = ISSUE_TYPES[it.type];
        lines.push(`${i + 1}. **【${m.label}】**「${it.snippet}」`);
        lines.push(`   - 问题：${it.reason}`);
        lines.push(`   - 怎么修：${it.fix}`);
      });
    }
    return lines.join("\n");
  }

  function buildSinglePolishPrompt(res, profileKey) {
    const prof = REWRITE_PROFILES[profileKey] || REWRITE_PROFILES.narrative;
    const anchors = extractFactAnchors(res.text);
    const ordered = sortedActiveIssues(res);
    const issueBullets = !ordered.length
      ? "- 无明显单点硬伤，仅需微调句长节奏使其更自然。"
      : ordered
          .slice(0, 12)
          .map((it, i) => `${i + 1}. 【${ISSUE_TYPES[it.type].label}】原文：「${it.snippet}」\n   - 怎么修：${it.fix}`)
          .join("\n");
    return [
      `请按【${prof.name}】帮我修改下面这段文字，要求 100% 保留事实、数字、人名和专名，不要胡乱删减信息：`,
      ``,
      `### 修改要求：`,
      `1. 文风要求：${prof.rule}`,
      `2. 硬性底线：单句尽量不超过 ${prof.maxIph} 字；不要出现近距离同音不同调；不要为了顺口乱塞一堆“了/着/呢/吧”。`,
      anchors.length ? `3. 必须原样保留的事实锚点：${anchors.join("、")}` : "",
      ``,
      `### 需要重点修掉的问题清单：`,
      issueBullets,
      ``,
      `### 原文：`,
      res.text.trim(),
      ``,
      `请直接输出修改后的完整正文。`
    ]
      .filter(Boolean)
      .join("\n");
  }

  function buildK5Prompt(res, profileKey) {
    const prof = REWRITE_PROFILES[profileKey] || REWRITE_PROFILES.narrative;
    const anchors = extractFactAnchors(res.text);
    const ordered = sortedActiveIssues(res);
    const bugs =
      ordered
        .slice(0, 10)
        .map((it, i) => `${i + 1}. 【${ISSUE_TYPES[it.type].label}】「${it.snippet}」→ ${it.fix}`)
        .join("\n") || "无明显硬伤，重点优化句长节奏和自然度。";
    return [
      `请按【${prof.name}】将下方原文改写为 5 个候选版本（100% 保留事实与关键数字专名），版本之间仅用独立一行 --- 分隔，不要输出序号或多余解释：`,
      ``,
      `改写要求：${prof.rule}`,
      `硬性底线：${prof.desc}；严禁同音不同调打架；单句不超过 ${prof.maxIph} 字。`,
      anchors.length ? `必须原样保留：${anchors.join("、")}` : "",
      ``,
      `待修问题：`,
      bugs,
      ``,
      `原文：`,
      res.text.trim()
    ]
      .filter(Boolean)
      .join("\n");
  }

  // ===========================================================================
  // 8. Pronunciation Override Helpers
  // ===========================================================================
  function savePronOverrides() {
    try {
      localStorage.setItem("tingfeng_v41_pron_overrides", JSON.stringify(state.userPronOverrides));
    } catch (e) {}
  }

  function countPronOverrides() {
    const w = Object.keys((state.userPronOverrides && state.userPronOverrides.words) || {}).length;
    const c = Object.keys((state.userPronOverrides && state.userPronOverrides.chars) || {}).length;
    return w + c;
  }

  function updatePronClearBtn() {
    const btn = document.getElementById("clearPronOverridesBtn");
    if (!btn) return;
    const cnt = countPronOverrides();
    btn.classList.toggle("hidden", cnt === 0);
    btn.textContent = `清除手动纠音(${cnt})`;
  }

  function openPronEditor(clauseIdx, tokIdx) {
    const res = state.analysis;
    if (!res || !res.clauses[clauseIdx]) return;
    const toks = res.clauses[clauseIdx].tokens;
    const t = toks[tokIdx];
    if (!t) return;
    const prevT = toks[tokIdx - 1];
    const nextT = toks[tokIdx + 1];
    let wordKey = "";
    let wordDisplay = "";
    if (nextT && nextT.globalIndex === t.globalIndex + 1) {
      wordKey = `${t.char}${nextT.char}@0`;
      wordDisplay = `${t.char}${nextT.char}`;
    } else if (prevT && prevT.globalIndex === t.globalIndex - 1) {
      wordKey = `${prevT.char}${t.char}@1`;
      wordDisplay = `${prevT.char}${t.char}`;
    }

    state.editingPronTarget = { char: t.char, wordKey, wordDisplay, tone: t.lexTone };
    const bar = document.getElementById("pronOverrideBar");
    document.getElementById("pronEditTitle").textContent = `手动纠音：「${t.char}」${wordDisplay ? `（词「${wordDisplay}」）` : ""} · 当前 ${t.pySymbol}`;
    document.getElementById("pronEditScope").innerHTML = wordKey
      ? `<option value="word">仅改词「${esc(wordDisplay)}」里的「${esc(t.char)}」</option><option value="char">全局改单字「${esc(t.char)}」</option>`
      : `<option value="char">全局改单字「${esc(t.char)}」</option>`;
    document.getElementById("pronEditPy").value = t.pyRaw || "";
    const hasExisting = Boolean((wordKey && state.userPronOverrides.words[wordKey]) || state.userPronOverrides.chars[t.char]);
    document.getElementById("pronDeleteBtn").classList.toggle("hidden", !hasExisting);

    document.querySelectorAll(".pron-tone-btn").forEach((b) => {
      const active = parseInt(b.dataset.tone, 10) === t.lexTone;
      b.className = active
        ? "pron-tone-btn px-2 py-1 rounded border border-zinc-900 bg-zinc-900 text-white font-semibold"
        : "pron-tone-btn px-2 py-1 rounded border border-zinc-300 bg-white hover:bg-amber-100";
    });
    bar.classList.remove("hidden");
  }

  // ===========================================================================
  // 9. UI Rendering (Streamlined Result -> Diagnosis -> Fix)
  // ===========================================================================
  function updateLexiconBadge() {
    const badge = document.getElementById("lexiconStatusBadge");
    if (!badge) return;
    const sylCnt = Object.keys(AISHELL_SYL_SURP).length;
    const pwCnt = DISYLLABIC_PW_SET.size;
    badge.textContent = sylCnt >= 1600 ? `全量词库 (${sylCnt}音节/${pwCnt}词)` : `词库加载不完整`;
  }

  function renderParagraphHeatmap(fullText) {
    const paras = splitParagraphs(fullText);
    state.paragraphs = paras;
    if (state.focusedParaIndex !== null && state.focusedParaIndex >= paras.length) {
      state.focusedParaIndex = null;
    }

    const bar = document.getElementById("paraHeatmapBar");
    const scopeLabel = document.getElementById("paraScopeLabel");
    const rwBtn = document.getElementById("paraRewriteBtn");
    const allBtn = document.getElementById("paraShowAllBtn");
    const rrBadge = document.getElementById("rerankScopeBadge");
    if (!bar) return;

    if (!paras.length) {
      bar.innerHTML = "";
      scopeLabel.textContent = "(当前：全文)";
      rwBtn.classList.add("hidden");
      allBtn.classList.add("hidden");
      if (rrBadge) rrBadge.textContent = "范围：全文";
      return;
    }

    bar.innerHTML = paras
      .map((p) => {
        const pr = analyzeFullText(p.text);
        const isFocused = state.focusedParaIndex === p.index;
        let cls = "bg-emerald-50 text-emerald-900 border-emerald-200 hover:bg-emerald-100";
        if (pr.aiRisk > 55 || pr.fluencyScore < 65) cls = "bg-rose-50 text-rose-900 border-rose-300 hover:bg-rose-100";
        else if (pr.aiRisk > 35 || pr.fluencyScore < 78) cls = "bg-amber-50 text-amber-950 border-amber-300 hover:bg-amber-100";
        return `<button type="button" data-pidx="${p.index}" class="para-pill px-2 py-0.5 rounded-md border text-[11px] font-mono transition ${cls} ${isFocused ? "ring-2 ring-zinc-900 font-bold" : ""}" title="${esc(p.text.slice(0, 40))}">P${p.index + 1} · 顺${pr.fluencyScore} · AI${pr.aiRisk}% · ${pr.activeIssues.length}问</button>`;
      })
      .join("");

    bar.querySelectorAll(".para-pill").forEach((btn) => {
      btn.onclick = () => {
        const idx = parseInt(btn.dataset.pidx, 10);
        state.focusedParaIndex = state.focusedParaIndex === idx ? null : idx;
        state.selectedIssueId = null;
        renderAll();
      };
    });

    if (state.focusedParaIndex !== null) {
      const pNum = state.focusedParaIndex + 1;
      scopeLabel.textContent = `(当前聚焦：第 ${pNum}/${paras.length} 段)`;
      rwBtn.classList.remove("hidden");
      allBtn.classList.remove("hidden");
      if (rrBadge) rrBadge.textContent = `范围：第 ${pNum} 段（只替换本段）`;
    } else {
      scopeLabel.textContent = `(当前：全文 · ${paras.length} 段)`;
      rwBtn.classList.add("hidden");
      allBtn.classList.add("hidden");
      if (rrBadge) rrBadge.textContent = "范围：全文";
    }
  }

  function filterList(issues) {
    if (state.activeFilter === "ALL") return issues;
    if (state.activeFilter === "AXIS_A") return issues.filter((i) => ISSUE_TYPES[i.type].axis === "A");
    if (state.activeFilter === "AXIS_B") return issues.filter((i) => ISSUE_TYPES[i.type].axis === "B");
    if (state.activeFilter === "PROBE_S") return issues.filter((i) => ISSUE_TYPES[i.type].axis === "S");
    return issues.filter((i) => i.type === state.activeFilter);
  }

  function renderAll() {
    const ed = document.getElementById("editorInput");
    const fullText = ed ? ed.value : "";
    state.textVersion = (state.textVersion || 0) + 1;
    renderParagraphHeatmap(fullText);

    const focusedPara =
      state.focusedParaIndex !== null && state.paragraphs[state.focusedParaIndex]
        ? state.paragraphs[state.focusedParaIndex]
        : null;
    const activeText = focusedPara ? focusedPara.text : fullText;
    const activeBaseOffset = focusedPara
      ? (typeof focusedPara.start === "number" ? focusedPara.start : Math.max(0, fullText.indexOf(activeText)))
      : 0;
    const res = analyzeFullText(activeText);
    res.activeBaseOffset = activeBaseOffset;
    res.textVersion = state.textVersion;
    state.analysis = res;
    updatePronClearBtn();
    paintAnalysisView(res);
    requestSingleSourceV5Audit(activeText);
  }

  let v5ReqSeq = 0;
  function mapV5PayloadIntoAnalysis(baseRes, v5) {
    // Map paragraph-local start/end back to activeText character offsets accurately
    const paraOffsets = [];
    const lines = baseRes.text.split(/\r?\n/);
    let off = 0;
    let pCounter = 0;
    for (let li = 0; li < lines.length; li++) {
      const ln = lines[li];
      const s = ln.trim();
      const hasHz = /[\u4e00-\u9fa5]/.test(s);
      if (hasHz && !s.startsWith("#") && !s.startsWith(">") && !/^[-*_]{3,}$/.test(s)) {
        pCounter++;
        const lead = ln.indexOf(s);
        paraOffsets[pCounter] = off + (lead >= 0 ? lead : 0);
      }
      off += ln.length + 1;
    }

    const rawList = [...(v5.hard_fails || []), ...(v5.soft_warnings || [])];
    const mappedIssues = rawList
      .map((it, idx) => {
        const uiType = V5_CODE_TO_UI_TYPE[it.code] || "DE_NOMINAL";
        const pOff = it.para && paraOffsets[it.para] !== undefined ? paraOffsets[it.para] : 0;
        let sIdx = pOff + (typeof it.start === "number" ? it.start : 0);
        let eIdx = pOff + (typeof it.end === "number" ? it.end : sIdx + (it.snippet || "").length);
        if (it.snippet && baseRes.text.slice(sIdx, eIdx) !== it.snippet) {
          const found = baseRes.text.indexOf(it.snippet, Math.max(0, pOff - 4));
          if (found >= 0) {
            sIdx = found;
            eIdx = found + it.snippet.length;
          }
        }
        const sig = `${uiType}:${it.snippet || ""}`;
        return {
          id: idx + 1,
          sig,
          ignored: state.ignoredSigs.has(sig),
          type: uiType,
          v5Code: it.code,
          severity: it.severity || "soft",
          track: it.track || "narration",
          scale: it.scale || "local",
          priority: it.severity === "hard" ? 1 : (ISSUE_TYPES[uiType] ? ISSUE_TYPES[uiType].priority : 3),
          start: Math.max(0, Math.min(baseRes.text.length, sIdx)),
          end: Math.max(0, Math.min(baseRes.text.length, eIdx)),
          snippet: it.snippet || baseRes.text.slice(sIdx, eIdx),
          phonetics: `${it.track === "dialogue" ? "对白轨" : it.track === "all" ? "整窗" : "叙述轨"} · 负荷 ${(it.cog_load || 1.0).toFixed(2)}`,
          cogLoad: typeof it.cog_load === "number" ? it.cog_load : 1.0,
          familiarityDiscounted: Boolean(it.familiarity_discounted),
          suggestions: Array.isArray(it.suggestions) ? it.suggestions : [],
          reason: it.reason || "",
          fix: it.fix || ""
        };
      })
      .filter((x) => x.end > x.start);

    const active = mappedIssues.filter((x) => !x.ignored);
    const merged = Object.assign({}, baseRes, {
      v5Backend: true,
      v5Version: v5.version || "6.0.0",
      v5G2pBackend: v5.g2p_backend || "pypinyin",
      v5FocusGain: typeof v5.focus_gain === "number" ? v5.focus_gain : 0,
      v5Subscores: v5.subscores || null,
      v5ImplicitProsody: v5.implicit_prosody || null,
      v5RhythmIso: v5.rhythm_isomorphism || null,
      v5Closures: v5.closures || null,
      v5AuthorDev: v5.author_deviation || null,
      v5Trajectory: v5.trajectory || null,
      v5AiAttribution: v5.ai_attribution || null,
      v5ScaleGate: v5.scale_gate || null,
      v5Tracks: v5.tracks || null,
      v5RepairPrompt: v5.repair_prompt || "",
      v5MarkdownReport: v5.markdown_report || "",
      fluencyScore: typeof v5.fluency_score === "number" ? v5.fluency_score : baseRes.fluencyScore,
      aiRisk: typeof v5.ai_risk === "number" ? v5.ai_risk : baseRes.aiRisk,
      ciHalfWidth: typeof v5.ci_half_width === "number" ? v5.ci_half_width : baseRes.ciHalfWidth,
      avgLen: typeof v5.avg_clause_len === "number" ? v5.avg_clause_len : baseRes.avgLen,
      maxLen: typeof v5.max_clause_len === "number" ? v5.max_clause_len : baseRes.maxLen,
      t5RatioPct: typeof v5.t5_pct === "number" ? v5.t5_pct : baseRes.t5RatioPct,
      hardFailCount: active.filter((x) => x.severity === "hard").length,
      softWarnCount: active.filter((x) => x.severity !== "hard").length,
      telemetryCount: v5.window_telemetry_count || 0,
      issues: mappedIssues,
      activeIssues: active,
      axisACount: active.filter((i) => ISSUE_TYPES[i.type] && ISSUE_TYPES[i.type].axis === "A").length,
      axisBCount: active.filter((i) => ISSUE_TYPES[i.type] && ISSUE_TYPES[i.type].axis === "B").length,
      probeSCount: active.filter((i) => ISSUE_TYPES[i.type] && ISSUE_TYPES[i.type].axis === "S").length
    });
    return merged;
  }

  async function requestSingleSourceV5Audit(activeText) {
    if (!activeText || !/[\u4e00-\u9fa5]/.test(activeText)) return;
    if (!global.location || !/^https?:$/i.test(global.location.protocol)) return;
    const seq = ++v5ReqSeq;
    const profMap = {
      novel: state.southernProseProtect ? "xianxia" : "novel",
      speech: "speech",
      audiobook: "audiobook",
      cantonese_wu: "cantonese_wu",
      essay: "essay"
    };
    const useNeural = Boolean(document.getElementById("chkNeuralG2p") && document.getElementById("chkNeuralG2p").checked);
    let savedAuthor = null;
    try {
      const rawAp = global.localStorage && global.localStorage.getItem("tingfeng_author_profile_v1");
      if (rawAp) savedAuthor = JSON.parse(rawAp);
    } catch (_) {}
    try {
      const resp = await fetch("/api/audit-v7", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: activeText,
          profile: profMap[state.mode] || "novel",
          locked_terms: state.lockedTerms || [],
          scale_mode: "auto",
          engine: useNeural ? "neural" : "fast",
          suggest: true,
          include_tokens: false,
          author_profile: savedAuthor
        })
      });
      if (!resp.ok || seq !== v5ReqSeq) return;
      const v5 = await resp.json();
      if (seq !== v5ReqSeq || !state.analysis || state.analysis.text !== activeText) return;
      const merged = mapV5PayloadIntoAnalysis(state.analysis, v5);
      state.analysis = merged;
      const badge = document.getElementById("lexiconStatusBadge");
      if (badge) {
        badge.textContent = `v${merged.v5Version} · ${merged.v5G2pBackend} · 解耦音系+DTW同构+声纹`;
        badge.className = "hidden sm:inline-flex items-center gap-1 text-[10px] font-medium px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-800 border border-indigo-200";
      }
      paintAnalysisView(merged);
    } catch (e) {
      // Offline / static file fallback silently preserves JS engine output
    }
  }

  function paintAnalysisView(res) {

    const scopePrefix = state.focusedParaIndex !== null ? `[第${state.focusedParaIndex + 1}段] ` : "";
    document.getElementById("textStats").textContent = `${scopePrefix}${res.totalHanzi} 字 · ${res.mClauses} 句`;
    document.getElementById("restoreIgnoredBtn").classList.toggle("hidden", state.ignoredSigs.size === 0);

    const fBadge = document.getElementById("fluencyBadge");
    const rBadge = document.getElementById("aiRiskBadge");

    if (!res.totalHanzi) {
      document.getElementById("fluencyScore").textContent = "--";
      fBadge.textContent = "待检测";
      fBadge.className = "text-[11px] font-semibold px-2 py-0.5 rounded-full bg-zinc-100 text-zinc-600";
      document.getElementById("aiRiskScore").textContent = "--";
      document.getElementById("aiCiText").textContent = "";
      rBadge.textContent = "待检测";
      rBadge.className = "text-[11px] font-semibold px-2 py-0.5 rounded-full bg-zinc-100 text-zinc-600";
      document.getElementById("issueCountBadge").textContent = "0";
      document.getElementById("quickStatLine").textContent = "句均 -- 字 · 最长 -- 字";
      document.getElementById("verdictSummaryText").textContent = "在左侧粘贴文本，右侧立即给出结论、问题点和改法。";
      document.getElementById("prescriptionContainer").innerHTML = `<div class="py-12 text-center text-xs text-zinc-400">左侧粘贴文本后，这里会按优先级列出「问题 → 怎么修」。</div>`;
      document.getElementById("annotatedContainer").innerHTML = `<div class="py-12 text-center text-xs text-zinc-400">暂无内容。</div>`;
      document.getElementById("matrixContainer").innerHTML = "";
      return;
    }

    // ① Verdict numbers & plain-language summary
    document.getElementById("fluencyScore").textContent = String(res.fluencyScore);
    if (res.fluencyScore >= 82) {
      fBadge.textContent = "顺畅好读";
      fBadge.className = "text-[11px] font-semibold px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800";
    } else if (res.fluencyScore >= 68) {
      fBadge.textContent = "略有拗口";
      fBadge.className = "text-[11px] font-semibold px-2 py-0.5 rounded-full bg-amber-100 text-amber-800";
    } else {
      fBadge.textContent = "明显绊嘴";
      fBadge.className = "text-[11px] font-semibold px-2 py-0.5 rounded-full bg-rose-100 text-rose-800";
    }

    document.getElementById("aiRiskScore").textContent = `${res.aiRisk}%`;
    document.getElementById("aiCiText").textContent = res.ciHalfWidth > 0 ? `±${res.ciHalfWidth}%` : "";
    if (res.aiRisk <= 28) {
      rBadge.textContent = "自然真人感";
      rBadge.className = "text-[11px] font-semibold px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800";
    } else if (res.aiRisk <= 55) {
      rBadge.textContent = "略带模板感";
      rBadge.className = "text-[11px] font-semibold px-2 py-0.5 rounded-full bg-amber-100 text-amber-800";
    } else {
      rBadge.textContent = "AI 味偏重";
      rBadge.className = "text-[11px] font-semibold px-2 py-0.5 rounded-full bg-rose-100 text-rose-800";
    }

    if (res.v5Backend) {
      const hardN = res.hardFailCount || 0;
      const softN = res.softWarnCount || 0;
      const tr = res.v5Tracks || {};
      const sg = res.v5ScaleGate || {};
      document.getElementById("issueCountBadge").textContent = `${hardN} 硬伤 / ${softN} 软提示`;
      document.getElementById("quickStatLine").textContent =
        `句均 ${res.avgLen.toFixed(1)} 字（叙述${(tr.narration && tr.narration.avg_len) || 0}｜对白${(tr.dialogue && tr.dialogue.avg_len) || 0}） · 最长 ${res.maxLen} 字 · 轻声 ${res.t5RatioPct.toFixed(1)}%`;
      document.getElementById("verdictSummaryText").textContent =
        `${hardN === 0 ? "✅ 无局部生理硬伤。" : `❌ 检出 ${hardN} 处硬伤（按认知负荷优先排序），${softN} 处可选打磨。`}${sg.note ? ` ${sg.note}` : ""}`;
      const ribbon = document.getElementById("trajectoryRibbon");
      if (ribbon) {
        const tj = res.v5Trajectory;
        const fg = typeof res.v5FocusGain === "number" ? res.v5FocusGain : 0;
        const fgTxt = `${fg >= 0 ? "+" : ""}${fg.toFixed(2)} bits (中性遥测)`;
        const tjTxt =
          tj && tj.valid_paragraphs >= 3
            ? `篇章波形：${tj.state === "flatline" ? "⚠️匀速直线" : "自然起伏"} (段均σ=${tj.len_std}字 · 峰谷差${tj.peak_trough_len_delta}字)`
            : "篇章波形：≥3段激活";
        const attr = res.v5AiAttribution;
        const sub = res.v5Subscores;
        const imp = res.v5ImplicitProsody;
        const iso = res.v5RhythmIso;
        const clo = res.v5Closures;
        const ad = res.v5AuthorDev;
        const subTxt = sub ? `🎵 纯音系无标点=${sub.phon_only_similarity}% ｜ 标点断句=${sub.punct_rhythm_similarity}%` : "";
        const impTxt = imp && imp.pph_count ? `🌊 隐性#2PPh均${imp.pph_mean}字(CV=${imp.pph_cv})` : "";
        const isoTxt = iso && iso.para_dtw_mean ? `🔁 跨段DTW=${iso.para_dtw_mean}` : "";
        const cloTxt = clo ? `✨ 比喻=${clo.simile_any_p1k}/千字` : "";
        const adTxt = ad
          ? `<span class="px-1.5 py-0.5 rounded ${ad.verdict === "strong_drift" ? "bg-rose-100 text-rose-800 font-bold" : ad.verdict === "mild_drift" ? "bg-amber-100 text-amber-900 font-semibold" : "bg-emerald-100 text-emerald-800 font-semibold"}">🧬 声纹偏离 ${ad.deviation_sigma}σ (${esc(ad.verdict_zh)})</span>`
          : "";
        const drvTxt =
          attr && attr.top_drivers && attr.top_drivers.length
            ? `🔍 主推手：${attr.top_drivers
                .slice(0, 2)
                .map((d) => `${d.label}(${d.contrib_logit >= 0 ? "+" : ""}${d.contrib_logit})`)
                .join(" · ")}`
            : "";
        ribbon.innerHTML = [
          adTxt,
          subTxt ? `<span>${esc(subTxt)}</span>` : "",
          `<span>📈 ${esc(tjTxt)}</span>`,
          impTxt ? `<span>${esc(impTxt)}</span>` : "",
          isoTxt ? `<span>${esc(isoTxt)}</span>` : "",
          cloTxt ? `<span>${esc(cloTxt)}</span>` : "",
          drvTxt ? `<span>${esc(drvTxt)}</span>` : ""
        ]
          .filter(Boolean)
          .join("");
        ribbon.classList.remove("hidden");
      }
    } else {
      const ribbon = document.getElementById("trajectoryRibbon");
      if (ribbon) ribbon.classList.add("hidden");
      document.getElementById("issueCountBadge").textContent = String(res.activeIssues.length);
      document.getElementById("quickStatLine").textContent = `句均 ${res.avgLen.toFixed(1)} 字 · 最长 ${res.maxLen} 字 · 轻声 ${res.t5RatioPct.toFixed(1)}%`;
      document.getElementById("verdictSummaryText").textContent = buildPlainVerdict(res);
    }

    renderFilterPills(res);
    renderPrescriptions(res);
    renderHighlighted(res);
    renderFootTree(res);
    renderDetailsTable(res);

    if (res.issues.length > 0) {
      const stillExists = res.issues.some((it) => it.id === state.selectedIssueId);
      const target = stillExists ? res.issues.find((it) => it.id === state.selectedIssueId) : res.activeIssues[0] || res.issues[0];
      if (target) selectIssue(target.id, false);
    } else {
      document.getElementById("inspectorTitle").textContent = "未发现明显声韵或节奏问题";
      document.getElementById("inspectorReason").textContent = "字句气口舒展、读感自然，可直接定稿。";
      document.getElementById("inspectorFix").textContent = "";
      document.getElementById("ignoreIssueBtn").classList.add("hidden");
    }
  }

  function renderFilterPills(res) {
    const el = document.getElementById("filterPills");
    const pills = [
      { k: "ALL", label: `全部 ${res.activeIssues.length}`, activeCls: "bg-zinc-900 text-white", idleCls: "bg-white text-zinc-700 border-zinc-200" },
      { k: "AXIS_A", label: `拗口/憋气 ${res.axisACount}`, activeCls: "bg-emerald-800 text-white", idleCls: "bg-emerald-50 text-emerald-900 border-emerald-200" },
      { k: "AXIS_B", label: `AI节奏 ${res.axisBCount}`, activeCls: "bg-indigo-800 text-white", idleCls: "bg-indigo-50 text-indigo-900 border-indigo-200" }
    ];
    if (res.probeSCount > 0) {
      pills.push({ k: "PROBE_S", label: `长词堆叠 ${res.probeSCount}`, activeCls: "bg-teal-800 text-white", idleCls: "bg-teal-50 text-teal-900 border-teal-200" });
    }
    el.innerHTML = pills
      .map(
        (p) =>
          `<button type="button" data-f="${p.k}" class="fpill px-2 py-1 rounded-md text-[11px] font-medium border transition ${
            state.activeFilter === p.k ? `${p.activeCls} border-transparent` : p.idleCls
          }">${p.label}</button>`
      )
      .join("");
    el.querySelectorAll(".fpill").forEach((b) => {
      b.onclick = () => {
        state.activeFilter = b.dataset.f;
        renderFilterPills(state.analysis);
        renderPrescriptions(state.analysis);
        renderHighlighted(state.analysis);
      };
    });
  }

  function renderPrescriptions(res) {
    const list = filterList(sortedActiveIssues(res));
    const box = document.getElementById("prescriptionContainer");
    if (!list.length) {
      box.innerHTML = `<div class="p-6 text-center rounded-xl border border-emerald-200 bg-emerald-50/70 space-y-1">
        <p class="text-sm font-semibold text-emerald-900">这段文字很干净，没有需要修改的硬伤</p>
        <p class="text-xs text-emerald-700">顺口度 ${res.fluencyScore}/100 · AI节律感 ${res.aiRisk}%，可以直接使用。</p>
      </div>`;
      return;
    }

    box.innerHTML = list
      .map((it, i) => {
        const m = ISSUE_TYPES[it.type];
        const prioBadge =
          it.severity === "hard"
            ? `<span class="px-1.5 py-0.5 rounded text-[10px] font-bold bg-rose-100 text-rose-800">硬伤优先修</span>`
            : `<span class="px-1.5 py-0.5 rounded text-[10px] font-medium bg-zinc-200/80 text-zinc-700">软提示</span>`;
        const trackBadge = it.track
          ? `<span class="px-1.5 py-0.5 rounded text-[10px] font-medium ${it.track === "dialogue" ? "bg-amber-100 text-amber-900" : "bg-zinc-100 text-zinc-600"}">${it.track === "dialogue" ? "对白轨" : it.track === "all" ? "整窗" : "叙述轨"}</span>`
          : "";
        return `<div class="rounded-xl border border-zinc-200 bg-[#FAF9F6] p-3.5 space-y-1.5 hover:border-zinc-300 transition">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div class="flex items-center gap-1.5 flex-wrap">
              <span class="text-xs font-mono text-zinc-400">#${i + 1}</span>
              ${prioBadge}
              ${trackBadge}
              <span class="px-2 py-0.5 rounded-full border text-[11px] font-semibold ${m.pillCls}">${m.label}</span>
              <span class="text-xs font-bold text-zinc-900">「${esc(it.snippet.slice(0, 26))}${it.snippet.length > 26 ? "…" : ""}」</span>
            </div>
            <div class="flex items-center gap-1.5">
              <button type="button" data-loc="${it.id}" class="loc-btn px-2 py-0.5 rounded border border-zinc-200 bg-white text-zinc-700 text-[11px] hover:bg-zinc-100">看原文位置</button>
              <button type="button" data-ig="${esc(it.sig)}" class="ig-list-btn px-2 py-0.5 rounded border border-zinc-200 bg-white text-zinc-500 text-[11px] hover:bg-amber-50 hover:text-amber-900">忽略</button>
            </div>
          </div>
          <p class="text-xs text-zinc-600"><span class="font-medium text-zinc-500">诊断：</span>${esc(it.reason)} <span class="font-mono text-[11px] text-zinc-400">(${esc(it.phonetics)})</span></p>
          <p class="text-xs text-emerald-800 font-semibold">👉 怎么修：${esc(it.fix)}</p>
          ${
            it.suggestions && it.suggestions.length
              ? `<div class="flex flex-wrap items-center gap-1.5 pt-1">
                  <span class="text-[11px] text-indigo-700 font-medium">✨ 反事实已验算替换：</span>
                  ${it.suggestions
                    .map(
                      (sg) => {
                        const absStart = (res.activeBaseOffset || 0) + it.start;
                        const absEnd = (res.activeBaseOffset || 0) + it.end;
                        return `<button type="button" data-abs-start="${absStart}" data-abs-end="${absEnd}" data-ver="${res.textVersion || state.textVersion || 0}" data-orig="${esc(it.snippet)}" data-rep="${esc(sg.replacement)}" class="apply-cf-btn px-2 py-0.5 rounded-md border border-emerald-300 bg-emerald-50 text-emerald-900 text-[11px] font-medium hover:bg-emerald-100 transition" title="${esc(sg.note)}">${sg.replacement ? `替换为「${esc(sg.replacement)}」` : `删去「${esc(it.snippet)}」`} (${sg.delta_load >= 0 ? "+" : ""}${sg.delta_load})</button>`;
                      }
                    )
                    .join("")}
                </div>`
              : ""
          }
        </div>`;
      })
      .join("");

    box.querySelectorAll(".apply-cf-btn").forEach((b) => {
      b.onclick = () => {
        const orig = b.dataset.orig || "";
        const rep = b.dataset.rep || "";
        const absStart = parseInt(b.dataset.absStart, 10);
        const absEnd = parseInt(b.dataset.absEnd, 10);
        const ver = parseInt(b.dataset.ver, 10);
        const ed = document.getElementById("editorInput");
        if (!ed || !orig || Number.isNaN(absStart) || Number.isNaN(absEnd)) return;
        if (ver !== (state.textVersion || 0)) {
          showToast("文本已变化，已自动拦截过期替换，请以最新诊断为准");
          return;
        }
        const cur = ed.value;
        if (cur.slice(absStart, absEnd) !== orig) {
          showToast("目标位置原片段已变动，已阻止误替换");
          return;
        }
        // Final lock-span guard against 《titles》 and custom locked terms
        let lockedHit = false;
        for (const m of cur.matchAll(/《[^》\r\n]{2,24}》/g)) {
          const ms = m.index || 0;
          const me = ms + m[0].length;
          if (absStart < me && absEnd > ms) {
            lockedHit = true;
            break;
          }
        }
        if (!lockedHit) {
          for (const term of getLockedTerms()) {
            if (!term) continue;
            let pos = cur.indexOf(term);
            while (pos >= 0) {
              if (absStart < pos + term.length && absEnd > pos) {
                lockedHit = true;
                break;
              }
              pos = cur.indexOf(term, pos + term.length);
            }
            if (lockedHit) break;
          }
        }
        if (lockedHit) {
          showToast("该片段命中锁定词/《书名》，已拒绝替换");
          return;
        }
        ed.value = cur.slice(0, absStart) + rep + cur.slice(absEnd);
        renderAll();
        showToast(rep ? `已按精确位置替换：「${orig}」→「${rep}」并重新验算` : `已按精确位置删去「${orig}」并重新验算`);
      };
    });

    box.querySelectorAll(".ig-list-btn").forEach((b) => {
      b.onclick = () => {
        state.ignoredSigs.add(b.dataset.ig);
        renderAll();
      };
    });
    box.querySelectorAll(".loc-btn").forEach((b) => {
      b.onclick = () => selectIssue(parseInt(b.dataset.loc, 10), true);
    });
  }

  function renderHighlighted(res) {
    const list = filterList(res.issues);
    const map = new Array(res.text.length).fill(null);
    [...list]
      .sort((a, b) => b.end - b.start - (a.end - a.start))
      .forEach((it) => {
        for (let p = it.start; p < it.end && p < res.text.length; p++) map[p] = it;
      });
    let html = "";
    let i = 0;
    while (i < res.text.length) {
      const cur = map[i];
      let j = i + 1;
      while (j < res.text.length && map[j] === cur) j++;
      const seg = esc(res.text.slice(i, j)).replace(/\n/g, "<br/>");
      if (cur) {
        const m = ISSUE_TYPES[cur.type];
        const softCls = cur.severity && cur.severity !== "hard" ? "hl-soft" : "";
        html += `<span class="hl-span ${m.cls} ${softCls} ${state.selectedIssueId === cur.id ? "hl-active" : ""} ${cur.ignored ? "hl-ignored" : ""}" data-id="${cur.id}" title="${esc(m.label)}">${seg}</span>`;
      } else {
        html += seg;
      }
      i = j;
    }
    const box = document.getElementById("annotatedContainer");
    box.innerHTML = `<div class="leading-[2.25] tracking-wide">${html}</div>`;
    box.querySelectorAll(".hl-span").forEach((sp) => {
      sp.onclick = () => selectIssue(parseInt(sp.dataset.id, 10), false);
    });
  }

  function selectIssue(id, scrollToSpan) {
    state.selectedIssueId = id;
    const it = state.analysis && state.analysis.issues.find((x) => x.id === id);
    if (!it) return;
    const m = ISSUE_TYPES[it.type];
    document.getElementById("inspectorTitle").textContent = `【${m.label}】「${it.snippet.slice(0, 26)}${it.snippet.length > 26 ? "…" : ""}」${it.ignored ? " (已忽略)" : ""}`;
    document.getElementById("inspectorReason").textContent = `问题：${it.reason} (${it.phonetics})`;
    document.getElementById("inspectorFix").textContent = `👉 怎么修：${it.fix}`;

    const igBtn = document.getElementById("ignoreIssueBtn");
    igBtn.classList.remove("hidden");
    igBtn.textContent = it.ignored ? "取消忽略" : "有意这样写(忽略)";
    igBtn.onclick = () => {
      if (state.ignoredSigs.has(it.sig)) state.ignoredSigs.delete(it.sig);
      else state.ignoredSigs.add(it.sig);
      renderAll();
    };

    renderHighlighted(state.analysis);
    if (scrollToSpan) {
      switchTab("highlight");
      const targetEl = document.querySelector(`.hl-span[data-id="${id}"]`);
      if (targetEl) targetEl.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function renderFootTree(res) {
    const box = document.getElementById("matrixContainer");
    if (!res.clauses.length) {
      box.innerHTML = "";
      return;
    }
    box.innerHTML = res.clauses
      .map((cl, idx) => {
        const toks = cl.tokens;
        let feetHtml = "";
        let f = 0;
        while (f < toks.length) {
          let fe = f + 1;
          while (fe < toks.length && toks[fe].footId === toks[f].footId) fe++;
          const fToks = toks.slice(f, fe);
          const hasLight = fToks.some((t) => t.tone === 0);
          const allLocked = fToks.every((t) => t.isLocked);
          const isSafe2T3 = fToks.length === 2 && fToks[0].lexTone === 3 && fToks[1].lexTone === 3;
          const isLeft3 = fToks.length === 3 && fToks[0].lexTone === 3 && fToks[1].lexTone === 3 && fToks[2].lexTone === 3;
          const isRightHead = fToks[0].branchTag === "R_HEAD";

          let cls = "pw-foot";
          let tag = `${fToks.length}字`;
          if (allLocked) {
            cls += " pw-locked";
            tag = "🔒锁定词";
          } else if (hasLight) {
            cls += " pw-trochee";
            tag = "轻声缓冲";
          } else if (isLeft3) {
            cls += " pw-safe2";
            tag = "左分支免罚";
          } else if (isSafe2T3) {
            cls += " pw-safe2";
            tag = "词内变调";
          } else if (isRightHead) {
            cls += " pw-rclash";
            tag = "右分支折返";
          }

          const cells = fToks
            .map((t, localIdx) => {
              const tokIdx = f + localIdx;
              const pzCls = t.tone === 0 ? "pz-light" : t.tone <= 2 ? "pz-ping" : t.tone === 3 ? "pz-ze3" : "pz-ze4";
              const pzTxt = t.tone === 0 ? "轻" : t.tone === 1 ? "1阴" : t.tone === 2 ? t.sandhiNote || "2阳" : t.tone === 3 ? "3上" : t.sandhiNote || "4去";
              return `<div class="char-cell ${t.userOverridden ? "char-overridden" : ""}" data-cidx="${idx}" data-tidx="${tokIdx}" title="点击手动改读音"><span class="char-py">${esc(t.pySymbol)}${t.userOverridden ? "✎" : ""}</span><span class="char-hz">${esc(t.char)}</span><span class="char-pz ${pzCls}">${esc(pzTxt)}</span></div>`;
            })
            .join("");
          feetHtml += `<div class="${cls}"><span class="pw-tag">${tag}</span><div class="flex">${cells}</div></div>`;
          f = fe;
        }
        return `<div class="p-2.5 rounded-xl border ${cl.hanziCount > state.breathLimit ? "border-sky-300 bg-sky-50/30" : "border-zinc-200/80 bg-[#FAF9F6]"}">
          <div class="text-[11px] text-zinc-500 mb-1">第 ${idx + 1} 句 · ${cl.hanziCount} 字 ${cl.hanziCount > state.breathLimit ? "（超长）" : ""}</div>
          <div class="flex flex-wrap items-end">${feetHtml}</div>
        </div>`;
      })
      .join("");
    box.querySelectorAll(".char-cell").forEach((cell) => {
      cell.onclick = () => openPronEditor(parseInt(cell.dataset.cidx, 10), parseInt(cell.dataset.tidx, 10));
    });
  }

  function renderDetailsTable(res) {
    document.getElementById("freeT4Readout").textContent = `全文 ${res.t4RatioPct.toFixed(1)}% → 剥离锁定术语后 ${res.freeT4Pct.toFixed(1)}%`;
    const t1 = Math.round((res.toneCounts[1] / res.totalHanzi) * 100);
    const t2 = Math.round((res.toneCounts[2] / res.totalHanzi) * 100);
    const t3 = Math.round((res.toneCounts[3] / res.totalHanzi) * 100);
    const t4 = Math.round((res.toneCounts[4] / res.totalHanzi) * 100);
    document.getElementById("toneDistSummary").innerHTML = `
      <span class="text-zinc-500">声调分布：</span>
      <span class="px-1.5 py-0.5 rounded bg-sky-50 text-sky-800 font-mono">1声 ${t1}%</span>
      <span class="px-1.5 py-0.5 rounded bg-blue-50 text-blue-800 font-mono">2声 ${t2}%</span>
      <span class="px-1.5 py-0.5 rounded bg-purple-50 text-purple-800 font-mono">3声 ${t3}%</span>
      <span class="px-1.5 py-0.5 rounded bg-rose-50 text-rose-800 font-mono">4声 ${t4}%</span>
      <span class="px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-800 font-mono">轻声 ${res.t5RatioPct.toFixed(1)}%</span>
    `;

    const NAMES = {
      cv_iph: "长短句错落度 (CV)",
      npvi_iph: "相邻句长起伏 (nPVI)",
      mean_iph: "平均分句字数",
      de_per_100: "“的”字密度 (/百字)",
      t5_ratio: "有效轻声占比 (%)",
      modal_clitic_per_100: "语气/体标记虚词 (/百字)",
      uid_local_diff: "相邻音节信息起伏",
      uid_surp_std: "全局音节丰富度",
      heterotone_syl_per_100: "同音不同调碰撞 (/百字)",
      t3_cluster_per_100: "三连上簇 (/百字)",
      final_tone_rep: "句尾同调顺拐率 (%)",
      tone_surprisal: "声调组合信息量"
    };
    document.getElementById("empiricalZTable").innerHTML = res.lrContribs
      .map((it) => {
        const col = it.contrib > 0.05 ? "text-rose-700 font-semibold" : it.contrib < -0.05 ? "text-emerald-700 font-semibold" : "text-zinc-400";
        return `<tr>
          <td class="px-2.5 py-1.5 text-zinc-800">${NAMES[it.fname] || it.fname}</td>
          <td class="px-2.5 py-1.5 font-mono">${it.val.toFixed(2)}</td>
          <td class="px-2.5 py-1.5 font-mono text-zinc-400">${it.mu.toFixed(2)} ± ${it.sd.toFixed(2)}</td>
          <td class="px-2.5 py-1.5 font-mono ${col}">${it.contrib >= 0 ? "+" : ""}${it.contrib.toFixed(2)}</td>
        </tr>`;
      })
      .join("");
  }

  function switchTab(t) {
    state.activeTab = t;
    document.querySelectorAll(".view-tab").forEach((b) => {
      b.className =
        b.dataset.tab === t
          ? "view-tab px-3 py-1.5 rounded-md text-xs font-semibold bg-white text-zinc-900 shadow-2xs transition"
          : "view-tab px-3 py-1.5 rounded-md text-xs font-semibold text-zinc-600 hover:text-zinc-900 transition";
    });
    ["action", "highlight", "details", "author", "triage"].forEach((k) => {
      const pel = document.getElementById("panel" + k.charAt(0).toUpperCase() + k.slice(1));
      if (pel) pel.classList.toggle("hidden", k !== t);
    });
  }

  function applyModePreset(modeKey) {
    state.mode = modeKey;
    const p = MODE_DEFAULTS[modeKey] || MODE_DEFAULTS.novel;
    state.breathLimit = p.breathLimit;
    state.tone4Limit = p.tone4Limit;
    state.deLimit = p.deLimit;
    state.checkCliche = p.checkCliche;
    state.checkMetronome = p.checkMetronome;

    document.getElementById("breathSlider").value = String(p.breathLimit);
    document.getElementById("breathVal").textContent = `${p.breathLimit} 字`;
    document.getElementById("tone4Slider").value = String(p.tone4Limit);
    document.getElementById("deSlider").value = String(p.deLimit);
    document.getElementById("t4DeVal").textContent = `${p.tone4Limit}字 / ${p.deLimit}个`;
    document.getElementById("chkCliche").checked = p.checkCliche;
    document.getElementById("chkMetronome").checked = p.checkMetronome;

    document.querySelectorAll(".mode-btn").forEach((x) => {
      x.className =
        x.dataset.mode === state.mode
          ? "mode-btn px-2.5 py-1 text-xs font-medium rounded-md bg-zinc-900 text-white transition"
          : "mode-btn px-2.5 py-1 text-xs font-medium rounded-md text-zinc-600 hover:text-zinc-900 transition";
    });
    renderAll();
  }

  function renderRankedList(ranked, origRes) {
    const box = document.getElementById("rerankCandidatesList");
    const isScopedPara = state.focusedParaIndex !== null && state.paragraphs[state.focusedParaIndex];
    box.innerHTML = ranked
      .map((item, rank) => {
        const pills = item.checks
          .map(
            (c) =>
              `<span class="px-1.5 py-0.5 rounded font-mono text-[10px] ${
                c.ok ? "bg-emerald-50 text-emerald-800 border border-emerald-200" : "bg-rose-50 text-rose-700 border border-rose-200"
              }">${c.ok ? "✓" : "✗"} ${esc(c.tag)}</span>`
          )
          .join(" ");
        const dA = item.res.fluencyScore - origRes.fluencyScore;
        const dB = item.res.aiRisk - origRes.aiRisk;
        const diffHtml = renderCharDiffHtml(origRes.text, item.text);
        return `<div class="p-3.5 rounded-xl border ${rank === 0 ? "border-2 border-emerald-600 bg-emerald-50/25" : "border-zinc-200 bg-white"} space-y-2">
          <div class="flex items-center justify-between flex-wrap gap-2">
            <div class="flex items-center gap-2 flex-wrap">
              <span class="px-2 py-0.5 rounded font-bold text-xs ${rank === 0 ? "bg-emerald-700 text-white" : "bg-zinc-200 text-zinc-800"}">#${rank + 1} ${rank === 0 ? "最推荐" : ""} (${item.passCnt}/${item.totalChecks}项通过)</span>
              <span class="font-mono text-xs font-semibold">顺口度 ${item.res.fluencyScore}(${dA >= 0 ? "+" : ""}${dA}) · AI感 ${item.res.aiRisk}%(${dB >= 0 ? "+" : ""}${dB}%)</span>
            </div>
            <div class="flex gap-1.5">
              <button type="button" data-df="${rank}" class="rr-df px-2 py-1 rounded border text-xs bg-white hover:bg-zinc-50">看纯文本</button>
              <button type="button" data-ap="${rank}" class="rr-ap px-3 py-1 rounded bg-zinc-900 text-white text-xs font-semibold hover:bg-zinc-800">${isScopedPara ? `替换第 ${state.focusedParaIndex + 1} 段` : "采纳替换"}</button>
            </div>
          </div>
          <div class="flex flex-wrap gap-1">${pills}</div>
          <div id="rrDiff_${rank}" class="text-xs text-zinc-800 leading-relaxed bg-[#FAF9F6] p-2.5 rounded-lg border border-zinc-100">${diffHtml}</div>
          <p id="rrPlain_${rank}" class="hidden text-xs text-zinc-800 leading-relaxed bg-[#FAF9F6] p-2.5 rounded-lg border border-zinc-100">${esc(item.text)}</p>
        </div>`;
      })
      .join("");

    box.querySelectorAll(".rr-df").forEach((b) => {
      b.onclick = () => {
        const idx = parseInt(b.dataset.df, 10);
        const dfEl = document.getElementById(`rrDiff_${idx}`);
        const plEl = document.getElementById(`rrPlain_${idx}`);
        const showingDiff = !dfEl.classList.contains("hidden");
        dfEl.classList.toggle("hidden", showingDiff);
        plEl.classList.toggle("hidden", !showingDiff);
        b.textContent = showingDiff ? "看红绿Diff" : "看纯文本";
      };
    });
    box.querySelectorAll(".rr-ap").forEach((b) => {
      b.onclick = () => {
        const candText = ranked[parseInt(b.dataset.ap, 10)].text;
        const ed = document.getElementById("editorInput");
        if (state.focusedParaIndex !== null && state.paragraphs[state.focusedParaIndex]) {
          const p = state.paragraphs[state.focusedParaIndex];
          ed.value = ed.value.slice(0, p.start) + candText + ed.value.slice(p.end);
          showToast(`已精准替换第 ${state.focusedParaIndex + 1} 段`);
        } else {
          ed.value = candText;
          showToast("已替换原文并重新体检");
        }
        document.getElementById("rerankModal").classList.add("hidden");
        renderAll();
      };
    });
  }

  // ===========================================================================
  // 10. DOMContentLoaded Wiring
  // ===========================================================================
  global.addEventListener("DOMContentLoaded", () => {
    if (global.lucide && typeof global.lucide.createIcons === "function") global.lucide.createIcons();

    try {
      const savedPron = localStorage.getItem("tingfeng_v41_pron_overrides");
      if (savedPron) {
        const p = JSON.parse(savedPron);
        if (p && typeof p === "object") state.userPronOverrides = { words: p.words || {}, chars: p.chars || {} };
      }
    } catch (e) {}
    updateLexiconBadge();

    const keyInput = document.getElementById("geminiKeyInput");
    try {
      const savedKey = sessionStorage.getItem("tingfeng_gemini_key");
      if (savedKey && keyInput) keyInput.value = savedKey;
    } catch (e) {}
    if (keyInput) {
      keyInput.addEventListener("input", () => {
        try {
          sessionStorage.setItem("tingfeng_gemini_key", keyInput.value.trim());
        } catch (e) {}
      });
    }

    const ed = document.getElementById("editorInput");
    ed.value = SAMPLES.deepseek_2026;
    let timer = null;
    ed.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(renderAll, 140);
    });

    // Header & Preferences
    document.getElementById("toggleConfigBtn").onclick = () => document.getElementById("configDrawer").classList.toggle("hidden");
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.onclick = () => applyModePreset(b.dataset.mode);
    });

    document.getElementById("sampleSelect").onchange = (e) => {
      const k = e.target.value;
      if (!k || !SAMPLES[k]) return;
      state.activeFilter = "ALL";
      state.focusedParaIndex = null;
      state.selectedIssueId = null;
      ed.value = SAMPLES[k];
      e.target.value = "";
      if (k === "southern_prose") {
        state.southernProseProtect = true;
        document.getElementById("chkSouthernProse").checked = true;
        applyModePreset("novel");
      } else if (k === "aishell_speech") {
        applyModePreset("speech");
      } else if (k === "hc3_human" || k === "hc3_ai") {
        applyModePreset("essay");
      } else {
        applyModePreset("novel");
      }
    };

    document.getElementById("clearBtn").onclick = () => {
      ed.value = "";
      state.focusedParaIndex = null;
      state.selectedIssueId = null;
      renderAll();
      ed.focus();
    };
    document.getElementById("restoreIgnoredBtn").onclick = () => {
      state.ignoredSigs.clear();
      renderAll();
      showToast("已恢复全部忽略项");
    };

    // Preferences controls
    document.getElementById("dialectModeSelect").onchange = (e) => {
      state.dialectMode = e.target.value;
      renderAll();
    };
    document.getElementById("chkSouthernProse").onchange = (e) => {
      state.southernProseProtect = e.target.checked;
      renderAll();
    };
    const chkNeural = document.getElementById("chkNeuralG2p");
    if (chkNeural) {
      chkNeural.onchange = () => renderAll();
    }
    const runTriage = async (mode) => {
      const box = document.getElementById("triageResultBox");
      const edEl = document.getElementById("editorInput");
      const txt = edEl ? edEl.value.trim() : "";
      if (!txt) return showToast("请先在左侧输入一条或多行评论");
      if (box) box.innerHTML = `<div class="py-6 text-center text-zinc-400">正在运行三层来源边界诊断…</div>`;
      try {
        const resp = await fetch("/api/triage-comments", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: txt, mode })
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "接口异常");
        if (data.account_verdict) {
          const sigHtml = (data.signals || []).length
            ? data.signals.map((s) => `<li class="text-rose-800">• ${esc(s)}</li>`).join("")
            : `<li class="text-emerald-800">• 未发现高频模板或跨帖人设锚词异常复读。</li>`;
          const rows = (data.items || [])
            .map(
              (x, idx) =>
                `<div class="rounded-lg border border-zinc-200 bg-[#FAF9F6] p-2.5 flex items-center justify-between gap-2 flex-wrap">
                  <span class="font-mono text-[11px] font-bold px-1.5 py-0.5 rounded bg-zinc-200 text-zinc-900">#${idx + 1} ${esc(x.label)}</span>
                  <span class="text-[11px] text-zinc-600 flex-1">${esc(x.reason)}</span>
                </div>`
            )
            .join("");
          box.innerHTML = `
            <div class="rounded-xl border border-zinc-200 bg-white p-3.5 space-y-2">
              <div class="flex items-center justify-between flex-wrap gap-2">
                <span class="font-bold text-sm text-zinc-900">账号时间线综合研判：${esc(data.account_verdict)}</span>
                <span class="font-mono text-[11px] text-zinc-500">共 ${data.post_count} 条 · 最高跨帖锚词复读 ${(data.l2_cross_post.max_anchor_ratio * 100).toFixed(0)}%</span>
              </div>
              <ul class="space-y-1 text-xs">${sigHtml}</ul>
            </div>
            <div class="space-y-1.5 max-h-[420px] overflow-y-auto">${rows}</div>`;
        } else {
          box.innerHTML = `
            <div class="rounded-xl border border-zinc-200 bg-white p-4 space-y-2">
              <div class="flex items-center justify-between gap-2 flex-wrap">
                <span class="font-bold text-sm text-zinc-900">判定标签：${esc(data.label)}</span>
                <span class="text-[11px] font-mono text-zinc-500">置信度：${esc(data.confidence)} · ${data.hanzi} 字</span>
              </div>
              <p class="text-zinc-700">${esc(data.reason)}</p>
              <p class="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-2.5 py-1.5">边界说明：${esc(data.boundary_note)}</p>
            </div>`;
        }
      } catch (err) {
        if (box) box.innerHTML = `<div class="py-6 text-center text-rose-600">三层筛查仅在本地 Python 服务端 (http://127.0.0.1:8765/) 模式下可用。</div>`;
      }
    };
    const btnTS = document.getElementById("runTriageSingleBtn");
    const btnTT = document.getElementById("runTriageTimelineBtn");
    if (btnTS) btnTS.onclick = () => runTriage("single");
    if (btnTT) btnTT.onclick = () => runTriage("timeline");
    document.getElementById("lockedTermsInput").oninput = (e) => {
      state.lockedTerms = e.target.value.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
      renderAll();
    };
    document.getElementById("breathSlider").oninput = (e) => {
      state.breathLimit = +e.target.value;
      document.getElementById("breathVal").textContent = `${state.breathLimit} 字`;
      renderAll();
    };
    const updT4De = () => {
      state.tone4Limit = +document.getElementById("tone4Slider").value;
      state.deLimit = +document.getElementById("deSlider").value;
      document.getElementById("t4DeVal").textContent = `${state.tone4Limit}字 / ${state.deLimit}个`;
      renderAll();
    };
    document.getElementById("tone4Slider").oninput = updT4De;
    document.getElementById("deSlider").oninput = updT4De;
    document.getElementById("chkMergeEnum").onchange = (e) => {
      state.mergeEnumPause = e.target.checked;
      renderAll();
    };
    document.getElementById("chkShrinkage").onchange = (e) => {
      state.useShrinkage = e.target.checked;
      renderAll();
    };
    document.getElementById("chkHeavyCompound").onchange = (e) => {
      state.checkHeavyCompound = e.target.checked;
      renderAll();
    };
    document.getElementById("chkMetronome").onchange = (e) => {
      state.checkMetronome = e.target.checked;
      renderAll();
    };
    document.getElementById("chkCliche").onchange = (e) => {
      state.checkCliche = e.target.checked;
      renderAll();
    };
    document.getElementById("resetConfigBtn").onclick = () => {
      applyModePreset(state.mode);
      showToast("已恢复默认设置");
    };

    // Theta import/reset
    document.getElementById("thetaFileInput").onchange = async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      try {
        const j = JSON.parse(await f.text());
        if (!Array.isArray(j.means) || j.means.length !== 12 || j.paired_protocol !== true) {
          showToast("仅支持带 paired_protocol=true 的 12 维同题配对参数包");
          return;
        }
        state.lrModel = Object.assign({}, DEFAULT_LR_MODEL, j);
        renderAll();
        showToast(`已切换语体参数：${state.lrModel.name || "Custom"}`);
      } catch (err) {
        showToast("参数文件格式不合法");
      }
    };
    document.getElementById("resetThetaBtn").onclick = () => {
      state.lrModel = JSON.parse(JSON.stringify(DEFAULT_LR_MODEL));
      renderAll();
      showToast("已恢复默认基线参数");
    };

    // Author Voice Fingerprint Builder & Clear (v7.0)
    const authorBox = document.getElementById("authorVoiceStatusBox");
    const renderAuthorStatus = () => {
      if (!authorBox) return;
      try {
        const raw = global.localStorage && global.localStorage.getItem("tingfeng_author_profile_v1");
        if (!raw) {
          authorBox.innerHTML = "尚未建立个人声纹。建立后将自动保存在本机浏览器中，并在每次审校时独立输出「作者声纹偏离度」。";
          return;
        }
        const ap = JSON.parse(raw);
        const f = ap.features || {};
        authorBox.innerHTML = `<div class="space-y-1.5">
          <div class="font-bold text-emerald-900">✅ 已启用个人声纹：${esc(ap.author_name || "MyVoice")}（参考 ${ap.reference_count || 0} 篇 / ${ap.total_reference_hanzi || 0} 字）</div>
          <div class="text-[11px] font-mono text-zinc-600 flex flex-wrap gap-x-3 gap-y-0.5">
            <span>叙述均长=${f.narr_avg ? f.narr_avg.mean.toFixed(1) : "--"}字</span>
            <span>CV=${f.cv ? f.cv.mean.toFixed(2) : "--"}</span>
            <span>轻声=${f.t5_pct ? f.t5_pct.mean.toFixed(1) : "--"}%</span>
            <span>跨段DTW=${f.para_dtw_mean ? f.para_dtw_mean.mean.toFixed(3) : "--"}</span>
            <span>比喻密度=${f.simile_any_p1k ? f.simile_any_p1k.mean.toFixed(2) : "--"}/千字</span>
          </div>
        </div>`;
      } catch (_) {}
    };
    renderAuthorStatus();
    const buildAuthorBtn = document.getElementById("buildAuthorVoiceBtn");
    if (buildAuthorBtn) {
      buildAuthorBtn.onclick = async () => {
        const raw = (document.getElementById("authorRefInput") || {}).value || "";
        if (!raw.trim()) return showToast("请先粘贴至少 2 篇参考章节（用 === 分隔）");
        try {
          const resp = await fetch("/api/author-profile/build", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ raw, author_name: "我的声纹", profile: "novel" })
          });
          const data = await resp.json();
          if (!resp.ok || data.error) return showToast(data.error || "建立声纹失败");
          if (global.localStorage) global.localStorage.setItem("tingfeng_author_profile_v1", JSON.stringify(data));
          renderAuthorStatus();
          renderAll();
          showToast(`已建立个人声纹（${data.reference_count} 篇），已自动对比当前草稿`);
        } catch (err) {
          showToast("请求失败，请确认本地服务端已启动");
        }
      };
    }
    const clearAuthorBtn = document.getElementById("clearAuthorVoiceBtn");
    if (clearAuthorBtn) {
      clearAuthorBtn.onclick = () => {
        if (global.localStorage) global.localStorage.removeItem("tingfeng_author_profile_v1");
        renderAuthorStatus();
        renderAll();
        showToast("已清除本地作者声纹");
      };
    }

    // Tabs & Direct Actions
    document.querySelectorAll(".view-tab").forEach((b) => {
      b.onclick = () => switchTab(b.dataset.tab);
    });
    document.getElementById("copyFixPromptBtn").onclick = () => {
      if (!state.analysis || !state.analysis.totalHanzi) return showToast("请先输入待检文本");
      const txt = (state.analysis.v5Backend && state.analysis.v5RepairPrompt) || buildSinglePolishPrompt(state.analysis, defaultProfileForMode());
      copyTextSafe(txt, "已复制给 AI 的 v6 精准修改指令，直接发给任意大模型即可");
    };
    document.getElementById("copyReportBtn").onclick = () => {
      if (!state.analysis || !state.analysis.totalHanzi) return showToast("请先输入待检文本");
      const txt = (state.analysis.v5Backend && state.analysis.v5MarkdownReport) || buildMarkdownReport(state.analysis);
      copyTextSafe(txt, "已复制 v6 修改清单");
    };

    // Paragraph focus buttons
    document.getElementById("paraShowAllBtn").onclick = () => {
      state.focusedParaIndex = null;
      state.selectedIssueId = null;
      renderAll();
    };

    // Pronunciation override controls
    document.querySelectorAll(".pron-tone-btn").forEach((b) => {
      b.onclick = () => {
        if (!state.editingPronTarget) return;
        state.editingPronTarget.tone = parseInt(b.dataset.tone, 10);
        document.querySelectorAll(".pron-tone-btn").forEach((x) => {
          const active = parseInt(x.dataset.tone, 10) === state.editingPronTarget.tone;
          x.className = active
            ? "pron-tone-btn px-2 py-1 rounded border border-zinc-900 bg-zinc-900 text-white font-semibold"
            : "pron-tone-btn px-2 py-1 rounded border border-zinc-300 bg-white hover:bg-amber-100";
        });
      };
    });
    document.getElementById("pronEditCloseBtn").onclick = () => document.getElementById("pronOverrideBar").classList.add("hidden");
    document.getElementById("pronSaveBtn").onclick = () => {
      const tgt = state.editingPronTarget;
      if (!tgt) return;
      const scope = document.getElementById("pronEditScope").value;
      const pyVal = document.getElementById("pronEditPy").value.trim().toLowerCase().replace(/[0-5]/g, "");
      const rec = { py: pyVal, tone: tgt.tone };
      if (scope === "word" && tgt.wordKey) {
        state.userPronOverrides.words[tgt.wordKey] = rec;
        showToast(`已保存词境纠音：${tgt.wordDisplay}`);
      } else {
        state.userPronOverrides.chars[tgt.char] = rec;
        showToast(`已保存单字纠音：${tgt.char}`);
      }
      savePronOverrides();
      document.getElementById("pronOverrideBar").classList.add("hidden");
      renderAll();
    };
    document.getElementById("pronDeleteBtn").onclick = () => {
      const tgt = state.editingPronTarget;
      if (!tgt) return;
      if (tgt.wordKey) delete state.userPronOverrides.words[tgt.wordKey];
      delete state.userPronOverrides.chars[tgt.char];
      savePronOverrides();
      document.getElementById("pronOverrideBar").classList.add("hidden");
      renderAll();
      showToast(`已恢复「${tgt.char}」默认读音`);
    };
    document.getElementById("clearPronOverridesBtn").onclick = () => {
      state.userPronOverrides = { words: {}, chars: {} };
      savePronOverrides();
      document.getElementById("pronOverrideBar").classList.add("hidden");
      renderAll();
      showToast("已清除全部手动纠音");
    };

    // Rewrite & Diff Modal
    const rrModal = document.getElementById("rerankModal");
    const profSel = document.getElementById("rewriteProfileSelect");
    const updProfDesc = () => {
      document.getElementById("profileGuardDesc").textContent = REWRITE_PROFILES[profSel.value].desc;
    };
    profSel.onchange = updProfDesc;
    updProfDesc();

    const openRewriteModal = () => {
      profSel.value = defaultProfileForMode();
      updProfDesc();
      rrModal.classList.remove("hidden");
    };
    document.getElementById("openRerankBtn").onclick = openRewriteModal;
    document.getElementById("paraRewriteBtn").onclick = openRewriteModal;
    document.getElementById("closeRerankBtn").onclick = () => rrModal.classList.add("hidden");
    rrModal.addEventListener("click", (e) => {
      if (e.target === rrModal) rrModal.classList.add("hidden");
    });

    document.getElementById("copySinglePromptBtn").onclick = () => {
      const txt = (state.analysis && state.analysis.v5Backend && state.analysis.v5RepairPrompt) || buildSinglePolishPrompt(state.analysis, profSel.value);
      copyTextSafe(txt, "已复制 v7.1 段落定点修改指令");
    };
    document.getElementById("copyK5PromptBtn").onclick = () => {
      const txt = (state.analysis && state.analysis.v5Backend && state.analysis.v5RepairPrompt) || buildK5Prompt(state.analysis, profSel.value);
      copyTextSafe(txt, "已复制多取向定点改写指令，生成后粘回下方跑四重硬约束帕累托验算即可");
    };
    document.getElementById("verifyManualBtn").onclick = async () => {
      const raw = document.getElementById("manualK5Input").value.trim();
      if (!raw) return showToast("请先粘贴修改后的文本");
      const cands = raw.split(/\r?\n-{3,}\r?\n/).map((s) => s.trim()).filter(Boolean);
      const statusEl = document.getElementById("rerankStatus");
      const listEl = document.getElementById("rerankList");
      let savedAuthor = null;
      try {
        const rawAp = global.localStorage && global.localStorage.getItem("tingfeng_author_profile_v1");
        if (rawAp) savedAuthor = JSON.parse(rawAp);
      } catch (_) {}

      const modalTextVer = state.textVersion || 0;
      const modalOrigText = state.analysis ? state.analysis.text : "";
      if (global.location && /^https?:$/i.test(global.location.protocol) && state.analysis) {
        try {
          statusEl.textContent = `正在对 ${cands.length} 个候选与原文 x_0 执行 v7.2 命题表层硬约束 + 帕累托验算…`;
          const resp = await fetch("/api/rerank-v71", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              orig_text: modalOrigText,
              candidates: cands,
              profile: state.mode === "novel" && state.southernProseProtect ? "xianxia" : state.mode || "novel",
              locked_terms: state.lockedTerms || [],
              author_profile: savedAuthor
            })
          });
          if (resp.ok) {
            const rr = await resp.json();
            const pickMap = {
              minimal_edit: "✂️ 最小侵入",
              most_fluent: "🌊 最自然顺口",
              strongest_de_ai: "🛡️ 最强去机械感",
              best_author_fit: "🧬 最贴合声纹"
            };
            if (rr.verdict === "NO_FEASIBLE" || rr.status === "no_feasible_candidate") {
              statusEl.textContent = `⚠️ [v7.2 后端验算] ${rr.total_candidates} 个候选全部未通过硬约束（建议保留原文，仅作诊断）：`;
            } else if (rr.verdict === "KEEP_ORIGINAL") {
              statusEl.textContent = `🛑 [v7.2 后端验算 · 建议保留原文] 全部可行候选均被原文 x_0 支配（改写后反而全面退化）：`;
            } else if (rr.verdict === "TRADEOFF") {
              statusEl.textContent = `⚖️ [v7.2 后端验算 · 存在权衡] ${rr.improved_over_original_count}/${rr.total_candidates} 个候选与原文并列帕累托前沿（需人工确认语义与取舍）：`;
            } else {
              statusEl.textContent = `✅ [v7.2 后端验算 · 可信改善] ${rr.improved_over_original_count}/${rr.total_candidates} 个候选优于原文（仍需人工确认深层语义）：`;
            }
            listEl.innerHTML = (rr.candidates || [])
              .map((c) => {
                const tags = [];
                if (c.feasible) {
                  if (c.dominated_by_original) {
                    tags.push(`<span class="px-1.5 py-0.5 rounded bg-amber-100 text-amber-900 font-bold text-[10px]">⚠️ 劣于原文 x_0</span>`);
                  } else if (c.pareto_optimal) {
                    tags.push(`<span class="px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800 font-bold text-[10px]">帕累托前沿</span>`);
                  }
                  Object.keys(pickMap).forEach((pk) => {
                    if (rr.picks && rr.picks[pk] === c.index) {
                      tags.push(`<span class="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-900 font-semibold text-[10px]">${pickMap[pk]}</span>`);
                    }
                  });
                } else {
                  tags.push(`<span class="px-1.5 py-0.5 rounded bg-rose-100 text-rose-800 font-bold text-[10px]">❌ 未过硬约束：${esc((c.violations || []).join("；"))}</span>`);
                }
                const m = c.metrics || {};
                const devTxt = m.author_deviation_sigma !== null && m.author_deviation_sigma !== undefined ? ` · 声纹 ${m.author_deviation_sigma}σ` : "";
                const canApply = c.feasible && !c.dominated_by_original;
                return `<div class="rounded-xl border ${canApply ? "border-zinc-200 bg-[#FAF9F6]" : "border-rose-200 bg-rose-50/40 opacity-85"} p-3 space-y-2">
                  <div class="flex items-center justify-between gap-2 flex-wrap">
                    <div class="flex items-center gap-1.5 flex-wrap">
                      <span class="font-mono font-bold text-zinc-800">候选 #${c.index}</span>
                      ${tags.join("")}
                      <span class="text-[11px] font-mono text-zinc-600">顺口 ${m.fluency_score} · AI相似 ${m.ai_similarity}% · 纯音系 ${m.phon_only_similarity}% · 比喻 ${m.simile_any_p1k}/千字${devTxt} · 保真 ${m.edit_similarity_pct}%</span>
                    </div>
                    ${canApply ? `<button type="button" data-cidx="${c.index}" data-ver="${modalTextVer}" class="apply-v71-cand px-2.5 py-1 rounded-md bg-zinc-900 text-white text-[11px] font-semibold hover:bg-zinc-700">采用此版</button>` : ""}
                  </div>
                  <div class="text-xs leading-relaxed text-zinc-800 bg-white rounded-lg border border-zinc-200/80 p-2.5 whitespace-pre-wrap">${esc(c.text)}</div>
                </div>`;
              })
              .join("");
            listEl.querySelectorAll(".apply-v71-cand").forEach((btn) => {
              btn.onclick = () => {
                if (parseInt(btn.dataset.ver, 10) !== (state.textVersion || 0)) {
                  showToast("编辑器文本在验算期间已变动，已自动拦截过期覆盖！");
                  return;
                }
                const chosen = (rr.candidates || []).find((x) => x.index === parseInt(btn.dataset.cidx, 10));
                if (!chosen) return;
                const ed = document.getElementById("editorInput");
                if (ed) {
                  if (state.focusedParaIndex !== null && state.paragraphs[state.focusedParaIndex]) {
                    const p = state.paragraphs[state.focusedParaIndex];
                    const off = typeof p.start === "number" ? p.start : ed.value.indexOf(p.text);
                    if (off < 0 || ed.value.slice(off, off + p.text.length) !== p.text) {
                      showToast("目标段落已变动，已拒绝误覆盖！");
                      return;
                    }
                    ed.value = ed.value.slice(0, off) + chosen.text + ed.value.slice(off + p.text.length);
                  } else {
                    if (ed.value !== modalOrigText) {
                      showToast("全文内容与验算基线不一致，已拒绝覆盖！");
                      return;
                    }
                    ed.value = chosen.text;
                  }
                  rrModal.classList.add("hidden");
                  renderAll();
                  showToast(`已采用候选 #${chosen.index} 并重新验算（请人工复核语义）`);
                }
              };
            });
            return;
          }
        } catch (_) {}
      }

      const ranked = verifyAndRankCandidates(state.analysis, cands, profSel.value);
      statusEl.textContent = `⚠️ [离线降级 · 前端基础验算，未启用 v7.2 后端命题硬约束] 已完成 ${ranked.length} 个版本排序：`;
      renderRankedList(ranked, state.analysis);
    };

    document.getElementById("runGeminiK5Btn").onclick = async () => {
      const key = document.getElementById("geminiKeyInput").value.trim();
      const model = document.getElementById("geminiModelSelect").value;
      if (!key) {
        document.getElementById("configDrawer").classList.remove("hidden");
        return showToast("请先在顶部「偏好设置」里填入 Gemini API Key，或直接点「复制修改指令」");
      }
      const status = document.getElementById("rerankStatus");
      status.textContent = `正在调用 ${model} 生成 5 个【${REWRITE_PROFILES[profSel.value].name}】改写候选并验算…`;
      try {
        const resp = await fetch(
          `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(key)}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              contents: [{ parts: [{ text: buildK5Prompt(state.analysis, profSel.value) }] }],
              generationConfig: {
                temperature: 0.85,
                responseMimeType: "application/json",
                responseSchema: {
                  type: "OBJECT",
                  properties: { candidates: { type: "ARRAY", items: { type: "STRING" } } },
                  required: ["candidates"]
                }
              }
            })
          }
        );
        const data = await resp.json();
        const parsed = JSON.parse(data.candidates[0].content.parts[0].text);
        const ranked = verifyAndRankCandidates(state.analysis, (parsed.candidates || []).slice(0, 5), profSel.value);
        status.textContent = `已按【${REWRITE_PROFILES[profSel.value].name}】完成 ${ranked.length} 个候选的验算排序：`;
        renderRankedList(ranked, state.analysis);
      } catch (err) {
        status.textContent = "Gemini 调用失败，请检查 API Key 或网络，也可直接复制修改指令后粘回验算。";
      }
    };

    applyModePreset("novel");
  });
})(typeof window !== "undefined" ? window : globalThis);
