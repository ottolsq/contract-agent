# 测试与验收记录

> 记录可复现的验收结论。原始报告在 `reports/`，端到端结果在外层工作区 `reviews/W4.md`。

### 范围

| 层次 | 测什么 | 入口 |
|---|---|---|
| 检索 | Recall micro/macro、MRR、排名分布 | `scripts/evaluate.py --mode retrieval` |
| 引用 | L1 条号存在性、覆盖率 | `--mode full` |
| 分类 | 准确率、降级率、域过滤丢失 | `--mode classify` |
| 端到端 | 整份合同逐条判定、失败降级 | 外层 `reviews/W4.md` |
| 代码 | 单元与集成测试 | `uv run pytest` |

### 环境

- Windows 11 / PowerShell 5.1；Python 3.12（uv 管理）
- 嵌入模型 `bge-small-zh-v1.5`（本地推理），向量库 Chroma（`data/chroma`，不入库）
- 模型服务：OpenAI 兼容接口，`temperature=0`
- 语料：18 部法规 1907 条（`data/processed/laws.jsonl`）
- 沙箱限制：无外网；临时目录问题已由 `conftest.py` 自动处理（见「已知缺陷」）

### 方法与结果

**检索（100 题，2026-11-22）**

| 配置 | Recall micro | 未召回 | 1–3 名占比 |
|---|---:|---:|---:|
| 混合检索（默认，`HYBRID_BM25_WEIGHT=0.7`） | **0.8348** | 6 | 84% |
| 纯向量 | 0.7739 | 9 | 77% |

子集拆分：v1 30 条 0.8293 vs 0.6585（+17.1 pt）；v2 新增 70 条两者均 0.8378（打平），但逐题 15 题分歧——混合赢 10 题（口语化劳动/民事），纯向量赢 5 题（4 题在技术域，稀有词被 BM25 放大）。

**引用（L1，30 题基线）**：准确率 0.9477；仅验证条号存在于语料，不验证支撑性。

**分类（30 题）**：准确率 0.90，判定准确率 1.00，降级率 10%，域过滤丢失 0/30。输入是问题文本而非完整合同，数字偏保守。

**端到端（两份公开示范合同，54 条）**

| 指标 | 技术开发（对外，29 条） | 劳动合同（对内，25 条） |
|---|---|---|
| 耗时 | 412 s | 273 s |
| 失败 | 1（3.4%） | 1（4.0%） |
| 工具调用 | 78 | 57 |

合计失败 2/54（3.7%），两条均为 6 步预算耗尽；失败条款全部进 `failures`，整份标 `partial`。

**真实模型冒烟（2026-12-02）**

用 `.env` 里的真实 Key 走完整 API：`POST /api/review/stream` 审一份 3 条合成合同（试用期九个月、竞业三年、逾期付款），再 `POST /api/followup` 追问第一条。

| 项 | 结果 |
|---|---|
| 审查 | HTTP 200，`status=ok`，3/3 判定成功（高 / 高 / 中），耗时 119 s |
| 引用 | 试用期引《劳动合同法》19、83 与《劳动法》21；竞业引 24、23；付款引《民法典》585 与《反不正当竞争法》15 |
| 追问 | HTTP 200；回答结论正确（九个月超六个月上限），并给出按合同期限分档的改法与赔偿依据 |

这次运行同时给出 L2 缺口的实例：第三条引的《反不正当竞争法》第 15 条讲的是大企业拖欠中小企业账款，**条号真实、摘录确实出自原文**（所以白名单与摘录校验都放行），但与本条款的支撑关系偏弱。这印证了 P2-4：校验保证"查过且没编"，不保证"引对了"。

**浏览器实测（2026-12-02）**

用 Chrome 157（headless + CDP，1440×1000）打开真实页面，走完「填合同 → 点审查 → 等结果」：

| 发现 | 现象 | 修法 |
|---|---|---|
| 主题跟随系统暗色 | 纸色容器上叠着浅色文字：h1、表单标签几乎不可见，textarea 是深色块 | `.streamlit/config.toml` 加 `[theme] base="light"` 并钉死纸色/墨色/朱红 |
| `layout="wide"` | 法条理由一行 130+ 字，横跨 1400px，读不下去 | 改 `layout="centered"`，版心约 700px |
| 顶部留白 | 默认 header 占位 + 6rem padding，首屏空掉一大块 | 隐藏 `stHeader`，padding-top 收到 2.2rem |
| 摘要标签重复 | 页面出现「整体结论　整体结论：……」 | 摘要本身以"整体结论"开头时不再加标签 |

复验：初始页与结果页均正常渲染，控制台 **0 错误**；3 条合同审查完成（高/高/中），追问框可用。

**旧断点升级（2026-12-02）**

续跑不再信任断点里存的条款列表，改成每次都按合同正文重新拆分（纯本地计算，毫秒级），断点里的拆分只在"编号与正文都一致"时才复用。

| 场景 | 旧行为 | 现行为 |
|---|---|---|
| 旧断点只存了截断后的 80 条 | 重交报 `ok / unreviewed=0`，第 81 条永远不审 | 重算为 81 条，报 `partial / unreviewed=1` |
| 旧断点缺少前言或未切分长行 | 沿用旧口径，那部分内容不送审 | 按新口径重算，受影响的条款重新判定 |

索引保留：条款 key 由「编号 + 正文哈希」组成，正文没变的条款仍命中缓存。

**Chroma 初始化诊断（2026-12-02）**

有环境报 `code: 14 — unable to open database file`，但同一环境里标准库 `sqlite3` 能建库建表。逐层排查：

| 检查 | 结果 |
|---|---|
| 相对路径 / 绝对路径（反斜杠）/ 绝对路径（正斜杠）/ 系统临时目录 / 含空格路径 | 五种形态**全部初始化并写入成功**，说明不是路径写法问题 |
| 受限沙箱里的临时目录 | 目录能创建、写入被拒；`diagnose_dir` 如实报「目录不可写」 |

因此 `vectorstore` 在 Chroma 打不开目录时不再只抛 `code: 14`，而是现场分层检查并给出结论：

- 目录不存在 / 目录不可写 / 标准库 sqlite 也建不了库 → 指出是哪一层，让用户先解决
- 目录可写 **且** 标准库 sqlite 正常 → 只能说明索引目录能完成基础写入，不能据此归因到锁定、WAL 或文件映射；还要单独检查进程实际使用的临时目录。

**Windows 复验：索引目录可写，默认临时目录不可写**

使用 Chroma 1.5.9 和项目内全新测试索引。测试输入为一条合成法条和二维向量 `[1.0, 0.0]`，不读取已有索引、不下载 embedding 模型。

| 对照 | 实际结果 |
|---|---|
| 保持默认临时目录 | Windows 返回的临时目录写入探针被拒；标准库 SQLite 在索引目录可以建表并启用 WAL，Chroma 持久化初始化仍报 `code: 14` |
| 只设置 `TEMP`、`TMPDIR` 或 `SQLITE_TMPDIR`（逐个试） | 本次 Windows 临时目录未改变，Chroma 仍报 `code: 14` |
| 只将 `TMP` 指向项目内可写目录 | Windows 临时目录随之改变；项目的 `add_articles` 写入 1 条，`search` 命中该条，新进程重开后仍能查询 |

**自动兜底（2026-12-03）**

`vectorstore` 在建立 Chroma 连接前检查 `TMP` 是否可写；不可写时自动切到索引同级的 `data/tmp`（不存在则创建），并在失败信息里带上 `TMP=…（不可写）`。

| 场景 | 实际结果 |
|---|---|
| `TMP` 指向不存在的目录，直接建 Chroma | `code: 14 — unable to open database file` |
| 同一进程经 `ensure_writable_temp` 兜底后再建 | 写入成功 |
| 坏 `TMP` + 现有索引（1907 条） | 兜底到 `data/tmp` 后正常打开，无需重建 |

仍可手动设置（与兜底等价，适合不想让程序改环境变量的场景）：

```powershell
$env:TMP = (New-Item -ItemType Directory -Force -Path .\.chroma-tmp.db).FullName
```

这项对照说明故障来自进程临时目录，不代表所有 `code: 14` 都是同一原因。

**环境自检脚本**：`uv run python scripts/check_vectorstore.py` 一次打出 TMP 状态、兜底结果、目录检查、写入探针和现有索引条数，退出码 0 表示可用。在坏 `TMP`（指向不存在目录）下实测输出：

```
TMP（检查前）：TMP=…（不可写）
TMP 不可用，已切换到：…\contract-agent\data\tmp
写入探针：OK（1 条）
现有索引：1907 条，可正常打开
结论：当前环境可以使用向量库。
```

**界面状态一致性（2026-12-03）**

| 发现 | 现象 | 修法 |
|---|---|---|
| 报告与当前合同脱钩 | 换合同后仍展示旧报告，追问会带到旧报告 | 提交时记下正文，输入变化即标「当前输入已变化」并隐藏追问入口 |
| 未送审提示随重跑消失 | 追问触发重跑后警告没了 | 警告改从报告的 `unreviewed` 渲染，不再依赖审查分支的局部变量 |
| 追问不引用上一轮 | 「你刚才说的那一点」接不上 | 请求带 `history`，服务端清洗后拼进提示词（最多 6 条、单条 500 字） |
| 结果不按风险分组 | 按报告原顺序展示 | 按 高 → 中 → 低 → 无 → 证据不足 → 判定失败 分组 |
| 只换合同类型未重审 | 类型变了法域就变了，旧报告仍可追问 | 过期判断同时比较正文与合同类型 |
| 长对话第八轮起 422 | schema 的 `max_length=12` 在清洗前拒绝，历史越滚越长 | 服务端不再按长度拒绝、统一裁到 6 条；客户端只发最近 6 条 |
| 输入框被反复重置 | `value=` 每轮覆盖，改完正文再点按钮会弹回审核过的文本 | `text_area` 改用 `key`，示例合同通过会话状态写入 |

**代码**：403 个用例全绿，退出码 0（受限环境自动切换 pytest basetemp 与 `tempfile.tempdir`）。

**评测可视化与界面改版（2026-12-06）**

问题：跑评测只能看终端四行摘要，`reports/*.json` 里的逐题明细没人翻；检索命中了什么、每条是向量还是词面捞上来的，界面上看不到；审查页的观感停留在 Streamlit 默认控件上。

| 改动 | 位置 | 验证 |
|---|---|---|
| 三页界面 + 共用视觉层 | `ui/app.py`（`st.navigation`）、`ui/theme.py`、`ui/views/{review,eval,lab}.py` | `tests/test_ui_views.py`（4）兜住"模块导入失败却渲染出空页面" |
| 评测看板：指标 / 排名分布 / 基线对比 / 逐题检索过程 / 在线重跑 | `ui/report_store.py`、`ui/views/eval.py`、`ui/eval_runner.py` | `test_report_store.py`（17）、`test_ui_eval.py`（9）、`test_eval_runner.py`（6） |
| 检索过程可见：每条命中的向量 / 词面分量 | `retriever.retrieve_traced`、`POST /api/retrieve`、`ui/views/lab.py` | `test_retriever_trace.py`（16）+ `test_retrieve_api.py`（17）、`test_ui_lab.py`（5） |
| 评测可边跑边看 | `scripts/evaluate.py --progress-jsonl` | 真实跑 `--mode retrieval`（30 题），进度文件 31 行 = 1 条 start + 30 条 question |

实测（2026-12-06，本机）：

| 项 | 结果 |
|---|---|
| `pytest` | **385 用例全绿，退出码 0**（由 311 增加 74） |
| `/api/retrieve`（"竞业限制期限最长可以约定多久"，hybrid，top_k=5） | 第 1 名《劳动合同法》第 24 条，融合 0.9993（向量 1.0 / 词面 0.999）；第 5 名《劳动合同法》第 90 条**只有词面 0.584，向量为 null**——这正是"只走 dense 会漏掉"的直观证据 |
| 在线重跑 | `evaluate.py --mode retrieval` 退出码 0；界面回调逐题收到 index / recall / bucket |
| 看板对比口径 | `find_baseline` 拒绝把 dense 与 hybrid 两次运行相减（`CONFIG_KEYS` 不一致），显示「没有找到同配置的历史运行」 |
| 检索模式下缺失的 L1 | 看板显示「—」与"仅 full 模式评估"，不显示 0 |

**已知限制**：本机沙箱内起不了 headless Chrome（mojo 命名管道被拒），这一批的界面验证走 `AppTest` 无头渲染 + 断言 HTML 内容，**没有截图比对**；视觉细节仍需人工在浏览器里过一遍。

**pytest 退出码**：`conftest.py` 原来只切了 basetemp 与 `TMP`，但 pytest 在 configure 之前就调用过 `tempfile.gettempdir()`，结果缓存在 `tempfile.tempdir` 里，之后新建的 `TemporaryDirectory` 仍指向不可写目录，清理时抛 `PermissionError` 把退出码变成 1。现在同时设置 `tempfile.tempdir`；探测逻辑也改成按 pytest 的真实动作（0o700 建目录 + 写 `.lock`）判断可用性。
**复验与修复（2026-12-06，评审四条 FAIL）**

| # | 缺陷 | 根因 | 修法 | 回归测试 |
|---|---|---|---|---|
| 1 | 看板"同配置重跑"没传检索口径：子进程读当前 .env，拿 dense 报告重跑会跑成 hybrid | 只传了 mode/top_k/深度 | `evaluate.py` 新增 `--retrieval-mode` / `--hybrid-bm25-weight`，在 `get_settings()` 之后用 `model_copy` 覆盖；`RunSpec` 从报告里取这两项并显式传参 | `test_evaluate_overrides.py`（3）+ `test_eval_runner.py`（2） |
| 2 | 切页后正文与合同类型被清空、旧报告被判过期 | Streamlit 清理未重新渲染的控件状态，而正文只存在控件 key 上 | 三个控件 key 各写一份 `draft_*` 镜像，进页面时 `restore_drafts` 恢复；`loaded_sample` 一并镜像，避免示例原文盖掉用户改动 | `test_ui_app.py`（4） |
| 3 | 目录里一份坏 JSON 会让打开好报告时抛 `JSONDecodeError` | `find_baseline` 直接 `load(other)` | 新增 `try_load` / `unreadable_runs`：基线、趋势跳过坏文件，页面点名列出被排除的文件，选中坏文件时只提示不崩 | `test_report_store.py`（5）+ `test_ui_eval.py`（1） |
| 4 | 检索实验室清空输入后仍显示上次结果 | 空查询只 warning，没清 `lab_result` | 空查询同时把结果置空 | `test_ui_lab.py`（1） |

真实脚本复验（本机，非 stub）：

```text
python scripts/evaluate.py --mode retrieval --dataset data/eval/eval_v1.jsonl \
  --reports-dir data/tmp/override --retrieval-mode bm25 --hybrid-bm25-weight 0.25
→ EXIT=0；报告 config 记录 retrieval_mode=bm25 / hybrid_bm25_weight=0.25
```

这条是 #1 的关键证据：口径从命令行一路传到检索与报告，不是只在 `.to_args()` 里拼了字符串。

**仍未验证**：真实浏览器里的切页行为（本机沙箱起不了 headless Chrome）。测试用"控件 key 已不存在、只剩 `draft_*` 镜像"的第一帧来复刻切页后的状态。
**浏览器实测：界面回归（2026-12-06）**

沙箱内 headless Chrome 起不来（mojo 命名管道被拒），本轮用 CDP 驱动 Chrome，等页面真正渲染完再截图，并把 DOM 探针结果与截图一起作为证据。

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | 侧栏导航显示成"gavel审查台 / monitor评测看板" | 我给 `[data-testid="stSidebarNav"] li a span` 统一设了字体，把 Material Symbols 的连字字体也覆盖掉了 | 只给链接本身（`stSidebarNavLink`）设字体，不再碰里面的 span |
| 2 | 排名分布的条形只剩灰色轨道，看不到填充 | `.fill` 是 `<span>`，默认 `display:inline`，`height/width` 全部失效（探针读到的 77% 只是计算值） | 给 `.fill` 补 `display:block` |
| 3 | 逐题表 80 行把后面几节顶到 3400px 之外 | 表格无高度上限 | 表格放进 `.table-scroll`（max-height 520px + 表头 sticky），全量仍在，可滚动查看 |
| 4 | 指标趋势把 hybrid 0.8348 与 dense 0.7739 连成一条线，读起来像退步 | `trend()` 只按数据集过滤，没按配置过滤 | 新增 `like=` 参数，只取与当前报告同配置的运行；不足两点就不画 |
| 5 | 章节编号 05 直接跳到 07 | 编号硬编码，"与基线对比"整节不渲染时留下空号 | 改成按渲染顺序递增 |
| 6 | 检索过程写着"朱色左线标记的是期望法条"，但那条根本没进前 10 | 说明文字写死，没有跟着内容走 | 按实际名次生成："20 条候选里没有出现期望法条——这就是它被判未召回的原因" |
| 7 | 侧栏收起按钮只在悬停时出现，第一次用找不到 | Streamlit 默认 `visibility:hidden` | 常显（opacity .55），悬停加深 |
| 8 | 导语被挤成两行且断在词中间（"不构/成"） | `max-width:62ch` 的 `ch` 按拉丁字符算，中文一行只有三十来字 | 改 `46rem`；审查页导语去掉与页脚重复的免责声明 |

三页在 1440×900 下实测：无横向溢出（`scrollWidth == clientWidth`）、无控制台异常、导航图标 16×16 且字体为 `Material Symbols Rounded`。

**整体字号上调（2026-12-06）**

反馈"文字太小"。量到实测值：标签 11.2px、表格 13.1px、导语 14.7px。做法是两层——根字号 16px→17px（组件都用 rem，一处生效），再按"小字多调、大字少调"逐档放大：标签 11.2→13.3px、表格 13.1→15.3px、导语 14.7→17px、侧栏导航 14.4→16.7px、KPI 数值 24.3→27.2px、H1 30.7→34px。

放大后暴露并修掉两个排版问题：题号 `labor-01` 被折成两行（短字段加 `white-space: nowrap`）、状态 chip 顶出表格右边缘（同类单元格一起 nowrap）。三页复测仍无横向溢出。

**仍未覆盖**：窄屏（<768px）与移动端未截图；浏览器只在本地 Chrome 上验过。
**文档数字门禁进仓库（2026-12-06）**

`check-status.py` 原先在外层工作区、没有测试、也不在仓库里：克隆者跑不了，CI 接不上；
匹配规则写窄了（只认「N 个用例」，漏掉「N 用例」）时，只能靠评审发现。

实现现在放在 `scripts/check_status.py`：

| 能力 | 说明 |
|---|---|
| 用例数 | 扫 README / AGENTS / docs 里**描述现状**的文档，四种实际写法都能识别；带日期的记录（test-records、history、adr、postmortems）排除 |
| 语料规模 | README 的「18 部、1907 条」与 `data/processed/laws.jsonl` 核对；语料缺失时整项跳过 |
| 外层 PLAN.md | 存在才核对，没有整项跳过——克隆环境不该因此失败 |
| 环境异常 | 统计不到用例数时返回 2 并说明是环境问题，不把每份文档都判成写错 |
| 规则自检 | `--self-test` 用六行真实文本钉住写法（含曾漏检的那种） |

`tests/test_check_status.py` 15 个用例覆盖四种写法、不一致按行号定位、缺文件跳过、语料统计与 `--self-test`。
外层 `check-status.py` 改成 runpy 转发，旧命令仍可用。

实测：仓库内入口与外层旧入口均 exit 0「全部一致」；把「385 用例全绿」写回 `docs/plan.md` 会在那一行报 FAIL；新增 13 个测试后门禁先报「文档写 403，实际 416」——它也跟着改动走。
**代码契约核对进仓库（2026-12-06）**

`check-code.py` 与 `check-status.py` 原先都在外层工作区：克隆跑不了、没有测试、三处写死 `uv run`。
现在两个都在 `scripts/` 下，各配一份测试，外层同名文件只剩 runpy 转发。

搬 `check_code.py` 时修掉两个一直没被发现的缺陷：

| 缺陷 | 现象 | 修法 |
|---|---|---|
| 依赖解析被截断 | 正则 `dependencies\s*=\s*\[(.*?)\]` 停在 `"uvicorn[standard]>=0.30"` 的 `]`，`python-docx`、`sentence-transformers` 被误报"未声明" | 改用 `tomllib` 解 TOML，只取 `[project] dependencies` |
| 标准库清单漏项 | 手写集合缺 `sqlite3`、`tempfile`，每次运行两条假警告 | 改用 `sys.stdlib_module_names` |

另外把"未登记的第三方导入"这条噪音去掉：判据只剩"导入的既不是标准库、也不是 pyproject 已声明的包"。
子进程的环境变量也改成继承 `os.environ`——只给 `PYTHONPATH` 会让 Windows 上的子解释器起不来，且报错看不出根因。

实测：`scripts/check_code.py` 退出码 0「通过（0 个警告）」，`scripts/check_status.py` 退出码 0「一致」，两个外层 shim 同样通过；`tests/test_check_code.py` 8 个用例 + `tests/test_check_status.py` 15 个用例。
**审查结果改为边判边出（2026-12-06）**

现象：审查过程中只有阶段条和 `第 i/n 条` 的计数，条款内容要等整份报告到齐才一次性出现。
根因不在模型：`judge_clause` 判完一条时，依据 / 理由 / 建议已经在 `payload` 里，
但 `clause` 事件只发了 `index / total / clause_no / status / risk_level`，正文全压在最后的 `report`。

| 改动 | 位置 |
|---|---|
| `clause` 事件带上 `basis / reasoning / suggestion / failure_reason`（原文 `text` 与 `rules_version` 不进事件，界面用不到，仍由报告携带） | `src/contract_agent/review.py` |
| 页面把每张卡追加到实时区域，判完一条画一条；全部结束后清掉实时区、按风险重新分组 | `ui/views/review.py`（新增 `_card_html` / `_feed_html`，流式与报告共用同一份卡渲染） |

真实服务实测（3 条合成合同，`POST /api/review/stream`，时间是本机观测）：

```text
 0.2s  stage classify 识别合同类型
 1.4s  stage split 3 条（article）
 5.5s  clause 1/3  第一条  risk=high  内容=有  理由=本条款有两处违法点…
 8.8s  clause 2/3  第二条  risk=high  内容=有  理由=该条款有两处违反法律强制性规定…
26.9s  clause 3/3  第三条  risk=None  内容=无（判定失败，failure_reason 携带原因）
26.9s  stage summarize 汇总报告
28.1s  report 条款=3 失败=1
```

内容在第 5.5 秒就到了，整份报告 28.1 秒才到——这就是"边判边出"与"一次性输出"的差别。
失败条款同样能立刻显示：它带 `failure_reason`，卡片走"判定失败：…"分支。

测试：`test_review.py` 断言事件内容与报告一致且不含原文；`test_ui_app.py` 断言实时区按到达顺序追加、计数正确、字段缺失的失败事件也能渲染。
**汇总结论也改为流式（2026-12-06）**

逐条内容已经在判完时到达，但"整体结论"仍是最后一次性出现：`_summarize` 走 `complete()`（非流式）。

| 改动 | 位置 |
|---|---|
| `stream_chat` 支持 `temperature` 参数（汇总沿用 0.0，其余调用方不受影响） | `src/contract_agent/llm.py` |
| 汇总改为边生成边发：新增 `summary_delta` 事件；失败或返回空时退回确定性摘要，并把它**当作一次 delta 发出去** | `src/contract_agent/review.py` |
| SSE 桥接新事件 → `{"summary": {"delta": ...}}` | `src/contract_agent/main.py` |
| 界面新增实时结论块（带 ▍ 表示还在写），报告到达后收起 | `ui/views/review.py` |

真实服务实测（同一份 3 条合同，第二次跑命中断点续跑）：

```text
 1.2s  clause 1/3   （断点续跑，命中缓存）
 1.2s  clause 2/3   （同上）
13.4s  clause 3/3   （上次失败的条款重判）
14.8s  第一条 summary 片段：'整体'
15.2s  report
汇总片段数=79  总字数=134  首片于 14.8s  报告于 15.2s
```

79 个独立片段而不是 1 个整块——接口层面确实是增量。肉眼能不能看到"打字机"取决于模型速度：这次整段摘要 1.4 秒写完，观感是"很快出现"；链路慢时才会明显逐字。

测试：`test_review.py` 断言 `summary_delta` 拼起来等于报告结论、且在报告之前；LLM 失败时最后一片是兜底文本并带 `fallback` 标记；`test_review_api.py` 断言 SSE 逐片透传且报告排在其后；`test_ui_app.py` 断言未写完时带 ▍、收完后去掉。
**接入 lint（2026-12-06，原 P1-5）**

| 项 | 内容 |
|---|---|
| 工具 | ruff 0.17.6，进 dev 依赖组（`pyproject.toml`），`uv.lock` 已重解析 |
| 规则集 | `E4/E7/E9/F/W/I/B/UP`，配置在 `[tool.ruff.lint]` |
| 为什么不全开 | 本项目大量用宽泛 `except` 做降级，打开 `BLE001` 会逼出成片 `noqa`，反而看不见真问题；`RUF100`、`PLW1510` 同理 |
| 门禁 | `tests/test_lint.py`：`python -m ruff check .` 必须退出 0；**缺 ruff 直接失败而不是 skip**——跳过等于没检查 |

首轮 32 处告警，分类处理：

| 类别 | 数量 | 处理 |
|---|---|---|
| `F821` 未定义名 | 2 | **真 bug**：`scripts/check_status.py` 里混进了一个 JS 变量名 `BT`，只在"统计不到用例数"的兜底分支会 `NameError` |
| `F401/F541/I001` 未用导入、空 f-string、导入顺序 | 17 | 自动修（`--fix`），修完全量 431 用例仍绿 |
| `B905` `zip` 缺 `strict` | 10 | 逐一确认"两边同长"，改为 `strict=True`：长度不一致时宁可抛错，也不要静默截断 |
| `B017` 断言盲异常 | 2 | 收窄到 `FrozenInstanceError` / `openai.BadRequestError`——盲捕会让"抛错类型变了"照样通过 |
| `UP031` 百分号格式、`B007` 未用循环变量 | 3 | 手工改 |

验证：`ruff check .` 退出 0；全量 432 用例通过；`uv lock` 后 `uv.lock` 只多 ruff 一项。
**接上 CI（2026-12-06，原 P1-4 收尾）**

.github/workflows/check.yml + ：push / PR / 手动触发，ubuntu-latest + Python 3.12，四步——`uv sync --frozen`、`pytest -q`、`scripts/check_status.py`、`scripts/check_code.py`。
用 `--frozen` 的理由：lock 与 pyproject 不一致时直接失败，不让 CI 悄悄重新解析出一份没提交的依赖。

**接 CI 之前先验证"干净克隆能跑"**，因为 CI 里没有被 `.gitignore` 掉的文件。`git clone` 在本机沙箱里挂了（cygwin 建 signal pipe 被拒），改用 `git archive HEAD` 导出"只有被跟踪文件"的树来模拟。

| 检查项 | 结果 |
|---|---|
| `data/processed/laws.jsonl`、`data/samples/*.txt` | 在（已入库） |
| `data/samples/*.doc` 官方原件 | 不在；唯一依赖它的用例自带 `skipif` |
| `.venv` | 不在（预期） |
| `pytest --collect-only` | 433 tests collected |

在这个模拟克隆里跑两个检查脚本，**发现一个会在 CI 里必挂的问题**：

| 现象 | 根因 | 修法 |
|---|---|---|
| `check_status.py` 报"无法统计用例数"并 exit 2 | 它优先找仓库内 `.venv`，克隆里没有就退回 `uv run`——而 CI 是 `uv run python scripts/check_status.py`，等于在 `uv run` 里再套一层 | 改为「当前解释器 → 仓库内 `.venv` → `uv run`」；当前解释器能 import pytest 就直接用 |

修完复测：模拟克隆里 `check_status.py` 输出「跳过 测试总数 外层 PLAN.md 不存在 / [OK] 全部一致」，exit 0——外层计划文档缺失被正确跳过，而不是判失败。
**CI 第一次真跑，挂了两个（2026-12-06）**

`check.yml` 推上去后 CI 报 `2 failed, 430 passed, 1 skipped`，两个都在 `tests/test_vectorstore.py`，而且**只在这台 Windows 机器上是绿的**。

| 失败 | 现象 | 根因 | 修法 |
|---|---|---|---|
| `test_chroma_failure_hints_at_lock_or_sandbox` | 断言 `锁定/WAL` 不在错误信息里 | **产品 bug**：`_temp_note()` 只读 `TMP` 与 `TEMP`，Linux 上两者通常都为空，于是把可写的 `/tmp` 报成"（未设置）（不可写）"，"锁定/WAL"这条提示永远进不去 | 抽出 `_resolved_temp_dir()`：`TMP → TEMP → TMPDIR → tempfile.gettempdir()`，两处共用 |
| `test_bad_tmp_causes_chroma_failure_and_fallback_fixes_it` | `DID NOT RAISE` | 这条验证的是 **Windows 机制**：SQLite 只为临时文件读 `TMP`；POSIX 上认 `TMPDIR` / `P_tmpdir`，把 `TMP` 指向坏目录根本不会让它失败 | 加 `skipif(sys.platform != "win32")` 并写明原因；同时补两条平台无关的用例顶上覆盖率 |

顺带修掉同一个病根的第三处：`ensure_writable_temp` 切换临时目录时只设 `TMP` 与 `TEMP`，在 Linux 上对 SQLite 无效——现在 `TMP` / `TEMP` / `TMPDIR` 一起设。

新增两条平台无关用例：

- `test_temp_note_falls_back_to_the_interpreter_temp_dir`：删掉三个环境变量后，`_temp_note()` 必须问解释器，并把可写目录报成"（可写）"
- `test_ensure_writable_temp_sets_every_platform_variable`：切换后三个变量都要指向同一个目录

本机复现验证（不走 pytest，避开 conftest 对 TMP 的改写）：把 `TMP/TEMP/TMPDIR` 全部清空、`tempfile.tempdir` 指向可写目录后调用，输出 `note: TMP=data\tmp\posix-sim（可写）`、`ensure: None`——修的正是 CI 走的那条路。
**用量与成本统计（2026-12-06，原 P1-3）**

| 位置 | 改动 |
|---|---|
| `llm.py` | `Usage` / `UsageMeter`；`complete` 与 `stream_chat` 加 `on_usage` 回调；流式默认带 `stream_options.include_usage` |
| `judge.py` / `classify.py` | 两者接受 `meter`，每次都把用量回报上去 |
| `review.py` | 一次审查一个 meter：分类 + 逐条判定（可能多步）+ 汇总都计入，写进 `report.usage.llm` |
| `main.py` | 三个流式接口按 `trace_id` 记 `llm_calls` / `prompt_tokens` / `completion_tokens` |
| 界面 | 报告顶部显示"模型调用 N 次 · N tokens" |
| 配置 | 新增 `LLM_STREAM_USAGE` 开关：极少数网关不认 `stream_options`，关掉后只失去 token 数，调用次数照记 |

真实服务实测（2 条款合同，未命中断点缓存）：

| 观测点 | 值 |
|---|---|
| 第 1 条判定完成 | 9.6 s |
| 第 2 条判定完成 | 27.5 s |
| `report.usage.llm` | `{"calls": 12, "prompt_tokens": 12080, "completion_tokens": 5090, "total_tokens": 17170}` |
| 结构化日志 | `{"event": "review_done", "trace_id": "740f63b2…", "llm_calls": 12, "prompt_tokens": 12080, "completion_tokens": 5090}` |

数字本身也说明问题：**2 条条款用掉 12 次模型调用**（分类 1 + 两条判定各若干步 + 汇总 1）。没有这行日志之前，这个量级完全不可见。

**为什么没做费用估算**：内置价目表会过期，换个模型立刻算错。另立 P2-18：加可选单价配置，配了才算金额。
**HF_ENDPOINT 生效了（2026-12-06，原 P1-1）**

原先两处都不对：`Settings` 没有 `hf_endpoint` 字段，`extra="ignore"` 把它静默吞掉；`embeddings` 又只认环境变量，.env 里的值从来没进过环境。

| 改动 | 说明 |
|---|---|
| `config.py` | 新增 `hf_endpoint`，空串表示用内置默认 |
| `embeddings.py` | `_apply_hf_endpoint()` 在 `import sentence_transformers` 之前把值写进 `os.environ`；优先级「真实环境变量 > .env > 内置默认」 |
| `.env.example` | `HF_ENDPOINT=` 取消注释，写清优先级 |

**修的过程中撞到第二个坑**：第一版在导入 `embeddings` 时就把默认镜像写进 `os.environ`。但 pydantic-settings 里**环境变量优先于 .env**，于是 `Settings.hf_endpoint` 读到的永远是我们自己塞的默认值，用户配的地址反而读不到——等于把 P1-1 换个方式重演。现在模块导入阶段不碰环境变量，只在加载模型前写。

实跑验证（临时目录 + 临时 .env，不复用仓库那份）：

| 观测点 | 值 |
|---|---|
| `settings.hf_endpoint` | `https://my-mirror.invalid`（来自 .env） |
| 导入时的环境变量 | `None`（不再被污染） |
| 加载模型前生效值 | `https://my-mirror.invalid` |

**检索结果缓存（2026-12-06，原 P1-6）**

缓存的是**两路原始结果**（dense 命中 / BM25 排名），不是融合后的列表：融合是几十微秒的纯算术，embedding 编码与 BM25 打分才是毫秒级开销。这样 `retrieve` 与 `retrieve_traced` 共用一份缓存，不会出现两套口径。

| 设计点 | 理由 |
|---|---|
| 键 = (查询, 法域, 候选数, 索引指纹) | 少一项就会拿错结果 |
| 指纹取 `chroma.sqlite3` 与语料文件的 `mtime_ns` | 重建索引 / 换语料自动失效，不依赖「记得手动清缓存」这种迟早会漏的约定 |
| 计算放在锁外 | 命中率不足 100% 时，两个并发请求各算一次也好过互相阻塞 |
| 返回列表是副本 | 调用方改自己的列表不会把缓存改坏 |

**实测**（100 道评测题，先预热排除模型加载时间）：

| 场景 | 耗时 | 每题目 | 命中率 |
|---|---|---|---|
| 第一遍（全未命中） | 2904 ms | 29.04 ms | 0% |
| 清空后重跑一遍 | 2859 ms | 28.59 ms | 0% |
| 第二遍（同批查询） | 99 ms | 0.99 ms | 50% |

第二遍是第一遍的 **3.4%**。命中率 50% 是因为每次检索缓存两路（dense + bm25）：第二遍 200 条全部命中，分母里包含了第一遍的 200 次写入。

**这个数字是上界，别当常态引用**：第二遍问的是完全相同的 100 道题。真实收益来自断点续跑、重跑同一份合同、以及判定环里重复的检索调用——那些场景重复率远没有 100%。写在这里是为了说明缓存确实生效，不是承诺整体快 30 倍。

顺带一个行为：`top_k` 变化不构成缓存失效，因为 hybrid 融合前两路取的是同一个候选数（`max(top_k, hybrid_candidates)`）——这一条也写进了用例。

**熔断与单次审查预算（2026-12-06，原 P1-2）**

| 机制 | 位置 | 行为 |
|---|---|---|
| 熔断 | `llm.py` 的 `_CircuitBreaker` | 连续失败达到 `llm_failure_threshold` 后暂停请求 `llm_breaker_seconds` 秒；抛 `CircuitOpenError`，调用方不必再等一次超时 |
| 探测恢复 | 同上 | 窗口到期放行一次；成功则清零，失败则重新打开 |
| 单次预算 | `review.py` `review_max_llm_calls` | 超出后剩余条款标记「未判定 / 超出预算」，**不写入断点**，下次重跑重判 |
| 提示 | `judge.py` | 熔断时 `failure_reason` 直接是"暂停请求，N 秒后重试"，而不是一个类名 |

**阈值不是拍脑袋**：来自 P1-3 的实测——2 条款审查用掉 12 次调用，约 6 次/条。按 `MAX_CLAUSES=30` 的上限，正常规模约 `30 × 6 + 2 = 182` 次，预算默认 240 只兜底、不误伤正常合同。

**为什么熔断比预算更关键**：单次调用内部已有 `max_retries=3`，但上游整体挂掉时，30 条 × 每条最多 6 步 × 3 次重试 = 540 次 HTTP 尝试，等于把"等一次超时"放大成几分钟。测试里断言的是"第四次根本不打到客户端"。

用例（`tests/test_llm_breaker.py`，4 例）：达到阈值后停手、成功清零计数、窗口到期放行探测、流式调用同样触发。

`conftest.py` 新增熔断器重置夹具：它是进程级状态，不重置会让上一条用例的失败串到下一条。

**区段标题不再挂在上一条末尾（2026-12-06，原 P2-9）**

劳动合同的版式是「区段标题单独一行、空行、然后才是第一条」：

- 原文：`四、劳动报酬` / 空行 / `第六条 …`
- 旧切分按条款起点切，于是标题落在**上一条**的末尾——判定模型拿到一段不属于该条的上下文

台账记的是 1 条，实测样本里 **9 条**都中招。

| 改动 | 说明 |
|---|---|
| `_attached_boundaries` | 从每个条款起点向前跳过空行，若紧贴区段标题，就把起点挪到标题行首 |
| 上一条的边界 | 等于下一条的新起点，自动收窄，脏尾巴消失 |
| 下一条 | 正文以「四、劳动报酬」开头，多一个"这一节讲什么"的提示 |
| `chinese-numeral` 模式 | 不动：那时「一、二、」本身就是条款编号 |
| 保底 | 挪了会把上一条挤成空文本时不挪，宁可留标题也不丢条款 |

实测（劳动合同样本）：

| 指标 | 修前 | 修后 |
|---|---:|---:|
| 末尾带出区段标题的条款 | 9 | **0** |
| 以区段标题开头的条款 | 0 | 9 |
| 条款数 | 25 | 25 |
| `offset` 全部可回溯 | 一致 | 一致 |

技术开发合同样本没有区段标题，行为不变（29 条）。

**副作用**：切分口径变化 → `text_hash` 变化 → 旧断点里受影响的条款缓存键失效、会重判。这是设计使然，加了用例钉住：用旧切分写一份断点，续跑后标题被挪回下一条，且两条都重判——标题挪位同时改了两条的正文，所以"受影响"是两条而不是一条。

**评测看板的两处小账（2026-12-06，原 P2-16 / P2-17）**

**P2-17：在线重跑共用进度文件**

| 项 | 以前 | 现在 |
|---|---|---|
| 进度文件 | 固定 `data/tmp/eval-progress.jsonl` | `eval-progress-<时间>-<随机>.jsonl` |
| 日志 | 固定 `eval-run.log`（同样会互相覆盖） | 跟着进度文件派生，每 run 一份 |
| 清理 | 无 | 启动时删超过一天的旧文件与遗留的固定文件名 |

**P2-16：报告解析缓存**

台账原文是"每次交互都重新解析全部报告"。实测**推翻了这句话**：

| 场景（100 份报告） | 旧实现 | 新实现 |
|---|---:|---:|
| 首屏（冷缓存） | 101.7 ms | **18.6 ms** |
| 跑完评测后的交互 | 20.2 ms | **5.5 ms** |
| 再交互一次 | 18.4 ms | **6.3 ms** |

同一份数据、新旧实现放在同一个进程里对照（旧实现从 HEAD 取出后动态加载）。

真正的问题不是"每次交互"，而是两处：

1. 每次写完新报告就 `clear_cache()` 清空全部缓存，等于把上百份报告的钱再付一遍；
2. 坏报告解析失败不进缓存，**每轮交互都重新解析并重新抛错**。

改法：缓存键从"路径 + 秒级 mtime"换成"路径 + 纳秒 mtime + 大小"，并把失败结果也缓存；去掉了 `clear_cache()` 的调用（函数保留作兜底）。用纳秒是因为评测跑完会立刻写下一份报告，秒级 mtime 相同，这正是当初必须清缓存的根因。

顺带修正台账里那句不准确的描述——**债的描述本身也会过期**。

**费用估算：配了单价才显示（2026-12-06，原 P2-18）**

| 项 | 内容 |
|---|---|
| 配置 | `LLM_PRICE_INPUT_PER_1K` / `LLM_PRICE_OUTPUT_PER_1K`，单位是「每 1000 token」 |
| 默认 | 0 = 不估算，`estimated_cost` 为 `None` |
| 展示 | 报告顶部「模型调用 12 次 · 17170 tokens · 约 ¥0.0234」 |
| 位置 | `report.usage.llm.estimated_cost`，日志里也带得出去 |

**为什么不内置价目表**：价格会变，模型一换就算错。算出一个错的钱比不给更糟——这条从 P1-3 立项时就是取舍的一部分，现在只是把接口留出来。

测试钉住两个方向：配了单价时金额符合"输入 1000 × 1 元 + 输出 500 × 2 元"的算式；没配时字段是 `None` 且界面不出现"约 ¥"。

**不可读目录：症状消了，根因没修（2026-12-06，原 P2-14）**

仓库里有两个当前用户读不了的目录，每条 git 命令都会打印 `warning: could not open directory ... Permission denied`：

| 路径 | 来源推测 |
|---|---|
| `data/ptmp/` | 早期把进程临时目录指到仓库 |
| `tmptm7kgzlh/`（仓库根） | 同上，名字是 tempfile 的 `tmptmpXXXXXXXX` 形态 |

先用技能脚本（diagnose-windows-sandbox-acl）做一次诊断 + 修复尝试，结果：

| 项 | 结果 |
|---|---|
| 判定 | `NOT_THIS_CLASS` |
| 原因 | 当前用户对这两个对象的写权限位是**在**的；没有需要补的条目，也没有外来程序包权限项 |
| 改动 | **0 处**（`FIXED=0 GRANTED=0`），无需回滚 |
| 报告 | `temp/acl-recovery/acl-report-def6eb47….jsonl`（仓库外） |

也就是说这不是"缺权限、补一条就好了"的问题，而是别的机制造成的拒绝。技能明确要求：不是它那一类就停下，不要手工改权限、不要手动抹除拒绝项。

改用可逆的做法：在 `.gitignore` 里忽略这两个目录。git 不再进入它们，**两条警告消失**，目录本身一个字节都没动（内容是未知的，不做删除）。

残留：两个目录仍在磁盘上、仍不可读。要彻底清除需要手动提升权限后删除；它们已不影响任何构建与检查。

**查询改写：replace 只赢一半，fuse 才是净收益（2026-12-06，原 P2-2）**

同一份 100 题集，三种口径各跑一遍（`--query-rewrite`）：

| 指标 | 基线（off） | replace | **fuse** |
|---|---:|---:|---:|
| Recall micro | 0.8348 | 0.8348 | **0.8783** |
| Recall macro | 0.8500 | 0.8450 | **0.9050** |
| MRR | 0.7326 | 0.7663 | **0.7978** |
| 1–3 名 | 84 | 83 | **87** |
| 未召回 | 6 | 4 | **2** |
| 报告 | 复现 11-22 基线 | — | `reports/2026-12-06-194513-eval_v2.json` |

逐题（fuse vs 基线）：**救回 4 道未召回、提升 15 道名次、降级 4 道、零丢失**。降级的 4 道仍在 top-k 内，只是名次后移。

救回的几道正好是"口语 vs 法条术语"那一类：

| 题 | 原描述 | 改写后查询 | 名次 |
|---|---|---|---:|
| labor-16 | 公司一直没给员工交社保，员工能直接走人并要补偿吗？ | 用人单位未依法缴纳社会保险 劳动者解除劳动合同 经济补偿 | 未召回 → 5 |
| civil-12 | 合同模板里写「本公司不承担任何责任」，这条有效吗？ | 免责条款 格式条款 无效情形 合同法第五十三条 | 未召回 → 2 |
| tech-12 | 用算法给不同客户定不同价格，这样做合规吗？ | 算法定价 差别待遇 消费者 价格歧视 合规 | 未召回 → 10 |

**成本**：100 次改写调用、17,770 tokens、57 秒——每题约 178 tokens、一次调用，外加一次额外检索（约 29 ms）。

**为什么只做 replace 不够**：replace 把口语问题整体换成术语查询，原本靠原词面命中的题反而被拖后（7 道降级）。fuse 保留两路、按名次（RRF，k=60）融合，两头都要。

**过程中修掉两个 bug**（都是"看起来跑通了"的坑）：

| 现象 | 根因 | 防回归 |
|---|---|---|
| fuse 组结果与基线**一模一样** | 评测脚本调 `aretrieve` 时，内部读的是 `settings.query_rewrite`（来自 .env，值是 off），命令行覆盖没传进去 | 把模式写进 `model_copy(update=...)` |
| 报告记 100 次调用，实际 200 次 | 评测先批量改写一次，`aretrieve` 内部又改写一次 | 改为评测侧只用已算好的改写结果，显式调 `retrieve` × 2 + `fuse_ranked`；用例断言 retrieve 恰好被调两次、参数是原查询与改写查询 |

**口径提醒**：`temperature=0` 在这个 provider 上不是严格确定性（W4 已记录）。两次 fuse 运行分别得到 Recall 0.8435 与 0.8783，方向一致但幅度有波动；结论按"明显优于基线"表述，不引用单次最优值。

**默认值**：代码里默认仍是 `off`（测试要确定性、不给没配 Key 的用户凭空加一次调用）；`.env.example` 里写的是 `fuse`，复制即启用。

### 已知缺陷

| 缺陷 | 影响 | 状态 |
|---|---|---|
| 受限环境的 pytest basetemp | `0o700` 建目录在本文件系统上不可读，6 个用例曾在 setup 阶段 ERROR | 已修：`conftest.py` 探测默认目录不可用时改用 `data/tmp`，并把 `0o700` 放宽为 `0o777` |
| 向量库两条用例曾依赖真实 Chroma | 它要写 `~/.cache/chroma` 和 sqlite 文件，用户目录只读或沙箱下测试从未执行到断言 | 已改为注入假客户端，测的是我们的元数据校验 |
| Chroma 默认 embedding 需要下载缓存 | 用默认 EF 写入会去建 `~/.cache/chroma`，受限环境报 `code: 14` | **生产路径已实测可用**：`embedding_function=None` + 显式向量，在可写目录下建集合与写入正常 |
| Chroma 打不开目录时只抛 `code: 14` | 报错不含路径，用户不知道查哪个目录 | 已包装成带目录路径与重建命令的提示；底层原因仍可能来自环境权限 |
| L1 只统计解析出的引用 | 生成失败的题不进分母：99 题生成失败时 `citation_l1` 仍可能是 1.0 | 报告另含 `generation_errors`；门禁通过≠全量生成成功 |
| 两条条款步数耗尽失败 | 复杂条款需要更多步；修正轮会吃掉一步 | P2-11 |
| 混合检索在技术域可能变差 | 等保、出境类稀有词被 BM25 放大 | P2-12 |
| `temperature=0` 非确定 | 同条款两次结果可不同，指标含波动 | 记录为前提，不视为缺陷 |
| L2 支撑性无自动判定 | "引用了"不等于"引对了" | P2-4，人工抽样 |
| 注入防护只有结构层验证 | 未跑过真实注入合同 | P2-13 |

### 结论

检索与引用的门禁（Recall ≥ 0.6、L1 ≥ 0.9）均已通过，数字可复现；端到端在 54 条公开样本上失败率 3.7%，失败可见且可复核。
2026-12-02 用真实 Key 跑通了「审查流 + 追问」的完整 API 链路，`docs/plan.md` 的 DoD 在没有浏览器的那一刻起成立——浏览器只是同一接口的客户端。
**放行前提**：样本仅两份标准模板合同 + 一份 3 条合成合同，真实合同（扫描件、手写补充、表格）未覆盖；对外引用指标时必须同时说明样本量与运行波动。
