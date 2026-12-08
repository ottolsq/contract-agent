# contract-agent 工作约定

> 项目级指令，只在 `contract-agent/` 下生效。优先于用户全局 `AGENTS.md`，但不覆盖 system、developer 与用户当轮的指令。

## 命令

```bash
uv sync                                                          # 安装依赖（pyproject + uv.lock）
uv run pytest                                                    # 全量测试（547 用例）
uv run python scripts/build_index.py --rebuild                   # 构建法条索引（约 30 秒）
uv run uvicorn contract_agent.main:app --reload --app-dir src    # 启动服务（默认 8000）
uv run streamlit run ui/app.py                                   # 启动界面（审查台 / 评测看板 / 检索实验室）
uv run python scripts/evaluate.py --mode retrieval --fail-under 0.6   # 检索门禁
uv run python scripts/evaluate.py --mode full --fail-under-l1 0.9     # 引用门禁
uv run python scripts/evaluate.py --mode classify                     # 分类评测
uv run python scripts/eval_injection.py                          # 注入对抗评测（真实模型；--cases 换数据集）
uv run python scripts/eval_stability.py                          # 判定稳定性（同一批条款重复判定，量噪声）
uv run python scripts/eval_support.py                            # 引用支撑性 L2 抽检（读 data/runs，真实模型）
uv run python scripts/verify_law_import.py --law <法规> --source <DOCX>   # 法规导入校验（单部）
uv run python scripts/verify_law_import.py --all --docx-dir ../laws      # 全量校验并输出 1.0000/低于/失败分组
uv run python scripts/check_status.py                            # 文档数字与实测一致性（--self-test 只验匹配规则）
uv run python scripts/check_code.py                              # 代码契约核对（依赖声明 / 配置 / 路由 / 冒烟）
uv run ruff check .                                              # lint（配置在 pyproject 的 [tool.ruff]）
```

以上命令来自 `pyproject.toml`、`README.md`、`scripts/`；改命令时同步更新本表。

## 完成定义

不靠"看起来对了"，每条都能执行：

- **改代码**：`uv run pytest` 必须全绿（547 个用例，退出码必须为 0）。受限环境里 `conftest.py` 会自动把 basetemp 与 `tempfile.tempdir` 切到 `data/tmp`，不需要手动处理；**新增失败一律不允许**。
- **改界面**：`ui/views/` 下每个页面都要能在 `AppTest` 里无头渲染（`tests/test_ui_views.py` 兜住"模块导入失败却渲染出空页面"的情况）。改视觉同步改 `ui/theme.py` 的 token，不要在页面里写死颜色。
- **改合同样本或任何文本导入**：先跑

  ```bash
  uv run python scripts/verify_text_source.py --source <原件> --derived <文本>
  ```

  退出码必须为 0。它只证明"派生文本忠实于源文档"，不证明源文档本身可信——来源另记 `data/samples/README.md`。
- **导入法规文本**：改 `data/processed/laws.jsonl` 后跑

  ```bash
  uv run python scripts/verify_law_import.py --law <法规名> --source <官方 DOCX>
  ```

  退出码必须为 0。口径固定：起点是**正文**里第一条之前的章节标题（跳过目录），终点按与导入相同的收录边界截断（民法典到第 988 条，见 `laws.MAX_ARTICLE_BY_LAW`），然后比覆盖率、顺序与新增字符。
- **改文档里的数字**：核对 README / PLAN 与实测一致（测试数、语料条数、评测指标）。提交前跑 `uv run python scripts/check_status.py`（退出码 0 才算一致；它只读仓库内文件与语料，克隆即可运行）。外层工作区若有 `PLAN.md`，脚本会顺带核对，没有就整项跳过。改匹配规则时先跑 `--self-test`。

## 工具顺序

处理 `.doc` / `.docx` / `.pdf` 前先试 `office_convert`。

**已知例外**：政府合同模板多为 WPS 生成的复合文档，`office_convert` 会以 `invalid or truncated compound-file header` 拒绝。此时用 `scripts/verify_text_source.py` 内置的解析器，并**必须**跑上面的校验命令。

未试过 `office_convert` 之前，不得声称"没有现成工具"。

## 禁止事项

仓库边界：

- 只写产品与设计，不写个人计划类表述
- 合同样本只用公开来源，来源、制定机关、获取日期记进 `data/samples/README.md`
- 禁止使用公司真实合同或内部资料
- 页面与文档标注"仅供参考，不构成法律意见"

## 提交习惯

- 每批一个可演示增量：代码 + 测试 + 文档同步，一起提交
- CI（`.github/workflows/check.yml`）在 push 与 PR 上跑 `uv sync --frozen` → `pytest` → 两个检查脚本；本地提交前跑同样这三件事即可对齐
- 提交信息用 `type: 英文 subject`，正文写清取舍与理由
- 关键决策写 `docs/adr/`，阶段结论写 `docs/history/`，验收数字写 `docs/test-records.md`
- 技术债登记在 `docs/tech-debt.md`，结案时写明依据
