# DayDayUp Standalone Quant AutoResearch (`research/`)

脱离聊天对话独立运行的本地自动化量化策略研究闭环，严格遵守 `AGENTS.md` 的防未来函数与摩擦成本口径。

## 核心防过拟合与安全机制
1. **三段严格切分**：`IS`（探索）→ `Val`（每轮迭代打分决定 `KEEP` / `DISCARD`）→ **`Locked Holdout`（全程不传入策略代码，仅在 `finalize` 时开箱一次）**。
2. **因果前缀一致性校验**：每轮自动截断未来行情，验证历史日期信号与完整区间严格一致，直接拦截 `shift(-1)`、`bfill()`、全样本归一化等未来函数。
3. **AST 静态安全护栏（`research/safety.py`）**：候选策略仅允许纯数学/数值库（`numpy`/`pandas`/`math` 等），禁止读写文件、联网或访问 `data/` 偷看 Holdout。
4. **4 项内置稳健性体检**：2x 交易成本压力测试、Top-2 盈利交易集中度检验、关键参数 ±15% 邻域扰动稳定度、分年度与最大回撤区段诊断。
5. **独立后台守护（`setsid` 脱离会话）**：支持关闭对话或终端后持续跑完所有轮次，实时落盘 `PROGRESS.md`、`ledger.jsonl`、`state.json`、`runner.log`，结束后自动解锁 Holdout 并导出到 `experiments/` 供 TradingView 面板可视化。

## 两种运行方式（共用同一套裁判与账本）

### 方式一：Antigravity 直接驱动探索（推荐日常研究，配合 `/goal` 或 `/schedule`）
1. Antigravity 阅读 `program.md`、`PROGRESS.md`、`best_strategy.py` 与上轮诊断；
2. 仅修改 `candidate_strategy.py`；
3. 调用单步裁判命令（自动完成 AST 校验、隐藏 Holdout 评估、因果防未来校验、KEEP/DISCARD 回滚与账本更新）：
```bash
uv run python -m research.runner step --topic cn_cross_asset_etf \
  --hypothesis "加入目标波动率定仓控制回撤" \
  --change "按20日波动率缩放至18%目标波动率，余仓配国债ETF"
```
4. 达标或探索完成后解锁 Holdout 盲测并导出 TradingView 看板：
```bash
uv run python -m research.runner finalize --topic cn_cross_asset_etf
```

### 方式二：独立后台循环（适合通宵无人值守）

```bash
# 1. 查看所有研究课题及当前状态
uv run python -m research.runner list

# 2. 启动独立后台循环（即使结束当前对话也会继续运行）
#    --backend 支持: auto | agy | openai | gemini | mock
uv run python -m research.runner start --topic cn_cross_asset_etf --backend agy --max-rounds 15

#    如使用 OpenAI / DeepSeek / 本地 Ollama 等兼容接口：
#    OPENAI_API_KEY=xxx OPENAI_BASE_URL=https://api.deepseek.com/v1 \
#      uv run python -m research.runner start --topic cn_cross_asset_etf --backend openai --model deepseek-chat --max-rounds 15

# 3. 查看后台运行进度、最优分与最新日志
uv run python -m research.runner status --topic cn_cross_asset_etf

# 4. 优雅停止后台循环（当前轮结束后安全退出；加 --force 立即终止）
uv run python -m research.runner stop --topic cn_cross_asset_etf

# 5. 手动解锁 Holdout 盲测、生成 FINAL_REPORT.md 并同步到 TradingView Viewer
uv run python -m research.runner finalize --topic cn_cross_asset_etf
```

## 目录产物说明（以 `research/topics/<slug>/` 为例）
- `topic.json`：课题配置（标的池、IS/Val/Holdout 切分、硬门槛、成本与预算，运行中由裁判只读加载）
- `program.md`：给 AI Researcher 的研究宪章与假设方向
- `baseline_strategy.py` / `best_strategy.py` / `candidate_strategy.py`：基线、当前最优与候选策略
- `history/`：每一轮的策略快照（无论保留或淘汰均可回溯）
- `ledger.jsonl`：结构化全量实验账本
- `PROGRESS.md`：实时可读看板
- `FINAL_REPORT.md`：最终解锁 Holdout 盲测后的完整研究报告
