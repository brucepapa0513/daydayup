# DayDayUp 量化研究协作规范 (`AGENTS.md`)

本工作区用于**日频择时与资产轮动**（A股 ETF / 指数、美股 ETF）的轻量级本地回测与快速验证。禁止引入重型系统框架，所有策略实验围绕 `core/` 的统一底座展开。

## 1. 目录分工
- `core/data.py`：Case-by-case 拉取日线 OHLCV，自动缓存至 `data/<KEY>.parquet`。
- `core/backtest.py`：纯日频择时/轮动撮合器，强制防未来函数。
- `core/report.py`：生成 `report.json`（供 TradingView 前端渲染）、`summary.md` 并更新 `experiments/LOG.md`。
- `viewer/`：本地零依赖 Web 可视化（TradingView Lightweight Charts），展示 K 线、指标、BS 买卖点、净值/回撤与交易明细。
- `experiments/<YYYYMMDD_slug>/`：每个策略假设一个独立目录，包含 `run.py`、`report.json`、`summary.md`。

## 2. 标的命名约定
- 美股 ETF / 指数：`US:QQQ`、`US:TQQQ`、`US:SPY`、`US:^NDX`（或直接写 `QQQ`）。
- A股 ETF（前复权）：`CN_ETF:159915`（创业板ETF）、`CN_ETF:510300`（沪深300ETF）、`CN_ETF:513100`（纳指ETF）。
- A股指数：`CN_IDX:399006`（创业板指）、`CN_IDX:000300`（沪深300）。
- A股个股（前复权含分红再投资，新浪日线+复权因子重建）：`CN_STOCK:600036`（招商银行）、`CN_STOCK:600900`（长江电力）、`CN_STOCK:000333`（美的集团）。

## 3. 铁律（回测口径与风控）
1. **严格防未来函数**：策略只计算“收盘时点 `t` 的目标仓位权重 `target_weights`”。`core/backtest.py` 会强制将信号向后平移 1 个交易日（`t+1` 日执行），默认按次日开盘价 `execution="next_open"` 成交；严禁自行用当日收盘价回填收益。
2. **默认交易摩擦**：默认 `commission_bps=5.0`、`slippage_bps=5.0`（单边合计 10 bps），同时保留 `Gross`（免佣）与 `Net`（扣费）双口径对比。
3. **强制样本外（OOS）划分**：凡超过 5 年的历史回测，必须显式传入 `oos_start`（例如 `"2022-01-01"`），分别汇报 IS 与 OOS 指标，严禁只汇报全样本最优参数。
4. **合理控制换手与标记密度**：日频策略利用 `rebalance_threshold=0.01` 避免微小权重漂移触发无效调仓；传给 `generate_report(..., indicators=...)` 的指标序列必须严格使用历史信息，并在 `reasons` 中简明记录买卖触发原因，便于在 TradingView 面板追溯。

## 4. 新实验标准流程
1. 新建 `experiments/<YYYYMMDD_name>/run.py`；
2. 用 `load_bars` / `load_universe` 按需拉取数据（自动缓存至 `data/`）；
3. 构造 `target_weights`（0~1）、可选 `reasons` 与 `indicators`；
4. 调用 `run_backtest(...)` 与 `generate_report(...)`（自动更新 `experiments/LOG.md`）；
5. 向用户回复时必须包含：
   - 对话框内的精炼中文总结（假设、IS vs OOS 核心指标对比、Gross vs Net 差异、分年度表现/失效区间与改进建议）；
   - 启动或确认 `viewer/server.py`（默认 `http://127.0.0.1:8765/?exp=<exp_id>`），提示用户在 TradingView Web 页面直观查看 K 线 BS 买卖点。
