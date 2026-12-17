# DayDayUp 本地量化回测工作区

面向 **A股 ETF / 指数** 与 **美股 ETF** 的轻量级日频择时与轮动研究环境，内置 **TradingView Lightweight Charts** 本地交互式看板，直观展示 K 线、技术指标、B/S 买卖点、净值/回撤曲线和可点击跳转的成交明细。

## 快速开始

### 1. 运行示例策略（QQQ 双均线择时）
```bash
uv run python experiments/20261214_demo_qqq_ma/run.py
```
运行后会自动：
- 拉取并缓存行情到 `data/US_QQQ.parquet`
- 生成 `experiments/20261214_demo_qqq_ma/report.json` 与 `summary.md`
- 更新实验总账 `experiments/LOG.md`

### 2. 启动 TradingView 可视化面板
```bash
uv run python viewer/server.py --port 8765
```
浏览器打开：<http://127.0.0.1:8765>

功能亮点：
- 左侧选择实验（支持 URL `?exp=<exp_id>` 直达），顶部切换 `全样本 / IS / OOS` 与 `美股绿涨红跌 / A股红涨绿跌` 配色；
- 主图展示 TradingView K 线 + 成交量 + 策略指标 + **B/S 买卖点箭头**；
- 多标的轮动支持上方标签切换标的，查看各自买卖点与当日持仓权重；
- 点击下方「买卖明细」任意一行，K 线图自动缩放定位到该笔交易前后窗口。

### 3. 运行单元测试
```bash
uv run python -m unittest tests/test_core.py
```
