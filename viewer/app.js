(function () {
  "use strict";

  const DARK_PALETTE = ["#f0b90b", "#a371f7", "#388bfd", "#fb8500", "#56d364"];
  const LIGHT_PALETTE = ["#c48800", "#8250df", "#0969da", "#d46b08", "#1a7f37"];
  const MIN_WINDOW_BARS = 10;
  const STEP_SHIFT_BARS = 63; // ~1 quarter

  const state = {
    experiments: [],
    currentId: null,
    report: null,
    activeSymbol: null,
    theme: localStorage.getItem("daydayup_theme") || "dark",
    scheme: "us", // "us": green up / red down; "cn": red up / green down
    showMarkers: true,
    visibleIndicators: {},
    bottomTab: "trades",
    tradeSymbolFilter: "ALL",
    tradeSideFilter: "ALL",
    selectedTradeKey: null,
    // Range & sliding window state
    rangeStartIdx: 0,
    rangeEndIdx: 0,
    activePreset: "all",
    customPresets: [],
    pinnedByExp: {},
    windowData: null,
  };

  let klineChart = null;
  let candleSeries = null;
  let volumeSeries = null;
  let indicatorSeriesMap = {};
  let equityChart = null;
  let equityNetSeries = null;
  let equityGrossSeries = null;
  let equityBenchSeries = null;
  let ddChart = null;
  let ddNetSeries = null;
  let ddBenchSeries = null;
  let isSyncingTimeScale = false;
  let rafPending = false;

  const $ = (id) => document.getElementById(id);

  function getIndicatorPalette() {
    return state.theme === "light" ? LIGHT_PALETTE : DARK_PALETTE;
  }

  function getSchemeColors() {
    if (state.theme === "light") {
      return state.scheme === "cn"
        ? { up: "#f23645", down: "#089981", buy: "#f23645", sell: "#089981" }
        : { up: "#089981", down: "#f23645", buy: "#089981", sell: "#f23645" };
    }
    return state.scheme === "cn"
      ? { up: "#ef5350", down: "#26a69a", buy: "#ef5350", sell: "#26a69a" }
      : { up: "#26a69a", down: "#ef5350", buy: "#26a69a", sell: "#ef5350" };
  }

  function fmtPct(v, showPlus = true) {
    if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
    const pct = (v * 100).toFixed(2) + "%";
    return showPlus && v > 0 ? "+" + pct : pct;
  }

  function fmtNum(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
    return Number(v).toFixed(digits);
  }

  function clsBySign(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "";
    return v >= 0 ? "pos" : "neg";
  }

  function parseUTC(dateStr) {
    const [y, m, d] = dateStr.split("-").map(Number);
    return Date.UTC(y, m - 1, d);
  }

  function subtractDateSpan(dateStr, amount, unit) {
    const [y, m, d] = dateStr.split("-").map(Number);
    const dt = new Date(Date.UTC(y, m - 1, d));
    if (unit === "y") {
      dt.setUTCFullYear(dt.getUTCFullYear() - amount);
    } else if (unit === "m") {
      dt.setUTCMonth(dt.getUTCMonth() - amount);
    }
    return dt.toISOString().slice(0, 10);
  }

  function chartBaseOptions() {
    const isLight = state.theme === "light";
    return {
      layout: {
        background: { color: isLight ? "#ffffff" : "#0d1117" },
        textColor: isLight ? "#4c525e" : "#8b949e",
      },
      grid: {
        vertLines: { color: isLight ? "#eef1f5" : "#1c222b" },
        horzLines: { color: isLight ? "#eef1f5" : "#1c222b" },
      },
      crosshair: {
        mode: LightweightCharts.CrosshairMode.Normal,
      },
      rightPriceScale: {
        borderColor: isLight ? "#d0d7de" : "#2a323d",
      },
      timeScale: {
        borderColor: isLight ? "#d0d7de" : "#2a323d",
        timeVisible: false,
      },
    };
  }

  let beforeReview = null;
  const rolling = createRollingPanel(chartBaseOptions, row => {
    beforeReview ??= {
      rangeStartIdx: state.rangeStartIdx, rangeEndIdx: state.rangeEndIdx,
      activePreset: state.activePreset
    };
    state.rangeStartIdx = row.start;
    state.rangeEndIdx = row.end;
    state.activePreset = "custom";
    renderRangeControls();
    applyRangeUpdate(true, true);
  }, () => {
    Object.assign(state, beforeReview);
    renderRangeControls();
    applyRangeUpdate(true);
  });

  function applyTheme(themeName, persist = true) {
    state.theme = themeName === "light" ? "light" : "dark";
    if (state.theme === "light") {
      document.documentElement.setAttribute("data-theme", "light");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    if (persist) {
      localStorage.setItem("daydayup_theme", state.theme);
    }

    $("themeGroup")
      .querySelectorAll("button")
      .forEach((btn) => btn.classList.toggle("active", btn.dataset.theme === state.theme));

    const opts = chartBaseOptions();
    if (klineChart) {
      klineChart.applyOptions(opts);
      const colors = getSchemeColors();
      if (candleSeries) {
        candleSeries.applyOptions({
          upColor: colors.up,
          downColor: colors.down,
          wickUpColor: colors.up,
          wickDownColor: colors.down,
        });
      }
      const symData = state.report && state.report.charts[state.activeSymbol];
      if (symData && volumeSeries) {
        volumeSeries.setData(
          (symData.bars || []).map((b) => ({
            time: b.time,
            value: b.volume || 0,
            color: b.close >= b.open ? colors.up + "55" : colors.down + "55",
          }))
        );
      }
      const palette = getIndicatorPalette();
      const indNames = Object.keys(indicatorSeriesMap);
      indNames.forEach((name, idx) => {
        indicatorSeriesMap[name].applyOptions({ color: palette[idx % palette.length] });
      });
      renderIndicatorToggles(indNames);
      applyMarkersToCandleSeries();
    }
    rolling.theme(opts);
    if (equityChart) equityChart.applyOptions(opts);
    if (ddChart) ddChart.applyOptions(opts);
    if (state.report) renderBottomPanel();
  }

  function destroyMainChart() {
    if (klineChart) {
      klineChart.remove();
      klineChart = null;
    }
    candleSeries = null;
    volumeSeries = null;
    indicatorSeriesMap = {};
  }

  function destroySubCharts() {
    if (equityChart) {
      equityChart.remove();
      equityChart = null;
    }
    if (ddChart) {
      ddChart.remove();
      ddChart = null;
    }
    equityNetSeries = null;
    equityGrossSeries = null;
    equityBenchSeries = null;
    ddNetSeries = null;
    ddBenchSeries = null;
  }

  async function fetchJson(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${url}`);
    return await res.json();
  }

  const shell = document.querySelector(".app-shell");
  let request = 0;
  let ids = new Set();
  const explorer = createExplorer({
    select: selectExperiment, fmtPct, fmtNum,
    update(rows) {
      state.experiments = rows;
      renderSidebar();
      updateNavigation();
    }
  });

  function updateNavigation() {
    const rows = state.experiments;
    const index = rows.findIndex(row => row.id === state.currentId);
    $("detail").disabled = !rows.length && shell.hidden;
    $("position").textContent = index < 0 ? "筛选范围外" : (index + 1) + " / " + rows.length;
    $("previous").disabled = index <= 0;
    $("next").disabled = index + 1 >= rows.length;
    $("previous").onclick = () => selectExperiment(rows[index - 1].id);
    $("next").onclick = () => selectExperiment(rows[index + 1].id);
    $("detail").onclick = () => {
      if (shell.hidden) selectExperiment(rows[Math.max(index, 0)].id);
    };
  }

  function showView(id) {
    const url = new URL(location.href);
    if (id) url.searchParams.set("exp", id);
    else url.searchParams.delete("exp");
    if (url.href !== location.href) history.pushState(null, "", url);
    shell.hidden = $("browse").hidden = !id;
    $("explorer").hidden = !!id;
    $("overview").classList.toggle("active", !id);
    $("detail").classList.toggle("active", !!id);
    updateNavigation();
    window.scrollTo(0,0);
  }

  function overview() {
    request++;
    showView(null);
  }

  function route() {
    const id = new URLSearchParams(location.search).get("exp");
    if (id && ids.has(id)) return selectExperiment(id);
    overview();
  }

  async function loadExperimentList() {
    try {
      const data = await fetchJson("/api/experiments");
      ids = new Set(data.experiments.map(row => row.id));
      explorer.load(data);
      await route();
    } catch (error) {
      $("hits").textContent = "加载失败 " + error.message;
      console.error(error);
    }
  }

  $("overview").onclick = overview;
  $("rescan").onclick = loadExperimentList;
  $("collapse").onclick = () => {
    const collapsed = shell.classList.toggle("collapsed");
    $("collapse").textContent = collapsed ? "展开侧栏" : "收起侧栏";
    window.dispatchEvent(new Event("resize"));
  };
  window.addEventListener("popstate", route);

  function renderSidebar() {
    const container = $("expList");
    if (!state.experiments.length) {
      container.innerHTML = '<div class="empty-state">暂无实验</div>';
      return;
    }

    container.innerHTML = state.experiments
      .map((exp) => {
        const active = exp.id === state.currentId ? "active" : "";
        const syms = explorer.escape(exp.symbols.join(", "));
        const m = explorer.metrics(exp);
        return `
          <div class="exp-item ${active}" data-id="${explorer.escape(exp.id)}">
            <div class="exp-item-title">${explorer.escape(exp.name)}</div>
            <div class="sort-key">${explorer.summary(exp)}</div>
            <div class="exp-item-meta">
              <span>${syms || "-"}</span>
              <span>${(exp.created_at || "").slice(0, 10)}</span>
            </div>
            <div class="exp-item-metrics">
              <span class="${clsBySign(m.cagr)}">年化 ${fmtPct(m.cagr)}</span>
              <span>夏普 ${fmtNum(m.sharpe)}</span>
              <span class="neg">回撤 ${fmtPct(m.max_drawdown, false)}</span>
            </div>
            ${
              m.bench_cagr !== undefined && m.bench_cagr !== null
                ? `<div class="exp-item-metrics" style="color:var(--text-secondary); margin-top:2px;">
                    <span>B&amp;H 收益 ${fmtPct(m.bench_total_return)}</span>
                    <span>年化 ${fmtPct(m.bench_cagr)}</span>
                    <span>回撤 ${fmtPct(m.bench_max_drawdown, false)}</span>
                  </div>`
                : ""
            }
          </div>
        `;
      })
      .join("");

    container.querySelectorAll(".exp-item").forEach((el) => {
      el.addEventListener("click", () => selectExperiment(el.dataset.id));
    });
  }

  async function selectExperiment(expId) {
    const token = ++request;
    state.currentId = expId;
    showView(expId);
    $("expList").querySelectorAll(".exp-item").forEach(el => {
      el.classList.toggle("active", el.dataset.id === expId);
      if (el.dataset.id === expId) el.scrollIntoView({block:"nearest"});
    });
    const main = shell.querySelector(".main");
    main.style.visibility = "hidden";
    let report;
    try {
      report = await fetchJson("/api/experiments/" + encodeURIComponent(expId));
    } catch (error) {
      if (token === request) {
        overview();
        $("hits").textContent = "详情加载失败 " + error.message;
      }
      return;
    }
    if (token !== request) return;
    main.style.visibility = "";
    state.report = report;
    state.activeSymbol = (report.symbols && report.symbols[0]) || null;
    state.tradeSymbolFilter = "ALL";
    state.tradeSideFilter = "ALL";
    state.selectedTradeKey = null;

    const curve = report.equity_curve || [];
    state.rangeStartIdx = 0;
    state.rangeEndIdx = Math.max(0, curve.length - 1);
    state.activePreset = "all";

    initIndicatorVisibility();
    renderHeader();
    renderSymbolTabs();
    renderKlineChart();
    initSubCharts();
    renderRangeControls();
    applyRangeUpdate(true);
  }

  function initIndicatorVisibility() {
    state.visibleIndicators = {};
    if (!state.report || !state.report.charts) return;
    Object.entries(state.report.charts).forEach(([sym, chartData]) => {
      state.visibleIndicators[sym] = {};
      Object.keys(chartData.indicators || {}).forEach((name) => {
        state.visibleIndicators[sym][name] = true;
      });
    });
  }

  function renderHeader() {
    const r = state.report;
    $("expTitle").textContent = `${r.name} (${r.id})`;
    $("expHypothesis").textContent = r.hypothesis || "";
    const tags = [
      `标的: ${(r.symbols || []).join(", ")}`,
      `基准: ${r.benchmark_name || "Benchmark"}`,
      `OOS起点: ${r.oos_start || "未划分"}`,
      `撮合: ${r.config.execution}`,
      `费率+滑点: ${r.config.commission_bps + r.config.slippage_bps} bps`,
    ];
    $("expTags").innerHTML = tags.map((t) => `<span class="tag">${t}</span>`).join("");
  }

  function computeNavMetricsJS(dates, vals) {
    if (!dates || vals.length < 2 || vals[0] <= 0) {
      return {
        total_return: null,
        cagr: null,
        volatility: null,
        sharpe: null,
        sortino: null,
        max_drawdown: null,
        max_dd_duration_days: 0,
        calmar: null,
      };
    }

    const n = vals.length;
    const base = vals[0];
    const norm = vals.map((v) => v / base);
    const totalReturn = norm[n - 1] - 1.0;
    const calDays = Math.max((parseUTC(dates[n - 1]) - parseUTC(dates[0])) / 86400000, 1);
    const years = calDays / 365.25;
    const cagr = norm[n - 1] > 0 && years > 0 ? Math.pow(norm[n - 1], 1.0 / years) - 1.0 : null;

    const rets = [];
    for (let i = 1; i < n; i++) {
      if (norm[i - 1] > 0) {
        rets.push(norm[i] / norm[i - 1] - 1.0);
      }
    }

    let vol = null;
    let sharpe = null;
    let sortino = null;
    if (rets.length > 1) {
      const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
      const variance = rets.reduce((acc, r) => acc + (r - mean) * (r - mean), 0) / (rets.length - 1);
      vol = Math.sqrt(variance) * Math.sqrt(252.0);
      const meanAnn = mean * 252.0;
      sharpe = vol > 1e-12 ? meanAnn / vol : null;

      const neg = rets.filter((r) => r < 0);
      if (neg.length > 0) {
        const downMeanSq = neg.reduce((acc, r) => acc + r * r, 0) / neg.length;
        const downDev = Math.sqrt(downMeanSq) * Math.sqrt(252.0);
        sortino = downDev > 1e-12 ? meanAnn / downDev : null;
      }
    }

    let peak = norm[0];
    let maxDD = 0.0;
    let maxDDDays = 0;
    let ddStartMs = null;

    for (let i = 0; i < n; i++) {
      if (norm[i] >= peak) {
        peak = norm[i];
        ddStartMs = null;
      } else {
        const dd = norm[i] / peak - 1.0;
        if (dd < maxDD) maxDD = dd;
        const dtMs = parseUTC(dates[i]);
        if (ddStartMs === null) {
          ddStartMs = dtMs;
        }
        const dur = Math.round((dtMs - ddStartMs) / 86400000);
        if (dur > maxDDDays) maxDDDays = dur;
      }
    }

    const calmar = cagr !== null && maxDD < -1e-12 ? cagr / Math.abs(maxDD) : null;
    return {
      total_return: totalReturn,
      cagr,
      volatility: vol,
      sharpe,
      sortino,
      max_drawdown: maxDD,
      max_dd_duration_days: maxDDDays,
      calmar,
    };
  }

  function computeWindowSlice(report, startIdx, endIdx) {
    const curve = report.equity_curve || [];
    if (!curve.length) return null;

    const sIdx = Math.max(0, Math.min(startIdx, curve.length - 1));
    const eIdx = Math.max(sIdx, Math.min(endIdx, curve.length - 1));
    const sub = curve.slice(sIdx, eIdx + 1);
    const startDate = sub[0].time;
    const endDate = sub[sub.length - 1].time;

    const baseNet = sub[0].net || 1.0;
    const baseGross = sub[0].gross || 1.0;
    const firstBench = sub.find((p) => p.benchmark !== null && p.benchmark !== undefined);
    const baseBench = firstBench ? firstBench.benchmark : null;

    let peakNet = -Infinity;
    let peakBench = -Infinity;

    const normCurve = sub.map((p) => {
      const nVal = p.net / baseNet;
      const gVal = p.gross / baseGross;
      if (nVal > peakNet) peakNet = nVal;
      const ddN = nVal / peakNet - 1.0;

      let bVal = null;
      let ddB = null;
      if (baseBench && p.benchmark !== null && p.benchmark !== undefined) {
        bVal = p.benchmark / baseBench;
        if (bVal > peakBench) peakBench = bVal;
        ddB = bVal / peakBench - 1.0;
      }
      return { time: p.time, net: nVal, gross: gVal, benchmark: bVal, dd_net: ddN, dd_benchmark: ddB };
    });

    const dates = normCurve.map((p) => p.time);
    const mNet = computeNavMetricsJS(dates, normCurve.map((p) => p.net));
    const mGross = computeNavMetricsJS(dates, normCurve.map((p) => p.gross));

    let mBench = null;
    let excessCagr = null;
    const benchPts = normCurve.filter((p) => p.benchmark !== null);
    if (benchPts.length >= 2) {
      mBench = computeNavMetricsJS(benchPts.map((p) => p.time), benchPts.map((p) => p.benchmark));
      if (mNet.cagr !== null && mBench.cagr !== null) {
        excessCagr = mNet.cagr - mBench.cagr;
      }
    }

    // Match precomputed annual turnover if window aligns with All / IS / OOS
    let annTurnover = null;
    const mAll = report.metrics?.all;
    const mIs = report.metrics?.is;
    const mOos = report.metrics?.oos;
    if (sIdx === 0 && eIdx === curve.length - 1) {
      annTurnover = mAll?.net?.annual_turnover ?? null;
    } else if (mIs && startDate === mIs.start && endDate === mIs.end) {
      annTurnover = mIs.net?.annual_turnover ?? null;
    } else if (mOos && startDate === mOos.start && endDate === mOos.end) {
      annTurnover = mOos.net?.annual_turnover ?? null;
    }
    mNet.annual_turnover = annTurnover;

    const trades = (report.trades || []).filter((t) => t.date >= startDate && t.date <= endDate);
    const closedTrades = (report.closed_trades || []).filter(
      (ct) => ct.exit_date >= startDate && ct.exit_date <= endDate
    );

    let winRate = null;
    let profitFactor = null;
    let avgHold = null;
    if (closedTrades.length > 0) {
      const wins = closedTrades.filter((ct) => ct.return_pct > 0).length;
      const gp = closedTrades.filter((ct) => ct.pnl > 0).reduce((a, ct) => a + ct.pnl, 0);
      const gl = Math.abs(closedTrades.filter((ct) => ct.pnl < 0).reduce((a, ct) => a + ct.pnl, 0));
      winRate = wins / closedTrades.length;
      profitFactor = gl > 1e-12 ? gp / gl : null;
      avgHold = closedTrades.reduce((a, ct) => a + ct.holding_days, 0) / closedTrades.length;
    }

    // Recompute yearly returns inside window
    const yearlyMap = new Map();
    normCurve.forEach((p, idx) => {
      const yr = Number(p.time.slice(0, 4));
      if (!yearlyMap.has(yr)) yearlyMap.set(yr, []);
      yearlyMap.get(yr).push({ idx, pt: p });
    });

    const yearlyReturns = [];
    for (const [yr, items] of yearlyMap.entries()) {
      const firstIdx = items[0].idx;
      const basePt = firstIdx > 0 ? normCurve[firstIdx - 1] : items[0].pt;
      const lastPt = items[items.length - 1].pt;
      const rNet = basePt.net > 0 ? lastPt.net / basePt.net - 1.0 : null;
      const rGross = basePt.gross > 0 ? lastPt.gross / basePt.gross - 1.0 : null;

      let yrPeak = -Infinity;
      let yrMaxDD = 0.0;
      items.forEach(({ pt }) => {
        if (pt.net > yrPeak) yrPeak = pt.net;
        const d = pt.net / yrPeak - 1.0;
        if (d < yrMaxDD) yrMaxDD = d;
      });

      let rBench = null;
      let excess = null;
      let yrBenchMaxDD = null;
      const benchItems = items.filter(({ pt }) => pt.benchmark !== null);
      if (benchItems.length > 0) {
        const bPrev = firstIdx > 0 && normCurve[firstIdx - 1].benchmark !== null
          ? normCurve[firstIdx - 1].benchmark
          : benchItems[0].pt.benchmark;
        const bLast = benchItems[benchItems.length - 1].pt.benchmark;
        if (bPrev > 0) {
          rBench = bLast / bPrev - 1.0;
          if (rNet !== null) excess = rNet - rBench;
        }
        let yrBenchPeak = -Infinity;
        yrBenchMaxDD = 0.0;
        benchItems.forEach(({ pt }) => {
          if (pt.benchmark > yrBenchPeak) yrBenchPeak = pt.benchmark;
          const bd = pt.benchmark / yrBenchPeak - 1.0;
          if (bd < yrBenchMaxDD) yrBenchMaxDD = bd;
        });
      }
      yearlyReturns.push({
        year: yr,
        net: rNet,
        gross: rGross,
        benchmark: rBench,
        excess,
        max_dd: yrMaxDD,
        bench_max_dd: yrBenchMaxDD,
      });
    }

    return {
      startIdx: sIdx,
      endIdx: eIdx,
      start: startDate,
      end: endDate,
      days: normCurve.length,
      calYears: (parseUTC(endDate) - parseUTC(startDate)) / (86400000 * 365.25),
      normCurve,
      net: mNet,
      gross: mGross,
      benchmark: mBench,
      excess_cagr: excessCagr,
      trades,
      closedTrades,
      tradeStats: {
        total_trades: trades.length,
        closed_count: closedTrades.length,
        win_rate: winRate,
        profit_factor: profitFactor,
        avg_holding_days: avgHold,
      },
      yearly_returns: yearlyReturns,
    };
  }

  function renderRangeControls() {
    const r = state.report;
    const curve = r ? r.equity_curve || [] : [];
    if (!curve.length) return;

    const totalYears = (parseUTC(curve[curve.length - 1].time) - parseUTC(curve[0].time)) / (86400000 * 365.25);
    const minSpanByPreset = {
      all: 0,
      "1y": 0.7,
      "3y": 2.0,
      "5y": 3.5,
      "10y": 7.5,
    };

    $("rangePresetGroup")
      .querySelectorAll("button")
      .forEach((btn) => {
        const preset = btn.dataset.preset;
        let disabled = false;
        if (preset === "is") disabled = !r.metrics?.is;
        else if (preset === "oos") disabled = !r.metrics?.oos;
        else if (minSpanByPreset[preset] !== undefined) {
          disabled = totalYears < minSpanByPreset[preset];
        }
        btn.disabled = disabled;
        btn.classList.toggle("active", preset === state.activePreset);
      });

    $("sliderMinDate").textContent = curve[0].time;
    $("sliderMaxDate").textContent = curve[curve.length - 1].time;
    $("rangeStartInput").min = curve[0].time;
    $("rangeStartInput").max = curve[curve.length - 1].time;
    $("rangeEndInput").min = curve[0].time;
    $("rangeEndInput").max = curve[curve.length - 1].time;

    renderPinnedAndCustomBar();
  }

  function renderSliderVisuals(winData) {
    const curve = state.report ? state.report.equity_curve || [] : [];
    const n = curve.length;
    if (n < 2 || !winData) return;

    const leftPct = (winData.startIdx / (n - 1)) * 100;
    const rightPct = (winData.endIdx / (n - 1)) * 100;
    const winEl = $("sliderWindow");
    winEl.style.left = `${leftPct}%`;
    winEl.style.width = `${Math.max(rightPct - leftPct, 1.0)}%`;

    $("rangeStartInput").value = winData.start;
    $("rangeEndInput").value = winData.end;
    $("sliderSummary").textContent = `${winData.start} ~ ${winData.end} (${winData.days} 交易日 / ${winData.calYears.toFixed(1)} 年)`;
  }

  function renderPinnedAndCustomBar() {
    const bar = $("pinnedWindowsBar");
    const pinned = state.pinnedByExp[state.currentId] || [];
    const hasCustom = state.customPresets.length > 0;
    const hasPinned = pinned.length > 0;

    if (!hasCustom && !hasPinned) {
      bar.style.display = "none";
      bar.innerHTML = "";
      return;
    }

    bar.style.display = "flex";
    const parts = [];

    if (hasCustom) {
      parts.push('<span style="font-size:11px; color:var(--text-secondary);">自定义窗口:</span>');
      state.customPresets.forEach((cp) => {
        const active = state.activePreset === cp.id ? "active" : "";
        parts.push(`
          <span class="custom-chip ${active}" data-custom-id="${cp.id}">
            <span>${cp.label}</span>
            <button class="chip-close" data-del-custom="${cp.id}" title="删除">&times;</button>
          </span>
        `);
      });
    }

    if (hasPinned) {
      parts.push('<span style="font-size:11px; color:var(--text-secondary); margin-left:4px;">窗口对比:</span>');
      pinned.forEach((pw, idx) => {
        parts.push(`
          <div class="pinned-card" data-pin-idx="${idx}" title="点击跳转至该窗口">
            <strong>${pw.start} ~ ${pw.end}</strong>
            <span class="${clsBySign(pw.cagr)}">策略年化 ${fmtPct(pw.cagr)}</span>
            <span class="neg">策略回撤 ${fmtPct(pw.maxDD, false)}</span>
            <span style="color:var(--text-secondary);">B&amp;H收益 ${fmtPct(pw.benchTotal)} (年化 ${fmtPct(pw.benchCagr)})</span>
            <span style="color:var(--text-secondary);">B&amp;H回撤 ${fmtPct(pw.benchMaxDD, false)}</span>
            <button class="chip-close" data-del-pin="${idx}" title="移除">&times;</button>
          </div>
        `);
      });
    }

    bar.innerHTML = parts.join("");

    bar.querySelectorAll("[data-custom-id]").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.dataset.delCustom) return;
        const cp = state.customPresets.find((c) => c.id === el.dataset.customId);
        if (cp) applySpanPreset(cp.id, cp.value, cp.unit);
      });
    });

    bar.querySelectorAll("[data-del-custom]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.customPresets = state.customPresets.filter((c) => c.id !== btn.dataset.delCustom);
        if (state.activePreset === btn.dataset.delCustom) {
          state.activePreset = "custom";
        }
        renderRangeControls();
      });
    });

    bar.querySelectorAll("[data-pin-idx]").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.dataset.delPin !== undefined) return;
        const pw = (state.pinnedByExp[state.currentId] || [])[Number(card.dataset.pinIdx)];
        if (!pw) return;
        state.rangeStartIdx = pw.startIdx;
        state.rangeEndIdx = pw.endIdx;
        state.activePreset = "custom";
        renderRangeControls();
        applyRangeUpdate(true);
      });
    });

    bar.querySelectorAll("[data-del-pin]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const idx = Number(btn.dataset.delPin);
        state.pinnedByExp[state.currentId].splice(idx, 1);
        renderPinnedAndCustomBar();
      });
    });
  }

  function applyPreset(presetName) {
    const r = state.report;
    const curve = r ? r.equity_curve || [] : [];
    if (!curve.length) return;

    const lastIdx = curve.length - 1;
    if (presetName === "all") {
      state.rangeStartIdx = 0;
      state.rangeEndIdx = lastIdx;
    } else if (presetName === "is" && r.metrics?.is) {
      const s = r.metrics.is.start;
      const e = r.metrics.is.end;
      state.rangeStartIdx = Math.max(0, curve.findIndex((p) => p.time >= s));
      let eIdx = curve.findIndex((p) => p.time > e);
      state.rangeEndIdx = eIdx === -1 ? lastIdx : Math.max(state.rangeStartIdx + 1, eIdx - 1);
    } else if (presetName === "oos" && r.metrics?.oos) {
      const s = r.metrics.oos.start;
      state.rangeStartIdx = Math.max(0, curve.findIndex((p) => p.time >= s));
      state.rangeEndIdx = lastIdx;
    } else {
      const map = { "1y": [1, "y"], "3y": [3, "y"], "5y": [5, "y"], "10y": [10, "y"] };
      const spec = map[presetName];
      if (!spec) return;
      applySpanPreset(presetName, spec[0], spec[1]);
      return;
    }

    state.activePreset = presetName;
    renderRangeControls();
    applyRangeUpdate(true);
  }

  function applySpanPreset(presetId, amount, unit) {
    const curve = state.report ? state.report.equity_curve || [] : [];
    if (!curve.length) return;

    const lastIdx = curve.length - 1;
    const targetStart = subtractDateSpan(curve[lastIdx].time, amount, unit);
    let idx = curve.findIndex((p) => p.time >= targetStart);
    if ([3, 5, 10].includes(amount) && unit === "y") {
      const cutoff = yearsBefore(curve[lastIdx].time, amount);
      idx = curve.findIndex(p => p.time > cutoff) - 1;
    }
    if (idx === -1) idx = 0;
    if (lastIdx - idx < MIN_WINDOW_BARS) {
      idx = Math.max(0, lastIdx - MIN_WINDOW_BARS);
    }

    state.rangeStartIdx = idx;
    state.rangeEndIdx = lastIdx;
    state.activePreset = presetId;
    renderRangeControls();
    applyRangeUpdate(true);
  }

  function applyRangeUpdate(syncKlineZoom, reviewing = false) {
    if (!state.report) return;
    const winData = computeWindowSlice(state.report, state.rangeStartIdx, state.rangeEndIdx);
    if (!winData) return;
    state.windowData = winData;

    renderSliderVisuals(winData);
    renderKpis(winData);
    if (!reviewing) {
      beforeReview = null;
      rolling.update(state.report, winData.endIdx);
    }
    updateSubChartsData(winData);
    if (syncKlineZoom) {
      syncKlineToRange(winData.start, winData.end);
    }
    renderBottomPanel();
  }

  function syncKlineToRange(startDate, endDate) {
    if (!klineChart || !state.report) return;
    const chartData = state.report.charts[state.activeSymbol];
    if (!chartData || !chartData.bars || chartData.bars.length < 2) return;

    const bars = chartData.bars;
    let lo = bars.findIndex((b) => b.time >= startDate);
    if (lo === -1) lo = 0;

    let hi = bars.length - 1;
    for (let i = bars.length - 1; i >= 0; i--) {
      if (bars[i].time <= endDate) {
        hi = i;
        break;
      }
    }
    if (hi <= lo) {
      hi = Math.min(bars.length - 1, lo + 1);
      if (hi <= lo) lo = Math.max(0, hi - 1);
    }

    klineChart.timeScale().setVisibleRange({
      from: bars[lo].time,
      to: bars[hi].time,
    });
  }

  function renderKpis(winData) {
    const net = winData.net || {};
    const gross = winData.gross || {};
    const bench = winData.benchmark || {};
    const trades = winData.tradeStats || {};
    const benchLabel = (state.report && state.report.benchmark_name) || "Buy & Hold";

    const hasBench = bench.total_return !== null && bench.total_return !== undefined;
    const excessTotal =
      hasBench && net.total_return !== null && net.total_return !== undefined
        ? net.total_return - bench.total_return
        : null;
    const ddDiff =
      hasBench &&
      net.max_drawdown !== null &&
      net.max_drawdown !== undefined &&
      bench.max_drawdown !== null &&
      bench.max_drawdown !== undefined
        ? net.max_drawdown - bench.max_drawdown
        : null;

    const turnoverOrPf =
      net.annual_turnover !== null && net.annual_turnover !== undefined
        ? `年换手 ${fmtPct(net.annual_turnover, false)}`
        : `盈亏比 ${fmtNum(trades.profit_factor)}`;

    const cards = [
      {
        label: "净年化收益 (Net CAGR)",
        value: fmtPct(net.cagr),
        cls: clsBySign(net.cagr),
        sub: `Gross ${fmtPct(gross.cagr)} | 超额年化 ${fmtPct(winData.excess_cagr)}`,
      },
      {
        label: "策略累计收益 (Total Return)",
        value: fmtPct(net.total_return),
        cls: clsBySign(net.total_return),
        sub: `超额收益(vs B&H) ${fmtPct(excessTotal)} | ${winData.start} ~ ${winData.end}`,
      },
      {
        label: `买入并持有收益 (${benchLabel})`,
        value: fmtPct(bench.total_return),
        cls: clsBySign(bench.total_return),
        cardCls: "bench-card",
        sub: `B&H 年化 ${fmtPct(bench.cagr)} | B&H 波动 ${fmtPct(bench.volatility, false)}`,
      },
      {
        label: "买入并持有最大回撤 (B&H Max DD)",
        value: fmtPct(bench.max_drawdown, false),
        cls: "neg",
        cardCls: "bench-card",
        sub: `策略回撤改善 ${fmtPct(ddDiff)} | B&H 修复 ${bench.max_dd_duration_days ?? "-"} 天`,
      },
      {
        label: "策略最大回撤 (Strategy Max DD)",
        value: fmtPct(net.max_drawdown, false),
        cls: "neg",
        sub: `修复 ${net.max_dd_duration_days ?? "-"} 天 | B&H ${fmtPct(bench.max_drawdown, false)}`,
      },
      {
        label: "夏普比率 (Sharpe)",
        value: fmtNum(net.sharpe),
        cls: net.sharpe >= 1 ? "pos" : "",
        sub: `Sortino ${fmtNum(net.sortino)} | B&H 夏普 ${fmtNum(bench.sharpe)}`,
      },
      {
        label: "Calmar / 波动率",
        value: fmtNum(net.calmar),
        cls: "",
        sub: `策略波动 ${fmtPct(net.volatility, false)} | B&H Calmar ${fmtNum(bench.calmar)}`,
      },
      {
        label: "交易与统计",
        value: `${trades.total_trades ?? 0} 笔`,
        cls: "",
        sub: `胜率 ${fmtPct(trades.win_rate, false)} | ${turnoverOrPf}`,
      },
    ];

    $("kpiGrid").innerHTML = cards
      .map(
        (c) => `
        <div class="kpi-card ${c.cardCls || ""}">
          <div class="kpi-label">${c.label}</div>
          <div class="kpi-value ${c.cls}">${c.value}</div>
          <div class="kpi-sub">${c.sub}</div>
        </div>
      `
      )
      .join("");
  }

  function renderSymbolTabs() {
    const r = state.report;
    const container = $("symbolTabs");
    const symbols = r.symbols || [];
    container.innerHTML = symbols
      .map((sym) => {
        const count = (r.trades || []).filter((t) => t.symbol === sym).length;
        const active = sym === state.activeSymbol ? "active" : "";
        return `<button class="btn ${active}" data-symbol="${sym}">${sym} (${count})</button>`;
      })
      .join("");

    container.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeSymbol = btn.dataset.symbol;
        renderSymbolTabs();
        renderKlineChart();
        if (state.windowData) {
          syncKlineToRange(state.windowData.start, state.windowData.end);
        }
      });
    });
  }

  function renderIndicatorToggles(indNames) {
    const container = $("indicatorToggles");
    const vis = state.visibleIndicators[state.activeSymbol] || {};
    const palette = getIndicatorPalette();
    container.innerHTML = indNames
      .map((name, idx) => {
        const color = palette[idx % palette.length];
        const checked = vis[name] !== false ? "checked" : "";
        return `
          <label class="toggle">
            <input type="checkbox" data-ind="${name}" ${checked} />
            <span style="color:${color}; font-weight:600;">━ ${name}</span>
          </label>
        `;
      })
      .join("");

    container.querySelectorAll("input").forEach((chk) => {
      chk.addEventListener("change", () => {
        const ind = chk.dataset.ind;
        state.visibleIndicators[state.activeSymbol][ind] = chk.checked;
        if (indicatorSeriesMap[ind]) {
          indicatorSeriesMap[ind].applyOptions({ visible: chk.checked });
        }
      });
    });
  }

  function buildWeightLookup(sym) {
    const map = {};
    const h = state.report && state.report.holdings;
    if (!h || !h.dates || !h.series || !h.series[sym]) return map;
    const arr = h.series[sym];
    h.dates.forEach((dt, idx) => {
      map[dt] = arr[idx];
    });
    return map;
  }

  function renderKlineChart() {
    destroyMainChart();
    const sym = state.activeSymbol;
    if (!sym || !state.report || !state.report.charts[sym]) return;

    const chartData = state.report.charts[sym];
    const bars = chartData.bars || [];
    const indicators = chartData.indicators || {};
    const indNames = Object.keys(indicators);
    renderIndicatorToggles(indNames);

    const container = $("klineChart");
    if (!bars.length || typeof LightweightCharts === "undefined") {
      container.innerHTML = '<div class="empty-state">无法渲染 TradingView 图表或无行情数据</div>';
      return;
    }

    const colors = getSchemeColors();
    const palette = getIndicatorPalette();
    klineChart = LightweightCharts.createChart(container, {
      ...chartBaseOptions(),
      width: container.clientWidth,
      height: container.clientHeight,
    });

    candleSeries = klineChart.addCandlestickSeries({
      upColor: colors.up,
      downColor: colors.down,
      borderVisible: false,
      wickUpColor: colors.up,
      wickDownColor: colors.down,
    });

    candleSeries.setData(
      bars.map((b) => ({
        time: b.time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );

    volumeSeries = klineChart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.82, bottom: 0 },
    });
    volumeSeries.setData(
      bars.map((b) => ({
        time: b.time,
        value: b.volume || 0,
        color: b.close >= b.open ? colors.up + "55" : colors.down + "55",
      }))
    );

    indicatorSeriesMap = {};
    indNames.forEach((name, idx) => {
      const color = palette[idx % palette.length];
      const vis = state.visibleIndicators[sym]?.[name] !== false;
      const line = klineChart.addLineSeries({
        color,
        lineWidth: 1.5,
        priceLineVisible: false,
        lastValueVisible: false,
        visible: vis,
      });
      line.setData(indicators[name] || []);
      indicatorSeriesMap[name] = line;
    });

    applyMarkersToCandleSeries();
    klineChart.timeScale().fitContent();

    const weightMap = buildWeightLookup(sym);
    const barByTime = {};
    bars.forEach((b) => {
      barByTime[b.time] = b;
    });

    klineChart.subscribeCrosshairMove((param) => {
      const legend = $("crosshairLegend");
      if (!param || !param.time || !barByTime[param.time]) {
        return;
      }
      const b = barByTime[param.time];
      const w = weightMap[param.time];
      const curPalette = getIndicatorPalette();
      const indParts = indNames.map((name, idx) => {
        const ser = indicatorSeriesMap[name];
        const pt = ser ? param.seriesData.get(ser) : null;
        const val = pt && pt.value !== undefined ? fmtNum(pt.value, 2) : "-";
        const color = curPalette[idx % curPalette.length];
        return `<span style="color:${color};">${name}: ${val}</span>`;
      });

      const chgCls = b.close >= b.open ? "pos" : "neg";
      legend.innerHTML = `
        <strong>${sym}</strong>
        <span>${b.time}</span>
        <span class="${chgCls}">O:${fmtNum(b.open)} H:${fmtNum(b.high)} L:${fmtNum(b.low)} C:${fmtNum(b.close)}</span>
        <span>持仓权重: <strong>${w !== undefined ? (w * 100).toFixed(1) + "%" : "-"}</strong></span>
        ${indParts.join("")}
      `;
    });
  }

  function applyMarkersToCandleSeries() {
    if (!candleSeries || !state.report) return;
    const chartData = state.report.charts[state.activeSymbol];
    if (!chartData) return;

    if (!state.showMarkers) {
      candleSeries.setMarkers([]);
      return;
    }

    const colors = getSchemeColors();
    const markers = (chartData.markers || []).map((m) => ({
      time: m.time,
      position: m.position,
      color: m.side === "BUY" ? colors.buy : colors.sell,
      shape: m.shape,
      text: m.text,
    }));
    candleSeries.setMarkers(markers);
  }

  function zoomKlineToDate(dateStr) {
    if (!klineChart || !state.report) return;
    const chartData = state.report.charts[state.activeSymbol];
    if (!chartData || !chartData.bars.length) return;

    const bars = chartData.bars;
    let idx = bars.findIndex((b) => b.time >= dateStr);
    if (idx === -1) idx = bars.length - 1;
    const fromIdx = Math.max(0, idx - 35);
    const toIdx = Math.min(bars.length - 1, idx + 35);
    klineChart.timeScale().setVisibleRange({
      from: bars[fromIdx].time,
      to: bars[toIdx].time,
    });
  }

  function renderSubchartDefaultLegends(winData) {
    if (!winData) return;
    const net = winData.net || {};
    const gross = winData.gross || {};
    const bench = winData.benchmark || {};
    const benchName = (state.report && state.report.benchmark_name) || "买入并持有";
    $("equityLegend").innerHTML = `
      <span>区间 (${winData.start} ~ ${winData.end}):</span>
      <span class="${clsBySign(net.total_return)}">Net 累计 <strong>${fmtPct(net.total_return)}</strong> (年化 ${fmtPct(net.cagr)})</span>
      <span style="color:#f0b90b;">Gross <strong>${fmtPct(gross.total_return)}</strong></span>
      <span style="color:#a371f7;">${benchName} <strong>${fmtPct(bench.total_return)}</strong> (年化 ${fmtPct(bench.cagr)})</span>
    `;
    $("ddLegend").innerHTML = `
      <span>区间最大回撤 (${winData.start} ~ ${winData.end}):</span>
      <span class="neg">策略最大回撤 <strong>${fmtPct(net.max_drawdown, false)}</strong> (修复 ${net.max_dd_duration_days ?? "-"}天)</span>
      <span style="color:#a371f7;">${benchName} 最大回撤 <strong>${fmtPct(bench.max_drawdown, false)}</strong> (修复 ${bench.max_dd_duration_days ?? "-"}天)</span>
    `;
  }

  function initSubCharts() {
    destroySubCharts();
    const curve = state.report ? state.report.equity_curve || [] : [];
    if (!curve.length || typeof LightweightCharts === "undefined") return;

    const eqEl = $("equityChart");
    const ddEl = $("ddChart");

    equityChart = LightweightCharts.createChart(eqEl, {
      ...chartBaseOptions(),
      width: eqEl.clientWidth,
      height: eqEl.clientHeight,
    });

    equityNetSeries = equityChart.addLineSeries({ color: "#388bfd", lineWidth: 2, title: "Net" });
    equityGrossSeries = equityChart.addLineSeries({ color: "#f0b90b", lineWidth: 1.5, lineStyle: 2, title: "Gross" });
    equityBenchSeries = equityChart.addLineSeries({ color: "#a371f7", lineWidth: 1.8, title: "买入并持有" });

    ddChart = LightweightCharts.createChart(ddEl, {
      ...chartBaseOptions(),
      width: ddEl.clientWidth,
      height: ddEl.clientHeight,
    });
    ddNetSeries = ddChart.addAreaSeries({
      title: "策略回撤",
      lineColor: "#ef5350",
      topColor: "rgba(239, 83, 80, 0.05)",
      bottomColor: "rgba(239, 83, 80, 0.30)",
      lineWidth: 1.8,
      priceFormat: {
        type: "custom",
        formatter: (val) => (val * 100).toFixed(1) + "%",
      },
    });
    ddBenchSeries = ddChart.addLineSeries({
      title: "买入并持有回撤",
      color: "#a371f7",
      lineWidth: 1.8,
      lineStyle: 2,
      priceFormat: {
        type: "custom",
        formatter: (val) => (val * 100).toFixed(1) + "%",
      },
    });

    function updateLegendsAtDate(dateStr) {
      const win = state.windowData;
      if (!win || !dateStr) {
        renderSubchartDefaultLegends(win);
        return;
      }
      const pt = win.curveByDate ? win.curveByDate.get(dateStr) : null;
      if (!pt) {
        renderSubchartDefaultLegends(win);
        return;
      }
      const netRet = pt.net - 1.0;
      const grossRet = pt.gross - 1.0;
      const benchRet = pt.benchmark !== null ? pt.benchmark - 1.0 : null;
      const benchName = (state.report && state.report.benchmark_name) || "买入并持有";
      $("equityLegend").innerHTML = `
        <span><strong>${pt.time}</strong></span>
        <span class="${clsBySign(netRet)}">Net 收益 <strong>${fmtPct(netRet)}</strong> (${fmtNum(pt.net, 3)}x)</span>
        <span style="color:#f0b90b;">Gross <strong>${fmtPct(grossRet)}</strong></span>
        <span style="color:#a371f7;">${benchName} <strong>${fmtPct(benchRet)}</strong>${pt.benchmark !== null ? ` (${fmtNum(pt.benchmark, 3)}x)` : ""}</span>
      `;
      $("ddLegend").innerHTML = `
        <span><strong>${pt.time}</strong></span>
        <span class="neg">策略回撤 <strong>${fmtPct(pt.dd_net, false)}</strong></span>
        <span style="color:#a371f7;">${benchName} 回撤 <strong>${fmtPct(pt.dd_benchmark, false)}</strong></span>
      `;
    }

    equityChart.subscribeCrosshairMove((param) => {
      updateLegendsAtDate(param && param.time ? String(param.time) : null);
    });
    ddChart.subscribeCrosshairMove((param) => {
      updateLegendsAtDate(param && param.time ? String(param.time) : null);
    });

    equityChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      if (isSyncingTimeScale || !range || !ddChart) return;
      isSyncingTimeScale = true;
      ddChart.timeScale().setVisibleLogicalRange(range);
      isSyncingTimeScale = false;
    });
    ddChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      if (isSyncingTimeScale || !range || !equityChart) return;
      isSyncingTimeScale = true;
      equityChart.timeScale().setVisibleLogicalRange(range);
      isSyncingTimeScale = false;
    });
  }

  function updateSubChartsData(winData) {
    if (!equityChart || !ddChart || !winData) return;
    const curve = winData.normCurve;
    winData.curveByDate = new Map(curve.map((p) => [p.time, p]));
    equityNetSeries.setData(curve.map((p) => ({ time: p.time, value: p.net })));
    equityGrossSeries.setData(curve.map((p) => ({ time: p.time, value: p.gross })));
    equityBenchSeries.setData(
      curve.filter((p) => p.benchmark !== null).map((p) => ({ time: p.time, value: p.benchmark }))
    );

    ddNetSeries.setData(curve.map((p) => ({ time: p.time, value: p.dd_net })));
    ddBenchSeries.setData(
      curve.filter((p) => p.dd_benchmark !== null).map((p) => ({ time: p.time, value: p.dd_benchmark }))
    );

    renderSubchartDefaultLegends(winData);

    isSyncingTimeScale = true;
    equityChart.timeScale().fitContent();
    ddChart.timeScale().fitContent();
    isSyncingTimeScale = false;
  }

  function renderBottomPanel() {
    const container = $("bottomContent");
    const r = state.report;
    const win = state.windowData;
    if (!r || !win) {
      container.innerHTML = "";
      return;
    }

    if (state.bottomTab === "trades") {
      const colors = getSchemeColors();
      const syms = r.symbols || [];
      const trades = (win.trades || []).filter((t) => {
        if (state.tradeSymbolFilter !== "ALL" && t.symbol !== state.tradeSymbolFilter) return false;
        if (state.tradeSideFilter !== "ALL" && t.side !== state.tradeSideFilter) return false;
        return true;
      });

      const rowsHtml = trades
        .map((t, idx) => {
          const key = `${t.date}_${t.symbol}_${t.side}_${idx}`;
          const isSel = key === state.selectedTradeKey ? "selected-row" : "";
          const badgeColor = t.side === "BUY" ? colors.buy : colors.sell;
          return `
            <tr class="clickable-row ${isSel}" data-date="${t.date}" data-symbol="${t.symbol}" data-key="${key}">
              <td>${t.date}</td>
              <td><strong>${t.symbol}</strong></td>
              <td><span class="pill" style="background:${badgeColor}22; color:${badgeColor};">${t.side}</span></td>
              <td>${fmtNum(t.price, 3)}</td>
              <td>${fmtNum(t.shares, 2)}</td>
              <td>${fmtNum(t.value, 2)}</td>
              <td>${fmtNum(t.cost, 2)}</td>
              <td>${(t.prev_weight * 100).toFixed(1)}% → <strong>${(t.new_weight * 100).toFixed(1)}%</strong></td>
              <td style="color:var(--text-secondary);">${t.reason || "-"}</td>
            </tr>
          `;
        })
        .join("");

      container.innerHTML = `
        <div style="display:flex; gap:10px; align-items:center; margin-bottom:10px; flex-wrap:wrap;">
          <span>筛选标的:</span>
          <select id="tradeSymFilter">
            <option value="ALL">窗口内全部 (${(win.trades || []).length})</option>
            ${syms.map((s) => `<option value="${s}" ${state.tradeSymbolFilter === s ? "selected" : ""}>${s}</option>`).join("")}
          </select>
          <span>方向:</span>
          <select id="tradeSideFilter">
            <option value="ALL" ${state.tradeSideFilter === "ALL" ? "selected" : ""}>全部</option>
            <option value="BUY" ${state.tradeSideFilter === "BUY" ? "selected" : ""}>BUY</option>
            <option value="SELL" ${state.tradeSideFilter === "SELL" ? "selected" : ""}>SELL</option>
          </select>
          <span style="color:var(--text-secondary); font-size:12px;">提示：点击任意成交记录，上方 TradingView K线将自动定位到该买卖点。</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>成交日期</th>
                <th>标的</th>
                <th>方向</th>
                <th>成交价</th>
                <th>股数</th>
                <th>成交额</th>
                <th>费用+滑点</th>
                <th>仓位变化</th>
                <th>信号说明</th>
              </tr>
            </thead>
            <tbody>${rowsHtml || '<tr><td colspan="9" class="empty-state">当前回测窗口内无匹配成交记录</td></tr>'}</tbody>
          </table>
        </div>
      `;

      $("tradeSymFilter").addEventListener("change", (e) => {
        state.tradeSymbolFilter = e.target.value;
        renderBottomPanel();
      });
      $("tradeSideFilter").addEventListener("change", (e) => {
        state.tradeSideFilter = e.target.value;
        renderBottomPanel();
      });

      container.querySelectorAll("tr.clickable-row").forEach((row) => {
        row.addEventListener("click", () => {
          const sym = row.dataset.symbol;
          const dt = row.dataset.date;
          state.selectedTradeKey = row.dataset.key;
          if (sym !== state.activeSymbol) {
            state.activeSymbol = sym;
            renderSymbolTabs();
            renderKlineChart();
          }
          zoomKlineToDate(dt);
          renderBottomPanel();
        });
      });
      return;
    }

    if (state.bottomTab === "yearly") {
      const rows = (win.yearly_returns || [])
        .map(
          (yr) => `
          <tr>
            <td><strong>${yr.year}</strong></td>
            <td class="${clsBySign(yr.net)}">${fmtPct(yr.net)}</td>
            <td class="${clsBySign(yr.gross)}">${fmtPct(yr.gross)}</td>
            <td class="${clsBySign(yr.benchmark)}">${fmtPct(yr.benchmark)}</td>
            <td class="${clsBySign(yr.excess)}">${fmtPct(yr.excess)}</td>
            <td class="neg">${fmtPct(yr.max_dd, false)}</td>
            <td class="neg">${fmtPct(yr.bench_max_dd, false)}</td>
          </tr>
        `
        )
        .join("");

      container.innerHTML = `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>年份</th>
                <th>策略 Net (扣费)</th>
                <th>策略 Gross (免佣)</th>
                <th>买入并持有收益</th>
                <th>超额收益</th>
                <th>策略年内回撤</th>
                <th>买入并持有回撤</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
      return;
    }

    if (state.bottomTab === "closed") {
      const closed = win.closedTrades || [];
      const rows = closed
        .map(
          (ct) => `
          <tr class="clickable-row" data-symbol="${ct.symbol}" data-date="${ct.exit_date}">
            <td><strong>${ct.symbol}</strong></td>
            <td>${ct.entry_date}</td>
            <td>${ct.exit_date}</td>
            <td>${fmtNum(ct.entry_price, 3)}</td>
            <td>${fmtNum(ct.exit_price, 3)}</td>
            <td class="${clsBySign(ct.return_pct)}">${fmtPct(ct.return_pct)}</td>
            <td>${ct.holding_days} 天</td>
            <td class="${clsBySign(ct.pnl)}">${fmtNum(ct.pnl, 2)}</td>
          </tr>
        `
        )
        .join("");

      container.innerHTML = `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>标的</th>
                <th>建仓日</th>
                <th>平仓日</th>
                <th>均价成本</th>
                <th>卖出价</th>
                <th>收益率</th>
                <th>持仓天数</th>
                <th>净盈亏</th>
              </tr>
            </thead>
            <tbody>${rows || '<tr><td colspan="8" class="empty-state">当前窗口内暂无已平仓记录</td></tr>'}</tbody>
          </table>
        </div>
      `;
      container.querySelectorAll("tr.clickable-row").forEach((row) => {
        row.addEventListener("click", () => {
          const sym = row.dataset.symbol;
          if (sym !== state.activeSymbol) {
            state.activeSymbol = sym;
            renderSymbolTabs();
            renderKlineChart();
          }
          zoomKlineToDate(row.dataset.date);
        });
      });
      return;
    }

    if (state.bottomTab === "params") {
      container.innerHTML = `
        <pre style="margin:0; padding:12px; background:var(--bg-root); border:1px solid var(--border); border-radius:8px; overflow:auto;">${JSON.stringify(
          {
            id: r.id,
            name: r.name,
            hypothesis: r.hypothesis,
            params: r.params,
            config: r.config,
            oos_start: r.oos_start,
            active_window: { start: win.start, end: win.end, days: win.days },
          },
          null,
          2
        )}</pre>
      `;
    }
  }

  function scheduleRangeUpdate() {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      applyRangeUpdate(true);
    });
  }

  function bindSliderInteractions() {
    const track = $("windowSlider");
    const winEl = $("sliderWindow");
    const leftHandle = $("sliderHandleLeft");
    const rightHandle = $("sliderHandleRight");

    let dragMode = null; // "left" | "right" | "move"
    let startX = 0;
    let initStartIdx = 0;
    let initEndIdx = 0;

    function startDrag(mode, e) {
      if (!state.report || !(state.report.equity_curve || []).length) return;
      e.preventDefault();
      e.stopPropagation();
      dragMode = mode;
      startX = e.clientX;
      initStartIdx = state.rangeStartIdx;
      initEndIdx = state.rangeEndIdx;
      e.currentTarget.setPointerCapture(e.pointerId);
    }

    leftHandle.addEventListener("pointerdown", (e) => startDrag("left", e));
    rightHandle.addEventListener("pointerdown", (e) => startDrag("right", e));
    winEl.addEventListener("pointerdown", (e) => {
      if (e.target === leftHandle || e.target === rightHandle) return;
      startDrag("move", e);
    });

    function onPointerMove(e) {
      if (!dragMode || !state.report) return;
      const curve = state.report.equity_curve || [];
      const n = curve.length;
      if (n < 2) return;
      const width = track.clientWidth || 1;
      const deltaIdx = Math.round(((e.clientX - startX) / width) * (n - 1));
      const minSpan = Math.min(MIN_WINDOW_BARS, n - 1);

      if (dragMode === "left") {
        state.rangeStartIdx = Math.max(0, Math.min(initStartIdx + deltaIdx, initEndIdx - minSpan));
      } else if (dragMode === "right") {
        state.rangeEndIdx = Math.min(n - 1, Math.max(initEndIdx + deltaIdx, initStartIdx + minSpan));
      } else if (dragMode === "move") {
        const span = initEndIdx - initStartIdx;
        let nextStart = Math.max(0, Math.min(initStartIdx + deltaIdx, n - 1 - span));
        state.rangeStartIdx = nextStart;
        state.rangeEndIdx = nextStart + span;
      }

      if (state.activePreset !== "custom") {
        state.activePreset = "custom";
        renderRangeControls();
      }
      scheduleRangeUpdate();
    }

    function onPointerUp() {
      if (!dragMode) return;
      dragMode = null;
      applyRangeUpdate(true);
    }

    [leftHandle, rightHandle, winEl].forEach((el) => {
      el.addEventListener("pointermove", onPointerMove);
      el.addEventListener("pointerup", onPointerUp);
      el.addEventListener("pointercancel", onPointerUp);
    });

    // Clicking empty track centers current window around clicked date
    track.addEventListener("pointerdown", (e) => {
      if (e.target !== track || !state.report) return;
      const curve = state.report.equity_curve || [];
      const n = curve.length;
      if (n < 2) return;
      const rect = track.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const centerIdx = Math.round(ratio * (n - 1));
      const span = state.rangeEndIdx - state.rangeStartIdx;
      const nextStart = Math.max(0, Math.min(centerIdx - Math.floor(span / 2), n - 1 - span));
      state.rangeStartIdx = nextStart;
      state.rangeEndIdx = nextStart + span;
      state.activePreset = "custom";
      renderRangeControls();
      applyRangeUpdate(true);
    });
  }

  function bindGlobalEvents() {
    $("refreshBtn").addEventListener("click", loadExperimentList);

    $("themeGroup")
      .querySelectorAll("button")
      .forEach((btn) => {
        btn.addEventListener("click", () => applyTheme(btn.dataset.theme, true));
      });

    $("colorGroup")
      .querySelectorAll("button")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          state.scheme = btn.dataset.scheme;
          $("colorGroup")
            .querySelectorAll("button")
            .forEach((b) => b.classList.toggle("active", b.dataset.scheme === state.scheme));
          renderKlineChart();
          if (state.windowData) {
            syncKlineToRange(state.windowData.start, state.windowData.end);
          }
          renderBottomPanel();
        });
      });

    $("rangePresetGroup")
      .querySelectorAll("button")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          if (btn.disabled) return;
          applyPreset(btn.dataset.preset);
        });
      });

    $("addCustomWinBtn").addEventListener("click", () => {
      const val = Math.max(1, Math.min(360, parseInt($("customWinLen").value || "2", 10)));
      const unit = $("customWinUnit").value === "m" ? "m" : "y";
      const label = `滑窗 ${val}${unit === "y" ? "年" : "月"}`;
      const id = `cw_${val}_${unit}`;
      if (!state.customPresets.some((c) => c.id === id)) {
        state.customPresets.push({ id, label, value: val, unit });
      }
      applySpanPreset(id, val, unit);
    });

    $("pinWindowBtn").addEventListener("click", () => {
      if (!state.currentId || !state.windowData) return;
      const w = state.windowData;
      const list = state.pinnedByExp[state.currentId] || (state.pinnedByExp[state.currentId] = []);
      if (list.some((p) => p.start === w.start && p.end === w.end)) return;
      list.push({
        startIdx: w.startIdx,
        endIdx: w.endIdx,
        start: w.start,
        end: w.end,
        cagr: w.net.cagr,
        sharpe: w.net.sharpe,
        maxDD: w.net.max_drawdown,
        benchTotal: w.benchmark ? w.benchmark.total_return : null,
        benchCagr: w.benchmark ? w.benchmark.cagr : null,
        benchMaxDD: w.benchmark ? w.benchmark.max_drawdown : null,
      });
      renderPinnedAndCustomBar();
    });

    function shiftWindow(direction) {
      const curve = state.report ? state.report.equity_curve || [] : [];
      if (curve.length < 2) return;
      const span = state.rangeEndIdx - state.rangeStartIdx;
      const delta = direction * STEP_SHIFT_BARS;
      const nextStart = Math.max(0, Math.min(state.rangeStartIdx + delta, curve.length - 1 - span));
      state.rangeStartIdx = nextStart;
      state.rangeEndIdx = nextStart + span;
      state.activePreset = "custom";
      renderRangeControls();
      applyRangeUpdate(true);
    }

    $("shiftLeftBtn").addEventListener("click", () => shiftWindow(-1));
    $("shiftRightBtn").addEventListener("click", () => shiftWindow(1));

    function onDateInputChange() {
      const curve = state.report ? state.report.equity_curve || [] : [];
      if (curve.length < 2) return;
      const sVal = $("rangeStartInput").value;
      const eVal = $("rangeEndInput").value;
      if (!sVal || !eVal) return;

      let sIdx = curve.findIndex((p) => p.time >= sVal);
      if (sIdx === -1) sIdx = curve.length - 1;

      let eIdx = curve.length - 1;
      for (let i = curve.length - 1; i >= 0; i--) {
        if (curve[i].time <= eVal) {
          eIdx = i;
          break;
        }
      }

      const minSpan = Math.min(MIN_WINDOW_BARS, curve.length - 1);
      if (eIdx - sIdx < minSpan) {
        if (sIdx + minSpan <= curve.length - 1) eIdx = sIdx + minSpan;
        else sIdx = Math.max(0, eIdx - minSpan);
      }
      state.rangeStartIdx = sIdx;
      state.rangeEndIdx = eIdx;
      state.activePreset = "custom";
      renderRangeControls();
      applyRangeUpdate(true);
    }

    $("rangeStartInput").addEventListener("change", onDateInputChange);
    $("rangeEndInput").addEventListener("change", onDateInputChange);

    $("toggleMarkers").addEventListener("change", (e) => {
      state.showMarkers = e.target.checked;
      applyMarkersToCandleSeries();
    });

    $("resetZoomBtn").addEventListener("click", () => {
      if (state.windowData) {
        syncKlineToRange(state.windowData.start, state.windowData.end);
      } else if (klineChart) {
        klineChart.timeScale().fitContent();
      }
    });

    $("bottomTabs")
      .querySelectorAll("button")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          state.bottomTab = btn.dataset.tab;
          $("bottomTabs")
            .querySelectorAll("button")
            .forEach((b) => b.classList.toggle("active", b.dataset.tab === state.bottomTab));
          renderBottomPanel();
        });
      });

    window.addEventListener("resize", () => {
      if (klineChart) {
        const el = $("klineChart");
        klineChart.resize(el.clientWidth, el.clientHeight);
      }
      if (equityChart) {
        const el = $("equityChart");
        equityChart.resize(el.clientWidth, el.clientHeight);
      }
      if (ddChart) {
        const el = $("ddChart");
        ddChart.resize(el.clientWidth, el.clientHeight);
      }
    });
  }

  applyTheme(state.theme, false);
  bindGlobalEvents();
  bindSliderInteractions();
  loadExperimentList();
})();
