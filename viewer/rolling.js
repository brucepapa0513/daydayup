"use strict";

function parseDateMs(time) {
  return Date.UTC(Number(time.slice(0, 4)), Number(time.slice(5, 7)) - 1, Number(time.slice(8, 10)));
}

function yearsBefore(time, years) {
  const year = Number(time.slice(0, 4)) - years;
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  return year + (!leap && time.endsWith("-02-29") ? "-02-28" : time.slice(4));
}

// A trading-day adjustment must never pull a window across the lower bound.
function rollingRange(curve, windows, end, prefs) {
  const observation = curve[end].time;
  const custom = prefs.range === "custom";
  const lower = custom ? prefs.start : prefs.range === "all" ? curve[0].time
    : yearsBefore(observation, Number(prefs.range));
  const upper = custom && prefs.finish < observation ? prefs.finish : observation;
  const first = curve.find(p => p.time >= lower);
  let last = end;
  while (last >= 0 && curve[last].time > upper) last--;
  if (!first || first.time > upper || last < 0) return {rows:[], messages:["区间内没有交易数据，请调整日期或恢复全部"]};
  const messages = [];
  if (lower < curve[0].time) messages.push("历史不足，已从首个交易日开始统计");
  if (custom && prefs.finish > observation) messages.push("截止日已限制到主滑块观察日");
  const rows = windows.filter(row => row.from >= lower && row.time <= upper);
  if (!rows.length) messages.push("没有完整的 " + prefs.years + " 年窗口，请扩大范围或缩短周期");
  return {rows, messages, start:first.time, finish:curve[last].time};
}

function rollingWindows(curve, years = 5) {
  const rows = [];
  const ts = new Float64Array(curve.length);
  let start = -1;
  const invalid = {net: -1, benchmark: -1};
  for (let end = 0; end < curve.length; end++) {
    const point = curve[end];
    ts[end] = parseDateMs(point.time);
    const cutoff = yearsBefore(point.time, years);
    while (start < end && curve[start + 1].time <= cutoff) start++;
    for (const key of ["net", "benchmark"]) {
      if (!Number.isFinite(point[key]) || point[key] <= 0) invalid[key] = end;
    }
    if (start < 0) continue;
    const base = curve[start];
    const days = (ts[end] - ts[start]) / 86400000;
    function annual(key) {
      if (invalid[key] >= start) return null;
      const result = (point[key] / base[key]) ** (365.25 / days) - 1;
      return Number.isFinite(result) ? result : null;
    }
    const net = annual("net"), benchmark = annual("benchmark");
    const excess = net == null || benchmark == null ? null : net - benchmark;
    rows.push({start, end, from:base.time, time:point.time, net, benchmark, excess});
  }
  return rows;
}

function rollingStats(rows, mode) {
  const valid = rows.filter(row => row[mode] != null);
  const n = valid.length;
  if (!n) return null;
  const sorted = valid.sort((a,b) => a[mode] - b[mode]);
  const current = rows[rows.length - 1];
  const x = current[mode];
  let sum = 0, rank = 0;
  for (const row of sorted) {
    const v = row[mode];
    sum += v;
    rank += v < x ? 1 : v === x ? 0.5 : 0;
  }
  const quantiles = [0, .25, .5, .75, 1].map(p => {
    const i = (n - 1) * p, lo = Math.floor(i);
    const a = sorted[lo][mode], b = sorted[Math.ceil(i)][mode];
    return a + (b-a) * (i-lo);
  });
  return {n, current, min:sorted[0], max:sorted[n-1], mean:sum/n, quantiles,
          percentile:n > 1 && x != null ? 100 * rank / n : null};
}

function createRollingPanel(chartOptions, selectWindow, exitReview) {
  const $ = id => document.getElementById(id);
  const labels = {net:"策略", benchmark:"基准", excess:"超额"};
  const colors = {net:"#388bfd", benchmark:"#d99524", excess:"#9974ee"};
  const panel = $("rollingPanel");
  const cache = new Map();
  const storage = "daydayup.rolling.v1";
  const prefs = {range:"all", years:5, mode:"net"};
  try {
    const saved = JSON.parse(localStorage.getItem(storage));
    if (saved && [3,5].includes(saved.years) && Object.hasOwn(labels, saved.mode)
        && ["all","5","10","15","20","custom"].includes(saved.range)) {
      Object.assign(prefs, saved);
    }
  } catch {}
  let report, rows, stats, end, chart, lines, median, mode, period;
  let rowByTime = new Map();
  let dirty = false;

  function jump(row) {
    $("rollingReview").hidden = false;
    $("rollingLock").textContent = "统计已锁定至 " + period.finish + " · 复盘 " + interval(row);
    selectWindow(row);
  }

  function refresh() {
    if (!report) return;
    const curve = report.equity_curve;
    if (!cache.has(prefs.years)) cache.set(prefs.years, rollingWindows(curve, prefs.years));
    period = rollingRange(curve, cache.get(prefs.years), end, prefs);
    rows = period.rows;
    for (const btn of $("rollingRanges").children)
      btn.classList.toggle("active", btn.dataset.range === prefs.range);
    for (const btn of $("rollingYears").children)
      btn.classList.toggle("active", Number(btn.dataset.years) === prefs.years);
    render();
  }

  function change(values) {
    if (!$("rollingReview").hidden) exitReview();
    Object.assign(prefs, values);
    try { localStorage.setItem(storage, JSON.stringify(prefs)); } catch {}
    refresh();
  }

  function format(value) {
    if (value == null) return "N/A";
    return (value * 100).toFixed(2) + (mode === "excess" ? " pp" : "%");
  }

  function interval(row) {
    const cross = row.from < report.oos_start && report.oos_start <= row.time;
    return row.from + " 至 " + row.time + (cross ? " · 跨 IS/OOS" : "");
  }

  function legend(row) {
    const values = mode === "excess" ? ["excess"] : ["net","benchmark"];
    $("rollingLegend").textContent = interval(row) + " ｜ " +
      values.filter(key => row[key] != null).map(key => labels[key] + " " + format(row[key])).join("  ·  ");
  }

  function initChart() {
    chart = LightweightCharts.createChart($("rollingChart"), {
      ...chartOptions(), autoSize:true, handleScroll:false, handleScale:false,
      timeScale:{...chartOptions().timeScale, minBarSpacing:0.01},
    });
    lines = {};
    for (const key of Object.keys(labels)) {
      lines[key] = chart.addLineSeries({
        color:colors[key], priceLineVisible:false, lastValueVisible:false,
        priceFormat:{type:"custom", minMove:0.0001, formatter:format}
      });
    }
    chart.subscribeCrosshairMove(event => {
      if (stats) legend(rowByTime.get(event.time) || stats.current);
    });
    chart.subscribeClick(event => {
      const row = rowByTime.get(event.time);
      if (row && row[mode] != null) jump(row);
    });
  }

  function plot() {
    if (!panel.open || !stats) return;
    if (!chart) initChart();
    if (median) median.series.removePriceLine(median.line);
    for (const [key, series] of Object.entries(lines)) {
      const visible = key === mode || (mode !== "excess" && key !== "excess");
      series.applyOptions({visible, lineWidth:key === mode ? 2 : 1,
        pointMarkersVisible:stats.n === 1, lastValueVisible:key === mode});
      series.setData(!visible ? [] : rows.map(row =>
        row[key] == null ? {time:row.time} : {time:row.time,value:row[key]}));
    }
    const series = lines[mode];
    median = {series, line:series.createPriceLine({
      price:stats.quantiles[2], title:"中位数", color:"#8895a8",
      lineWidth:1, lineStyle:LightweightCharts.LineStyle.Dashed
    })};
    chart.timeScale().fitContent();
    legend(stats.current);
  }

  function render() {
    rowByTime = new Map(rows.map(row => [row.time, row]));
    const hasBench = rows.some(row => row.benchmark != null);
    mode = hasBench ? prefs.mode : "net";
    for (const btn of $("rollingModes").children) {
      btn.disabled = btn.dataset.mode !== "net" && !hasBench;
      btn.classList.toggle("active", btn.dataset.mode === mode);
    }
    stats = rollingStats(rows, mode);
    const n = stats?.n || 0;
    $("rollingCount").textContent = prefs.years + " 年 CAGR · " + n + " 个有效窗口";
    $("rollingBody").hidden = !stats;
    const messages = [...period.messages];
    let description = period.finish ? "数据区间 " + period.start + " 至 " + period.finish : "";
    if (stats) {
      const first = rows.find(row => row[mode] != null);
      const last = rows.findLast(row => row[mode] != null);
      description += " ｜ 有效窗口截止日 " + first.time + " 至 " + last.time;
    }
    $("rollingPeriod").textContent = description;
    if (rows.length > n) messages.push("净值缺失或非正，已排除 " + (rows.length-n) + " 个窗口");
    if (n && n < 30) messages.push("有效窗口少于 30 个，样本较少");
    $("rollingNotice").textContent = messages.join(" · ");
    if (!stats) return;

    const {current,min,max,mean,quantiles,percentile:p} = stats;
    const cards = $("rollingCards");
    cards.replaceChildren();
    for (const [label,row,value] of [
      ["当前值",current,current[mode]], ["最低值",min,min[mode]], ["最高值",max,max[mode]],
      ["中位数",null,quantiles[2]], ["平均数",null,mean]
    ]) {
      const clickable = row && value != null;
      const card = document.createElement(clickable ? "button" : "div");
      card.innerHTML = '<span></span><strong></strong><small></small>';
      card.firstChild.textContent = label;
      card.children[1].textContent = format(value);
      card.lastChild.textContent = row ? row.time : label === "中位数" ? "P50" : "算术平均";
      if (clickable) {
        card.title = "复盘 " + interval(row);
        card.onclick = () => jump(row);
      }
      cards.append(card);
    }
    const level = p < 10 ? "极低" : p < 25 ? "较低" : p < 75 ? "正常" : p < 90 ? "较高" : "极高";
    $("rollingRank").textContent = p == null ? "N/A" : "P" + p.toFixed(1) + " · " + level + "水位";
    $("rollingMarker").hidden = p == null;
    $("rollingMarker").style.left = (p ?? 0) + "%";
    $("rollingTicks").replaceChildren(...quantiles.map((v,i) => {
      const tick = document.createElement("span");
      tick.textContent = "P" + i*25 + "  " + format(v);
      return tick;
    }));
    $("rollingKeys").textContent = mode === "excess" ? "超额年化（百分点）" :
      hasBench ? "策略（蓝） · 基准（橙）" : "策略（蓝）";
    plot();
  }

  const dates = $("rollingDates");
  function showDates() {
    dates.hidden = false;
    $("rollingStart").value = prefs.start || period.start || report.equity_curve[0].time;
    $("rollingEnd").value = prefs.finish || report.equity_curve[end].time;
  }
  $("rollingRanges").onclick = event => {
    const range = event.target.dataset.range;
    if (!range) return;
    if (range === "custom") return showDates();
    dates.hidden = true;
    change({range});
  };
  dates.onsubmit = event => {
    event.preventDefault();
    const start = $("rollingStart").value, finish = $("rollingEnd").value;
    if (start > finish) {
      $("rollingNotice").textContent = "统计起点不能晚于终点，请修改后再应用";
      return;
    }
    change({range:"custom", start, finish});
  };
  $("rollingReset").onclick = () => {
    dates.hidden = true;
    change({range:"all", start:null, finish:null});
  };
  $("rollingYears").onclick = event => {
    if (event.target.dataset.years) change({years:Number(event.target.dataset.years)});
  };
  $("rollingModes").onclick = event => {
    if (event.target.dataset.mode) change({mode:event.target.dataset.mode});
  };
  $("rollingExit").onclick = exitReview;
  panel.ontoggle = () => {
    if (!panel.open) return;
    if (dirty) {
      dirty = false;
      refresh();
      dates.hidden = prefs.range !== "custom";
      if (!dates.hidden) showDates();
    } else {
      plot();
    }
  };
  return {
    update(next, index) {
      $("rollingReview").hidden = true;
      if (report === next && index === end) return;
      const changed = report !== next;
      if (changed) cache.clear();
      report = next;
      end = index;
      if (!panel.open) {
        dirty = true;
        if (changed) dates.hidden = prefs.range !== "custom";
        return;
      }
      dirty = false;
      refresh();
      if (changed) {
        dates.hidden = prefs.range !== "custom";
        if (!dates.hidden) showDates();
      }
    },
    theme(options) { chart?.applyOptions(options); }
  };
}
