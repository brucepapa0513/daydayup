function createExplorer({ select, update, fmtPct, fmtNum, toggleStar }) {
  const $ = id => document.getElementById(id);
  const escape = value => String(value ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll('"', "&quot;");
  const columns = {
    starred:"★",
    name:"实验名称", symbols:"标的池", years:"跨度 / OOS", cagr:"净年化",
    return5:"近5年", return10:"近10年", excess_cagr:"超额年化",
    max_drawdown:"最大回撤", dd_improvement:"回撤改善", sharpe:"夏普", oos_sharpe_net:"OOS 夏普",
    calmar:"Calmar", win_rate:"胜率", total_trades:"交易笔数", created_at:"创建日期"
  };
  const trailing = {
    return5:[5,"total_return"], annual5:[5,"cagr"],
    return10:[10,"total_return"], annual10:[10,"cagr"]
  };
  const limits = {cagr:"年化 ≥ %", max_drawdown:"回撤幅度 ≤ %", sharpe:"夏普 ≥", calmar:"Calmar ≥", years:"跨度 ≥ 年"};
  const scopes = {all:"全样本", is:"IS", oos:"OOS"};
  const defaults = {sort:"created_at", direction:-1, scope:"all", selected:[], match:"any", onlyStarred:false, pinStarred:false};
  const storage = "daydayup.explorer.v1";
  let prefs = {...defaults};
  try { Object.assign(prefs, JSON.parse(localStorage.getItem(storage))); } catch {}
  let items = [], labels = new Map();

  $("limits").innerHTML = Object.entries(limits).map(([key,label]) =>
    `<label>${label}<input class="input-ctrl" type="number" step="any" id="${key}"></label>`).join("");
  const fields = [...$("filters").querySelectorAll("input,select")];
  function restore() {
    for (const el of fields) {
      if (el.type === "checkbox") el.checked = !!prefs[el.id];
      else el.value = prefs[el.id] ?? "";
    }
    render();
  }

  function value(row, key) {
    if (trailing[key]) {
      const [years, metric] = trailing[key];
      return row.trailing?.[years]?.[metric];
    }
    if (key === "symbols") return row.symbols.join(", ");
    return row[key] ?? row.metrics[prefs.scope]?.[key];
  }

  function matches(row, words) {
    const {market, mode, selected, match, positive, hasOos, onlyStarred} = prefs;
    if (market && !row.markets.includes(market) || mode && mode !== row.asset_mode) return false;
    if (onlyStarred && !row.starred) return false;
    if (hasOos && !row.has_oos || positive && !(value(row,"excess_cagr") > 0)) return false;
    if (selected.length && !(match === "primary" ? selected.includes(row.primary_symbol)
        : selected[match === "every" ? "every" : "some"](s => row.symbols.includes(s)))) return false;
    for (const key of Object.keys(limits)) {
      if (!prefs[key]) continue;
      const n = value(row,key);
      if (n == null) return false;
      if (key === "max_drawdown" ? Math.abs(n) > Number(prefs[key])/100
          : n < Number(prefs[key]) / (key === "cagr" ? 100 : 1)) return false;
    }
    const text = [row.id,row.name,row.hypothesis,...row.symbols,...row.symbols.map(s => labels.get(s))].join(" ").toLowerCase();
    return words.every(word => text.includes(word));
  }

  function compare(a,b) {
    if (prefs.sort === "starred") {
      const diff = Number(!!a.starred) - Number(!!b.starred);
      if (diff !== 0) return prefs.direction * diff;
      const ca = a.created_at || "", cb = b.created_at || "";
      return cb.localeCompare(ca, "zh-CN") || (b.id || "").localeCompare(a.id || "");
    }
    if (prefs.pinStarred && Boolean(a.starred) !== Boolean(b.starred)) {
      return a.starred ? -1 : 1;
    }
    const x = value(a,prefs.sort), y = value(b,prefs.sort);
    if (x == null || y == null) return Number(x == null) - Number(y == null);
    return prefs.direction * (typeof x === "string" ? x.localeCompare(y,"zh-CN") : x-y);
  }

  function format(row,key) {
    if (key === "starred") return row.starred ? "★ 已星标" : "未星标";
    const n = value(row,key);
    if (n == null) return "—";
    if (key === "years") return n.toFixed(1) + " 年";
    if (key === "created_at") return n.slice(0,10);
    if (["total_trades","name","symbols"].includes(key)) return escape(n);
    if (["sharpe","oos_sharpe_net","calmar"].includes(key)) return fmtNum(n);
    if (["dd_improvement","excess_cagr"].includes(key)) return fmtPct(n).replace("%"," pp");
    return fmtPct(n,key === "cagr" || !!trailing[key]);
  }

  function cell(row,key) {
    if (key === "starred") {
      const label = row.starred ? "取消星标" : "标星收藏";
      return `<td class="col-star"><button type="button" class="star-toggle${row.starred ? " starred" : ""}" data-star="${escape(row.id)}" aria-pressed="${row.starred ? "true" : "false"}" aria-label="${label}" title="${label}">${row.starred ? "★" : "☆"}</button></td>`;
    }
    const text = format(row,key);
    if (key === "name") return `<td class="col-name"><button class="name" title="${escape(row.hypothesis)}">${text}</button></td>`;
    if (key === "symbols") return '<td class="pool col-symbols">' + row.symbols.map(s =>
      `<button data-symbol="${escape(s)}" title="${escape(labels.get(s))}">${escape(s.split(":").pop())}</button>`).join("") + "</td>";
    if (key === "years") return `<td title="${escape(row.start)} 至 ${escape(row.end)}">${text}<small>${escape(row.oos_start || "无 OOS")}</small></td>`;
    if (trailing[key]) {
      const [years] = trailing[key];
      const period = row.trailing?.[years];
      if (!period) return `<td title="不足完整 ${years} 年或净值无效，不参与排名">—</td>`;
      const hint = escape(period.start + " 至 " + period.end + " · 扣费后累计收益 / 年化收益");
      const color = period.total_return > 0 ? "pos" : period.total_return < 0 ? "neg" : "";
      return `<td title="${hint}"><span class="${color}">${text}</span><small>${format(row,"annual"+years)}</small></td>`;
    }
    const n = value(row,key);
    const color = ["cagr","excess_cagr","dd_improvement"].includes(key) && n ? (n>0?"pos":"neg") : "";
    const cls = key === "cagr" ? (color ? `col-cagr ${color}` : "col-cagr") : color;
    const hint = ["excess_cagr","dd_improvement"].includes(key) ? row.benchmark_name + " · 单位为百分点" : "";
    return `<td class="${cls}" title="${escape(hint)}">${text}</td>`;
  }

  function render() {
    for (const el of fields) prefs[el.id] = el.type === "checkbox" ? el.checked : el.value;
    try { localStorage.setItem(storage,JSON.stringify(prefs)); } catch {}
    for (const el of $("chips").children) el.classList.toggle("active",prefs.selected.includes(el.dataset.symbol));
    for (const el of $("scopes").children) el.classList.toggle("active",prefs.scope === el.dataset.scope);
    const words = prefs.query.trim().toLowerCase().split(/\s+/);
    const rows = items.filter(row => matches(row, words)).sort(compare);
    const starredTotal = items.filter(r => r.starred).length;
    const starredCountEl = $("starredCount");
    if (starredCountEl) starredCountEl.textContent = `(${starredTotal})`;
    $("hits").textContent = starredTotal ? `命中 ${rows.length} / ${items.length} · ★ ${starredTotal}` : `命中 ${rows.length} / ${items.length}`;
    $("overview").textContent = `实验排选台 (${rows.length})`;
    function sortButton(key,label) {
      const active = key === prefs.sort;
      const arrow = active ? (prefs.direction === 1 ? " ↑" : " ↓") : "";
      return `<button class="${active?"sorted":""}" data-sort="${key}">${label}${arrow}</button>`;
    }
    $("ranking").querySelector("thead").innerHTML = "<tr>" + Object.entries(columns).map(([key,label]) => {
      if (key === "starred") return `<th class="col-star" title="按星标排序">${sortButton(key,label)}</th>`;
      const thCls = key === "name" ? ' class="col-name"' : key === "symbols" ? ' class="col-symbols"' : "";
      if (!trailing[key]) return `<th${thCls}>${sortButton(key,label)}</th>`;
      const [years] = trailing[key];
      return `<th title="从每份报告末日回溯完整 ${years} 年，扣费后收益，不随样本口径切换">
        ${sortButton(key,label+"累计")}<small>${sortButton("annual"+years,label+"年化")}</small></th>`;
    }).join("") + "</tr>";
    $("ranking").querySelector("tbody").innerHTML = rows.map(row =>
      `<tr class="clickable-row${row.starred ? " starred-row" : ""}" data-id="${escape(row.id)}">${Object.keys(columns).map(k => cell(row,k)).join("")}</tr>`
    ).join("") || `<tr><td class="empty-state" colspan="${Object.keys(columns).length}">没有匹配的实验</td></tr>`;
    update(rows);
  }

  $("filters").oninput = render;
  $("resetFilters").onclick = () => { prefs = {...defaults}; restore(); };
  $("explorer").addEventListener("click", event => {
    const {star,symbol,sort,scope} = event.target.closest("button")?.dataset || {};
    if (star) {
      event.stopPropagation();
      if (toggleStar) toggleStar(star);
      return;
    }
    if (symbol) {
      prefs.selected = prefs.selected.includes(symbol) ? prefs.selected.filter(s => s !== symbol) : [...prefs.selected,symbol];
    } else if (sort) {
      prefs.direction = prefs.sort === sort ? -prefs.direction : -1;
      prefs.sort = sort;
    } else if (scope) prefs.scope = scope;
    else {
      const row = event.target.closest("tr[data-id]");
      if (row) select(row.dataset.id);
      return;
    }
    render();
  });

  return {
    escape,
    refresh: render,
    summary(row) {
      const key = prefs.sort;
      if (key === "starred") return row.starred ? "★ 已星标" : "未星标";
      if (trailing[key]) {
        const [years, metric] = trailing[key];
        return `近${years}年${metric === "cagr" ? "年化" : "累计"} ${format(row,key)}`;
      }
      return `${scopes[prefs.scope]} · ${columns[key]} ${format(row,key)}`;
    },
    metrics: row => row.metrics[prefs.scope] || {},
    load(data) {
      items = data.experiments;
      labels = new Map(data.facets.symbols.map(s => [s.symbol,s.label]));
      prefs.selected = prefs.selected.filter(s => labels.has(s));
      $("market").innerHTML = '<option value="">全部市场</option>' + data.facets.markets.map(({market,count}) =>
        `<option value="${market}">${market} (${count})</option>`).join("");
      $("chips").innerHTML = data.facets.symbols.map(({symbol,label,count}) =>
        `<button class="btn" data-symbol="${escape(symbol)}">${escape(label)} <small>${count}</small></button>`).join("");
      restore();
    }
  };
}
