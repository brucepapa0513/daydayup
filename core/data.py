"""Data loading and Parquet caching for US/A-share ETFs and indices."""

from __future__ import annotations

import ast
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import akshare as ak
import numpy as np
import pandas as pd
import requests
import yfinance as yf

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = WORKSPACE_ROOT / "data"
REQUIRED_COLS = ["open", "high", "low", "close", "volume"]


def parse_symbol(symbol: str) -> tuple[str, str]:
    """Parse a symbol string into (market, raw_code).

    Examples:
        "US:QQQ" -> ("US", "QQQ")
        "QQQ" -> ("US", "QQQ")
        "CN_ETF:159915" -> ("CN_ETF", "159915")
        "159915" -> ("CN_ETF", "159915")
        "CN_IDX:399006" -> ("CN_IDX", "399006")
        "CN_STOCK:600036" -> ("CN_STOCK", "600036")
        "HK:00700" -> ("HK", "00700")
        "0700.HK" -> ("HK", "00700")
    """
    sym = symbol.strip()
    if ":" in sym:
        market, code = sym.split(":", 1)
        market = market.strip().upper()
        code = code.strip()
        if market not in {"US", "CN_ETF", "CN_IDX", "CN_STOCK", "HK"}:
            raise ValueError(f"Unsupported market prefix '{market}' in symbol '{symbol}'")
        if market == "HK":
            raw_hk = re.sub(r"\.HK$", "", code, flags=re.IGNORECASE)
            code = raw_hk.zfill(5) if raw_hk.isdigit() else raw_hk
        return market, code

    if sym.upper().endswith(".HK"):
        raw_hk = sym[:-3].strip()
        code = raw_hk.zfill(5) if raw_hk.isdigit() else raw_hk
        return "HK", code

    if re.fullmatch(r"\d{6}", sym):
        if sym.startswith(("15", "51", "52", "56", "58")):
            return "CN_ETF", sym
        return "CN_IDX", sym

    return "US", sym


def normalize_symbol_key(symbol: str) -> str:
    """Return a filesystem-safe canonical key like 'US_QQQ' or 'CN_ETF_159915'."""
    market, code = parse_symbol(symbol)
    safe_code = re.sub(r"[^A-Za-z0-9_.-]+", "_", code)
    return f"{market}_{safe_code}"


def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize OHLCV DataFrame: tz-naive DatetimeIndex 'date', float64 columns."""
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_COLS, index=pd.DatetimeIndex([], name="date"))

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(col[0]).strip().lower() for col in out.columns]
    else:
        out.columns = [str(col).strip().lower() for col in out.columns]

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
        out = out.set_index("date")
    else:
        out.index = pd.to_datetime(out.index)

    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = "date"

    if "volume" not in out.columns:
        out["volume"] = 0.0

    for col in REQUIRED_COLS:
        if col not in out.columns:
            raise ValueError(f"Missing required column '{col}' in fetched data")
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)

    out = out[REQUIRED_COLS]
    out = out.dropna(subset=["open", "high", "low", "close"])
    oc_max = np.maximum(out["open"], out["close"])
    oc_min = np.minimum(out["open"], out["close"])
    valid_ohlc = (
        (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
        & (out["high"] >= out["low"] - 1e-6)
        & (out["high"] >= oc_max - 1e-6)
        & (out["low"] <= oc_min + 1e-6)
    )
    out = out[valid_ohlc]
    if not out.empty:
        oc_max = np.maximum(out["open"], out["close"])
        oc_min = np.minimum(out["open"], out["close"])
        out["high"] = np.maximum(out["high"], oc_max)
        out["low"] = np.minimum(out["low"], oc_min)
    out = out[~out.index.duplicated(keep="last")]
    out = out.sort_index()
    return out


def _fetch_us(code: str, start: str, end: str | None) -> pd.DataFrame:
    try:
        raw = yf.download(
            code,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                # yfinance >= 0.2.40 returns (Price, Ticker) MultiIndex even for one ticker
                raw.columns = [col[0] for col in raw.columns]
            rename_map = {
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
            raw = raw.rename(columns=rename_map)
            df = _standardize_ohlcv(raw)
            if not df.empty:
                return df
    except Exception:
        pass

    # Fallback to akshare Sina US daily bars when Yahoo Finance is rate-limited.
    # Reconstruct multiplicative split + dividend total-return OHLCV from adjust="" and qfq-factor.
    try:
        raw_ak = ak.stock_us_hist_sina(symbol=code, adjust="")
        fac_ak = ak.stock_us_hist_sina(symbol=code, adjust="qfq-factor")
        if raw_ak is not None and not raw_ak.empty and fac_ak is not None and not fac_ak.empty:
            raw_df = _map_akshare_columns(raw_ak).copy()
            raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.normalize()
            raw_df = raw_df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")

            fac_df = fac_ak.copy()
            fac_df["date"] = pd.to_datetime(fac_df["date"]).dt.normalize()
            fac_df["qfq_factor"] = pd.to_numeric(fac_df["qfq_factor"], errors="coerce").astype(np.float64)
            fac_df["adjust"] = pd.to_numeric(fac_df["adjust"], errors="coerce").astype(np.float64)
            fac_df = fac_df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")

            aligned = fac_df.reindex(raw_df.index.union(fac_df.index)).sort_index().ffill().bfill().reindex(raw_df.index)
            split_close = pd.to_numeric(raw_df["close"], errors="coerce").astype(np.float64) * aligned["qfq_factor"]
            div_delta = aligned["adjust"].diff().fillna(0.0)
            prev_split_close = split_close.shift(1)
            step_mult = np.where(
                (div_delta > 1e-10) & (prev_split_close > div_delta),
                1.0 - div_delta / prev_split_close,
                1.0,
            )
            rev_cum = pd.Series(step_mult, index=raw_df.index).shift(-1, fill_value=1.0).iloc[::-1].cumprod().iloc[::-1]
            total_factor = aligned["qfq_factor"] * rev_cum

            adj_df = pd.DataFrame(index=raw_df.index)
            for col in ("open", "high", "low", "close"):
                adj_df[col] = pd.to_numeric(raw_df[col], errors="coerce").astype(np.float64) * total_factor
            adj_df["volume"] = (
                pd.to_numeric(raw_df["volume"], errors="coerce").astype(np.float64)
                / aligned["qfq_factor"].replace(0.0, np.nan)
            )
            df = _standardize_ohlcv(adj_df)
            if not df.empty:
                return df.loc[start:end].copy()
    except Exception:
        pass

    return _standardize_ohlcv(pd.DataFrame())


def _map_akshare_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {
        "日期": "date",
        "date": "date",
        "开盘": "open",
        "open": "open",
        "收盘": "close",
        "close": "close",
        "最高": "high",
        "high": "high",
        "最低": "low",
        "low": "low",
        "成交量": "volume",
        "volume": "volume",
    }
    return df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})


def _fetch_sina_cn_etf_factors(prefix: str, code: str) -> pd.DataFrame:
    """Fetch Sina ETF split/dividend factor history (hfq.js) for multiplicative QFQ."""
    url = f"https://finance.sina.com.cn/realstock/company/{prefix}{code}/hfq.js"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    text = resp.text.strip()
    if not text.startswith("var") or "=" not in text or "}" not in text:
        raise RuntimeError(f"Malformed Sina hfq.js response for {prefix}{code}")

    json_str = text.split("=", 1)[1].strip().rsplit("}", maxsplit=1)[0].strip() + "}"
    data = ast.literal_eval(json_str)
    if not isinstance(data, dict) or "data" not in data:
        raise RuntimeError(f"Missing 'data' in Sina hfq.js response for {prefix}{code}")

    rows = data["data"]
    if not rows:
        return pd.DataFrame(columns=["f", "s", "u"], index=pd.DatetimeIndex([], name="date"))

    fac_df = pd.DataFrame(rows)
    if "d" in fac_df.columns and "date" not in fac_df.columns:
        fac_df = fac_df.rename(columns={"d": "date"})
    elif list(fac_df.columns[:4]) != ["date", "f", "s", "u"] and len(fac_df.columns) == 4:
        fac_df.columns = ["date", "f", "s", "u"]

    fac_df["date"] = pd.to_datetime(fac_df["date"], errors="coerce")
    fac_df = fac_df.dropna(subset=["date"]).copy()
    if fac_df["date"].dt.tz is not None:
        fac_df["date"] = fac_df["date"].dt.tz_localize(None)
    fac_df["date"] = fac_df["date"].dt.normalize()

    for col in ("f", "s", "u"):
        fac_df[col] = pd.to_numeric(fac_df[col], errors="coerce").astype(np.float64)
    fac_df = fac_df.dropna(subset=["s", "u"])
    fac_df = fac_df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    fac_df.index.name = "date"
    return fac_df


def _reconstruct_multiplicative_qfq(
    raw_df: pd.DataFrame,
    factor_df: pd.DataFrame,
) -> pd.DataFrame:
    """Reconstruct multiplicative total-return QFQ bars from unadjusted OHLCV and (s, u) factors."""
    if raw_df.empty or factor_df.empty:
        return raw_df.copy()

    raw = raw_df.sort_index().copy()
    fac = factor_df.sort_index().copy()

    # Compress split factor changes into distinct transitions (ignoring duplicate record-date entries).
    transitions: list[tuple[pd.Timestamp, float, float]] = []
    prev_s: float | None = None
    for dt, row in fac.iterrows():
        cur_s = float(row["s"])
        if not np.isfinite(cur_s) or cur_s <= 0.0:
            continue
        if prev_s is None:
            prev_s = cur_s
            continue
        if abs(cur_s / prev_s - 1.0) > 1e-6:
            transitions.append((dt, prev_s, cur_s))
            prev_s = cur_s

    pre_rows = fac.loc[fac.index <= raw.index[0], "s"]
    init_s = float(pre_rows.iloc[-1]) if not pre_rows.empty else 1.0
    split_s = pd.Series(init_s, index=raw.index, dtype=np.float64)
    raw_close = pd.to_numeric(raw["close"], errors="coerce").astype(np.float64)

    for event_date, s_prev, s_new in transitions:
        if event_date <= raw.index[0]:
            continue
        cand_mask = (raw.index >= event_date) & (raw.index <= event_date + timedelta(days=14))
        candidates = raw.index[cand_mask][:5]
        if len(candidates) == 0:
            continue

        ratio = s_new / s_prev
        best_dt = candidates[0]
        best_adj_err = float("inf")
        found_improvement = False

        for dt in candidates:
            pos = int(raw.index.get_loc(dt))
            if pos <= 0:
                continue
            prev_dt = raw.index[pos - 1]
            c_cur = float(raw_close.loc[dt])
            c_prev = float(raw_close.loc[prev_dt])
            if c_cur <= 0.0 or c_prev <= 0.0:
                continue
            unadj_err = abs(float(np.log(c_cur / c_prev)))
            adj_err = abs(float(np.log((c_cur * ratio) / c_prev)))
            if adj_err < unadj_err and adj_err < best_adj_err:
                best_adj_err = adj_err
                best_dt = dt
                found_improvement = True

        if not found_improvement:
            best_dt = candidates[0]
        split_s.loc[best_dt:] = s_new

    s_latest = float(split_s.iloc[-1])
    split_qfq = split_s / s_latest

    u_aligned = (
        fac["u"]
        .reindex(raw.index.union(fac.index))
        .sort_index()
        .ffill()
        .bfill()
        .reindex(raw.index)
    )
    div_delta = u_aligned.diff().fillna(0.0)
    split_close = raw_close * split_qfq
    prev_split_close = split_close.shift(1)
    step_mult = np.where(
        (div_delta > 1e-10) & (prev_split_close > div_delta),
        1.0 - div_delta / prev_split_close,
        1.0,
    )
    rev_cum = (
        pd.Series(step_mult, index=raw.index)
        .shift(-1, fill_value=1.0)
        .iloc[::-1]
        .cumprod()
        .iloc[::-1]
    )
    total_factor = split_qfq * rev_cum

    adj_df = pd.DataFrame(index=raw.index)
    for col in ("open", "high", "low", "close"):
        adj_df[col] = pd.to_numeric(raw[col], errors="coerce").astype(np.float64) * total_factor
    adj_df["volume"] = (
        pd.to_numeric(raw["volume"], errors="coerce").astype(np.float64)
        / split_qfq.replace(0.0, np.nan)
    )
    return _standardize_ohlcv(adj_df)


def _fetch_cn_etf(code: str, start: str, end: str | None) -> pd.DataFrame:
    start_compact = start.replace("-", "")
    today_compact = datetime.today().strftime("%Y%m%d")
    prefix = "sz" if code.startswith(("15", "16", "18")) else "sh"

    raw_df = pd.DataFrame()
    try:
        raw_tx = ak.stock_zh_a_hist_tx(
            symbol=f"{prefix}{code}",
            start_date=start_compact,
            end_date=today_compact,
            adjust="",
        )
        if raw_tx is not None and not raw_tx.empty:
            raw_df = _standardize_ohlcv(_map_akshare_columns(raw_tx))
    except Exception:
        pass

    if raw_df.empty:
        try:
            raw_sina = ak.fund_etf_hist_sina(symbol=f"{prefix}{code}")
            if raw_sina is not None and not raw_sina.empty:
                raw_df = _standardize_ohlcv(_map_akshare_columns(raw_sina))
        except Exception:
            pass

    if raw_df.empty:
        raw_em = ak.fund_etf_hist_em(
            symbol=code,
            period="daily",
            start_date=start_compact,
            end_date=today_compact,
            adjust="",
        )
        raw_df = _standardize_ohlcv(_map_akshare_columns(raw_em))

    if raw_df.empty:
        return raw_df

    fac_df = _fetch_sina_cn_etf_factors(prefix, code)
    adj_df = _reconstruct_multiplicative_qfq(raw_df, fac_df)
    return adj_df.loc[start:end].copy()


def _fetch_cn_idx(code: str, start: str, end: str | None) -> pd.DataFrame:
    start_compact = start.replace("-", "")
    end_compact = (end or datetime.today().strftime("%Y-%m-%d")).replace("-", "")
    hist_fn = getattr(ak, "index_zh_hist_em", None) or getattr(ak, "index_zh_a_hist", None)
    if hist_fn is not None:
        try:
            raw = hist_fn(
                symbol=code,
                period="daily",
                start_date=start_compact,
                end_date=end_compact,
            )
            if raw is not None and not raw.empty:
                return _standardize_ohlcv(_map_akshare_columns(raw))
        except Exception:
            pass

    prefix = "sz" if code.startswith(("39",)) else "sh"
    daily_em_fn = getattr(ak, "index_zh_daily_em", None) or getattr(ak, "stock_zh_index_daily_em", None)
    if daily_em_fn is not None:
        try:
            raw = daily_em_fn(
                symbol=f"{prefix}{code}",
                start_date=start_compact,
                end_date=end_compact,
            )
            if raw is not None and not raw.empty:
                return _standardize_ohlcv(_map_akshare_columns(raw))
        except Exception:
            pass

    raw = ak.index_zh_daily_sina(symbol=f"{prefix}{code}")
    return _standardize_ohlcv(_map_akshare_columns(raw)).loc[start:end].copy()


def _cn_stock_prefix(code: str) -> str:
    if code.startswith(("6", "9")):
        return "sh"
    if code.startswith(("0", "2", "3")):
        return "sz"
    if code.startswith(("4", "8")):
        return "bj"
    return "sh"


def _fetch_sina_stock_qfq(raw_df: pd.DataFrame, prefix: str, code: str) -> pd.DataFrame:
    """Rebuild total-return (dividend-reinvested) prices from Sina's qfq factor.

    Sina's ``qfq-factor`` is a backwards cumulative factor, i.e.
    ``qfq_price = raw_price / factor`` (factor is 1.0 on the latest bar).  The
    provider's ready-made ``qfq`` column can contain negative prices for old
    bars, so we apply the factor ourselves.
    """
    fac = ak.stock_zh_a_hist_sina(
        symbol=f"{prefix}{code}",
        period="daily",
        start_date=raw_df.index[0].strftime("%Y%m%d"),
        end_date=datetime.today().strftime("%Y%m%d"),
        adjust="qfq-factor",
    )
    if fac is None or fac.empty:
        raise RuntimeError(f"Empty qfq factor series for {prefix}{code}")
    fac_df = fac.copy()
    fac_df["date"] = pd.to_datetime(fac_df["date"], errors="coerce").dt.normalize()
    fac_df["qfq_factor"] = pd.to_numeric(fac_df["qfq_factor"], errors="coerce").astype(np.float64)
    fac_df = (
        fac_df.dropna(subset=["date", "qfq_factor"])
        .loc[lambda d: d["qfq_factor"] > 0]
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .set_index("date")
    )
    if fac_df.empty:
        raise RuntimeError(f"No valid qfq factor rows for {prefix}{code}")

    aligned = (
        fac_df["qfq_factor"]
        .reindex(raw_df.index.union(fac_df.index))
        .sort_index()
        .ffill()
        .bfill()
        .reindex(raw_df.index)
    )
    adj_df = raw_df.copy()
    for col in ("open", "high", "low", "close"):
        adj_df[col] = adj_df[col] / aligned
    return _standardize_ohlcv(adj_df)


def _fetch_cn_stock(code: str, start: str, end: str | None) -> pd.DataFrame:
    """A-share single stock daily bars, total-return adjusted (前复权含分红)."""
    prefix = _cn_stock_prefix(code)
    start_compact = start.replace("-", "")
    end_compact = (end or datetime.today().strftime("%Y-%m-%d")).replace("-", "")

    raw_df = pd.DataFrame()
    try:
        raw = ak.stock_zh_a_hist_sina(
            symbol=f"{prefix}{code}",
            period="daily",
            start_date=start_compact,
            end_date=end_compact,
        )
        if raw is not None and not raw.empty:
            raw_df = _standardize_ohlcv(_map_akshare_columns(raw))
    except Exception:
        pass

    if not raw_df.empty:
        try:
            adj_df = _fetch_sina_stock_qfq(raw_df, prefix, code)
            if not adj_df.empty:
                return adj_df.loc[start:end].copy()
        except Exception:
            pass

    # Fallback: Tencent raw bars (Sina factor if it worked, otherwise qfq as-is).
    try:
        raw_tx = ak.stock_zh_a_hist_tx(
            symbol=f"{prefix}{code}",
            start_date=start_compact,
            end_date=end_compact,
            adjust="",
        )
        if raw_tx is not None and not raw_tx.empty:
            tx_df = _standardize_ohlcv(_map_akshare_columns(raw_tx))
            try:
                adj_df = _fetch_sina_stock_qfq(tx_df, prefix, code)
            except Exception:
                adj_df = tx_df
            if not adj_df.empty:
                return adj_df.loc[start:end].copy()
    except Exception:
        pass

    raw_qfq = ak.stock_zh_a_hist_tx(
        symbol=f"{prefix}{code}",
        start_date=start_compact,
        end_date=end_compact,
        adjust="qfq",
    )
    return _standardize_ohlcv(_map_akshare_columns(raw_qfq)).loc[start:end].copy()


def _fetch_hk(code: str, start: str, end: str | None) -> pd.DataFrame:
    hk_code = code.zfill(5) if code.isdigit() else code
    start_compact = start.replace("-", "")
    today_compact = datetime.today().strftime("%Y%m%d")

    try:
        raw_tx = ak.stock_zh_a_hist_tx(
            symbol=f"hk{hk_code}",
            start_date=start_compact,
            end_date=today_compact,
            adjust="",
        )
        fac_ak = ak.stock_hk_hist_sina(symbol=hk_code, period="daily", adjust="qfq-factor")
        if raw_tx is not None and not raw_tx.empty and fac_ak is not None and not fac_ak.empty:
            raw_df = _standardize_ohlcv(_map_akshare_columns(raw_tx))
            fac_df = fac_ak.copy()
            fac_df["date"] = pd.to_datetime(fac_df["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
            fac_df["qfq_factor"] = pd.to_numeric(fac_df["qfq_factor"], errors="coerce").astype(np.float64)
            fac_df = fac_df.dropna(subset=["date", "qfq_factor"]).sort_values("date").drop_duplicates("date", keep="last").set_index("date")
            if not raw_df.empty and not fac_df.empty:
                aligned = (
                    fac_df["qfq_factor"]
                    .reindex(raw_df.index.union(fac_df.index))
                    .sort_index()
                    .ffill()
                    .bfill()
                    .reindex(raw_df.index)
                )
                adj_df = raw_df.copy()
                for col in ("open", "high", "low", "close"):
                    adj_df[col] = adj_df[col] * aligned
                df = _standardize_ohlcv(adj_df)
                if not df.empty:
                    return df.loc[start:end].copy()
    except Exception:
        pass

    yf_code = f"{int(hk_code):04d}.HK" if hk_code.isdigit() else f"{hk_code}.HK"
    df_yf = _fetch_us(yf_code, start=start, end=end)
    if not df_yf.empty:
        return df_yf

    try:
        raw = ak.stock_hk_hist_sina(symbol=hk_code, period="daily", adjust="qfq")
        if raw is not None and not raw.empty:
            df = _standardize_ohlcv(_map_akshare_columns(raw))
            if not df.empty:
                return df.loc[start:end].copy()
    except Exception:
        pass

    return _standardize_ohlcv(pd.DataFrame())


def _fetch_remote(symbol: str, start: str, end: str | None) -> pd.DataFrame:
    market, code = parse_symbol(symbol)
    if market == "US":
        return _fetch_us(code, start=start, end=end)
    if market == "CN_ETF":
        return _fetch_cn_etf(code, start=start, end=end)
    if market == "CN_IDX":
        return _fetch_cn_idx(code, start=start, end=end)
    if market == "CN_STOCK":
        return _fetch_cn_stock(code, start=start, end=end)
    if market == "HK":
        return _fetch_hk(code, start=start, end=end)
    raise ValueError(f"Unsupported market: {market}")


def _cache_covers(
    cached: pd.DataFrame,
    start: str | None,
    end: str | None,
) -> bool:
    if cached.empty:
        return False
    first_dt = cached.index.min()
    last_dt = cached.index.max()

    if start:
        req_start = pd.Timestamp(start)
        if first_dt > req_start + timedelta(days=10):
            return False

    if end:
        req_end = pd.Timestamp(end)
        if last_dt < req_end - timedelta(days=7):
            return False
    else:
        today = pd.Timestamp.today().normalize()
        if last_dt < today - timedelta(days=5):
            return False

    return True


def merge_bars(cached: pd.DataFrame, fetched: pd.DataFrame) -> pd.DataFrame:
    """Extend the cache with newly fetched sessions.

    Two failure modes are guarded against:

    * A fallback source (e.g. Sina after a Yahoo rate limit) can return a
      *shorter* history; replacing the cache would silently drop years of data.
    * The same source can return a different adjustment regime (split/dividend
      re-anchoring).  Overwriting overlapping rows would splice two regimes
      together and corrupt every backtest that already used the cache.

    Therefore cached values always win on overlap and only new sessions are
    appended.  Use ``load_bars(..., refresh=True)`` to deliberately rebuild a
    series.
    """
    if cached is None or cached.empty:
        return fetched
    if fetched is None or fetched.empty:
        return cached
    merged = pd.concat([cached, fetched])
    merged = merged[~merged.index.duplicated(keep="first")].sort_index()
    return merged[REQUIRED_COLS]


def load_bars(
    symbol: str,
    start: str | None = "2010-01-01",
    end: str | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load daily OHLCV bars for a symbol, using Parquet cache in data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    key = normalize_symbol_key(symbol)
    cache_path = DATA_DIR / f"{key}.parquet"

    cached = pd.DataFrame()
    if cache_path.exists() and not refresh:
        cached = _standardize_ohlcv(pd.read_parquet(cache_path))
        if _cache_covers(cached, start=start, end=end):
            return cached.loc[start:end].copy()

    fetch_start = start or "2010-01-01"
    if not cached.empty:
        fetch_start = min(pd.Timestamp(fetch_start), cached.index.min()).strftime("%Y-%m-%d")

    try:
        fetched = _fetch_remote(symbol, start=fetch_start, end=None)
    except Exception as exc:
        if not refresh and not cached.empty:
            return cached.loc[start:end].copy()
        raise RuntimeError(f"Failed to fetch OHLCV data for '{symbol}'") from exc

    if fetched.empty:
        if not refresh and not cached.empty:
            return cached.loc[start:end].copy()
        raise RuntimeError(f"Failed to fetch any OHLCV data for '{symbol}'")

    if not refresh:
        fetched = merge_bars(cached, fetched)
    fetched.to_parquet(cache_path)
    return fetched.loc[start:end].copy()


def load_universe(
    symbols: Iterable[str],
    start: str | None = "2010-01-01",
    end: str | None = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load OHLCV bars for multiple symbols keyed by their original symbol string."""
    return {
        sym: load_bars(sym, start=start, end=end, refresh=refresh)
        for sym in symbols
    }


def align_close_matrix(
    bars: dict[str, pd.DataFrame],
    method: str = "ffill",
) -> pd.DataFrame:
    """Build an aligned close-price matrix across a universe of symbols."""
    closes = {sym: df["close"] for sym, df in bars.items()}
    mat = pd.DataFrame(closes).sort_index()
    if method == "ffill":
        mat = mat.ffill()
    elif method == "drop":
        mat = mat.dropna()
    elif method != "none":
        raise ValueError(f"Unsupported alignment method: {method}")
    mat.index.name = "date"
    return mat
