"""Valuation and macro data with Parquet caching.

This module intentionally keeps the raw data sources separate from the
backtest engine.  The CSI 300 PE/PB series from Legulegu are monthly; the
China 10-year government bond yield is daily.  Downstream strategies must
apply their own release-lag / as-of alignment rules to avoid lookahead.
"""

from __future__ import annotations

from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = WORKSPACE_ROOT / "data"
VALUATION_CACHE = DATA_DIR / "CN_IDX_000300_valuation.parquet"
YIELD_CACHE = DATA_DIR / "CN_10Y_YIELD.parquet"


def _empty_valuation() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "index_level",
            "pe_static",
            "pe_ttm",
            "pe_ttm_median",
            "pe_ttm_equal_weight",
            "pb",
            "pb_median",
            "pb_equal_weight",
        ],
        index=pd.DatetimeIndex([], name="date"),
        dtype="float64",
    )


def _standardize_valuation(pe_raw: pd.DataFrame, pb_raw: pd.DataFrame) -> pd.DataFrame:
    pe = pe_raw.copy()
    pe["日期"] = pd.to_datetime(pe["日期"]).dt.normalize()
    pe = pe.rename(
        columns={
            "日期": "date",
            "指数": "index_level",
            "静态市盈率": "pe_static",
            "等权静态市盈率": "pe_static_equal_weight",
            "静态市盈率中位数": "pe_static_median",
            "滚动市盈率": "pe_ttm",
            "等权滚动市盈率": "pe_ttm_equal_weight",
            "滚动市盈率中位数": "pe_ttm_median",
        }
    )

    pb = pb_raw.copy()
    pb["日期"] = pd.to_datetime(pb["日期"]).dt.normalize()
    pb = pb.rename(
        columns={
            "日期": "date",
            "指数": "pb_index_level",
            "市净率": "pb",
            "等权市净率": "pb_equal_weight",
            "市净率中位数": "pb_median",
        }
    )

    pe_cols = [
        "date",
        "index_level",
        "pe_static",
        "pe_ttm",
        "pe_ttm_median",
        "pe_ttm_equal_weight",
    ]
    pe_cols = [c for c in pe_cols if c in pe.columns]
    pb_cols = ["date", "pb", "pb_median", "pb_equal_weight"]
    pb_cols = [c for c in pb_cols if c in pb.columns]

    out = pd.merge(pe[pe_cols], pb[pb_cols], on="date", how="inner")
    out = out.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    out.index.name = "date"

    expected = [
        "index_level",
        "pe_static",
        "pe_ttm",
        "pe_ttm_median",
        "pe_ttm_equal_weight",
        "pb",
        "pb_median",
        "pb_equal_weight",
    ]
    for col in expected:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)
    return out[expected].dropna(how="all")


def load_csi300_valuation(refresh: bool = False) -> pd.DataFrame:
    """Load monthly CSI 300 PE/PB, cached under ``data/``.

    Source:
      - ``ak.stock_index_pe_lg('沪深300')``
      - ``ak.stock_index_pb_lg('沪深300')``

    The returned index is the monthly observation date.  ``pe_ttm`` and
    ``pb`` are the market-cap weighted index values; the ``*_median`` and
    ``*_equal_weight`` columns are cross-sectional breadth measures.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cached = pd.DataFrame()
    if VALUATION_CACHE.exists() and not refresh:
        cached = pd.read_parquet(VALUATION_CACHE)
        cached.index = pd.to_datetime(cached.index).normalize()
        cached.index.name = "date"
        if not cached.empty:
            return cached.astype(np.float64)

    try:
        pe_raw = ak.stock_index_pe_lg(symbol="沪深300")
        pb_raw = ak.stock_index_pb_lg(symbol="沪深300")
        out = _standardize_valuation(pe_raw, pb_raw)
        if out.empty:
            raise RuntimeError("Empty CSI 300 valuation data")
        out.to_parquet(VALUATION_CACHE)
        return out
    except Exception:
        if not cached.empty:
            return cached.astype(np.float64)
        raise


def load_china_10y_yield(
    start: str = "2005-01-01",
    refresh: bool = False,
) -> pd.DataFrame:
    """Load daily China 10-year government bond yield, cached under ``data/``."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cached = pd.DataFrame()
    if YIELD_CACHE.exists() and not refresh:
        cached = pd.read_parquet(YIELD_CACHE)
        cached.index = pd.to_datetime(cached.index).normalize()
        cached.index.name = "date"
        if not cached.empty:
            return cached.loc[pd.Timestamp(start):].astype(np.float64)

    try:
        start_compact = pd.Timestamp(start).strftime("%Y%m%d")
        raw = ak.bond_zh_us_yield_em(start_date=start_compact)
        if raw is None or raw.empty:
            raise RuntimeError("Empty China 10Y yield data")
        out = raw.rename(
            columns={
                "日期": "date",
                "中国国债收益率10年": "yield_10y",
            }
        )
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        out["yield_10y"] = pd.to_numeric(out["yield_10y"], errors="coerce").astype(np.float64)
        out = (
            out.loc[:, ["date", "yield_10y"]]
            .dropna(subset=["yield_10y"])
            .sort_values("date")
            .drop_duplicates("date", keep="last")
            .set_index("date")
        )
        out.index.name = "date"
        if out.empty:
            raise RuntimeError("Empty China 10Y yield data after cleaning")
        out.to_parquet(YIELD_CACHE)
        return out
    except Exception:
        if not cached.empty:
            return cached.loc[pd.Timestamp(start):].astype(np.float64)
        raise
