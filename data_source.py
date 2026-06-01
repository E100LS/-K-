# -*- coding: utf-8 -*-
"""
data_source.py — 多数据源股票数据获取模块

数据源优先级（按质量、稳定性、速度综合排序）：
  1. Tushare      — 主要数据源（官方API，结构化好，质量高）
  2. Efinance     — 一级备用（东方财富，免费无限制，实时速度快）
  3. AkShare      — 二级备用（开源整合，覆盖广，但稳定性依赖目标网站）
  4. 必盈数据     — 三级备用（特定品种补充）

使用方式：
    from data_source import get_stock_data
    df = get_stock_data("000001", start="20200101", end="20260531")

返回统一格式 DataFrame，列：date, open, high, low, close, volume, amount
"""

import os
import sys
import time
import json
import urllib.request
import warnings
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}

# ═══════════════════════════════════════════════════════════════════════
#  数据源优先级配置
# ═══════════════════════════════════════════════════════════════════════

DATA_SOURCE_PRIORITY = [
    ("Tushare", 1),
    ("Efinance", 2),
    ("AkShare", 3),
    ("Biyin", 4),
]

# Tushare token — 请替换为你的 token（https://tushare.pro/user/token）
# 可通过环境变量设置：set TUSHARE_TOKEN=your_token
TUSHARE_TOKEN = os.environ.get("TUSHARE_TOKEN", "")

# ═══════════════════════════════════════════════════════════════════════
#  统一数据格式
# ═══════════════════════════════════════════════════════════════════════

_REQUIRED_COLS = {"date", "open", "high", "low", "close", "volume", "amount"}

_COLUMN_MAP = {
    "日期": "date", "时间": "date", "timestamps": "date", "date": "date",
    "开盘": "open", "开盘价": "open", "open": "open",
    "收盘": "close", "收盘价": "close", "close": "close",
    "最高": "high", "最高价": "high", "high": "high",
    "最低": "low", "最低价": "low", "low": "low",
    "成交量": "volume", "volume": "volume",
    "成交额": "amount", "amount": "amount",
}


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame | None:
    """将任意来源的 DataFrame 标准化为统一格式。"""
    if df is None or df.empty:
        return None

    rename = {k: v for k, v in _COLUMN_MAP.items() if k in df.columns and k != v}
    if rename:
        df = df.rename(columns=rename)

    if "date" not in df.columns and isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        df.rename(columns={"index": "date"}, inplace=True)

    if "date" not in df.columns:
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    if df.empty:
        return None

    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            return None

    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col not in df.columns:
            continue
        df[col] = (
            df[col].astype(str)
            .str.replace(",", "", regex=False)
            .replace({"--": None, "": None, "-": None})
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad_open = (df["open"] == 0) | df["open"].isna()
    if bad_open.any():
        df.loc[bad_open, "open"] = df["close"].shift(1)
    df["open"].fillna(df["close"], inplace=True)

    if "volume" not in df.columns or df["volume"].isna().all() or (df["volume"] == 0).all():
        df["volume"] = 0
    if "amount" not in df.columns or df["amount"].isna().all() or (df["amount"] == 0).all():
        df["amount"] = df["close"] * df["volume"]

    for col in ["high", "low"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

    return df


def _prefix(symbol: str) -> str:
    if symbol.startswith(("4", "8")):
        return "bj"
    elif symbol.startswith(("6", "9")):
        return "sh"
    return "sz"


def _secid(symbol: str) -> str:
    return f"1.{symbol}" if symbol.startswith("6") else f"0.{symbol}"


# ═══════════════════════════════════════════════════════════════════════
#  Source 1: Tushare (主要数据源)
# ═══════════════════════════════════════════════════════════════════════

def _fetch_tushare(symbol: str, start: str = "20100101", end: str = "") -> pd.DataFrame | None:
    """Tushare pro_api — 主要数据源。"""
    if not TUSHARE_TOKEN:
        print(f"  [Tushare] 未配置 token，跳过")
        return None

    try:
        import tushare as ts
        ts.set_token(TUSHARE_TOKEN)
        pro = ts.pro_api()
    except Exception as e:
        print(f"  [Tushare] 导入失败: {e}")
        return None

    try:
        ts_code = f"{symbol}.SZ" if not symbol.startswith("6") else f"{symbol}.SH"
        df = pro.daily(ts_code=ts_code, start_date=start, end_date=end or datetime.now().strftime("%Y%m%d"))
        if df is None or df.empty:
            print(f"  [Tushare] 无数据")
            return None

        rename_map = {
            "trade_date": "date", "open": "open", "high": "high",
            "low": "low", "close": "close", "vol": "volume", "amount": "amount",
        }
        rename_map = {k: v for k, v in rename_map.items() if k in df.columns}
        if rename_map:
            df = df.rename(columns=rename_map)

        print(f"  [Tushare] OK: {len(df)} 条")
        return _normalize_df(df)

    except Exception as e:
        print(f"  [Tushare] 失败: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════
#  Source 2: Efinance (东方财富 — 一级备用)
# ═══════════════════════════════════════════════════════════════════════

def _fetch_efinance(symbol: str, start: str = "20100101", end: str = "") -> pd.DataFrame | None:
    """Efinance — 东方财富数据。"""
    try:
        import akshare as ak
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", adjust="qfq")
        if df is not None and not df.empty:
            print(f"  [Efinance(ak)] OK: {len(df)} 条")
            return _normalize_df(df)
    except Exception as e:
        print(f"  [Efinance(ak)] 失败: {e}")

    try:
        secid = _secid(symbol)
        url = (
            f"https://push2his.eastmoney.com/api/qt/stock/kline/get?"
            f"secid={secid}&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61&"
            f"klt=101&fqt=1&beg={start}&end={end or '20991231'}"
        )
        req = urllib.request.Request(url, headers=_HTTP_HEADERS)
        resp = urllib.request.urlopen(req, timeout=15)
        raw = resp.read().decode("utf-8", errors="ignore")
        data = json.loads(raw)

        klines = data.get("data", {}).get("klines", [])
        if not klines:
            print(f"  [Efinance(api)] 无数据")
            return None

        rows = []
        for item in klines:
            parts = item.split(",")
            if len(parts) >= 11:
                try:
                    rows.append({
                        "date": parts[0],
                        "open": float(parts[1]),
                        "close": float(parts[2]),
                        "high": float(parts[3]),
                        "low": float(parts[4]),
                        "volume": float(parts[5]),
                        "amount": float(parts[6]) if parts[6] else 0,
                    })
                except (ValueError, IndexError):
                    continue

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        print(f"  [Efinance(api)] OK: {len(df)} 条")
        return _normalize_df(df)

    except Exception as e:
        print(f"  [Efinance(api)] 失败: {e}")

    return None


# ═══════════════════════════════════════════════════════════════════════
#  Source 3: AkShare (二级备用)
# ═══════════════════════════════════════════════════════════════════════

def _fetch_akshare(symbol: str, start: str = "20100101", end: str = "") -> pd.DataFrame | None:
    """AkShare — 开源数据整合平台。"""
    try:
        import akshare as ak
        for adjust in ["qfq", "hfq", ""]:
            try:
                df = ak.stock_zh_a_hist(symbol=symbol, period="daily", adjust=adjust)
                if df is not None and not df.empty:
                    print(f"  [AkShare] OK (adjust={adjust}): {len(df)} 条")
                    return _normalize_df(df)
            except Exception:
                continue

        df = ak.stock_zh_a_hist_min_em(
            symbol=symbol, period="daily",
            start_date=start, end_date=end or "20991231", adjust="qfq",
        )
        if df is not None and not df.empty:
            print(f"  [AkShare(min)] OK: {len(df)} 条")
            return _normalize_df(df)

    except Exception as e:
        print(f"  [AkShare] 失败: {e}")

    return None


# ═══════════════════════════════════════════════════════════════════════
#  Source 4: 必盈数据 (三级备用)
# ═══════════════════════════════════════════════════════════════════════

def _fetch_biyin(symbol: str, start: str = "20100101", end: str = "") -> pd.DataFrame | None:
    """必盈数据 — 三级备用。"""
    print(f"  [Biyin] 暂不支持股票数据直连（需配置API密钥或本地数据文件）")
    return None


# ═══════════════════════════════════════════════════════════════════════
#  主入口：多数据源自动切换
# ═══════════════════════════════════════════════════════════════════════

def get_stock_data(symbol: str, start: str = "20100101", end: str = "",
                   source_order: list | None = None) -> pd.DataFrame:
    """
    获取股票日K线数据，按优先级自动切换数据源。

    参数:
        symbol: 股票代码（如 "000001", "688362"）
        start: 起始日期（YYYYMMDD）
        end: 结束日期（YYYYMMDD，留空则到最新）
        source_order: 自定义数据源顺序，如 ["Efinance", "Tushare", "AkShare"]

    返回:
        标准化 DataFrame: date, open, high, low, close, volume, amount

    数据源优先级（默认）:
        1. Tushare  >  2. Efinance  >  3. AkShare  >  4. 必盈
    """
    print(f"\n[*] 获取 {symbol} 数据 ({start} ~ {end or '最新'})")
    print(f"    数据源优先级: {' > '.join(s for s, _ in DATA_SOURCE_PRIORITY)}")

    if source_order:
        order = [(s, i) for i, s in enumerate(source_order)]
    else:
        order = DATA_SOURCE_PRIORITY

    SOURCE_FUNCS = {
        "Tushare": _fetch_tushare,
        "Efinance": _fetch_efinance,
        "AkShare": _fetch_akshare,
        "Biyin": _fetch_biyin,
    }

    last_error = None
    for name, _ in order:
        fn = SOURCE_FUNCS.get(name)
        if fn is None:
            print(f"  [{name}] 未知数据源，跳过")
            continue

        print(f"  [{name}] 尝试...")
        try:
            df = fn(symbol, start=start, end=end)
            if df is not None and not df.empty:
                missing = _REQUIRED_COLS - set(df.columns)
                if missing:
                    print(f"  [{name}] 缺少列: {missing}，跳过")
                    continue
                print(f"  [OK] 成功使用 [{name}] 数据源 ({len(df)} 条)")
                print(f"       日期范围: {df['date'].min().strftime('%Y-%m-%d')} ~ {df['date'].max().strftime('%Y-%m-%d')}")
                return df
        except Exception as e:
            last_error = e
            print(f"  [{name}] 异常: {e}")

        time.sleep(0.5)

    print(f"\n[X] 所有数据源获取失败")
    if last_error:
        print(f"    最后错误: {last_error}")
    raise RuntimeError(f"无法获取 {symbol} 的数据，所有数据源均失败")


if __name__ == "__main__":
    test_symbol = "000001"
    try:
        df = get_stock_data(test_symbol, start="20250101")
        print(f"\n✅ 测试成功！")
        print(df.tail())
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
