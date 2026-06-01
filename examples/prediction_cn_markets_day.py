# -*- coding: utf-8 -*-
"""
prediction_cn_markets_day.py

Description:
    Predicts future daily K-line (1D) data for A-share markets using Kronos model.
    Data sources (auto-fallback): Tushare > Efinance > AkShare > Biyin.
    The script automatically downloads the latest historical data, cleans it, and runs model inference.

Usage:
    python prediction_cn_markets_day.py --symbol 000001

Arguments:
    --symbol     Stock code (e.g. 002594 for BYD, 000001 for SSE Index)

Output:
    - Saves the prediction results to ./outputs/pred_<symbol>_data.csv and ./outputs/pred_<symbol>_chart.png
    - Logs and progress are printed to console

Example:
    bash> python prediction_cn_markets_day.py --symbol 000001
    python3 prediction_cn_markets_day.py --symbol 002594
"""

import os
import argparse
import time
import json
import urllib.request
import urllib.parse
import pandas as pd
import struct
import numpy as np
import akshare as ak
# import matplotlib.pyplot as plt  # 延迟导入，web 版不需要
# 中文字体配置 — 消除 Glyph missing from font(s) DejaVu Sans 警告
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 延迟导入
# plt.rcParams['axes.unicode_minus'] = False  # 延迟导入
import sys
sys.path.append("../")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# 多数据源模块（优先级：Tushare > Efinance > AkShare > 必盈）
from data_source import get_stock_data

save_dir = "./outputs"
os.makedirs(save_dir, exist_ok=True)

# Setting
LOOKBACK = 400
PRED_LEN = 30
LOCAL_DATA_DIRS = [
    r"E:\东兴证券融资\vipdoc\sh\lday",
    r"E:\东兴证券融资\vipdoc\sz\lday",
    r"E:\东兴证券融资\vipdoc\bj\lday",
    r"E:\东兴证券融资\T0002\hq_cache",

    r"D:\lianghuajiaoyi\Kronos\examples\data",
    r"D:\Kronos\examples\data",
    r"C:\Users\James.Young\Desktop\ReplayTool\sina_full",
]
T = 1.0
TOP_P = 0.9
SAMPLE_COUNT = 1

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}



def _check_extreme_pattern(pred_df, symbol):
    """检测连续一字板（涨跌停且 open≈high≈low≈close），发出警告"""
    cols = ["open", "high", "low", "close"]
    extreme_count = 0
    for i in range(len(pred_df)):
        row = pred_df.iloc[i][cols]
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        # 一字板：最高=最低（或差值极小，<0.1%）
        if h > 0 and (h - l) / h < 0.001:
            pct = (c / pred_df.iloc[max(i-1,0)]["close"] - 1) * 100 if i > 0 else 0
            extreme_count += 1
        else:
            if extreme_count >= 3:
                print(f"  ⚠ [{symbol}] 检测到连续 {extreme_count} 根一字板K线（第{i-extreme_count+1}-{i}根），模型预测可能不可靠")
            extreme_count = 0
    if extreme_count >= 3:
        print(f"  ⚠ [{symbol}] 检测到连续 {extreme_count} 根一字板K线，模型预测可能不可靠")


def _compute_hist_stats(hist_df):
    """从历史数据计算统计特征（涨跌幅分位数、振幅均值、连续涨跌最大天数）"""
    closes = hist_df["close"].values
    pct_changes = np.diff(closes) / closes[:-1] * 100
    
    # 振幅
    amps = (hist_df["high"] - hist_df["low"]) / hist_df["open"] * 100
    
    # 连续涨跌
    streaks_up, streaks_down = [], []
    cur_up = cur_down = 0
    for pc in pct_changes:
        if pc > 0:
            cur_up += 1
            if cur_down > 0:
                streaks_down.append(cur_down); cur_down = 0
        elif pc < 0:
            cur_down += 1
            if cur_up > 0:
                streaks_up.append(cur_up); cur_up = 0
    
    return {
        "pct_mean": float(np.mean(pct_changes)),
        "pct_std": float(np.std(pct_changes)),
        "pct_p01": float(np.percentile(pct_changes, 1)),
        "pct_p05": float(np.percentile(pct_changes, 5)),
        "pct_p95": float(np.percentile(pct_changes, 95)),
        "pct_p99": float(np.percentile(pct_changes, 99)),
        "amp_mean": float(np.mean(amps)),
        "amp_median": float(np.median(amps)),
        "max_streak_up": max(streaks_up) if streaks_up else 5,
        "max_streak_down": max(streaks_down) if streaks_down else 5,
    }




# ═══════════════════════════════════════════════════════════════════════
#  统计K线预测器 — 基于历史概率分布生成最可能形态
# ═══════════════════════════════════════════════════════════════════════

def generate_pattern_prediction(df, pred_len):
    """形态匹配预测：20:1 自回归。
    
    每20根K线 → 生成1根预测，滚动推进直到生成 pred_len 根。
    每次用当前窗口（含已预测K线）在历史中找最佳匹配，取其后续2根。
    返回 (pred_df, avg_corr)
    """
    closes = df["close"].values.copy()
    opens = df["open"].values.copy()
    highs = df["high"].values.copy()
    lows = df["low"].values.copy()
    volumes = df["volume"].values.copy()
    
    hist_len = len(closes)  # 原始历史长度（不变）
    query_len = 20          # 20:1 → 20根查1根
    step_len = 1
    
    total_needed = pred_len  # 30
    iterations = (total_needed + step_len - 1) // step_len
    
    print(f"  [形态匹配] 20:1 自回归: 每{query_len}根→预测{step_len}根, 共{iterations}轮→{total_needed}根")
    
    # 扩展数组（历史 + 预测填充）
    ext_closes = closes.tolist()
    ext_opens = opens.tolist()
    ext_highs = highs.tolist()
    ext_lows = lows.tolist()
    
    pred_rows = []
    all_corrs = []
    
    for iteration in range(iterations):
        current_len = len(ext_closes)
        remaining = total_needed - len(pred_rows)
        actual_step = min(step_len, remaining)
        
        if current_len < query_len:
            print(f"  [!] 轮次{iteration+1}: 数据不足")
            break
        
        # --- 查询窗口：最近 query_len 根（可能含已预测的） ---
        q_closes = np.array(ext_closes[-query_len:])
        q_start = q_closes[0]
        if q_start <= 0:
            break
        q_pct = (q_closes / q_start - 1) * 100
        
        # --- 只在原始历史中搜索 ---
        best_corr = -2
        best_start = -1
        max_start = hist_len - query_len - actual_step
        
        for start in range(max(0, max_start)):
            w_closes = closes[start:start + query_len]
            if w_closes[0] <= 0:
                continue
            w_pct = (w_closes / w_closes[0] - 1) * 100
            
            corr = np.corrcoef(q_pct, w_pct)[0, 1]
            if np.isnan(corr):
                continue
            
            if corr > best_corr:
                best_corr = corr
                best_start = start
        
        if best_start < 0:
            print(f"  [!] 轮次{iteration+1}: 未找到匹配")
            break
        
        all_corrs.append(best_corr)
        match_date = df.iloc[best_start]["date"] if "date" in df.columns else f"idx={best_start}"
        print(f"  轮次{iteration+1}: 最佳匹配 corr={best_corr:.4f} @ {match_date}")
        
        # --- 取匹配段的后续 actual_step 根 ---
        ref_close = closes[best_start + query_len - 1]
        if ref_close <= 0:
            break
        
        last_price = ext_closes[-1]  # 当前最后一根收盘价
        
        for i in range(actual_step):
            idx = best_start + query_len + i
            if idx >= hist_len:
                break
            
            # 归一化比例
            r_o = opens[idx] / ref_close
            r_h = highs[idx] / ref_close
            r_l = lows[idx] / ref_close
            r_c = closes[idx] / ref_close
            r_v = volumes[idx]
            
            # 缩放到当前价格水平
            if i == 0 and len(pred_rows) == 0:
                # 第一轮的第一根：从历史最后收盘价接续
                scale = last_price / r_c if r_c > 0 else 1.0
            else:
                scale = last_price / r_o if r_o > 0 else 1.0
            
            o = r_o * scale
            h = r_h * scale
            l = r_l * scale
            c = r_c * scale
            
            h = max(h, o, c)
            l = max(min(l, o, c), 0.01)
            
            pred_rows.append({
                "open": round(float(o), 2),
                "high": round(float(h), 2),
                "low": round(float(l), 2),
                "close": round(float(c), 2),
                "volume": max(1, int(r_v)),
                "amount": round(float(c * max(1, int(r_v))), 2),
            })
            
            # 扩展到数组，供下一轮查询
            ext_closes.append(c)
            ext_opens.append(o)
            ext_highs.append(h)
            ext_lows.append(l)
            
            last_price = c
    
    if not pred_rows:
        print("  [X] 预测失败，回退随机")
        return _fallback_random_prediction(df, pred_len)
    
    avg_corr = float(np.mean(all_corrs)) if all_corrs else 0
    print(f"  生成{pred_len}根预测, 平均相关系数: {avg_corr:.4f}")
    
    pred_df = pd.DataFrame(pred_rows)
    return pred_df, avg_corr


def _fallback_random_prediction(df, pred_len):
    """回退：随机从历史涨跌幅生成"""
    closes = df["close"].values
    pct_changes = np.diff(closes) / closes[:-1] * 100
    amps = (df["high"].values - df["low"].values) / df["open"].values * 100
    
    last_close = float(closes[-1])
    rows = []
    np.random.seed(int(abs(last_close) * 100) % 10000)
    
    for i in range(pred_len):
        pct = float(np.random.choice(pct_changes))
        amp = float(np.random.choice(amps[~np.isnan(amps) & (amps > 0)]))
        new_close = last_close * (1 + pct / 100)
        open_price = last_close
        half_range = last_close * amp / 200
        high = max(new_close + half_range, open_price + half_range)
        low = max(min(new_close - half_range, open_price - half_range), 0.01)
        avg_vol = float(df["volume"].mean())
        rows.append({
            "open": round(float(open_price), 2),
            "high": round(float(high), 2),
            "low": round(float(low), 2),
            "close": round(float(new_close), 2),
            "volume": max(1, int(avg_vol * (0.7 + np.random.random() * 0.6))),
            "amount": round(float(new_close * avg_vol), 2),
        })
        last_close = float(new_close)
    
    return pd.DataFrame(rows), 0


def _prefix(symbol: str) -> str:
    """Return 'sh' for Shanghai, 'sz' for Shenzhen."""
    return "sh" if symbol.startswith("6") else "sz"


def _secid(symbol: str) -> str:
    """Eastmoney secid format: '1.xxxxxx' (SH) / '0.xxxxxx' (SZ)."""
    return f"1.{symbol}" if symbol.startswith("6") else f"0.{symbol}"


# ── Source 1: Tencent Finance K-line (Primary) ────────────────────────

def _fetch_tencent(symbol: str) -> pd.DataFrame | None:
    """
    Primary source: Tencent Finance K-line API.
    Returns up to ~1200 days of daily OHLCV with forward-adjusted prices.
    Tested working from China mainland network.
    """
    p = _prefix(symbol)
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={p}{symbol},day,,,1200,qfq"

    try:
        req = urllib.request.Request(url, headers=_HTTP_HEADERS)
        resp = urllib.request.urlopen(req, timeout=15)
        raw = resp.read().decode("utf-8", errors="ignore")
        data = json.loads(raw)

        klines = data.get("data", {}).get(f"{p}{symbol}", {}).get("qfqday", [])
        if not klines or not isinstance(klines[0], list):
            print(f"  [!] Tencent qfqday empty for {symbol}, not falling back to unadjusted data")
            return None

        rows = []
        for item in klines:
            try:
                _vol = item[5]
                if isinstance(_vol, dict):
                    _vol = _vol.get("n", 0) or 0
                vol = float(_vol or 0)
                amt = float(item[6]) if len(item) > 6 and item[6] else 0.0
                rows.append({
                    "date": item[0],
                    "open": float(item[1] or 0),
                    "close": float(item[2] or 0),
                    "high": float(item[3] or 0),
                    "low": float(item[4] or 0),
                    "volume": vol,
                    "amount": amt,
                })
            except (IndexError, ValueError, TypeError):
                continue

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        print(f"  [OK] Tencent: {len(df)} rows")
        return df

    except Exception as e:
        print(f"  [!] Tencent failed: {e}")
        return None


# ── Source 2: akshare (Eastmoney) ───────────────────────────────────

def _fetch_akshare(symbol: str) -> pd.DataFrame | None:
    """
    Secondary source: akshare stock_zh_a_hist (Eastmoney push2 API).
    May be blocked by IP in some regions.
    """
    df = None
    for adjust in ["qfq"]:
        for attempt in range(1, 3):
            try:
                df = ak.stock_zh_a_hist(
                    symbol=symbol, period="daily", adjust=adjust
                )
                if df is not None and not df.empty:
                    break
            except Exception as e:
                print(f"  [!] akshare adjust={adjust!r} try {attempt}: {e}")
                time.sleep(2)
        if df is not None and not df.empty:
            break

    if df is not None and not df.empty:
        print(f"  [OK] akshare: {len(df)} rows")
        return df

    # Fallback: akshare minute-line aggregation
    try:
        df = ak.stock_zh_a_hist_min_em(
            symbol=symbol, period="daily",
            start_date="19900101", end_date="20500101", adjust="qfq",
        )
        if df is not None and not df.empty:
            print(f"  [OK] akshare(min): {len(df)} rows")
            return df
    except Exception as e:
        print(f"  [!] akshare(min) failed: {e}")

    return None


# ── Source 3: Netease (163) Finance CSV ─────────────────────────────

def _fetch_netease(symbol: str) -> pd.DataFrame | None:
    """
    Tertiary source: Netease Finance CSV download.
    Returns raw CSV with columns: code,name,TCLOSE,HIGH,LOW,TOPEN,LCLOSE,VOLUME,...
    """
    # Netease code format: 1=SH, 0=SZ
    netease_code = f"1{symbol}" if symbol.startswith("6") else f"0{symbol}"
    url = (
        f"https://quotes.money.163.com/service/chddata.html?"
        f"code={netease_code}"
        f"&start=20200101&end=20261231"
        f"&fields=TCLOSE;HIGH;LOW;TOPEN;VOLUME;TURNOVER"
    )

    try:
        req = urllib.request.Request(url, headers={
            **_HTTP_HEADERS,
            "Referer": "https://quotes.money.163.com/",
        })
        resp = urllib.request.urlopen(req, timeout=20)
        raw = resp.read().decode("gb2312", errors="ignore")
        lines = [l.strip() for l in raw.strip().split("\n") if l.strip()]

        if len(lines) < 2:
            return None

        # Parse CSV manually (header + data rows)
        header = lines[0].split(",")
        rows = []
        for line in lines[1:]:
            cols = line.split(",")
            if len(cols) >= 8:
                try:
                    rows.append({
                        "date": cols[0],
                        "open": float(cols[5]),   # TOPEN
                        "close": float(cols[2]),   # TCLOSE
                        "high": float(cols[3]),    # HIGH
                        "low": float(cols[4]),     # LOW
                        "volume": float(cols[7]) if len(cols) > 7 else 0.0,
                    })
                except (ValueError, IndexError):
                    continue

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df["amount"] = df["close"] * df["volume"]

        print(f"  [OK] Netease: {len(df)} rows")
        return df

    except Exception as e:
        print(f"  [!] Netease failed: {e}")
        return None


# ── Source 4: Sina Finance real-time snapshot ────────────────────────

def _fetch_sina_rt(symbol: str) -> pd.DataFrame | None:
    """
    Last resort: Sina real-time quote only (single day).
    NOT a full history source — used only when all others fail to get at least some data.
    This is very limited and should rarely be needed.
    """
    p = _prefix(symbol)
    url = f"https://hq.sinajs.cn/list={p}{symbol}"

    try:
        req = urllib.request.Request(url, headers={
            **_HTTP_HEADERS,
            "Referer": "https://finance.sina.com.cn/",
        })
        resp = urllib.request.urlopen(req, timeout=10)
        raw = resp.read().decode("gbk", errors="ignore")

        # Parse: var hq_str_sz300243="name,open,pre_close,...";
        start = raw.find('"')
        end = raw.rfind('"')
        if start == -1 or end <= start:
            return None

        fields = raw[start+1:end].split(",")
        if len(fields) < 10:
            return None

        # Sina returns today's data only — build single-row DataFrame
        row = {
            "date": pd.Timestamp.now().normalize(),
            "open": float(fields[1]) if fields[1] else 0,
            "close": float(fields[3]) if fields[3] else 0,
            "high": float(fields[4]) if fields[4] else 0,
            "low": float(fields[5]) if fields[5] else 0,
            "volume": float(fields[8]) if len(fields) > 8 and fields[8] else 0,
        }
        df = pd.DataFrame([row])
        df["amount"] = df["close"] * df["volume"]

        print(f"  [OK] Sina RT: 1 row (today only, limited)")
        return df

    except Exception as e:
        print(f"  [!] Sina RT failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════
#  Main Data Loader (priority order)
# ═══════════════════════════════════════════════════════════════════════

_COLUMN_MAP = {
    "\u65e5\u671f": "date", "\u65f6\u95f4": "date",
    "\u5f00\u76d8": "open", "\u6536\u76d8": "close",
    "\u6700\u9ad8": "high", "\u6700\u4f4e": "low",
    "\u6210\u4ea4\u91cf": "volume", "\u6210\u4ea4\u989d": "amount",
}




def _parse_tdx_day(filepath):
    """解析通达信 .day 文件 (32B/条: 4B日期YYYYMMDD + 4*4B价格*100 + 4B成交额 + 4B成交量)"""
    try:
        with open(filepath, 'rb') as f:
            data = f.read()
        rec_size = 32
        n = len(data) // rec_size
        rows = []
        for i in range(n):
            rec = data[i*rec_size:(i+1)*rec_size]
            date_int = struct.unpack('<I', rec[:4])[0]
            y = date_int // 10000
            m = (date_int % 10000) // 100
            d = date_int % 100
            if y < 2000 or y > 2100:
                continue
            prices = struct.unpack('<IIII', rec[4:20])
            o, h, l, c = prices[0]/100.0, prices[1]/100.0, prices[2]/100.0, prices[3]/100.0
            if o <= 0:
                continue
            amount = struct.unpack('<f', rec[20:24])[0]
            vol = struct.unpack('<I', rec[24:28])[0]
            rows.append({
                'date': f"{y}-{m:02d}-{d:02d}",
                'open': o, 'high': h, 'low': l, 'close': c,
                'volume': max(0, vol), 'amount': max(0, amount),
            })
        if not rows:
            return None
        df = pd.DataFrame(rows)
        df['date'] = pd.to_datetime(df['date'])
        return df.sort_values('date').reset_index(drop=True)
    except:
        return None



def _try_local_data(symbol: str):
    """从本地目录查找股票数据，支持CSV和通达信.day格式。扫描所有目录，选数据量最多的源。"""
    import glob
    
    # 确定市场前缀：沪市6xx→sh, 深市0xx/3xx→sz, 北交所4xx/8xx→bj
    if symbol.startswith(('4', '8')):
        market = 'bj'
    elif symbol.startswith(('6', '9')):
        market = 'sh'
    else:
        market = 'sz'
    
    # ---- 第一轮：扫描所有 .day 文件，选数据最多的 ----
    best_day = None
    best_day_count = 0
    for d in LOCAL_DATA_DIRS:
        if not os.path.exists(d):
            continue
        # 尝试所有市场前缀（文件可能放在不同子目录）
        for mkt in [market, 'sh', 'sz', 'bj']:
            day_file = os.path.join(d, f"{mkt}{symbol}.day")
            if os.path.exists(day_file):
                df = _parse_tdx_day(day_file)
                if df is not None and len(df) > best_day_count:
                    best_day = (day_file, df)
                    best_day_count = len(df)
    
    if best_day is not None:
        fp, df = best_day
        print(f"  [本地] 通达信: {fp} ({len(df)} 条, {df.iloc[0]['date'].strftime('%Y-%m-%d')} ~ {df.iloc[-1]['date'].strftime('%Y-%m-%d')})")
        return df
    
    # ---- 第二轮：扫描所有 CSV 文件，选数据最多的 ----
    csv_candidates = []
    for d in LOCAL_DATA_DIRS:
        if not os.path.exists(d):
            continue
        patterns = [
            f"{symbol}_stock_data.csv",
            f"{symbol}_all_history.csv",
            f"{symbol}.csv",
            f"*{symbol}*.csv",
        ]
        for pat in patterns:
            for fp in glob.glob(os.path.join(d, pat)):
                if os.path.isfile(fp) and fp not in [c[0] for c in csv_candidates]:
                    csv_candidates.append((fp, d))
    
    best_csv = None
    best_csv_count = 0
    for fp, d in csv_candidates:
        try:
            for enc in ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']:
                try:
                    df = pd.read_csv(fp, encoding=enc)
                    break
                except:
                    continue
            
            # 标准化列名
            col_map = {
                '日期': 'date', '日期时间': 'date', 'timestamps': 'date',
                '开盘': 'open', '开盘价': 'open',
                '收盘': 'close', '收盘价': 'close',
                '最高': 'high', '最高价': 'high',
                '最低': 'low', '最低价': 'low',
                '成交量': 'volume', '成交额': 'amount',
                'volume': 'volume', 'amount': 'amount',
            }
            rename = {k: v for k, v in col_map.items() if k in df.columns}
            if rename:
                df.rename(columns=rename, inplace=True)
            
            if df.index.name and 'date' not in df.columns:
                if any(kw in str(df.index.name).lower() for kw in ['date', '日期']):
                    df = df.reset_index()
                    if df.columns[0] not in ['date', 'open', 'close']:
                        df.rename(columns={df.columns[0]: 'date'}, inplace=True)
            
            if 'date' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df.rename(columns={'index': 'date'}, inplace=True)
            
            if 'date' in df.columns and 'close' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date').reset_index(drop=True)
                if len(df) > best_csv_count:
                    best_csv = (fp, df)
                    best_csv_count = len(df)
        except:
            continue
    
    if best_csv is not None:
        fp, df = best_csv
        print(f"  [本地] CSV: {fp} ({len(df)} 条, {df.iloc[0]['date'].strftime('%Y-%m-%d')} ~ {df.iloc[-1]['date'].strftime('%Y-%m-%d')})")
        return df
    
    return None


def load_data(symbol: str) -> pd.DataFrame:
    """Fetch daily K-line data — local files first, network as fallback."""

    print(f"\n[*] Fetching {symbol} daily data ...")

    
    # === 1. 尝试本地读取（.day / CSV） ===
    local_df = _try_local_data(symbol)

    # === 2. 尝试腾讯前复权数据 ===
    print(f"  [Tencent qfq] Trying ...")
    qfq_df = _fetch_tencent(symbol)

    if qfq_df is not None and not qfq_df.empty:
        print(f"  [OK] 使用 Tencent 前复权数据 ({len(qfq_df)} 条)")
        return qfq_df

    # === 3. 前复权失败，使用本地数据 ===
    if local_df is not None:
        print(f"  [!] 前复权获取失败，使用本地数据（可能不复权）")
        return local_df

    # === 本地未找到，询问是否联网 ===
    print(f"\n[!] 本地未找到 {symbol} 的数据")
    ans = input("  是否从网络获取? (y/n): ").strip().lower()
    if ans != 'y':
        print("[X] 已取消，请将数据文件放入本地目录后重试")
        print(f"  本地目录: {LOCAL_DATA_DIRS}")
        sys.exit(1)

    # === 使用多数据源模块获取 ===
    # 优先级: Tushare(主) > Efinance(备1) > AkShare(备2) > 必盈(备3)
    # 如果 Tushare token 未配置，会自动跳过并尝试下一个源
    try:
        df = get_stock_data(symbol, start="20100101", end="")
    except RuntimeError as e:
        print(f"[X] {e}")
        sys.exit(1)

    print(f"[OK] Data loaded: {len(df)} rows, range: {df['date'].min()} ~ {df['date'].max()}")
    print(df.head())
    return df


# ═══════════════════════════════════════════════════════════════════════
#  Prediction Pipeline
# ═══════════════════════════════════════════════════════════════════════

def prepare_inputs(df, predict_from=None):
    x_df = df.iloc[-LOOKBACK:][["open","high","low","close","volume","amount"]]
    x_timestamp = df.iloc[-LOOKBACK:]["date"]
    if predict_from:
        y_start = pd.to_datetime(predict_from, format="%Y%m%d")
    else:
        y_start = df["date"].iloc[-1] + pd.Timedelta(days=1)
    y_timestamp = pd.bdate_range(start=y_start, periods=PRED_LEN)
    return x_df, pd.Series(x_timestamp), pd.Series(y_timestamp)


    pred_df = pred_df.reset_index(drop=True)
    cols = ["open", "high", "low", "close"]
    pred_df[cols] = pred_df[cols].astype("float64")

    for i in range(len(pred_df)):
        limit_up = last_close * (1 + limit_rate)
        limit_down = last_close * (1 - limit_rate)
        for col in cols:
            value = pred_df.at[i, col]
            if pd.notna(value):
                pred_df.at[i, col] = float(max(min(value, limit_up), limit_down))
        last_close = float(pred_df.at[i, "close"])

    return pred_df


def plot_result(df_hist, df_pred, symbol, show_hist=120, overall_prob=None):
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    # plt.rcParams['axes.unicode_minus'] = False  # 延迟导入
    """绘制K线图+成交量柱。参考格式: 历史K线(实心)+预测K线(浅色透明)"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9),
                                    gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    plt.subplots_adjust(hspace=0.05)

    # 只取最后 show_hist 根历史K线用于显示
    df_hist = df_hist.tail(show_hist).reset_index(drop=True)
    hist_len = len(df_hist)
    pred_len = len(df_pred)
    body_width = 0.6

    # ---------- 画历史的 K 线 ----------
    for i in range(hist_len):
        o, h, l, c = df_hist.iloc[i][['open', 'high', 'low', 'close']]
        color = '#e15241' if c >= o else '#41a85f'  # 红涨绿跌
        body_bottom = min(o, c)
        body_height = abs(c - o)
        # 影线
        ax1.plot([i, i], [l, h], color=color, linewidth=0.8)
        # 实体
        if body_height > 0:
            ax1.add_patch(plt.Rectangle(
                (i - body_width/2, body_bottom), body_width, body_height,
                facecolor=color, edgecolor=color, linewidth=0.5))
        else:
            ax1.plot([i - body_width/2, i + body_width/2], [c, c], color=color, linewidth=1)

    # ---------- 画预测的 K 线 ----------
    for i in range(pred_len):
        idx = hist_len + i
        o, h, l, c = df_pred.iloc[i][['open', 'high', 'low', 'close']]
        fill = '#ff9999' if c >= o else '#99cc99'
        edge = '#e15241' if c >= o else '#41a85f'
        body_bottom = min(o, c)
        body_height = abs(c - o)
        ax1.plot([idx, idx], [l, h], color=edge, linewidth=0.8, alpha=0.7)
        if body_height > 0:
            ax1.add_patch(plt.Rectangle(
                (idx - body_width/2, body_bottom), body_width, body_height,
                facecolor=fill, edgecolor=edge, linewidth=0.5, alpha=0.7))
        else:
            ax1.plot([idx - body_width/2, idx + body_width/2], [c, c],
                     color=edge, linewidth=1, alpha=0.7)

    # 分界线
    ax1.axvline(x=hist_len - 0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
    split_date = pd.to_datetime(df_hist['date'].iloc[-1]).strftime('%Y-%m-%d')
    ax1.text(hist_len - 0.5, ax1.get_ylim()[1], f'← 历史 | 预测 → [{split_date}]',
             ha='center', va='bottom', fontsize=10, color='gray',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    # ---------- 成交量 ----------
    for i in range(hist_len):
        o, c, v = df_hist.iloc[i]['open'], df_hist.iloc[i]['close'], df_hist.iloc[i]['volume']
        color = '#e1524180' if c >= o else '#41a85f80'
        ax2.bar(i, v, width=body_width, color=color, edgecolor='none')
    for i in range(pred_len):
        idx = hist_len + i
        o, c, v = df_pred.iloc[i]['open'], df_pred.iloc[i]['close'], df_pred.iloc[i]['volume']
        color = '#e1524140' if c >= o else '#41a85f40'
        ax2.bar(idx, v, width=body_width, color=color, edgecolor='none')
    ax2.axvline(x=hist_len - 0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)

    # ---------- 标签 ----------
    title_text = f'{symbol} - 日K线预测 (历史{hist_len}根→预测{pred_len}根)'
    ax1.set_title(title_text, fontsize=14, fontweight='bold')
    # 右上角标注：形态匹配相关系数
    if overall_prob is not None and overall_prob != 0:
        corr_text = f'形态相似度: {overall_prob:.2%}'
        ax1.text(0.75, 0.95, corr_text, transform=ax1.transAxes,
                 fontsize=11, color='#d62728', fontweight='bold',
                 ha='right', va='top',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#fff9c4', alpha=0.9))
    ax1.set_ylabel('价格', fontsize=12)
    ax1.legend([
        plt.Rectangle((0,0),1,1, facecolor='#e15241', edgecolor='#e15241', label='历史涨'),
        plt.Rectangle((0,0),1,1, facecolor='#41a85f', edgecolor='#41a85f', label='历史跌'),
        plt.Rectangle((0,0),1,1, facecolor='#ff9999', edgecolor='#e15241', label='预测涨', alpha=0.7),
        plt.Rectangle((0,0),1,1, facecolor='#99cc99', edgecolor='#41a85f', label='预测跌', alpha=0.7),
    ], ['历史涨', '历史跌', '预测涨', '预测跌'], loc='upper left', fontsize=9, ncol=4)

    ax2.set_ylabel('成交量', fontsize=12)
    ax2.set_xlabel('日期', fontsize=12)
    ax1.grid(True, alpha=0.2)
    ax2.grid(True, alpha=0.2)

    # X轴日期刻度
    hist_dates = pd.to_datetime(df_hist['date'].values)
    pred_dates = pd.to_datetime(df_pred['date'].values)
    all_dates = list(hist_dates) + list(pred_dates)
    total = hist_len + pred_len
    tick_positions = [0, hist_len//4, hist_len//2, hist_len-1,
                      hist_len + pred_len//4, hist_len + pred_len//2, total-1]
    tick_labels = []
    for pos in tick_positions:
        t = all_dates[pos]
        tick_labels.append(t.strftime('%m-%d'))
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(tick_labels, rotation=30, fontsize=7)

    plt.tight_layout()

    os.makedirs("./outputs", exist_ok=True)
    plot_path = os.path.join("./outputs", f"pred_{symbol}_chart.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 图表保存: {plot_path}")

def predict_future(symbol, predict_from=None):
    df = load_data(symbol)
    if predict_from:
        pred_date = pd.to_datetime(predict_from, format="%Y%m%d")
        df = df[df["date"] < pred_date].copy()
        if len(df) < LOOKBACK:
            print(f"[X] 预测起始日 {predict_from} 之前仅有 {len(df)} 根K线，不足 LOOKBACK({LOOKBACK}) 根")
            return
        print(f'[*] 预测起点: {pred_date.date()}, 历史数据: {len(df)} 条 (最后日期: {df["date"].iloc[-1].date()})')
    x_df, x_timestamp, y_timestamp = prepare_inputs(df, predict_from)

    
    print(f"[*] {symbol} 使用形态匹配预测模式（20:1 历史会重演）")
    pred_df, overall_prob = generate_pattern_prediction(df, PRED_LEN)
    pred_df["date"] = y_timestamp.values
    # 检测一字板跌停/涨停（连续3根 open≈high≈low≈close）
    _check_extreme_pattern(pred_df, symbol)
    df_out = pd.concat([
        df[["date", "open", "high", "low", "close", "volume", "amount"]],
        pred_df[["date", "open", "high", "low", "close", "volume", "amount"]]
    ]).reset_index(drop=True)

    out_file = os.path.join(save_dir, f"pred_{symbol.replace('.', '_')}_data.csv")
    df_out.to_csv(out_file, index=False)
    print(f"[OK] Prediction completed and saved: {out_file}")

    plot_result(df, pred_df, symbol, overall_prob=overall_prob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kronos stock prediction script")
    parser.add_argument("--symbol", type=str, default=None, help="Stock code (e.g. 000001, 688362)")
    parser.add_argument("--file", type=str, default=None, help="Local CSV file path (overrides symbol lookup)")
    parser.add_argument("--predict_from", type=str, default=None, help="Prediction start date (YYYYMMDD, e.g. 20260520)")
    args = parser.parse_args()

    if args.file:
        # 本地文件模式
        print(f"[*] 本地文件模式: {args.file}")
        symbol = os.path.splitext(os.path.basename(args.file))[0][:6]
        # 直接加载文件
        import csv as _csv
        df = None
        for enc in ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']:
            try:
                df = pd.read_csv(args.file, encoding=enc)
                break
            except:
                continue
        if df is None:
            print("[X] 无法读取文件")
            sys.exit(1)
        
        col_map = {
            '日期': 'date', 'timestamps': 'date',
            '开盘': 'open', '开盘价': 'open',
            '收盘': 'close', '收盘价': 'close',
            '最高': 'high', '最高价': 'high',
            '最低': 'low', '最低价': 'low',
            '成交量': 'volume', '成交额': 'amount',
            'volume': 'volume', 'amount': 'amount',
        }
        rename = {k: v for k, v in col_map.items() if k in df.columns}
        if rename:
            df.rename(columns=rename, inplace=True)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        print(f"  加载: {len(df)} 条, 列: {list(df.columns)}")
        
        # 直接走形态匹配预测
        pred_df, overall_prob = generate_pattern_prediction(df, PRED_LEN)
        y_ts = pd.bdate_range(start=df['date'].iloc[-1] + pd.Timedelta(days=1), periods=PRED_LEN)
        pred_df["date"] = y_ts.values
        
        _check_extreme_pattern(pred_df, symbol)
        plot_result(df, pred_df, symbol, overall_prob=overall_prob)
        
        out_file = os.path.join(save_dir, f"pred_{symbol}_data.csv")
        pd.concat([df[['date','open','high','low','close','volume','amount']], 
                   pred_df[['date','open','high','low','close','volume','amount']]]
                  ).reset_index(drop=True).to_csv(out_file, index=False)
        print(f"[OK] 完成: {out_file}")
    elif args.symbol:
        predict_future(symbol=args.symbol, predict_from=args.predict_from)
    else:
        print("Usage: --symbol STOCK_CODE  or  --file PATH/TO/data.csv")
