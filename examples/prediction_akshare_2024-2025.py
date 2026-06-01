import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# 添加项目路径以便导入自定义模块
sys.path.append("../")
from model import Kronos, KronosTokenizer, KronosPredictor

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def ensure_output_directory(output_dir):
    """确保输出目录存在，如果不存在则创建"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✅ 创建输出目录: {output_dir}")
    return output_dir


def prepare_stock_data(csv_file_path, stock_code):
    """
    准备股票数据，转换为Kronos模型需要的格式

    参数:
    csv_file_path: CSV文件路径
    stock_code: 股票代码，用于显示信息

    返回:
    df: 处理后的DataFrame
    """
    print(f"正在加载和预处理股票 {stock_code} 数据...")

    # 读取CSV文件
    df = pd.read_csv(csv_file_path, encoding='utf-8-sig')

    # 检查数据列名并重命名为标准格式
    column_mapping = {
        '日期': 'timestamps',
        '开盘价': 'open',
        '最高价': 'high',
        '最低价': 'low',
        '收盘价': 'close',
        '成交量': 'volume',
        '成交额': 'amount'
    }

    # 只重命名存在的列
    actual_mapping = {k: v for k, v in column_mapping.items() if k in df.columns}
    df = df.rename(columns=actual_mapping)

    # 确保时间戳列存在并转换为datetime格式
    if 'timestamps' not in df.columns:
        # 如果数据有日期索引，重置索引
        if df.index.name == '日期':
            df = df.reset_index()
            df = df.rename(columns={'日期': 'timestamps'})

    df['timestamps'] = pd.to_datetime(df['timestamps'])

    # 按时间排序
    df = df.sort_values('timestamps').reset_index(drop=True)

    print(f"✅ 数据加载完成，共 {len(df)} 条记录")
    print(f"时间范围: {df['timestamps'].min()} 到 {df['timestamps'].max()}")
    print(f"数据列: {df.columns.tolist()}")

    return df


def calculate_prediction_parameters(df, target_days=100):
    """
    根据目标预测天数计算合适的参数

    参数:
    df: 股票数据DataFrame
    target_days: 目标预测天数（自然日）

    返回:
    lookback: 回看期数
    pred_len: 预测期数
    """
    # 计算平均交易日数量（考虑节假日）
    total_days = (df['timestamps'].max() - df['timestamps'].min()).days
    trading_days = len(df)
    trading_ratio = trading_days / total_days if total_days > 0 else 0.7  # 交易日比例

    # 计算目标预测的交易日数量
    pred_trading_days = int(target_days * trading_ratio)

    # 设置回看期数为预测期数的2-3倍，但不超过数据总量的70%
    max_lookback = int(len(df) * 0.7)
    lookback = min(pred_trading_days * 2, max_lookback, len(df) - pred_trading_days)
    pred_len = min(pred_trading_days, len(df) - lookback)

    print(f"📊 参数计算:")
    print(f"  目标预测天数: {target_days} 天（自然日）")
    print(f"  预计交易日数量: {pred_trading_days} 天")
    print(f"  回看期数 (lookback): {lookback}")
    print(f"  预测期数 (pred_len): {pred_len}")

    return lookback, pred_len


def generate_future_dates_with_holidays(last_date, pred_len):
    """
    生成未来的交易日日期，考虑中国节假日

    参数:
    last_date: 最后一个历史数据的日期
    pred_len: 预测期数

    返回:
    future_dates: 未来的交易日日期列表
    """
    # 中国主要节假日（需要根据实际情况调整）
    holidays_2025 = [
        # 2025年国庆节假期（通常为10月1日-10月8日）
        datetime(2025, 10, 1), datetime(2025, 10, 2), datetime(2025, 10, 3),
        datetime(2025, 10, 4), datetime(2025, 10, 5), datetime(2025, 10, 6),
        datetime(2025, 10, 7), datetime(2025, 10, 8),  # 添加10月8日
        # 周末调休等可以根据需要添加
    ]

    future_dates = []
    current_date = last_date + timedelta(days=1)

    while len(future_dates) < pred_len:
        # 如果是工作日（周一到周五）且不是节假日
        if current_date.weekday() < 5 and current_date not in holidays_2025:
            future_dates.append(current_date)
        current_date += timedelta(days=1)

    print(f"📅 生成的未来交易日: 共 {len(future_dates)} 天")
    print(f"   起始日期: {future_dates[0].strftime('%Y-%m-%d')}")
    print(f"   结束日期: {future_dates[-1].strftime('%Y-%m-%d')}")

    # 显示节假日信息
    holiday_count = sum(1 for date in holidays_2025 if date > last_date)
    print(f"   包含节假日: {holiday_count} 天")

    return future_dates[:pred_len]


def plot_prediction_with_details(kline_df, pred_df, future_dates, stock_code="002354", stock_name="股票", pred_len=100,
                                 output_dir="."):
    """
    绘制K线图+成交量柱。历史K线(实心)+预测K线(浅色透明)
    """
    os.makedirs(output_dir, exist_ok=True)

    # 确保数据长度一致
    min_len = min(len(pred_df), len(future_dates))
    pred_df = pred_df.iloc[:min_len].reset_index(drop=True)

    # 取历史数据最后 show_hist 根用于显示
    show_hist = 90
    hist_df = kline_df.tail(show_hist).reset_index(drop=True)
    hist_len = len(hist_df)
    pred_len_actual = len(pred_df)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9),
                                    gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    plt.subplots_adjust(hspace=0.05)

    body_width = 0.6

    # ---------- 画历史的 K 线 ----------
    for i in range(hist_len):
        o, h, l, c = hist_df.iloc[i][['open', 'high', 'low', 'close']]
        color = '#e15241' if c >= o else '#41a85f'
        body_bottom = min(o, c)
        body_height = abs(c - o)
        ax1.plot([i, i], [l, h], color=color, linewidth=0.8)
        if body_height > 0:
            ax1.add_patch(plt.Rectangle(
                (i - body_width/2, body_bottom), body_width, body_height,
                facecolor=color, edgecolor=color, linewidth=0.5))
        else:
            ax1.plot([i - body_width/2, i + body_width/2], [c, c], color=color, linewidth=1)

    # ---------- 画预测的 K 线 ----------
    for i in range(pred_len_actual):
        idx = hist_len + i
        o, h, l, c = pred_df.iloc[i][['open', 'high', 'low', 'close']]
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
    ax1.text(hist_len - 0.5, ax1.get_ylim()[1], '← 历史 | 预测 →',
             ha='center', va='bottom', fontsize=10, color='gray',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    # ---------- 成交量 ----------
    for i in range(hist_len):
        o, c, v = hist_df.iloc[i]['open'], hist_df.iloc[i]['close'], hist_df.iloc[i]['volume']
        color = '#e1524180' if c >= o else '#41a85f80'
        ax2.bar(i, v, width=body_width, color=color, edgecolor='none')
    for i in range(pred_len_actual):
        idx = hist_len + i
        o, c, v = pred_df.iloc[i]['open'], pred_df.iloc[i]['close'], pred_df.iloc[i]['volume']
        color = '#e1524140' if c >= o else '#41a85f40'
        ax2.bar(idx, v, width=body_width, color=color, edgecolor='none')
    ax2.axvline(x=hist_len - 0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)

    # ---------- 标签 ----------
    current_price = kline_df['close'].iloc[-1]
    ax1.set_title(f'{stock_name}({stock_code}) - K线预测 (历史{hist_len}根→预测{pred_len_actual}根) 当前价: {current_price:.2f}',
                  fontsize=14, fontweight='bold')
    ax1.set_ylabel('价格', fontsize=12)
    ax1.legend([
        plt.Rectangle((0,0),1,1, facecolor='#e15241', edgecolor='#e15241'),
        plt.Rectangle((0,0),1,1, facecolor='#41a85f', edgecolor='#41a85f'),
        plt.Rectangle((0,0),1,1, facecolor='#ff9999', edgecolor='#e15241', alpha=0.7),
        plt.Rectangle((0,0),1,1, facecolor='#99cc99', edgecolor='#41a85f', alpha=0.7),
    ], ['历史涨', '历史跌', '预测涨', '预测跌'], loc='upper left', fontsize=9, ncol=4)
    ax2.set_ylabel('成交量', fontsize=12)
    ax2.set_xlabel('K线序号', fontsize=12)
    ax1.grid(True, alpha=0.2)
    ax2.grid(True, alpha=0.2)

    total = hist_len + pred_len_actual
    ticks = [0, hist_len//2, hist_len-1, hist_len, hist_len + pred_len_actual//2, total-1]
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(ticks, rotation=0, fontsize=8)

    plt.tight_layout()

    chart_filename = os.path.join(output_dir, f'{stock_code}_prediction_chart.png')
    plt.savefig(chart_filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 图表保存: {chart_filename}")

    return None, None
