import pandas as pd
import matplotlib.pyplot as plt
import sys
sys.path.append("../")
from model import Kronos, KronosTokenizer, KronosPredictor


def plot_prediction(kline_df, pred_df, lookback=400):
    """绘制K线图+成交量柱。历史K线(实心)+预测K线(浅色透明)"""
    hist_len = lookback
    pred_len = len(pred_df)
    has_vol = 'volume' in kline_df.columns and 'volume' in pred_df.columns
    
    if has_vol:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9),
                                        gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
        plt.subplots_adjust(hspace=0.05)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(16, 7))
        ax2 = None

    body_width = 0.6

    # ---------- 画历史的 K 线 ----------
    for i in range(hist_len):
        o, h, l, c = kline_df.iloc[i][['open', 'high', 'low', 'close']]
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
    for i in range(pred_len):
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
    if has_vol and ax2 is not None:
        for i in range(hist_len):
            o, c, v = kline_df.iloc[i]['open'], kline_df.iloc[i]['close'], kline_df.iloc[i]['volume']
            color = '#e1524180' if c >= o else '#41a85f80'
            ax2.bar(i, v, width=body_width, color=color, edgecolor='none')
        for i in range(pred_len):
            idx = hist_len + i
            o, c, v = pred_df.iloc[i]['open'], pred_df.iloc[i]['close'], pred_df.iloc[i]['volume']
            color = '#e1524140' if c >= o else '#41a85f40'
            ax2.bar(idx, v, width=body_width, color=color, edgecolor='none')
        ax2.axvline(x=hist_len - 0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
        ax2.set_ylabel('成交量', fontsize=12)
        ax2.set_xlabel('K线序号', fontsize=12)
        ax2.grid(True, alpha=0.2)
        total = hist_len + pred_len
        ticks = [0, hist_len//2, hist_len-1, hist_len, hist_len + pred_len//2, total-1]
        ax2.set_xticks(ticks)
        ax2.set_xticklabels(ticks, rotation=0, fontsize=8)
    else:
        ax1.set_xlabel('K线序号', fontsize=12)
        total = hist_len + pred_len
        ticks = [0, hist_len//2, hist_len-1, hist_len, hist_len + pred_len//2, total-1]
        ax1.set_xticks(ticks)
        ax1.set_xticklabels(ticks, rotation=0, fontsize=8)

    # ---------- 标签 ----------
    ax1.set_title(f'K线预测 (历史{hist_len}根→预测{pred_len}根)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('价格', fontsize=12)
    ax1.legend([
        plt.Rectangle((0,0),1,1, facecolor='#e15241', edgecolor='#e15241'),
        plt.Rectangle((0,0),1,1, facecolor='#41a85f', edgecolor='#41a85f'),
        plt.Rectangle((0,0),1,1, facecolor='#ff9999', edgecolor='#e15241', alpha=0.7),
        plt.Rectangle((0,0),1,1, facecolor='#99cc99', edgecolor='#41a85f', alpha=0.7),
    ], ['历史涨', '历史跌', '预测涨', '预测跌'], loc='upper left', fontsize=9, ncol=4)
    ax1.grid(True, alpha=0.2)

    plt.tight_layout()

    os.makedirs("./outputs", exist_ok=True)
    chart_path = f"./outputs/pred_wo_vol_chart.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 图表保存: {chart_path}")

# 1. Load Model and Tokenizer
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

# 2. Instantiate Predictor
predictor = KronosPredictor(model, tokenizer, device="cuda:0", max_context=512)

# 3. Prepare Data
df = pd.read_csv("./data/XSHG_5min_600977.csv")
df['timestamps'] = pd.to_datetime(df['timestamps'])

lookback = 400
pred_len = 120

x_df = df.loc[:lookback-1, ['open', 'high', 'low', 'close']]
x_timestamp = df.loc[:lookback-1, 'timestamps']
y_timestamp = df.loc[lookback:lookback+pred_len-1, 'timestamps']

# 4. Make Prediction
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
    verbose=True
)

# 5. Visualize Results
print("Forecasted Data Head:")
print(pred_df.head())

# Combine historical and forecasted data for plotting
kline_df = df.loc[:lookback+pred_len-1]

# visualize
plot_prediction(kline_df, pred_df, lookback=lookback)

