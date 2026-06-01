# -*- coding: utf-8 -*-
"""股票 K 线预测 - Web Edition"""
import os, sys, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'examples'))

# Redirect stdout for PyInstaller onefile EXE compatibility
# (broken stdout causes OSError [Errno 22] on print())
NULL = open(os.devnull, 'w')
sys.stdout = NULL

from flask import Flask, render_template, request, jsonify
import pandas as pd
from prediction_cn_markets_day import (
    load_data, generate_pattern_prediction, prepare_inputs,
    LOOKBACK, PRED_LEN, _check_extreme_pattern,
)

app = Flask(__name__)
_last_error = []


def df_to_ohlc(df):
    recs = []
    for _, r in df.iterrows():
        d = r['date']
        if hasattr(d, 'strftime'):
            d = d.strftime('%Y-%m-%d')
        recs.append([str(d), float(r['open']), float(r['close']), float(r['low']), float(r['high'])])
    return recs


def df_to_volume(df):
    recs = []
    for _, r in df.iterrows():
        d = r['date']
        if hasattr(d, 'strftime'):
            d = d.strftime('%Y-%m-%d')
        flag = 1 if float(r['close']) >= float(r['open']) else -1
        recs.append([str(d), float(r['volume']), flag])
    return recs


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/last_error')
def last_error():
    if _last_error:
        return jsonify({'error': _last_error[-1]})
    return jsonify({'error': 'none'})


@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json(force=True)
        symbol = data.get('symbol', '').strip()
        predict_from = data.get('predict_from', '').strip() or None
        if not symbol:
            return jsonify({'success': False, 'error': 'Please enter a stock code'})

        df = load_data(symbol)

        if predict_from:
            pred_date = pd.to_datetime(predict_from, format='%Y%m%d')
            df = df[df['date'] < pred_date].copy()
            if len(df) < LOOKBACK:
                return jsonify({'success': False, 'error': f'Need {LOOKBACK} bars, only {len(df)}'})

        x_df, x_timestamp, y_timestamp = prepare_inputs(df, predict_from)
        pred_df, avg_corr = generate_pattern_prediction(df, PRED_LEN)
        pred_df['date'] = y_timestamp.values
        _check_extreme_pattern(pred_df, symbol)

        hist = df.tail(120).copy()
        hist['date'] = pd.to_datetime(hist['date'])
        pred = pred_df[['date','open','high','low','close','volume']].copy()
        pred['date'] = pd.to_datetime(pred['date'])

        last_c = float(df['close'].iloc[-1])
        pred_c = float(pred['close'].iloc[-1])
        chg = round((pred_c - last_c) / last_c * 100, 2)

        return jsonify({
            'success': True, 'symbol': symbol,
            'historical': {
                'ohlc': df_to_ohlc(hist), 'volume': df_to_volume(hist),
                'last_date': str(hist['date'].iloc[-1])[:10],
            },
            'prediction': {
                'ohlc': df_to_ohlc(pred), 'volume': df_to_volume(pred),
                'first_date': str(pred['date'].iloc[0])[:10],
                'last_date': str(pred['date'].iloc[-1])[:10],
            },
            'stats': {
                'avg_corr': round(float(avg_corr), 4), 'pred_len': PRED_LEN,
                'hist_len': int(len(df)), 'last_close': round(last_c, 2),
                'pred_last_close': round(pred_c, 2), 'change_pct': chg,
            },
        })
    except Exception as e:
        _last_error.append(traceback.format_exc())
        if len(_last_error) > 10:
            _last_error.pop(0)
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    import webbrowser, threading
    print('股票 K 线预测: http://localhost:5000', flush=True)
    threading.Timer(1.5, lambda: webbrowser.open('http://localhost:5000')).start()
    app.run(host='127.0.0.1', port=5000, debug=False)
