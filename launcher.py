# -*- coding: utf-8 -*-
"""
股票 K 线预测启动器 — 打包版本
自动设置 HuggingFace 模型路径为内置缓存，无需联网下载模型。
"""

import os
import sys
import runpy
import subprocess
import importlib.util
from datetime import datetime

# ════════════════════════════════════════════════════
# 强制导入 PyInstaller 可能遗漏的关键模块
# ════════════════════════════════════════════════════
import torch
import safetensors
import safetensors.torch

# ════════════════════════════════════════════════════
# 预加载 torch (解决 PyInstaller 中 torch._C DLL 加载问题)
# ════════════════════════════════════════════════════
if getattr(sys, 'frozen', False):
    _torch_lib = os.path.join(sys._MEIPASS, 'torch', 'lib')
    if os.path.isdir(_torch_lib):
        os.add_dll_directory(_torch_lib)
        _path = os.environ.get('PATH', '')
        if _torch_lib not in _path:
            os.environ['PATH'] = _torch_lib + ';' + _path

# ════════════════════════════════════════════════════
# 确保 Windows 终端 UTF-8 输出
# ════════════════════════════════════════════════════
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stdin.reconfigure(encoding='utf-8', errors='replace')

# ════════════════════════════════════════════════════
# 路径设置 — 支持 PyInstaller 打包和源码直接运行
# ════════════════════════════════════════════════════

if getattr(sys, 'frozen', False):
    # PyInstaller 打包：sys._MEIPASS 是解压后的临时目录
    BASE_DIR = sys._MEIPASS
else:
    # 源码运行：launcher.py 所在目录
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 预置模型路径
BUNDLED_MODELS = os.path.join(BASE_DIR, '_bundled_models')

# 设置 HuggingFace 缓存目录指向内置模型
os.environ['HF_HOME'] = BUNDLED_MODELS
os.environ['HF_HUB_CACHE'] = os.path.join(BUNDLED_MODELS, 'hub')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

# Python 可执行文件（PYZ 内不适用，保留给源码模式）
PYTHON_EXE = sys.executable

# examples 目录
EXAMPLES_DIR = os.path.join(BASE_DIR, 'examples')


def verify_env():
    """验证 Kronos 模型是否可用"""
    print()
    try:
        sys.path.insert(0, BASE_DIR)
        from model import KronosTokenizer, Kronos, KronosPredictor
        print('✅ Kronos 模型加载成功！')
        print(f'   模型缓存: {BUNDLED_MODELS}')
        import torch
        print(f'   PyTorch: {torch.__version__}')
    except Exception as e:
        print(f'❌ 环境检查失败: {e}')
        import traceback
        traceback.print_exc()
    print()


def predict_daily():
    """A 股日线预测"""
    symbol = input('股票代码 (如 000001, 688498): ').strip()
    if not symbol:
        return
    predict_from = input('预测起始日 (YYYYMMDD, 例如：20260530，回车=从最新开始): ').strip()
    if predict_from:
        while True:
            if len(predict_from) == 8 and predict_from.isdigit():
                try:
                    datetime.strptime(predict_from, '%Y%m%d')
                    break
                except ValueError:
                    pass
            predict_from = input('   日期格式错误，请输入8位日期 (如 20260301，回车跳过): ').strip()
            if not predict_from:
                break
    script = os.path.join(EXAMPLES_DIR, 'prediction_cn_markets_day.py')
    if predict_from:
        print(f'\n🚀 运行: prediction_cn_markets_day.py --symbol {symbol} --predict_from {predict_from}\n')
        sys.argv = ['prediction_cn_markets_day', '--symbol', symbol, '--predict_from', predict_from]
    else:
        print(f'\n🚀 运行: prediction_cn_markets_day.py --symbol {symbol}\n')
        sys.argv = ['prediction_cn_markets_day', '--symbol', symbol]
    saved_cwd = os.getcwd()
    try:
        os.chdir(EXAMPLES_DIR)
        runpy.run_path(script, run_name='__main__')
    except SystemExit:
        pass  # argparse 正常退出
    except Exception as e:
        print(f'\n❌ 预测出错: {e}\n')
        import traceback
        traceback.print_exc()
    else:
        print(f'\n📁 结果: {os.path.join(EXAMPLES_DIR, "outputs")}\n')
    finally:
        os.chdir(saved_cwd)



def main():
    while True:
        print()
        print('=' * 46)
        print('    股票 K 线预测系统')
        print('=' * 46)
        print()
        print('[1] 环境检查')
        print('[2] A 股日线预测')
        print('[3] Python 终端')
        print('[0] 退出')
        print()

        try:
            choice = input('请选择 [0-3]: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\n退出')
            break

        if choice == '0':
            print('再见！')
            break
        elif choice == '1':
            try:
                verify_env()
            except Exception:
                pass  # 错误已在 verify_env() 内部打印
            input('按回车继续...')
        elif choice == '2':
            predict_daily()
            input('按回车继续...')
        elif choice == '3':
            print('\n启动 Python 交互终端...')
            print('输入 exit() 退出\n')
            import code
            code.interact(local=locals())
        else:
            print(f'无效选项: {choice}')


if __name__ == '__main__':
    main()
