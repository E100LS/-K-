# -*- mode: python ; coding: utf-8 -*-

a = Analysis(
    ['web_app.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('C:\\Users\\James.Young\\AppData\\Roaming\\Python\\Python314\\site-packages\\akshare\\file_fold', 'akshare/file_fold'),
        ('D:\\K线预测\\templates', 'templates'),
        ('D:\\K线预测\\examples\\prediction_cn_markets_day.py', '.'),
        ('D:\\K线预测\\data_source.py', '.'),
    ],
    hiddenimports=['akshare.file_fold'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'matplotlib'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='股票K线预测',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
