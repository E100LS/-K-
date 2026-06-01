# 股票 K 线预测

基于历史统计概率的 A 股 K 线预测工具。

## 功能特点

- ✅ 支持 A 股股票代码查询与预测
- ✅ 显示历史 K 线 + 预测 K 线
- ✅ 红色 K 线=涨，绿色 K 线=跌
- ✅ 虚线左侧=历史数据，右侧=预测数据
- ✅ 支持均线 (MA) 和布林线 (BOLL) 指标
- ✅ 基于历史统计概率，非 ML 随机采样

## 快速开始

### 方法 1：直接运行 EXE（推荐）

双击 `KronosWeb.exe`，浏览器自动打开预测界面。

### 方法 2：Python 运行

```bash
pip install -r requirements.txt
python web_app.py
```

然后访问 http://127.0.0.1:5000

## 使用方法

1. 在输入框输入 A 股股票代码（如 `600000`、`000001`）
2. 点击"预测"按钮
3. 查看历史 K 线与预测 K 线对比图
4. 点击底部按钮可显示/隐藏指标

## 注意事项

- 需要联网（从腾讯/新浪获取实时行情数据）
- 预测仅供参考，不构成投资建议
- 首次运行可能需要几十秒初始化

## 文件说明

| 文件 | 说明 |
|------|------|
| `web_app.py` | Flask Web 应用主程序 |
| `data_source.py` | 从腾讯/新浪获取股票数据 |
| `requirements.txt` | Python 依赖列表 |
| `templates/index.html` | 前端页面（ECharts 图表） |
| `KronosWeb.spec` | PyInstaller 打包配置 |
| `launcher.py` | 启动器 |

## 重新打包 EXE

```bash
pip install pyinstaller
pyinstaller --noconfirm 股票K线预测.spec
```

打包后的 EXE 在 `dist/` 目录。

## 许可证

MIT License
