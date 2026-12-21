# 全球广度规则（Global Breadth Rule）复刻版

复刻美银 Michael Hartnett 团队在《The Flow Show》中使用的全球广度规则，每个交易日自动更新，并把历次信号标在纳斯达克综合指数和纳斯达克100指数的走势图上。

**网页：** https://chaodu211-cell.github.io/Global-Breadth-Rule/

## 规则

- 市场范围：MSCI ACWI 的全部国家指数（目前 23 个发达市场加 24 个新兴市场，共 47 个），历史按当时的成分国计算。
- **买入信号**：超过 88% 的国家指数同时低于 50 日和 200 日均线。
- **卖出信号**：超过 88% 的国家指数同时高于两条均线。
- 发出信号后，读数要先回落到 80% 以下，才会记下一次信号。

美银没有公开计算细节。下面的设定是对照美银公布的读数选出来的：美元计价的价格指数，简单移动平均含当天收盘。网页上的“和美银公布的读数对得上吗”一节列出了逐条核对结果。

## 自动更新

`.github/workflows/update.yml` 在每周二到周六的 UTC 06:23 和 14:23 各运行一次，也可以在 Actions 页面手动运行。每次运行会：

1. 从 MSCI 官网接口下载各国指数的日收盘点位，从 Yahoo Finance 下载纳斯达克指数（失败时改用 FRED）。
2. 运行 `python gbr.py update`，重新生成 `data/*.json`。
3. 把有变化的数据提交到 `main`，然后发布 GitHub Pages。

原始点位只缓存在 Actions 里（`cache/`），不提交到仓库。

### GitHub Pages 设置

在 Settings → Pages → Build and deployment → Source 里，选下面任意一种都可以：

- **GitHub Actions**（推荐）：由工作流里的 deploy 任务发布。
- **Deploy from a branch**，分支选 `main`，目录选 `/ (root)`：每次数据提交后自动发布。

### 注意

- 仓库连续 60 天没有任何提交时，GitHub 会自动停用定时任务。本工作流每天都会提交数据，正常情况下不会触发；如果被停用，到 Actions 页面重新启用即可。
- 如果 MSCI 接口暂时无法访问，该指数沿用上一次缓存的数据，工作流不会失败。只有某个指数从来没有下载成功过，工作流才会报错。

## 本地运行

```bash
pip install -r requirements.txt
python gbr.py update          # 下载或增量更新数据，然后计算并导出
python gbr.py update --full   # 从 1997 年起重新下载全部数据
python gbr.py report          # 只用已缓存的数据计算
python -m http.server         # 然后打开 http://localhost:8000
```

## 文件

| 路径 | 内容 |
|---|---|
| `gbr.py` | 下载数据、计算读数和信号、导出网页数据 |
| `index.html` | 网页（d3 绘图，读取 `data/`） |
| `data/breadth.json` | 每日读数，附纳斯达克综合和纳斯达克100收盘点位 |
| `data/signals.json` | 历次信号，以及 ACWI 和两个纳斯达克指数在信号后 1 个月、4 个月的涨跌和 4 个月内最大跌幅 |
| `data/stats.json` | 信号后表现的汇总，按指数分组 |
| `data/countries.json` | 最新一天各市场相对两条均线的位置 |
| `data/validation.json` | 与美银公布读数的逐条核对 |
| `data/latest.json`、`data/meta.json` | 最新读数、数据日期、构建时间 |

仅供研究，不构成投资建议。复刻版读数和美银原版通常相差 1 到 3 个市场，信号日期可能差几个交易日。
