# A 股首板高胜率研究与每日筛选

面向沪深 A 股的首板研究工具：历史回测、空仓门控，以及每日 0 到 3 只的命令行筛选。不构成投资建议。

## 安装

```bash
pip install -r requirements.txt
```

## 数据

```bash
python scripts/fetch_data.py            # 首次全量
python scripts/fetch_data.py --update   # 补到最近已收盘交易日
```

主行情源是腾讯不复权日线。腾讯失败时降级到新浪。股票名单来自新浪，行业来自申万历史分类，深市 ST 来自简称变更，沪市 ST 来自巨潮公告。缓存写在 `data/cache/`，不入库。

## 回测与每日筛选

```bash
python scripts/run_backtest.py
python scripts/daily_screen.py
python scripts/daily_screen.py --date 2026-12-25 --no-update
python -m pytest -q
```

`run_backtest.py` 读取已经冻结的 `config/scorecard.json`，写出 `reports/backtest_report.md`。`daily_screen.py` 默认使用最近一个已收盘交易日；情绪分或个股分不到及格线时输出「今日空仓」。

研究说明见 `docs/strategy_research.md`。
