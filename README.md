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
python scripts/collect_limitup_pool.py --date 2026-12-25
python scripts/weekly_review.py --end-date 2026-12-25
python -m pytest -q
```

`run_backtest.py` 读取已经冻结的 `config/scorecard.json`，写出 `reports/backtest_report.md`。`daily_screen.py` 在已收盘交易日筛选 0 到 3 只，并把当日信号写入 `data/paper_ledger.jsonl`。周末或节假日会给出 `is_trading_day: false`，不重复记账。涨停池和炸板池按日落在 `data/limitup_pool/`。`weekly_review.py` 只复盘最近 5 个交易日，不改情绪线 90、个股线 95 和离场纪律。

研究说明见 `docs/strategy_research.md`。
