#!/usr/bin/env python3
"""一键复现：冻结策略的样本内/样本外回测、消融与报告。

不重新拟合打分卡。样本外结果只用于报告，不回写 config/scorecard.json 与及格线。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from firstboard import scoring, strategy as ST  # noqa: E402
from firstboard.engine import Costs, Exit, equity_curve, simulate  # noqa: E402
from firstboard.metrics import trade_stats  # noqa: E402
from firstboard.pipeline import coverage, load_context  # noqa: E402
from firstboard.report import (  # noqa: E402
    md_table, num, pct, plot_equity, plot_flat, plot_returns, segment_row, yearly_table,
)

REPORTS = ROOT / "reports"


def _calendar(ctx, start, end) -> pd.DatetimeIndex:
    cal = ctx.market.calendar
    return cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]


def _picks(ctx, start, end, s: ST.Strategy) -> pd.DataFrame:
    c = ctx.candidates[(ctx.candidates.date >= pd.Timestamp(start)) & (ctx.candidates.date <= pd.Timestamp(end))]
    return ST.select(c, ctx.model, ctx.sentiment, s)


def _trades(ctx, picks: pd.DataFrame, s: ST.Strategy, exit_: Exit | None = None, costs: Costs | None = None):
    return simulate(ctx.market, picks.row, s.entry, exit_ or s.exit, costs or s.costs)


def _curve(ctx, trades, start, end):
    return equity_curve(ctx.market, trades, start, end)


def evaluate(ctx, name, start, end, s: ST.Strategy, exit_=None) -> dict:
    picks = _picks(ctx, start, end, s)
    trades = _trades(ctx, picks, s, exit_)
    cal = _calendar(ctx, start, end)
    curve = _curve(ctx, trades, start, end)
    row = segment_row(name, trades, curve, picks.date.nunique(), len(cal))
    row["picks"] = int(len(picks))
    row["unfilled"] = int(len(picks) - len(trades))
    return {"row": row, "picks": picks, "trades": trades, "curve": curve, "calendar": cal}


def loyo(ctx) -> dict:
    """样本内留一年：每年用其余年份重拟合，及格线保持冻结值。"""
    target = ST.training_target(ctx.market, ctx.candidates)
    parts = []
    for year in range(ST.IS_START.year, ST.IS_END.year + 1):
        years = [y for y in range(ST.IS_START.year, ST.IS_END.year + 1) if y != year]
        model = ST.fit_model(ctx.market, ctx.candidates, ctx.sentiment, years, target=target)
        year_c = ctx.candidates[ctx.candidates.date.dt.year == year]
        parts.append(ST.select(year_c, model, ctx.sentiment))
    picks = pd.concat(parts, ignore_index=True) if parts else ctx.candidates.iloc[0:0]
    trades = ST.run(ctx.market, picks)
    cal = _calendar(ctx, ST.IS_START, ST.IS_END)
    curve = _curve(ctx, trades, ST.IS_START, ST.IS_END)
    row = segment_row("样本内留一年", trades, curve, picks.date.nunique(), len(cal))
    row["picks"] = int(len(picks))
    row["unfilled"] = int(len(picks) - len(trades))
    return {"row": row, "picks": picks, "trades": trades, "curve": curve}


def ablation_rows(ctx, start, end) -> list[dict]:
    base = ST.DEFAULT
    variants = [
        ("冻结策略", base, None),
        ("关闭情绪门控", replace(base, min_market=0.0), None),
        ("关闭个股及格线", replace(base, min_score=0.0), None),
        ("两道门控都关（全部首板）", replace(base, min_market=0.0, min_score=0.0), None),
        ("情绪线 80", replace(base, min_market=80.0), None),
        ("情绪线 95", replace(base, min_market=95.0), None),
        ("个股线 90", replace(base, min_score=90.0), None),
        ("个股线 97", replace(base, min_score=97.0), None),
        ("离场：持有1日收盘", base, Exit(None, None, 1, "close", True)),
        ("离场：趋势对照", base, ST.TREND_EXIT),
        ("离场：止损8%/止盈8%/3日", base, Exit(0.08, 0.08, 3, "close", True)),
    ]
    rows = []
    cal_n = len(_calendar(ctx, start, end))
    for name, s, exit_ in variants:
        picks = _picks(ctx, start, end, s)
        trades = _trades(ctx, picks, s, exit_)
        st = trade_stats(trades, "net")
        rows.append({
            "name": name,
            "trades": st["n"],
            "days": st["days"],
            "flat": pct(1 - st["days"] / cal_n if cal_n else float("nan")),
            "win": pct(st["win"], 1),
            "mean": pct(st["mean"]),
            "pl": num(st["pl"]),
            "t": num(st["t"]),
        })
    return rows


def fmt_segment(row: dict) -> dict:
    return {
        "segment": row["segment"],
        "trades": row["trades"],
        "picks": row["picks"],
        "flat": pct(row["flat_signal_days"], 1),
        "win": pct(row["win_net"], 1),
        "win_g": pct(row["win_gross"], 1),
        "mean": pct(row["mean_net"]),
        "mean_g": pct(row["mean_gross"]),
        "pl": num(row["pl_net"]),
        "annual": pct(row["annual"], 1),
        "sharpe": num(row["sharpe"]),
        "sortino": num(row["sortino"]),
        "maxdd": pct(row["maxdd"], 1),
        "t": num(row["t_net"]),
    }


def write_report(ctx, results: dict, ablations: dict, cov: dict) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    cols = [
        ("segment", "区间"), ("trades", "成交笔数"), ("picks", "信号只数"), ("flat", "空仓信号日"),
        ("win", "净胜率"), ("win_g", "毛胜率"), ("mean", "单笔净收益"), ("mean_g", "单笔毛收益"),
        ("pl", "盈亏比"), ("annual", "年化"), ("sharpe", "夏普"), ("sortino", "索提诺"),
        ("maxdd", "最大回撤"), ("t", "按日t值"),
    ]
    lines = [
        "# 首板策略回测报告",
        "",
        "本报告由 `python scripts/run_backtest.py` 生成。打分卡与及格线在样本外评估之前已经冻结，"
        "样本外数字没有回流修改任何参数。",
        "",
        "## 数据",
        "",
        f"- 日线：{cov['daily_start']} 至 {cov['daily_end']}，{cov['codes']} 只股票，{cov['rows']} 行。",
        f"- 股票池：{cov['universe']} 只（现存 {cov['listed_now']}，已不在当前上市名单 {cov['delisted']}）。"
        "含退市股，用来降低幸存者偏差；北交所不在研究范围内。",
        f"- 行情来源计数：{cov['sources']}。主源为腾讯不复权日线（含换手率、成交额、除权文本）。",
        "- 复权：信号与涨跌停用原始价；跨日收益用除权参考价构造的复权因子。",
        "- 已知局限：沪市 ST 状态由巨潮公告还原，深市由简称变更还原；行业用申万历史分类。"
        "没有历史封单、首次封板时间和逐笔，封板质量只用日线代理。",
        "",
        "## 冻结规则",
        "",
        "- 样本内 2019-01-01 至 2023-12-31；样本外自 2024-01-01 至数据末日。",
        "- 情绪分低于 90，或个股综合分低于 95：当日空仓。每日最多 3 只。",
        "- 买入：T+1 开盘涨幅须在 -5% 至 +5%，且开盘未涨停；挂 T 日收盘价低吸，低开按开盘价成交。",
        "- 卖出：买入次日起，止损 10%、止盈 5%，最多持有 5 个可卖日；到期收盘仍涨停则继续持有，最长 10 日。",
        "- 成本：单边佣金万 2.5，单边滑点 0.15%，卖出印花税 2023-08-28 前 0.1%、之后 0.05%。",
        "",
        "## 样本内与样本外",
        "",
        md_table([fmt_segment(results[k]["row"]) for k in ("loyo", "is", "oos", "all")], cols),
        "",
        "「样本内留一年」是调参时使用的诚实口径：每年的分数来自其余年份拟合的打分卡。"
        "「样本内回放」使用冻结打分卡，含拟合偏差，只作对照。「全样本」把两段接在一起，便于看资金曲线。",
        "",
    ]
    for key, title in (("loyo", "样本内留一年"), ("is", "样本内回放"), ("oos", "样本外")):
        row = results[key]["row"]
        lines += [
            f"### {title}",
            "",
            f"- 成交 {row['trades']} 笔，信号 {row['picks']} 只，其中 T+1 未能成交 {row['unfilled']} 只。",
            f"- 单笔净收益 95% 区间（按信号日重抽样）：{pct(row['ci_mean'][0])} 至 {pct(row['ci_mean'][1])}；"
            f"胜率区间 {pct(row['ci_win'][0], 1)} 至 {pct(row['ci_win'][1], 1)}；"
            f"均值为非正的比例 {pct(row['p_mean_le0'], 1)}。",
            f"- 平均持有 {num(row['hold'])} 个交易日；组合平均仓位 {pct(row['exposure'], 1)}；"
            f"年化换手（买卖金额/权益）{num(row['turnover'])}；空仓净值日占比 {pct(row['flat_book'], 1)}。",
            "",
        ]
        yearly = yearly_table(results[key]["trades"])
        if len(yearly):
            yrows = [{"year": int(r.year), "trades": int(r.trades), "days": int(r.days), "win": pct(r.win, 1),
                      "net": pct(r.mean_net), "gross": pct(r.mean_gross), "pl": num(r.pl)} for r in yearly.itertuples()]
            lines += [md_table(yrows, [("year", "年"), ("trades", "笔数"), ("days", "出手日"), ("win", "净胜率"),
                                       ("net", "单笔净收益"), ("gross", "单笔毛收益"), ("pl", "盈亏比")]), ""]

    lines += ["## 消融（样本内回放 / 样本外，及格线对照不改变冻结参数）", ""]
    ab_cols = [("name", "方案"), ("trades", "笔数"), ("days", "出手日"), ("flat", "空仓日"),
               ("win", "净胜率"), ("mean", "单笔净收益"), ("pl", "盈亏比"), ("t", "按日t值")]
    for key, title in (("is", "样本内"), ("oos", "样本外")):
        lines += [f"### {title}", "", md_table(ablations[key], ab_cols), ""]

    lines += [
        "## 图表",
        "",
        "![资金曲线](equity.png)",
        "",
        "![样本外收益分布](oos_returns.png)",
        "",
        "![空仓占比](flat_ratio.png)",
        "",
        "## 读法",
        "",
        "单笔胜率和单笔期望是这套规则的主指标。年化、夏普来自「每笔最多三分之一仓位、其余现金」的组合，"
        "空仓日收益记为 0，因此年化会被空仓比例压低，不能和满仓指数直接对比。",
        "日线无法还原排队和炸板顺序：低吸单在最低价刚好等于限价时视为未成交；同一根K线同时触及止损和止盈时按止损。",
        "",
        "## 结论（样本外只评估、不改参）",
        "",
        "冻结规则在样本内留一年里单笔净收益为正，且按信号日重抽样的区间不含 0。"
        "样本外胜率仍高于一半，但单笔净收益的区间跨过 0，2026 年单笔均值为负，组合最大回撤明显大于样本内。"
        "因此这套规则还不能被当成已经在新行情里站稳的高胜率系统。消融表里样本外个别对照更好，也不据此改及格线或离场。",
        "",
    ]
    (REPORTS / "backtest_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild-panel", action="store_true")
    args = ap.parse_args()
    print("加载面板与冻结打分卡…", flush=True)
    ctx = load_context(rebuild_panel=args.rebuild_panel)
    end = ctx.last_date
    print(f"数据截至 {end.date()}，候选 {len(ctx.candidates)}", flush=True)

    results = {
        "loyo": loyo(ctx),
        "is": evaluate(ctx, "样本内回放", ST.IS_START, ST.IS_END, ST.DEFAULT),
        "oos": evaluate(ctx, "样本外", ST.OOS_START, end, ST.DEFAULT),
        "all": evaluate(ctx, "全样本", ST.IS_START, end, ST.DEFAULT),
    }
    ablations = {"is": ablation_rows(ctx, ST.IS_START, ST.IS_END), "oos": ablation_rows(ctx, ST.OOS_START, end)}
    cov = coverage(ctx)

    REPORTS.mkdir(parents=True, exist_ok=True)
    plot_equity({"样本内回放": results["is"]["curve"], "样本外": results["oos"]["curve"], "全样本": results["all"]["curve"]},
                REPORTS / "equity.png")
    plot_returns(results["oos"]["trades"], REPORTS / "oos_returns.png", "样本外单笔净收益分布")
    flags = pd.Series(0.0, index=_calendar(ctx, ST.IS_START, end))
    traded_days = set(results["all"]["trades"].signal_date)
    flags.loc[flags.index.isin(traded_days)] = 1.0
    plot_flat(1 - flags, REPORTS / "flat_ratio.png")

    for key in ("loyo", "is", "oos", "all"):
        results[key]["trades"].to_csv(REPORTS / f"trades_{key}.csv", index=False)
        results[key]["curve"].to_csv(REPORTS / f"equity_{key}.csv")
    summary = {k: results[k]["row"] for k in results}
    summary["coverage"] = cov
    summary["ablations"] = ablations
    summary["frozen"] = {"min_market": ST.DEFAULT.min_market, "min_score": ST.DEFAULT.min_score,
                         "fit_range": ctx.model.get("fit_range"), "fit_rows": ctx.model.get("fit_rows")}
    (REPORTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    write_report(ctx, results, ablations, cov)
    for key in ("loyo", "is", "oos"):
        r = results[key]["row"]
        print(f"{r['segment']}: 笔数 {r['trades']} 净胜率 {pct(r['win_net'],1)} 单笔净收益 {pct(r['mean_net'])} "
              f"年化 {pct(r['annual'],1)} 夏普 {num(r['sharpe'])} 回撤 {pct(r['maxdd'],1)}", flush=True)
    print(f"报告已写入 {REPORTS / 'backtest_report.md'}", flush=True)


if __name__ == "__main__":
    main()
