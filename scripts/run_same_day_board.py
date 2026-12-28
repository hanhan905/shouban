#!/usr/bin/env python3
"""首板当天打板对照实验。样本内选参并冻结后，才评估样本外。不改冻结策略。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from firstboard import board_buy as BB  # noqa: E402
from firstboard import scoring, strategy as ST  # noqa: E402
from firstboard.engine import Exit, equity_curve  # noqa: E402
from firstboard.metrics import bootstrap_ci, curve_stats, trade_stats  # noqa: E402
from firstboard.pipeline import load_context  # noqa: E402
from firstboard.sentiment import build_sentiment  # noqa: E402
from firstboard import store  # noqa: E402

OUT = ROOT / "reports"
CONFIG = ROOT / "config" / "same_day_board.json"

EXITS = [
    Exit(stop=0.05, take=0.05, max_hold=1, at="close", ride_limit=False),
    Exit(stop=0.08, take=0.05, max_hold=2, at="close", ride_limit=True),
    Exit(stop=0.10, take=0.05, max_hold=3, at="close", ride_limit=True),
    Exit(stop=0.10, take=0.08, max_hold=3, at="close", ride_limit=True),
    Exit(stop=0.08, take=None, max_hold=2, at="close", ride_limit=True),
]
MARKET_GRID = [40, 50, 60, 70, 80, 90]
SCORE_GRID = [60, 70, 80, 85, 90, 95]


def _years():
    return range(2019, 2024)


def fit_loyo(train_rows, targets, sentiment, calendar):
    models = {}
    scored_parts = []
    for year in _years():
        years = [y for y in _years() if y != year]
        mask = train_rows.date.dt.year.isin(years)
        mask &= BB.year_tail_mask(train_rows.date, calendar, years)
        y = targets.loc[train_rows.index]
        model = scoring.fit(train_rows[mask], y[mask], BB.prev_sentiment(sentiment), features=BB.FEATURES)
        models[year] = model
        part = train_rows[train_rows.date.dt.year == year]
        # 观察名单来自当年全部开盘合格股票，不只是触板样本
        scored_parts.append(year)
        models[year] = model
    return models


def evaluate(market, watch, rule, start, end, fill="touch", with_ci=True):
    trades = BB.simulate_watchlist(market, watch, rule, fill=fill)
    if trades.empty:
        trades = pd.DataFrame(columns=["signal_date", "net", "gross", "hold_days", "broke", "sealed", "code"])
    cal = market.calendar[(market.calendar >= pd.Timestamp(start)) & (market.calendar <= pd.Timestamp(end))]
    curve = equity_curve(market, trades, start, end) if len(trades) else pd.DataFrame(
        {"nav": 1.0, "exposure": 0.0, "turnover": 0.0}, index=cal
    )
    stats = trade_stats(trades) if len(trades) else trade_stats(trades)
    ci = bootstrap_ci(trades) if with_ci and len(trades) else {"win": (np.nan, np.nan), "mean": (np.nan, np.nan), "p_mean_le0": np.nan}
    curve_s = curve_stats(curve) if len(curve) else {}
    signal_days = watch.date.nunique() if len(watch) else 0
    broke = trades[trades.broke] if len(trades) and "broke" in trades else trades.iloc[0:0]
    yearly = []
    if len(trades):
        for year, g in trades.groupby(trades.signal_date.dt.year):
            yearly.append({
                "year": int(year),
                "n": int(len(g)),
                "win": float((g.net > 0).mean()),
                "mean_net": float(g.net.mean()),
                "broke_share": float(g.broke.mean()) if "broke" in g else None,
            })
    return {
        "trades": trades,
        "curve": curve,
        "n": int(len(trades)),
        "signal_days": int(signal_days),
        "calendar_days": int(len(cal)),
        "flat_signal_days": None if len(cal) == 0 else 1 - signal_days / len(cal),
        "win": stats.get("win"),
        "mean_net": stats.get("mean"),
        "mean_gross": float(trades.gross.mean()) if len(trades) else np.nan,
        "pl": stats.get("pl"),
        "annual": curve_s.get("annual"),
        "sharpe": curve_s.get("sharpe"),
        "sortino": curve_s.get("sortino"),
        "maxdd": curve_s.get("maxdd"),
        "turnover": curve_s.get("turnover"),
        "flat_book": curve_s.get("flat_days"),
        "ci_mean": ci.get("mean"),
        "ci_win": ci.get("win"),
        "p_mean_le0": ci.get("p_mean_le0"),
        "broke_share": float(trades.broke.mean()) if len(trades) else np.nan,
        "broke_mean_net": float(broke.net.mean()) if len(broke) else np.nan,
        "sealed_mean_net": float(trades.loc[trades.sealed, "net"].mean()) if len(trades) and trades.sealed.any() else np.nan,
        "yearly": yearly,
    }


def frozen_eval(ctx, start, end):
    c = ctx.candidates[(ctx.candidates.date >= pd.Timestamp(start)) & (ctx.candidates.date <= pd.Timestamp(end))]
    picks = ST.select(c, ctx.model, ctx.sentiment)
    trades = ST.run(ctx.market, picks) if len(picks) else pd.DataFrame()
    cal = ctx.market.calendar[(ctx.market.calendar >= pd.Timestamp(start)) & (ctx.market.calendar <= pd.Timestamp(end))]
    curve = equity_curve(ctx.market, trades, start, end) if len(trades) else pd.DataFrame(
        {"nav": [1.0], "exposure": [0.0], "turnover": [0.0]}, index=cal[:1]
    )
    stats = trade_stats(trades) if len(trades) else {}
    ci = bootstrap_ci(trades) if len(trades) else {}
    cs = curve_stats(curve) if len(trades) else {}
    yearly = []
    if len(trades):
        for year, g in trades.groupby(trades.signal_date.dt.year):
            yearly.append({"year": int(year), "n": int(len(g)), "win": float((g.net > 0).mean()), "mean_net": float(g.net.mean())})
    return {
        "n": int(len(trades)),
        "picks": int(len(picks)),
        "signal_days": int(picks.date.nunique()) if len(picks) else 0,
        "calendar_days": int(len(cal)),
        "flat_signal_days": 1 - (picks.date.nunique() / len(cal) if len(cal) else 0),
        "win": stats.get("win"),
        "mean_net": stats.get("mean"),
        "mean_gross": float(trades.gross.mean()) if len(trades) else np.nan,
        "pl": stats.get("pl"),
        "annual": cs.get("annual"),
        "sharpe": cs.get("sharpe"),
        "sortino": cs.get("sortino"),
        "maxdd": cs.get("maxdd"),
        "turnover": cs.get("turnover"),
        "flat_book": cs.get("flat_days"),
        "ci_mean": ci.get("mean"),
        "ci_win": ci.get("win"),
        "yearly": yearly,
        "trades": trades,
    }


def cheat_upper(universe, market, exit_, start, end):
    """不可执行：收盘后才知道谁封住，再按当日收盘涨幅从封住首板里挑最多 3 只，并假设涨停价买到。"""
    day = universe[(universe.date >= pd.Timestamp(start)) & (universe.date <= pd.Timestamp(end)) & universe.is_up & universe.buyable_touch].copy()
    day["cheat_rank"] = day.close / day.preclose - 1
    picks = day.sort_values(["date", "cheat_rank", "code"], ascending=[True, False, True]).groupby("date").head(3)
    rule = BB.BoardRule(0, 0, exit_)
    # 直接把这些收盘后选出的股票当作已决定买入
    picks = picks.copy()
    picks["buyable_touch"] = True
    return evaluate(market, picks, rule, start, end, fill="touch")


def pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2%}"


def num(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def row(name, s):
    ci = s.get("ci_mean") or (np.nan, np.nan)
    return (
        f"| {name} | {s['n']} | {pct(s['flat_signal_days'])} | {pct(s['win'])} | {pct(s['mean_net'])} | "
        f"{pct(s['mean_gross'])} | {num(s['pl'])} | {pct(s['annual'])} | {num(s['sharpe'])} | {num(s['sortino'])} | "
        f"{pct(s['maxdd'])} | {num(s['turnover'])} | {pct(ci[0])} 至 {pct(ci[1])} |"
    )


def main():
    print("加载面板", flush=True)
    ctx = load_context()
    sentiment = ctx.sentiment
    calendar = ctx.market.calendar
    dates = calendar[(calendar >= BB.IS_START) & (calendar <= BB.OOS_END)]
    print("构建开盘观察宇宙", flush=True)
    universe = BB.open_universe(ctx.panel, sentiment, dates)
    print(f"开盘合格 {len(universe)}，其中可买触板 {int(universe.buyable_touch.sum())}", flush=True)
    train = BB.touched_training_rows(universe)
    train = train[train.date <= BB.IS_END]

    # 先用一个中性离场生成各离场规则下的训练标签，再留一年打分
    chosen = None
    search_rows = []
    is_universe = universe[universe.date <= BB.IS_END]
    for exit_ in EXITS:
        print(f"离场 {exit_}", flush=True)
        target = BB.trade_target(ctx.market, train.row, exit_)
        models = {}
        scored_years = []
        for year in _years():
            years = [y for y in _years() if y != year]
            mask = train.date.dt.year.isin(years) & BB.year_tail_mask(train.date, calendar, years)
            model = scoring.fit(train[mask], target[mask], BB.prev_sentiment(sentiment), features=BB.FEATURES)
            models[year] = model
            part = is_universe[is_universe.date.dt.year == year].copy()
            scored = BB.score_frame(model, part)
            scored["market_score"] = scored.date.map(BB.market_scores(model, sentiment))
            scored_years.append(scored)
        scored_is = pd.concat(scored_years, ignore_index=True)
        for min_market in MARKET_GRID:
            for min_score in SCORE_GRID:
                rule = BB.BoardRule(min_market, min_score, exit_)
                ok = (scored_is.market_score >= min_market) & (scored_is.score >= min_score)
                watch = scored_is[ok].sort_values(["date", "raw", "code"], ascending=[True, False, True]).groupby("date").head(3)
                ev = evaluate(ctx.market, watch, rule, BB.IS_START, BB.IS_END, with_ci=False)
                rec = {
                    "exit": exit_.__dict__,
                    "min_market": min_market,
                    "min_score": min_score,
                    "n": ev["n"],
                    "win": ev["win"],
                    "mean_net": ev["mean_net"],
                }
                search_rows.append(rec)
                eligible = ev["n"] >= 80 and ev["win"] == ev["win"] and ev["win"] >= 0.50 and ev["mean_net"] == ev["mean_net"]
                if eligible and (chosen is None or ev["mean_net"] > chosen["mean_net"] or (
                    ev["mean_net"] == chosen["mean_net"] and ev["win"] > chosen["win"]
                )):
                    chosen = {**rec, "rule": rule, "models": models, "ev": ev, "scored_is": scored_is}
        print(f"  当前最优 {None if chosen is None else (chosen['min_market'], chosen['min_score'], chosen['mean_net'], chosen['n'])}", flush=True)

    if chosen is None:
        raise SystemExit("样本内没有同时满足至少 80 笔且净胜率不低于 50% 的参数")

    # 冻结：用全部样本内触板样本重拟合最终打分卡，及格线沿用留一年选出的值
    final_target = BB.trade_target(ctx.market, train.row, chosen["rule"].exit)
    fit_mask = BB.year_tail_mask(train.date, calendar, list(_years()))
    final_model = scoring.fit(train[fit_mask], final_target[fit_mask], BB.prev_sentiment(sentiment), features=BB.FEATURES)
    freeze = {
        "min_market": chosen["min_market"],
        "min_score": chosen["min_score"],
        "exit": chosen["rule"].exit.__dict__,
        "top_k": 3,
        "fill_main": "触板即按涨停价成交",
        "selection": "开盘用 T-1 与开盘价打分，每日最多 3 只观察名单；名单内触板才买，不事后替换",
        "objective": "样本内留一年：净胜率>=50% 且成交>=80 笔时，最大化单笔净收益",
        "is_loyo": {k: chosen[k] for k in ("n", "win", "mean_net", "min_market", "min_score")},
        "model": final_model,
        "frozen_before_oos": True,
    }
    CONFIG.write_text(json.dumps(freeze, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已冻结", CONFIG, flush=True)

    rule = chosen["rule"]
    # 样本外只用冻结模型和冻结及格线
    oos_u = universe[(universe.date >= BB.OOS_START) & (universe.date <= BB.OOS_END)]
    oos_scored = BB.score_frame(final_model, oos_u)
    oos_scored["market_score"] = oos_scored.date.map(BB.market_scores(final_model, sentiment))
    ok = (oos_scored.market_score >= rule.min_market) & (oos_scored.score >= rule.min_score)
    oos_watch = oos_scored[ok].sort_values(["date", "raw", "code"], ascending=[True, False, True]).groupby("date").head(3)

    is_watch = chosen["scored_is"]
    ok_is = (is_watch.market_score >= rule.min_market) & (is_watch.score >= rule.min_score)
    is_watch = is_watch[ok_is].sort_values(["date", "raw", "code"], ascending=[True, False, True]).groupby("date").head(3)
    chosen["ev"] = evaluate(ctx.market, is_watch, rule, BB.IS_START, BB.IS_END, with_ci=True)

    results = {
        "board_loyo": chosen["ev"],
        "board_oos": evaluate(ctx.market, oos_watch, rule, BB.OOS_START, BB.OOS_END, "touch"),
        "board_oos_adverse": evaluate(ctx.market, oos_watch, rule, BB.OOS_START, BB.OOS_END, "adverse"),
        "board_is_adverse": evaluate(ctx.market, is_watch, rule, BB.IS_START, BB.IS_END, "adverse"),
        "cheat_oos": cheat_upper(universe, ctx.market, rule.exit, BB.OOS_START, BB.OOS_END),
        "frozen_is": frozen_eval(ctx, BB.IS_START, BB.IS_END),
        "frozen_oos": frozen_eval(ctx, BB.OOS_START, BB.OOS_END),
    }

    def slim(s):
        return {k: v for k, v in s.items() if k not in ("trades", "curve", "scored_is", "models", "rule")}

    payload = {
        "freeze": {k: freeze[k] for k in freeze if k != "model"},
        "search_best": {k: chosen[k] for k in ("min_market", "min_score", "n", "win", "mean_net", "exit")},
        "results": {k: slim(v) for k, v in results.items()},
    }
    (OUT / "same_day_board_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    lines = [
        "# 首板当天打板对照实验",
        "",
        "本报告只做研究回测，不接实盘。现有冻结策略的打分卡、90/95 及格线和 T+1 低吸规则没有改动。",
        "",
        "## 可执行口径",
        "",
        "每天开盘后，用 T-1 及以前的行情、行业热度和情绪，加上 T 日开盘价，给昨日未涨停、开盘未封死的股票打分。",
        "情绪分或个股分不到冻结及格线时，当天观察名单为空。否则按分数取最多 3 只，代码并列时按代码排序。",
        "盘中只有名单内的股票触及涨停才买入，买价为涨停价。开盘已经涨停的一字板不买。名单外即使后来触板也不补。",
        "这样不会用到 T 日收盘、全天换手、当日最低价、当日收盘情绪或当日板块收盘数据，也不会从全天触板名单里事后挑最高分。",
        "",
        "## 冻结参数",
        "",
        f"样本内留一年选出：情绪及格线 {rule.min_market:.0f}，个股及格线 {rule.min_score:.0f}。",
        f"卖出：止损 {rule.exit.stop:.0%}，止盈 {rule.exit.take if rule.exit.take is None else format(rule.exit.take, '.0%')}，"
        f"最多持有 {rule.exit.max_hold} 个可卖日，到期仍涨停则继续持有：{rule.exit.ride_limit}。",
        "买入当日不能卖。佣金万分之 2.5，滑点千分之 1.5，印花税按 2023-08-28 前后分别为千分之一和万分之五。单笔最多三分之一仓位。",
        "",
        "选参目标事先固定：留一年结果里，成交不少于 80 笔且净胜率不低于 50% 时，取单笔净收益最高的一组。样本外不再改参。",
        "",
        "## 对比",
        "",
        "| 方案 | 成交笔数 | 空仓信号日 | 净胜率 | 单笔净收益 | 单笔毛收益 | 盈亏比 | 年化 | 夏普 | 索提诺 | 最大回撤 | 换手 | 净收益95%区间 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        row("冻结策略 样本内回放", results["frozen_is"]),
        row("打板 样本内留一年", results["board_loyo"]),
        row("打板 样本内留一年 保守成交", results["board_is_adverse"]),
        row("冻结策略 样本外", results["frozen_oos"]),
        row("打板 样本外 触板即成交", results["board_oos"]),
        row("打板 样本外 保守成交", results["board_oos_adverse"]),
        row("不可执行上界 样本外", results["cheat_oos"]),
        "",
        "空仓信号日 = 1 - 有观察名单或有选股的交易日 / 区间交易日。",
        "保守成交假设：炸板全部按涨停价成交；收盘仍封住的板，用代码和日期的稳定哈希只保留约 40%。这是逆向选择的近似，不是真实排队数据。",
        "不可执行上界：收盘后才从当日封住的首板里按收盘涨幅取最多 3 只，并假设涨停价买到。它使用了收盘信息，不能作为策略。",
        "",
        "## 打板成交中的炸板",
        "",
        f"样本内留一年：炸板占比 {pct(results['board_loyo']['broke_share'])}，炸板单笔净收益 {pct(results['board_loyo']['broke_mean_net'])}，收盘封住单笔净收益 {pct(results['board_loyo']['sealed_mean_net'])}。",
        f"样本外触板即成交：炸板占比 {pct(results['board_oos']['broke_share'])}，炸板单笔净收益 {pct(results['board_oos']['broke_mean_net'])}，收盘封住单笔净收益 {pct(results['board_oos']['sealed_mean_net'])}。",
        f"样本外保守成交：炸板占比 {pct(results['board_oos_adverse']['broke_share'])}，炸板单笔净收益 {pct(results['board_oos_adverse']['broke_mean_net'])}。",
        "",
        "## 分年",
        "",
    ]
    for title, key in (("打板样本内留一年", "board_loyo"), ("打板样本外", "board_oos"), ("冻结策略样本外", "frozen_oos")):
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| 年 | 笔数 | 净胜率 | 单笔净收益 |")
        lines.append("| --- | ---: | ---: | ---: |")
        for y in results[key]["yearly"]:
            lines.append(f"| {y['year']} | {y['n']} | {pct(y['win'])} | {pct(y['mean_net'])} |")
        lines.append("")
    oos = results["board_oos"]
    fr = results["frozen_oos"]
    better = (
        oos["mean_net"] == oos["mean_net"] and fr["mean_net"] == fr["mean_net"]
        and oos["mean_net"] > fr["mean_net"] and oos["win"] >= fr["win"]
    )
    lines += [
        "## 结论",
        "",
        ("样本外里，打板的单笔净收益和净胜率都高于冻结策略，可以继续作为候选，但仍受日线无法模拟排队的限制。"
         if better else
         "样本外里，当天打板没有同时在单笔净收益和净胜率上超过现有冻结的 T+1 低吸策略，不值得替代。"),
        "",
        "## 局限",
        "",
        "- 日线不知道触板时刻和排队位置。主结果假设观察名单内一旦触板就能按涨停价买到，偏乐观。",
        "- 保守成交用哈希近似好板更难买到，不能代替逐笔委托。",
        "- 开盘观察名单最多 3 只，名单内股票当天可能根本不触板，因此出手次数受名单命中率限制。",
        "- 样本外截止 2026-12-25，与原冻结评估区间一致。",
        "",
    ]
    (OUT / "same_day_board_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("报告已写", OUT / "same_day_board_report.md", flush=True)


if __name__ == "__main__":
    main()
