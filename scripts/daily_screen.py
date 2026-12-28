#!/usr/bin/env python3
"""每日选股、盘口落盘、纸面记账，并输出可推送的中文简报。

  python scripts/daily_screen.py
  python scripts/daily_screen.py --date 2026-12-25 --no-update
  python scripts/daily_screen.py --run-date 2026-12-27 --no-update
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from firstboard import paper, pools, scoring, sources, store, strategy as ST  # noqa: E402
from firstboard.pipeline import load_context  # noqa: E402

DISCIPLINE = {
    "signal": "信号在 T 日收盘后计算，T 日不能买入。",
    "buy": "T+1 开盘涨幅须在 -5% 至 +5%，且开盘价未到涨停；否则放弃。挂 T 日收盘价低吸，若低开则按开盘价成交；全天最低价未低于该限价则放弃。",
    "sell": "买入当日不能卖。次日起止损 10%、止盈 5%；同一天两者都触及时按止损。最多持有 5 个可卖交易日，到期收盘仍涨停则继续持有，最长 10 日。跌停无法卖出时顺延。",
    "size": "单只不超过当时权益的三分之一；当日无标的则空仓，不递补。",
}


def market_snapshot(sentiment: pd.DataFrame, date: pd.Timestamp) -> dict:
    row = sentiment.loc[date]
    keys = ["n_up", "n_broke", "n_down", "max_board", "promote_rate", "broke_rate",
            "up_premium_close", "first_intraday", "adv_ratio", "amount_ratio", "sh_bias20", "zz1000_ret"]
    out = {}
    for k in keys:
        v = row.get(k)
        out[k] = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    return out


def explain(model: dict, cand: pd.Series) -> list[dict]:
    parts = scoring.contributions(model, cand.to_frame().T).iloc[0]
    items = []
    for feat, value in parts.items():
        items.append({
            "factor": feat,
            "label": scoring.LABELS.get(feat, feat),
            "value": None if pd.isna(cand.get(feat)) else float(cand.get(feat)),
            "contribution": round(float(value), 3),
        })
    items.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    return items


def screen(ctx, date: pd.Timestamp) -> dict:
    day = ctx.candidates[ctx.candidates.date == date].copy()
    mscore = float(scoring.market_score(ctx.model, ctx.sentiment).get(date, np.nan))
    if len(day):
        scored = day.join(scoring.score(ctx.model, day))
        scored["market_score"] = mscore
    else:
        scored = day
    best = float(scored.score.max()) if len(scored) else None
    picks = ST.select(day, ctx.model, ctx.sentiment) if len(day) else day
    reasons = ST.reasons_for_cash(mscore, len(day), best)
    if len(picks) == 0 and not reasons:
        reasons = ["没有股票同时满足情绪及格线与个股及格线"]
    names = ctx.universe.drop_duplicates("code").set_index("code").name
    chosen = []
    for rec in picks.itertuples():
        cand = scored.loc[rec.Index] if rec.Index in scored.index else scored[scored.code == rec.code].iloc[0]
        chosen.append({
            "code": rec.code,
            "name": str(names.get(rec.code, "")),
            "score": float(cand.score),
            "row": int(cand.row),
            "groups": {g: round(float(cand[g]), 3) for g in scoring.GROUPS},
            "close": float(cand.close),
            "limit_price_ref": float(cand.close),
            "turnover": None if pd.isna(cand.turnover) else float(cand.turnover),
            "float_cap_yi": None if pd.isna(cand.float_cap) else round(float(cand.float_cap) / 1e8, 2),
            "industry_sw2": str(cand.sw2),
            "top_factors": explain(ctx.model, cand)[:8],
        })
    watch = []
    if len(scored):
        near = scored.sort_values(["score", "code"], ascending=[False, True]).head(5)
        for rec in near.itertuples():
            watch.append({"code": rec.code, "name": str(names.get(rec.code, "")), "score": float(rec.score)})
    return {
        "date": str(date.date()),
        "market_score": None if np.isnan(mscore) else round(mscore, 1),
        "market_gate": ST.DEFAULT.min_market,
        "score_gate": ST.DEFAULT.min_score,
        "candidates": int(len(day)),
        "best_score": None if best is None else round(best, 1),
        "action": "空仓" if not chosen else "出手",
        "cash_reasons": reasons if not chosen else [],
        "picks": chosen,
        "watch_only": watch,
        "discipline": DISCIPLINE,
        "market": market_snapshot(ctx.sentiment, date),
    }


def render_brief(result: dict) -> str:
    session = result["session"]
    lines = [f"# 首板日报 {session['run_date']}", ""]
    if not session["is_trading_day"] or not session["can_book"]:
        lines += [
            f"is_trading_day: {str(session['is_trading_day']).lower()}",
            session.get("reason") or "今日不记账。",
            "",
        ]
        if result.get("last_signal_date"):
            lines.append(f"最近已收盘交易日是 {result['last_signal_date']}，本次没有重复记账。")
            lines.append("")
    screen = result.get("screen")
    if screen:
        m = screen["market"]
        lines += [
            f"## {screen['date']} 结论",
            "",
            f"情绪分 {screen['market_score']}（及格线 {screen['market_gate']:.0f}）。"
            f"涨停 {m['n_up']:.0f} 家，炸板 {m['n_broke']:.0f} 家，跌停 {m['n_down']:.0f} 家，最高 {m['max_board']:.0f} 板。",
            f"通过硬过滤的首板 {screen['candidates']} 只，最高综合分 {screen['best_score']}（及格线 {screen['score_gate']:.0f}）。",
            "",
        ]
        if screen["action"] == "空仓":
            lines += ["今日空仓。", ""]
            lines += [f"- {r}" for r in screen["cash_reasons"]]
        else:
            lines.append(f"出手 {len(screen['picks'])} 只。")
            lines.append("")
            for i, p in enumerate(screen["picks"], 1):
                lines.append(f"{i}. {p['code']} {p['name']} 综合分 {p['score']:.1f}，收盘 {p['close']:.2f}")
                lines.append("分组：" + "，".join(f"{k} {v:+.2f}" for k, v in p["groups"].items()))
        lines += ["", "## 买入与风控", ""]
        lines += [f"- {v}" for v in screen["discipline"].values()]
    lines += ["", "## 纸面跟踪", ""]
    recent = result.get("paper_recent") or []
    if not recent:
        lines.append("账本里还没有已记录的交易日。")
    for rec in recent:
        if rec["action"] == "空仓":
            lines.append(f"- {rec['signal_date']} 空仓，情绪分 {rec['market_score']}")
            continue
        bits = []
        for p in rec.get("picks") or []:
            if p.get("status") == "closed":
                bits.append(f"{p['code']} 净收益 {p['net']:.2%}")
            elif p.get("next_close_ret") is not None:
                bits.append(f"{p['code']} {p.get('status')}，次日收盘 {p['next_close_ret']:.2%}")
            else:
                bits.append(f"{p['code']} {p.get('status')}")
        lines.append(f"- {rec['signal_date']} 出手：{'；'.join(bits)}")
    pool = result.get("pool") or {}
    lines += ["", "## 涨停池落盘", ""]
    if pool.get("summary"):
        s = pool["summary"]
        lines.append(
            f"{pool.get('date')} 涨停 {s.get('limit_up')}，炸板 {s.get('broken')}，"
            f"有涨停原因 {s.get('with_reason')}，有行业 {s.get('with_industry')}，"
            f"有首次封板时间 {s.get('with_first_seal')}。"
        )
        lines.append("来源：" + ("、".join(pool.get("sources_ok") or []) or "无"))
        if pool.get("errors"):
            lines.append("未成功的源：" + "；".join(f"{k} {v}" for k, v in pool["errors"].items()))
        lines.append("这里的炸板家数来自交易所口径的炸板池，和日线统计的炸板家数可以不同。")
        lines.append("概念板块没有独立字段。缺失项保持为空，没有估算。")
    elif pool.get("error"):
        lines.append(f"盘口落盘失败：{pool['error']}")
    else:
        lines.append("本次没有新的盘口落盘。")
    lines.append("")
    return "\n".join(lines)


def _today_bar(calendar: pd.DatetimeIndex, today: pd.Timestamp) -> bool | None:
    if today in set(pd.DatetimeIndex(calendar).normalize()):
        return True
    if len(calendar) and today > pd.Timestamp(calendar.max()).normalize() and today.weekday() < 5:
        try:
            idx = sources.tencent_daily("sh000001", 5)
            return bool(len(idx) and pd.Timestamp(idx.date.max()).normalize() == today)
        except Exception:
            return None
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="要筛选并记账的已收盘交易日")
    ap.add_argument("--run-date", help="把运行日固定为该日，用于识别周末或节假日")
    ap.add_argument("--no-update", action="store_true", help="不增量更新行情缓存")
    ap.add_argument("--no-collect", action="store_true", help="不抓取涨停池")
    ap.add_argument("--json-out", help="把 JSON 写到该路径")
    args = ap.parse_args()

    if not args.no_update:
        try:
            latest = store.update_incremental()
            print(f"行情已更新至 {latest.date()}", flush=True)
        except Exception as e:
            print(f"增量更新失败，改用本地缓存：{e}", flush=True)

    ctx = load_context()
    calendar = ctx.market.calendar
    now = paper.beijing_now()
    run_date = pd.Timestamp(args.run_date or args.date or now.date())
    today_bar = _today_bar(calendar, run_date)
    session = paper.classify_session(run_date, calendar, now=now if not args.run_date and not args.date else datetime_for(run_date, now),
                                     today_bar=today_bar)

    # 显式指定已收盘交易日时，按该日收盘后处理。
    if args.date and pd.Timestamp(args.date).normalize() in set(pd.DatetimeIndex(calendar).normalize()):
        session = paper.classify_session(args.date, calendar, now=pd.Timestamp(args.date).to_pydatetime().replace(hour=16),
                                         today_bar=True)

    last_signal = pd.Timestamp(calendar.max())
    result = {
        "session": session,
        "is_trading_day": session["is_trading_day"],
        "last_signal_date": str(last_signal.date()),
        "booked": False,
        "screen": None,
        "pool": None,
        "paper_recent": [],
    }

    ledger = paper.read_ledger()
    if session["can_book"]:
        signal_date = pd.Timestamp(args.date) if args.date else last_signal
        if signal_date not in set(pd.DatetimeIndex(calendar).normalize()):
            prior = calendar[calendar <= signal_date]
            signal_date = pd.Timestamp(prior.max())
        screened = screen(ctx, signal_date)
        pool_meta = None
        if not args.no_collect:
            try:
                pool_meta = pools.collect_and_store(signal_date)
            except Exception as e:
                pool_meta = {"date": str(signal_date.date()), "error": str(e)[:200]}
        ledger = paper.backfill(ledger, ctx.panel, ctx.market)
        ledger, inserted = paper.upsert_signal(ledger, paper.signal_record(screened))
        if inserted:
            ledger = paper.backfill(ledger, ctx.panel, ctx.market)
        paper.write_ledger(ledger)
        if pool_meta is None:
            _, pool_meta = pools.load_day(signal_date)
        result.update({
            "booked": inserted,
            "already_booked": not inserted,
            "screen": screened,
            "pool": pool_meta or None,
            "paper_recent": paper.recent_status(ledger),
        })
    else:
        # 非交易日或未收盘：可以回填已经收盘的持仓，但不新增信号
        if ledger:
            ledger = paper.backfill(ledger, ctx.panel, ctx.market)
            paper.write_ledger(ledger)
        if last_signal in set(calendar):
            result["screen"] = screen(ctx, last_signal)
        result["paper_recent"] = paper.recent_status(ledger)
        rows, meta = pools.load_day(last_signal)
        if meta:
            result["pool"] = meta

    text = render_brief(result)
    print(text)
    payload = json.dumps(result, ensure_ascii=False, indent=1, default=str)
    out = Path(args.json_out) if args.json_out else ROOT / "reports" / f"brief_{session['run_date']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload, encoding="utf-8")
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    if result.get("screen") and session["can_book"]:
        day = result["screen"]["date"]
        (ROOT / "reports" / f"screen_{day}.json").write_text(
            json.dumps(result["screen"], ensure_ascii=False, indent=1, default=str), encoding="utf-8"
        )


def datetime_for(run_date: pd.Timestamp, now):
    """--run-date 只用于判定那一天是不是交易日，时刻沿用当前北京时间。"""
    if pd.Timestamp(run_date).date() == now.date():
        return now
    return pd.Timestamp(run_date).to_pydatetime().replace(hour=16, minute=0)


if __name__ == "__main__":
    main()
