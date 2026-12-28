#!/usr/bin/env python3
"""每日选股：输出 0~3 只，或不达标时明确空仓。

  python scripts/daily_screen.py
  python scripts/daily_screen.py --date 2026-12-25 --no-update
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

from firstboard import scoring, store, strategy as ST  # noqa: E402
from firstboard.pipeline import load_context  # noqa: E402
from firstboard.sources import eastmoney_limit_pool  # noqa: E402

DISCIPLINE = {
    "signal": "信号在 T 日收盘后计算，T 日不能买入。",
    "buy": "T+1 开盘涨幅须在 -5% 至 +5%，且开盘价未到涨停；否则放弃。挂 T 日收盘价低吸，若低开则按开盘价成交；全天最低价未低于该限价则放弃。",
    "sell": "买入当日不能卖。次日起止损 10%、止盈 5%；同一天两者都触及时按止损。最多持有 5 个可卖交易日，到期收盘仍涨停则继续持有，最长 10 日。跌停无法卖出时顺延。",
    "size": "单只不超过当时权益的三分之一；当日无标的则空仓，不递补。",
}


def resolve_date(calendar: pd.DatetimeIndex, text: str | None) -> pd.Timestamp:
    if text is None:
        return pd.Timestamp(calendar.max())
    want = pd.Timestamp(text)
    prior = calendar[calendar <= want]
    if prior.empty:
        raise SystemExit(f"{text} 之前没有交易日")
    return pd.Timestamp(prior.max())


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
    pool = None
    try:
        em = eastmoney_limit_pool(date)
        if len(em):
            pool = em[em.code.isin([x["code"] for x in chosen])][
                ["code", "seal_amount", "first_seal", "breaks", "boards"]
            ].to_dict("records")
    except Exception as e:
        pool = {"error": str(e)[:160]}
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
        "limit_pool_note": "东方财富涨停池只作盘口补充，不参与打分；历史不足时可能为空。",
        "limit_pool": pool,
        "discipline": DISCIPLINE,
        "market": market_snapshot(ctx.sentiment, date),
    }


def render(result: dict) -> str:
    m = result["market"]
    lines = [
        f"# {result['date']} 首板筛选",
        "",
        f"情绪分 {result['market_score']}（及格线 {result['market_gate']:.0f}）。"
        f"涨停 {m['n_up']} 家，炸板 {m['n_broke']} 家，跌停 {m['n_down']} 家，最高 {m['max_board']} 板。",
        f"通过硬过滤的首板 {result['candidates']} 只，最高综合分 {result['best_score']}（及格线 {result['score_gate']:.0f}）。",
        "",
    ]
    if result["action"] == "空仓":
        lines += ["## 今日空仓", ""]
        lines += [f"- {r}" for r in result["cash_reasons"]]
        lines.append("")
    else:
        lines += [f"## 出手 {len(result['picks'])} 只", ""]
        for i, p in enumerate(result["picks"], 1):
            lines.append(f"### {i}. {p['code']} {p['name']}  综合分 {p['score']}")
            lines.append(
                f"收盘 {p['close']:.2f}，换手 {p['turnover']}%，流通市值 {p['float_cap_yi']} 亿，申万二级 {p['industry_sw2']}。"
            )
            lines.append("分组贡献：" + "，".join(f"{k} {v:+.2f}" for k, v in p["groups"].items()))
            lines.append("主要因子：")
            for f in p["top_factors"]:
                lines.append(f"- {f['label']} = {f['value']}，贡献 {f['contribution']:+.3f}")
            lines.append("")
    lines += ["## 买入与风控", ""]
    lines += [f"- {v}" for v in result["discipline"].values()]
    if result["watch_only"]:
        lines += ["", "## 未入选的高分观察（不构成出手）", ""]
        lines += [f"- {w['code']} {w['name']} 综合分 {w['score']}" for w in result["watch_only"]]
    lines += ["", result["limit_pool_note"], ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="YYYY-MM-DD，默认最近一个已收盘交易日")
    ap.add_argument("--no-update", action="store_true", help="不增量更新行情缓存")
    ap.add_argument("--json-out", help="把 JSON 写到该路径")
    args = ap.parse_args()
    if not args.no_update:
        try:
            latest = store.update_incremental()
            print(f"行情已更新至 {latest.date()}", flush=True)
        except Exception as e:
            print(f"增量更新失败，改用本地缓存：{e}", flush=True)
    ctx = load_context()
    date = resolve_date(ctx.market.calendar, args.date)
    if args.date and str(date.date()) != args.date:
        print(f"{args.date} 不是交易日，改用 {date.date()}", flush=True)
    result = screen(ctx, date)
    text = render(result)
    print(text)
    payload = json.dumps(result, ensure_ascii=False, indent=1, default=str)
    print(payload)
    out = Path(args.json_out) if args.json_out else ROOT / "reports" / f"screen_{date.date()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload, encoding="utf-8")
    (out.with_suffix(".md")).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
