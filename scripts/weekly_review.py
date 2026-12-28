#!/usr/bin/env python3
"""最近 5 个交易日的纸面复盘。只输出分析，不修改冻结参数。

  python scripts/weekly_review.py
  python scripts/weekly_review.py --end-date 2026-12-25
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from firstboard import paper, review, scoring, strategy as ST  # noqa: E402
from firstboard.pipeline import load_context  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end-date", help="YYYY-MM-DD，默认行情里最近一个交易日")
    args = ap.parse_args()
    ctx = load_context()
    end = args.end_date or str(ctx.market.calendar.max().date())
    window = review.trading_window(ctx.market.calendar, end, 5)
    scores = scoring.market_score(ctx.model, ctx.sentiment)
    replay = {}
    market_scores = {}
    for day in window:
        key = str(day.date())
        market_scores[key] = None if day not in scores.index else round(float(scores.loc[day]), 1)
        day_cands = ctx.candidates[ctx.candidates.date == day]
        picked = ST.select(day_cands, ctx.model, ctx.sentiment) if len(day_cands) else day_cands
        replay[key] = [] if picked is None or len(picked) == 0 else picked.code.tolist()
    report = review.weekly_review(
        ctx.panel, ctx.sentiment, paper.read_ledger(), ctx.market.calendar, end,
        candidates=ctx.candidates, replay_picks=replay, market_scores=market_scores,
    )
    text = review.render_weekly(report)
    print(text)
    review.write_weekly(report, text)


if __name__ == "__main__":
    main()
