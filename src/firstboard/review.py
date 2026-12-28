"""周度复盘：只汇总已发生的纸面结果和次日涨幅，不改冻结参数。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import pools
from .store import ROOT

# 复盘观察线，只用于列出漏抓样本，不是选股参数。
MISS_NEXT_CLOSE = 0.05


def trading_window(calendar, end_date, n: int = 5) -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().unique().sort_values()
    end = pd.Timestamp(end_date).normalize()
    prior = cal[cal <= end]
    if prior.empty:
        raise ValueError(f"{end.date()} 之前没有交易日")
    return prior[-n:]


def weekly_review(panel: pd.DataFrame, sentiment: pd.DataFrame, ledger: list[dict], calendar,
                  end_date, pool_root: Path | None = None, candidates: pd.DataFrame | None = None,
                  replay_picks: dict | None = None, market_scores: dict | None = None) -> dict:
    window = trading_window(calendar, end_date, 5)
    days = [str(d.date()) for d in window]
    by_day = {r["signal_date"]: r for r in ledger}
    cash_days = [d for d in days if by_day.get(d, {}).get("action") == "空仓"]
    missing_ledger = [d for d in days if d not in by_day]

    closed = []
    open_or_pending = []
    wrong = []
    for d in days:
        rec = by_day.get(d)
        if not rec:
            continue
        for p in rec.get("picks") or []:
            item = {"signal_date": d, **{k: p.get(k) for k in
                    ("code", "name", "score", "status", "net", "gross", "next_close_ret", "exit_reason", "buy_date", "sell_date")}}
            if p.get("status") == "closed" and p.get("net") is not None:
                closed.append(item)
                if p["net"] < 0:
                    wrong.append(item)
            elif p.get("status") not in {None}:
                open_or_pending.append(item)

    wins = [x for x in closed if x["net"] > 0]
    sentiment_path = []
    for d in window:
        if d in sentiment.index:
            row = sentiment.loc[d]
            sentiment_path.append({
                "date": str(d.date()),
                "n_up": None if pd.isna(row.n_up) else int(row.n_up),
                "n_broke": None if pd.isna(row.n_broke) else int(row.n_broke),
                "n_down": None if pd.isna(row.n_down) else int(row.n_down),
                "max_board": None if pd.isna(row.max_board) else int(row.max_board),
                "market_score": (market_scores or {}).get(str(d.date()), by_day.get(str(d.date()), {}).get("market_score")),
                "action": by_day.get(str(d.date()), {}).get("action"),
            })

    picked = {(d, p["code"]) for d in days for p in (by_day.get(d, {}).get("picks") or [])}
    if replay_picks:
        for d, codes in replay_picks.items():
            for code in codes:
                picked.add((d, code))
    missed = []
    pool_notes = []
    cal = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().unique().sort_values()
    for d in window:
        day = str(d.date())
        rows, meta = pools.load_day(day, pool_root)
        pool_notes.append({
            "date": day,
            "stored": bool(rows),
            "limit_up": sum(1 for r in rows if r.get("pool") == "limit_up"),
            "broken": sum(1 for r in rows if r.get("pool") == "broken"),
            "sources_ok": meta.get("sources_ok") or [],
            "errors": meta.get("errors") or {},
        })
        nxt = cal[cal > d]
        if nxt.empty:
            continue
        next_day = nxt[0]
        # 次日必须紧挨着，避免停牌后的远期收益被当成次日溢价
        day_panel = panel[panel.date == d]
        if candidates is not None and len(candidates):
            base = candidates[candidates.date == d]
        else:
            base = day_panel[(day_panel.is_up) & (day_panel.boards == 1) & (~day_panel.one_word)]
        pool_by_code = {r["code"]: r for r in rows if r.get("pool") == "limit_up"}
        for rec in base.itertuples():
            if (day, rec.code) in picked:
                continue
            nxt_rows = panel[(panel.code == rec.code) & (panel.date == next_day)]
            if nxt_rows.empty:
                continue
            ret = float(nxt_rows.iloc[0].close * nxt_rows.iloc[0].adj / (rec.close * rec.adj) - 1)
            if ret < MISS_NEXT_CLOSE:
                continue
            info = pool_by_code.get(rec.code, {})
            missed.append({
                "signal_date": day,
                "code": rec.code,
                "name": getattr(rec, "name", None),
                "next_close_ret": round(ret, 4),
                "industry": info.get("industry"),
                "reason": info.get("reason"),
                "first_seal": info.get("first_seal"),
                "breaks": info.get("breaks"),
            })
    missed.sort(key=lambda x: x["next_close_ret"], reverse=True)

    # 给误抓补上当日已落盘的盘口，没有就不补
    for item in wrong:
        rows, _ = pools.load_day(item["signal_date"], pool_root)
        info = next((r for r in rows if r.get("code") == item["code"] and r.get("pool") == "limit_up"), {})
        item["industry"] = info.get("industry")
        item["reason"] = info.get("reason")
        item["first_seal"] = info.get("first_seal")
        item["breaks"] = info.get("breaks")

    hypotheses = []
    if missed:
        late = [m for m in missed if m.get("first_seal") and m["first_seal"] >= "10:30:00"]
        if late:
            hypotheses.append("漏抓样本里有首次封板晚于 10:30 的首板，可单独统计封板时间与次日溢价，不在本周改门槛。")
        reasons = [m["reason"] for m in missed if m.get("reason")]
        if reasons:
            hypotheses.append("漏抓样本已留下涨停原因原文，可按原因文本做描述统计，确认是否集中在少数题材。")
        industries = [m["industry"] for m in missed if m.get("industry")]
        if industries:
            hypotheses.append("漏抓样本已留下行业，可看高溢价是否集中在当周涨停家数上升的行业。")
    if wrong:
        hypotheses.append("误抓亏损板需要对照买入日开盘缺口和是否触发止损，检查离场是否按冻结纪律执行。")
    if not ledger:
        hypotheses.append("纸面账本还没有覆盖本周，先保证每个交易日收盘后记账，再比较漏抓与误抓。")
    if replay_picks and missed and all(not codes for codes in replay_picks.values()):
        hypotheses.append("本周按冻结规则回看全部空仓，漏抓清单反映的是空仓期间出现的次日高溢价首板，用来观察而不是下调及格线。")
    if not hypotheses:
        hypotheses.append("本周可核对的漏抓和误抓样本不足，继续按日积累盘口和纸面结果。")

    return {
        "end_date": str(pd.Timestamp(window[-1]).date()),
        "window": days,
        "ledger_days": [d for d in days if d in by_day],
        "missing_ledger": missing_ledger,
        "replay_picks": replay_picks or {},
        "cash_days": cash_days,
        "closed_trades": len(closed),
        "win_rate": None if not closed else round(len(wins) / len(closed), 4),
        "mean_net": None if not closed else round(sum(x["net"] for x in closed) / len(closed), 6),
        "open_or_pending": open_or_pending,
        "sentiment_path": sentiment_path,
        "missed": missed[:30],
        "wrong": wrong,
        "pool_notes": pool_notes,
        "hypotheses": hypotheses,
        "frozen": {"min_market": 90, "min_score": 95, "note": "复盘不修改冻结参数"},
        "miss_rule": f"漏抓观察线：通过硬过滤的首板，次日收盘涨幅不低于 {MISS_NEXT_CLOSE:.0%}，并且当日没有入选",
    }


def render_weekly(report: dict) -> str:
    lines = [
        f"# 首板周度复盘 {report['window'][0]} 至 {report['end_date']}",
        "",
        f"交易日：{'、'.join(report['window'])}。",
        f"纸面已结清 {report['closed_trades']} 笔。"
        + (" 胜率与单笔净收益要等有结清样本后再计。" if report["win_rate"] is None
           else f" 胜率 {report['win_rate']:.1%}，单笔平均净收益 {report['mean_net']:.2%}。"),
        f"空仓日 {len(report['cash_days'])} 天"
        + (f"：{'、'.join(report['cash_days'])}。" if report["cash_days"] else "。"),
        "",
        "## 情绪走势",
        "",
    ]
    for row in report["sentiment_path"]:
        score = "未计算" if row["market_score"] is None else row["market_score"]
        lines.append(
            f"- {row['date']} 情绪分 {score}，涨停 {row['n_up']}，炸板 {row['n_broke']}，"
            f"跌停 {row['n_down']}，最高 {row['max_board']} 板，纸面结论 {row['action'] or '未记账'}"
        )
    lines += ["", "## 盘口落盘", ""]
    for note in report["pool_notes"]:
        if note["stored"]:
            lines.append(
                f"- {note['date']} 涨停 {note['limit_up']}，炸板 {note['broken']}，来源 {','.join(note['sources_ok']) or '无'}"
            )
        else:
            lines.append(f"- {note['date']} 当日盘口尚未落盘")
    lines += ["", "## 漏抓的高溢价首板", "", report["miss_rule"], ""]
    if report.get("replay_picks"):
        lines.append("对照名单按冻结规则回看，不写入纸面账本。")
        for day, codes in report["replay_picks"].items():
            lines.append(f"- {day} 回看出手：{'、'.join(codes) if codes else '空仓'}")
        lines.append("")
    if report["missed"]:
        for m in report["missed"][:15]:
            lines.append(
                f"- {m['signal_date']} {m['code']} 次日收盘 {m['next_close_ret']:.2%}，"
                f"行业 {m['industry'] or '未落盘'}，原因 {m['reason'] or '未落盘'}，首封 {m['first_seal'] or '未落盘'}"
            )
    else:
        lines.append("- 本周没有同时满足观察线、且次日行情已经收盘的漏抓样本。")
    lines += ["", "## 误抓的亏损板", ""]
    if report["wrong"]:
        for m in report["wrong"]:
            lines.append(
                f"- {m['signal_date']} {m['code']} {m.get('name') or ''} 净收益 {m['net']:.2%}，"
                f"离场 {m.get('exit_reason')}，原因 {m.get('reason') or '未落盘'}"
            )
    else:
        lines.append("- 本周没有已结清且净收益为负的纸面交易。")
    if report["missing_ledger"]:
        lines += ["", "未记账交易日：" + "、".join(report["missing_ledger"])]
    lines += ["", "## 候选研究假设", ""]
    lines += [f"- {h}" for h in report["hypotheses"]]
    lines += ["", "以上只作复盘，冻结的情绪线 90、个股线 95 和离场纪律保持不变。", ""]
    return "\n".join(lines)


def write_weekly(report: dict, text: str, root: Path | None = None) -> tuple[Path, Path]:
    root = ROOT if root is None else Path(root)
    folder = root / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"weekly_{report['end_date']}"
    stem.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    stem.with_suffix(".md").write_text(text, encoding="utf-8")
    return stem.with_suffix(".json"), stem.with_suffix(".md")
