"""把缓存、面板、情绪、候选与冻结打分卡串成一次可复现的研究上下文。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import factors, panel as panel_mod, scoring, sentiment as sentiment_mod, store, strategy
from .engine import Market


@dataclass
class Context:
    panel: pd.DataFrame
    sentiment: pd.DataFrame
    candidates: pd.DataFrame
    market: Market
    model: dict
    universe: pd.DataFrame

    @property
    def last_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.panel.date.max())


def load_context(rebuild_panel: bool = False) -> Context:
    panel = panel_mod.load_panel(rebuild=rebuild_panel)
    sentiment = sentiment_mod.build_sentiment(panel, store.load("index.parquet"))
    dates = sentiment.index[sentiment.index >= strategy.IS_START]
    candidates = factors.first_board_candidates(panel, sentiment, dates=pd.DatetimeIndex(dates))
    model = scoring.load(strategy.MODEL_PATH)
    return Context(panel, sentiment, candidates, Market(panel), model, store.load("universe.parquet"))


def coverage(ctx: Context) -> dict:
    daily = store.load("daily.parquet")
    uni = ctx.universe
    stats = {}
    stats_path = store.path("fetch_stats.json")
    if stats_path.exists():
        import json

        stats = json.loads(stats_path.read_text())
    return {
        "daily_start": str(daily.date.min().date()),
        "daily_end": str(daily.date.max().date()),
        "rows": int(len(daily)),
        "codes": int(daily.code.nunique()),
        "universe": int(len(uni)),
        "listed_now": int(uni.listed_now.sum()),
        "delisted": int((~uni.listed_now).sum()),
        "sources": daily.src.value_counts().to_dict() if "src" in daily else {},
        "fetch": stats,
        "boards": uni.groupby(["board", "listed_now"]).size().rename("n").reset_index().to_dict("records"),
    }
