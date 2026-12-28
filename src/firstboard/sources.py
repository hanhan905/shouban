"""公开行情数据源的薄封装。每个函数只负责取数与统一单位，不做缓存。

统一单位：price=元，volume=股，amount=元，turnover=%。
"""
from __future__ import annotations

import datetime as dt
import threading
import time

import pandas as pd
import requests

from .rules import board_of, market_prefix

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}
BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount", "turnover", "fh"]
_local = threading.local()


class SourceError(RuntimeError):
    pass


def _session() -> requests.Session:
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(UA)
    return _local.session


def _get(url: str, retries: int = 4, timeout: int = 15, **kw) -> requests.Response:
    err: Exception | None = None
    for i in range(retries):
        try:
            r = _session().get(url, timeout=timeout, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            err = e
            time.sleep(1.5 * 2**i)
    raise SourceError(f"{url[:90]}: {err!r}")


def _retry(fn, attempts: int = 10, pause: float = 2.0):
    """不稳定接口的重试包装：深交所官网 TLS 会间歇性中断，新浪偶尔返回空页。"""
    import warnings

    for i in range(attempts):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as e:
            if i == attempts - 1:
                raise SourceError(f"重试 {attempts} 次仍失败: {e!r}"[:300]) from e
            time.sleep(pause)


def beijing_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) + dt.timedelta(hours=8)


def last_completed_date() -> pd.Timestamp:
    """已收盘的最后自然日。北京时间 15:30 之前，当日K线视为未完成，必须丢弃。"""
    now = beijing_now()
    day = now.date() if (now.hour, now.minute) >= (15, 30) else now.date() - dt.timedelta(days=1)
    return pd.Timestamp(day)


# ---------------------------------------------------------------- 腾讯（主源）

def tencent_daily(symbol: str, count: int = 2000) -> pd.DataFrame:
    """不复权日线，含换手率、成交额与除权除息文本。退市股同样可取。count 上限 2000。"""
    url = f"https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={symbol},day,,,{count},"
    for attempt in range(3):
        payload = _get(url).json()
        data = payload.get("data")
        if isinstance(data, dict) and symbol in data:
            rows = data[symbol].get("day") or []
            break
        if payload.get("code") == 0:
            rows = []
            break
        time.sleep(2 * (attempt + 1))
    else:
        raise SourceError(f"tencent {symbol}: {str(payload)[:120]}")
    if not rows:
        return pd.DataFrame(columns=BAR_COLUMNS)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime([r[0] for r in rows]),
            "open": [float(r[1]) for r in rows],
            "close": [float(r[2]) for r in rows],
            "high": [float(r[3]) for r in rows],
            "low": [float(r[4]) for r in rows],
            "volume": [float(r[5]) for r in rows],
            "fh": [(r[6] or {}).get("FHcontent", "") if len(r) > 6 and isinstance(r[6], dict) else "" for r in rows],
            "turnover": [float(r[7]) if len(r) > 7 and r[7] else float("nan") for r in rows],
            "amount": [float(r[8]) * 1e4 if len(r) > 8 and r[8] else float("nan") for r in rows],
        }
    )
    # 科创板成交量单位是「股」，其余为「手」；用成交额反推，避免写死规则
    traded = df[(df.volume > 0) & (df.amount > 0)]
    if len(traded):
        implied = (traded.amount / traded.close / traded.volume).median()
        if implied > 10:
            df["volume"] *= 100
    return df[BAR_COLUMNS]


def tencent_quotes(symbols: list[str], batch: int = 400) -> pd.DataFrame:
    """批量行情快照，用于收盘后快速补当日K线。preclose 已是除权参考价。"""
    out = []
    for i in range(0, len(symbols), batch):
        text = _get("https://qt.gtimg.cn/q=" + ",".join(symbols[i : i + batch])).content.decode("gbk", "ignore")
        for line in text.split(";"):
            if "~" not in line:
                continue
            f = line.split("~")
            if len(f) < 50 or not f[30]:
                continue
            price, volume, amount = f[35].split("/")
            out.append(
                dict(
                    code=f[2], name=f[1], date=pd.Timestamp(f[30][:8]), time=f[30][8:],
                    open=float(f[5]), high=float(f[33]), low=float(f[34]), close=float(f[3]),
                    preclose=float(f[4]), volume=float(volume), amount=float(amount),
                    turnover=float(f[38] or "nan"), float_cap_yi=float(f[44] or "nan"),
                    up_limit=float(f[47] or "nan"), down_limit=float(f[48] or "nan"),
                )
            )
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 新浪（备源/交叉校验）

def sina_daily(symbol: str, count: int = 1023) -> pd.DataFrame:
    """备源：不复权 OHLCV，没有换手率、成交额与除权文本。"""
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
        f"?symbol={symbol}&scale=240&ma=no&datalen={count}"
    )
    rows = _get(url).json() or []
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    df = df.rename(columns={"day": "date"})
    df["date"] = pd.to_datetime(df["date"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["amount"] = float("nan")
    df["turnover"] = float("nan")
    df["fh"] = ""
    return df[BAR_COLUMNS]


def sina_a_share_list() -> pd.DataFrame:
    """当前上市 A 股代码与名称。"""
    base = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center."
    total = int(_get(base + "getHQNodeStockCount?node=hs_a").json())
    rows = []
    for page in range(1, total // 100 + 2):
        url = base + f"getHQNodeData?page={page}&num=100&sort=symbol&asc=1&node=hs_a&symbol=&_s_r_a=page"
        rows += _retry(lambda u=url: _get(u).json(), pause=5) or []
        time.sleep(0.2)
    return pd.DataFrame(rows)[["code", "name"]].drop_duplicates("code")


# ---------------------------------------------------------------- 交易所 / 申万 / 巨潮

def sw_industry_history() -> pd.DataFrame:
    """申万行业分类历史（含生效日期），用于还原「当时」的行业归属。"""
    import akshare as ak

    df = _retry(ak.stock_industry_clf_hist_sw)
    df = df.rename(columns={"symbol": "code"})
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["industry_code"] = df["industry_code"].astype(str)
    return df[["code", "start_date", "industry_code"]].sort_values(["code", "start_date"])


def sz_name_changes() -> pd.DataFrame:
    """深交所证券简称变更历史，可还原深市 ST 状态。"""
    import akshare as ak

    df = _retry(lambda: ak.stock_info_sz_change_name(symbol="简称变更"))
    df.columns = ["date", "code", "name_now", "name_before", "name_after"]
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"])
    return df


def listed_and_delisted() -> tuple[pd.DataFrame, pd.DataFrame]:
    import akshare as ak

    listed = pd.concat([_retry(lambda s=s: ak.stock_info_sh_name_code(symbol=s)) for s in ("主板A股", "科创板")])
    listed = listed[["证券代码", "证券简称", "上市日期"]].set_axis(["code", "name", "list_date"], axis=1)
    cols = ["code", "name", "list_date", "delist_date"]
    delisted = pd.concat([
        _retry(lambda: ak.stock_info_sh_delist(symbol="全部")).set_axis(cols, axis=1),
        _retry(lambda: ak.stock_info_sz_delist(symbol="终止上市公司")).set_axis(cols, axis=1),
    ])
    for d in (listed, delisted):
        d["code"] = d["code"].astype(str).str.zfill(6)
        d["list_date"] = pd.to_datetime(d["list_date"], errors="coerce")
    delisted["delist_date"] = pd.to_datetime(delisted["delist_date"], errors="coerce")
    return listed, delisted


def cninfo_sh_st_events(start: str = "2019-01-01") -> pd.DataFrame:
    """巨潮沪市公告：实施/撤销风险警示事件（上交所不提供更名历史接口）。"""
    rows = []
    end = beijing_now().date()
    years = range(int(start[:4]), end.year + 1)
    for key, kind in (("实施 风险警示 停牌", 1), ("撤销 风险警示 停牌", 0)):
        for y in years:
            page = 1
            while True:
                r = _session().post(
                    "http://www.cninfo.com.cn/new/hisAnnouncement/query", timeout=20,
                    data=dict(pageNum=page, pageSize=30, column="sse", tabName="fulltext", plate="sh",
                              searchkey=key, seDate=f"{y}-01-01~{y}-12-31", isHLtitle="false"),
                ).json()
                for a in r.get("announcements") or []:
                    rows.append((a["secCode"], pd.Timestamp(a["announcementTime"], unit="ms") + pd.Timedelta(hours=8),
                                 a["announcementTitle"], kind))
                if not r.get("hasMore"):
                    break
                page += 1
                time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["code", "date", "title", "kind"])
    df["date"] = df["date"].dt.normalize()
    return df.drop_duplicates(["code", "date", "title"]).sort_values(["code", "date"])


# ---------------------------------------------------------------- 东方财富涨停池（仅近端，用于日报增强）

def eastmoney_limit_pool(date: pd.Timestamp) -> pd.DataFrame:
    """封单额、首次封板时间、炸板次数。只保留近端历史，因此不参与回测与打分。"""
    url = (
        "https://push2ex.eastmoney.com/getTopicZTPool?ut=7eea3edcaed734bea9cbfc24409ed989&dpt=wz.ztzt"
        f"&Pageindex=0&pagesize=1000&sort=fbt:asc&date={date:%Y%m%d}"
    )
    data = _get(url, retries=2).json().get("data") or {}
    pool = data.get("pool") or []
    return pd.DataFrame(
        [
            dict(code=p["c"], name=p["n"], close=p["p"] / 1000, seal_amount=p["fund"], first_seal=f"{p['fbt']:06d}",
                 last_seal=f"{p['lbt']:06d}", breaks=p["zbc"], boards=p["lbc"], em_industry=p["hybk"])
            for p in pool
        ]
    )


def universe_symbols(codes) -> list[str]:
    return [market_prefix(c) + c for c in codes if board_of(c)]
