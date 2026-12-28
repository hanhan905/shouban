"""涨停池、炸板池的盘后采集。只保存接口原文映射出的字段，缺失就记缺失。

东方财富涨停池提供封板时间、封单额、炸板次数、连板数和行业，但没有涨停原因。
同花顺涨停池提供封板时间、封单额、开板次数、连板描述和涨停原因，但没有行业。
两边都没有单独的概念板块列表。选股宝在当前环境连接失败。新浪没有对应的盘后涨停池接口。
这些盘口字段不参与冻结打分。
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from .store import ROOT

CST = timezone(timedelta(hours=8))
POOL_DIR = ROOT / "data" / "limitup_pool"
EM_UT = "7eea3edcaed734bea9cbfc24409ed989"
THS_FIELDS = "199112,10,9001,330323,330324,330325,9002,330329,133971,133970,1968584,3475914,9003,9004"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"

SOURCE_NOTES = {
    "eastmoney": "push2ex 涨停/炸板/跌停/强势股池，近端可用，更早日期会返回空池",
    "tonghuashun": "dataapi 涨停池与炸板池，含涨停原因；实测大约保留近一年",
    "xuangubao": "flash-api 连接失败，未采用",
    "sina": "公开行情接口没有涨停原因、封板时间或封单额，未作为盘口源",
}


class PoolSourceError(RuntimeError):
    pass


def _get(url: str, headers: dict, retries: int = 3, timeout: int = 20) -> requests.Response:
    err: Exception | None = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            err = e
            time.sleep(1.2 * (i + 1))
    raise PoolSourceError(f"{url.split('?')[0]}: {err!r}"[:240])


def _hhmmss(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = f"{int(value):06d}"
    if len(text) != 6:
        return None
    return f"{text[:2]}:{text[2:4]}:{text[4:]}"


def _unix_hms(value) -> str | None:
    if value in (None, "", 0, "0"):
        return None
    try:
        ts = int(value)
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(ts, CST).strftime("%H:%M:%S")


def _num(value):
    if value is None or value == "":
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return value


def fetch_eastmoney(kind: str, date: pd.Timestamp) -> dict:
    """kind: zt / zb / dt / qs。空池只表示该日接口没有返回名单，不解释成零涨停。"""
    spec = {
        "zt": ("getTopicZTPool", "fbt:asc"),
        "zb": ("getTopicZBPool", "fbt:asc"),
        "dt": ("getTopicDTPool", "fund:asc"),
        "qs": ("getTopicQSPool", "zdp:desc"),
    }[kind]
    url = (
        f"https://push2ex.eastmoney.com/{spec[0]}?ut={EM_UT}&dpt=wz.ztzt"
        f"&Pageindex=0&pagesize=5000&sort={spec[1]}&date={date:%Y%m%d}"
    )
    payload = _get(url, {"User-Agent": UA, "Referer": "https://quote.eastmoney.com/"}).json()
    data = payload.get("data") or {}
    pool = data.get("pool") or []
    return {
        "source": "eastmoney",
        "kind": kind,
        "requested_date": str(date.date()),
        "response_qdate": data.get("qdate"),
        "reported_count": data.get("tc"),
        "rows": pool,
        "available": bool(pool),
    }


def fetch_tonghuashun(kind: str, date: pd.Timestamp) -> dict:
    """kind: zt / zb。日期超出保留窗口时接口返回 date参数不合法。"""
    path = {"zt": "limit_up_pool", "zb": "open_limit_pool"}[kind]
    rows = []
    page = 1
    total = None
    while True:
        url = (
            f"https://data.10jqka.com.cn/dataapi/limit_up/{path}"
            f"?page={page}&limit=100&field={THS_FIELDS}&date={date:%Y%m%d}"
        )
        payload = _get(url, {"User-Agent": UA, "Referer": "https://data.10jqka.com.cn/"}).json()
        if payload.get("status_code") != 0:
            raise PoolSourceError(str(payload.get("status_msg") or payload)[:200])
        data = payload.get("data") or {}
        info = data.get("info") or []
        page_info = data.get("page") or {}
        total = page_info.get("total")
        rows.extend(info)
        if not info or (total is not None and len(rows) >= int(total)):
            break
        page += 1
        if page > 30:
            raise PoolSourceError("同花顺分页超过预期")
    return {
        "source": "tonghuashun",
        "kind": kind,
        "requested_date": str(date.date()),
        "reported_count": total,
        "rows": rows,
        "available": bool(rows),
    }


def _em_limit_row(item: dict, pool: str, date: str) -> dict:
    price = item.get("p")
    return {
        "date": date,
        "pool": pool,
        "code": str(item.get("c", "")).zfill(6),
        "name": item.get("n"),
        "close": None if price is None else round(float(price) / 1000, 3),
        "first_seal": _hhmmss(item.get("fbt")),
        "last_seal": _hhmmss(item.get("lbt")),
        "seal_amount": _num(item.get("fund")),
        "breaks": _num(item.get("zbc")),
        "boards": _num(item.get("lbc")),
        "board_text": None,
        "industry": item.get("hybk") or None,
        "reason": None,
        "limit_up_type": None,
        "pct": _num(item.get("zdp")),
        "sources": ["eastmoney"],
        "raw": {"eastmoney": item},
    }


def _ths_limit_row(item: dict, pool: str, date: str) -> dict:
    return {
        "date": date,
        "pool": pool,
        "code": str(item.get("code", "")).zfill(6),
        "name": item.get("name"),
        "close": _num(item.get("latest")),
        "first_seal": _unix_hms(item.get("first_limit_up_time")),
        "last_seal": _unix_hms(item.get("last_limit_up_time")),
        "seal_amount": _num(item.get("order_amount")),
        "breaks": _num(item.get("open_num")),
        "boards": None,
        "board_text": item.get("high_days") or None,
        "industry": None,
        "reason": item.get("reason_type") or None,
        "limit_up_type": item.get("limit_up_type") or None,
        "pct": _num(item.get("change_rate")),
        "sources": ["tonghuashun"],
        "raw": {"tonghuashun": item},
    }


def _merge_row(base: dict, extra: dict) -> dict:
    out = dict(base)
    out["sources"] = sorted(set(base.get("sources", []) + extra.get("sources", [])))
    raw = dict(base.get("raw") or {})
    raw.update(extra.get("raw") or {})
    out["raw"] = raw
    for key in ("name", "close", "first_seal", "last_seal", "seal_amount", "breaks", "boards",
                "board_text", "industry", "reason", "limit_up_type", "pct"):
        if out.get(key) is None and extra.get(key) is not None:
            out[key] = extra[key]
    return out


def _missing(row: dict) -> list[str]:
    wanted = ["first_seal", "last_seal", "seal_amount", "breaks", "boards", "industry", "reason"]
    if row["pool"] == "broken":
        wanted = ["first_seal", "breaks", "industry", "reason"]
    miss = [k for k in wanted if row.get(k) is None]
    miss.append("concept")
    return miss


def merge_pools(date: pd.Timestamp, fetched: dict) -> tuple[list[dict], dict]:
    """把各源名单按代码合并。某字段只有一个源给出时，保留该源的值并记录来源。"""
    day = str(pd.Timestamp(date).date())
    by_key: dict[tuple[str, str], dict] = {}

    def add(row: dict) -> None:
        key = (row["pool"], row["code"])
        by_key[key] = row if key not in by_key else _merge_row(by_key[key], row)

    em_zt = fetched.get("eastmoney_zt") or {}
    em_zb = fetched.get("eastmoney_zb") or {}
    ths_zt = fetched.get("tonghuashun_zt") or {}
    ths_zb = fetched.get("tonghuashun_zb") or {}
    for item in em_zt.get("rows") or []:
        add(_em_limit_row(item, "limit_up", day))
    for item in ths_zt.get("rows") or []:
        add(_ths_limit_row(item, "limit_up", day))
    for item in em_zb.get("rows") or []:
        add(_em_limit_row(item, "broken", day))
    for item in ths_zb.get("rows") or []:
        add(_ths_limit_row(item, "broken", day))

    rows = []
    for row in by_key.values():
        row["missing"] = _missing(row)
        row["field_sources"] = {
            "first_seal": "eastmoney" if (row.get("raw") or {}).get("eastmoney", {}).get("fbt") is not None
            else ("tonghuashun" if row.get("first_seal") else None),
            "seal_amount": "eastmoney" if (row.get("raw") or {}).get("eastmoney", {}).get("fund") is not None
            else ("tonghuashun" if row.get("seal_amount") is not None else None),
            "breaks": "eastmoney" if (row.get("raw") or {}).get("eastmoney", {}).get("zbc") is not None
            else ("tonghuashun" if row.get("breaks") is not None else None),
            "industry": "eastmoney" if row.get("industry") else None,
            "reason": "tonghuashun" if row.get("reason") else None,
            "boards": "eastmoney" if row.get("boards") is not None else None,
        }
        rows.append(row)
    rows.sort(key=lambda r: (r["pool"], r["code"]))

    zt = [r for r in rows if r["pool"] == "limit_up"]
    zb = [r for r in rows if r["pool"] == "broken"]
    summary = {
        "date": day,
        "limit_up": len(zt),
        "broken": len(zb),
        "with_reason": sum(1 for r in zt if r.get("reason")),
        "with_industry": sum(1 for r in zt if r.get("industry")),
        "with_first_seal": sum(1 for r in zt if r.get("first_seal")),
        "with_seal_amount": sum(1 for r in zt if r.get("seal_amount") is not None),
        "with_breaks": sum(1 for r in zt if r.get("breaks") is not None),
    }
    return rows, summary


def collect_day(date, fetchers: dict | None = None) -> dict:
    """抓取一个交易日。单个源失败时继续用其余源，并在结果里留下错误原文。"""
    date = pd.Timestamp(date)
    fetchers = fetchers or {
        "eastmoney_zt": lambda: fetch_eastmoney("zt", date),
        "eastmoney_zb": lambda: fetch_eastmoney("zb", date),
        "eastmoney_dt": lambda: fetch_eastmoney("dt", date),
        "tonghuashun_zt": lambda: fetch_tonghuashun("zt", date),
        "tonghuashun_zb": lambda: fetch_tonghuashun("zb", date),
    }
    fetched, errors = {}, {}
    for name, fn in fetchers.items():
        try:
            fetched[name] = fn()
        except Exception as e:
            errors[name] = str(e)[:240]
            fetched[name] = {"rows": [], "available": False, "error": str(e)[:240]}
    rows, summary = merge_pools(date, fetched)
    sources_ok = sorted({s for row in rows for s in row["sources"]})
    meta = {
        "date": str(date.date()),
        "collected_at": datetime.now(CST).isoformat(timespec="seconds"),
        "sources_ok": sources_ok,
        "errors": errors,
        "source_notes": SOURCE_NOTES,
        "counts": {
            name: {
                "available": bool(block.get("available")),
                "reported_count": block.get("reported_count"),
                "rows": len(block.get("rows") or []),
                "response_qdate": block.get("response_qdate"),
            }
            for name, block in fetched.items()
        },
        "summary": summary,
        "missing_fields": {
            "concept": "东方财富与同花顺本次接口都没有返回独立概念板块列表",
            "reason_on_broken": "同花顺炸板池的 reason_type 实测为空，涨停原因只在涨停池保留",
            "boards_from_ths": "同花顺只给 high_days 文本，连板数取东方财富 lbc",
            "breaks_null": "同花顺 open_num 为空时保持为空，不改写成 0",
        },
        "complete": bool(rows) and not errors,
    }
    # 跌停池只记家数和行业，供日报对照，不和涨停名单混写
    dt = fetched.get("eastmoney_dt") or {}
    meta["limit_down_count"] = dt.get("reported_count") if dt.get("available") else None
    meta["limit_down_available"] = bool(dt.get("available"))
    return {"rows": rows, "meta": meta}


def pool_paths(date, root: Path | None = None) -> tuple[Path, Path]:
    folder = Path(root) if root else POOL_DIR
    day = str(pd.Timestamp(date).date())
    return folder / f"{day}.jsonl", folder / f"{day}.meta.json"


def write_day(result: dict, root: Path | None = None, force: bool = False) -> dict:
    """同一日期重复写入时覆盖为当日最新完整快照，不追加重复行。"""
    meta = result["meta"]
    jsonl, meta_path = pool_paths(meta["date"], root)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    if jsonl.exists() and meta_path.exists() and not force:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("complete") and result["rows"]:
            old["skipped"] = True
            return old
    if not result["rows"]:
        meta["complete"] = False
        meta["write"] = "empty"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return meta
    tmp = jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in result["rows"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(jsonl)
    meta["write"] = "written"
    meta["rows"] = len(result["rows"])
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def load_day(date, root: Path | None = None) -> tuple[list[dict], dict]:
    jsonl, meta_path = pool_paths(date, root)
    rows = []
    if jsonl.exists():
        rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return rows, meta


def collect_and_store(date, root: Path | None = None, force: bool = False, fetchers: dict | None = None) -> dict:
    jsonl, meta_path = pool_paths(date, root)
    if jsonl.exists() and meta_path.exists() and not force:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("complete"):
            old["skipped"] = True
            return old
    result = collect_day(date, fetchers=fetchers)
    return write_day(result, root=root, force=True)
