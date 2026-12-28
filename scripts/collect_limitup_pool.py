#!/usr/bin/env python3
"""盘后采集涨停池与炸板池，按日期幂等落盘。

  python scripts/collect_limitup_pool.py --date 2026-12-25
  python scripts/collect_limitup_pool.py --date 2026-12-25 --force
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from firstboard import pools  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="YYYY-MM-DD，必须是已收盘交易日")
    ap.add_argument("--force", action="store_true", help="已有完整落盘时仍重新抓取")
    ap.add_argument("--out", help="落盘目录，默认 data/limitup_pool")
    args = ap.parse_args()
    meta = pools.collect_and_store(args.date, root=args.out, force=args.force)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    if not meta.get("summary", {}).get("limit_up") and not meta.get("skipped"):
        raise SystemExit("涨停池没有落到任何真实名单，详见 meta 中的 errors")


if __name__ == "__main__":
    main()
