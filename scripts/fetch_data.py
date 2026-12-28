#!/usr/bin/env python3
"""下载/更新本地行情缓存。

  python scripts/fetch_data.py            # 首次全量（约 15~25 分钟）
  python scripts/fetch_data.py --update   # 增量补到最近收盘日
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from firstboard import store  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="只做增量更新")
    ap.add_argument("--skip-meta", action="store_true", help="沿用已有股票池/行业/ST 元数据")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.update:
        print("最新交易日:", store.update_incremental(args.workers).date())
    else:
        if not args.skip_meta:
            store.refresh_meta()
        store.download_all(args.workers)
