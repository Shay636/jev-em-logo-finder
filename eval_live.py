#!/usr/bin/env python3
"""Grade em_find on the 5 puzzle positions used by jonathanmelian/jev-disappearing-logo.

Same rule: the predicted box's center lies in the true logo box and IoU >= 0.5.
Costs real Jev calls (about 3-6 per position)."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageChops

import em_find

TRUE = (1176, 599, 1197, 629)
SHIFTS = [(0, 0), (-679, -321), (236, -441), (-955, 136), (93, 219)]


def grade(box, dx, dy, W, H):
    left, top = (TRUE[0] + dx) % W, (TRUE[1] + dy) % H
    right, bottom = left + 21, top + 30
    x, y, r, b = math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])
    inside = left <= (x + r) / 2 < right and top <= (y + b) / 2 < bottom
    inter = max(0, min(r, right) - max(x, left)) * max(0, min(b, bottom) - max(y, top))
    iou = inter / ((r - x) * (b - y) + 21 * 30 - inter)
    return inside and iou >= 0.5, iou


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("only", nargs="?", type=int, default=None)
    ap.add_argument("--one-call", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    board0 = Image.open(em_find.HERE / "ref" / "puzzle.jpg").convert("RGB")
    logo = Image.open(em_find.HERE / "ref" / "logo.png").convert("RGB")
    W, H = board0.size
    finder = em_find.find_one_call if args.one_call else em_find.find
    base_out = (Path(args.out_dir) if Path(args.out_dir).is_absolute() else em_find.HERE / args.out_dir) if args.out_dir else em_find.HERE / ("runs/onecall" if args.one_call else "out")
    rows = []
    for i, (dx, dy) in enumerate(SHIFTS):
        if args.only is not None and i != args.only:
            continue
        board = ImageChops.offset(board0, dx, dy)
        run = finder(board, logo)
        ok, iou = grade(run["box"], dx, dy, W, H) if run["box"] else (False, 0.0)
        out = base_out / f"pos{i}"
        em_find.save_pictures(board, run, out)
        (out / "trace.json").write_text(json.dumps(run, indent=1))
        rows.append({"pos": i, "hit": ok, "iou": round(iou, 3), "calls": run["calls"],
                     "cost_usd": run["cost_usd"], "tokens": run["input_tokens"],
                     "seconds": run.get("seconds"), "api_seconds": run.get("api_seconds"),
                     "call_seconds": run.get("call_seconds")})
        print(f"pos{i} {('HIT' if ok else 'miss')}  IoU {iou:.2f}  calls {run['calls']}  "
              f"tokens {run['input_tokens']}  ${run['cost_usd']:.5f}  "
              f"time {run.get('seconds')}s (api {run.get('api_seconds')}s)", flush=True)
    hits = sum(r["hit"] for r in rows)
    secs = [r["seconds"] for r in rows if r["seconds"] is not None]
    api_secs = [r["api_seconds"] for r in rows if r["api_seconds"] is not None]
    summary = {"searches": len(rows), "found": hits,
               "calls_mean": round(sum(r["calls"] for r in rows) / max(1, len(rows)), 2),
               "iou_mean": round(sum(r["iou"] for r in rows) / max(1, len(rows)), 3),
               "cost_total_usd": round(sum(r["cost_usd"] for r in rows), 5),
               "seconds_median": round(statistics.median(secs), 2) if secs else None,
               "seconds_mean": round(sum(secs) / len(secs), 2) if secs else None,
               "api_seconds_median": round(statistics.median(api_secs), 2) if api_secs else None,
               "api_seconds_mean": round(sum(api_secs) / len(api_secs), 2) if api_secs else None,
               "rows": rows}
    base_out.mkdir(parents=True, exist_ok=True)
    (base_out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\n{hits}/{len(rows)} found · mean calls {summary['calls_mean']:.2f} · "
          f"total ${summary['cost_total_usd']:.5f} · "
          f"median {summary['seconds_median']}s (api {summary['api_seconds_median']}s)")


if __name__ == "__main__":
    main()
