#!/usr/bin/env python3
"""Held-out benchmark: hide the logo at N random positions the settings were never
tuned on, run em_find on each (in parallel), grade, and draw a hit map + a grid of finds.

Positions are drawn with a fixed seed so anyone can rerun the exact same set. The
puzzle is rolled with wrap-around (like jev-disappearing-logo's compare.py), and only
positions where the 21x30 logo stays whole are used.

Usage: python bench.py [N=100] [--workers 16] [--seed 2026]
Resumable: finished positions are kept in bench/results.jsonl and skipped on rerun."""
import argparse
import json
import math
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

import em_find

LOGO = (1176, 599, 1197, 629)
OUT = em_find.HERE / "bench"
FINDER = em_find.find


def positions(n, seed, W, H):
    rng = random.Random(seed)
    lw, lh = LOGO[2] - LOGO[0], LOGO[3] - LOGO[1]
    return [(rng.randint(0, W - lw), rng.randint(0, H - lh)) for _ in range(n)]


def grade(box, truth):
    left, top, right, bottom = truth
    x, y, r, b = math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])
    inside = left <= (x + r) / 2 < right and top <= (y + b) / 2 < bottom
    inter = max(0, min(r, right) - max(x, left)) * max(0, min(b, bottom) - max(y, top))
    iou = inter / ((r - x) * (b - y) + (right - left) * (bottom - top) - inter)
    return inside and iou >= 0.5, iou


def board_at(board0, lx, ly):
    return ImageChops.offset(board0, lx - LOGO[0], ly - LOGO[1])


def run_one(i, lx, ly, board0, logo, key):
    truth = (lx, ly, lx + LOGO[2] - LOGO[0], ly + LOGO[3] - LOGO[1])
    t0 = time.time()
    try:
        run = FINDER(board_at(board0, lx, ly), logo, key=key, log=lambda *a: None)
        ok, iou = grade(run["box"], truth) if run["box"] else (False, 0.0)
        row = {"i": i, "truth": truth, "box": run["box"], "hit": ok, "iou": round(iou, 3),
               "calls": run["calls"], "present": run["present"], "cost_usd": run["cost_usd"],
               "retries": run.get("retries", 0), "seconds": round(time.time() - t0, 1),
               "api_seconds": run.get("api_seconds"), "call_seconds": run.get("call_seconds")}
        (OUT / "traces").mkdir(parents=True, exist_ok=True)
        (OUT / "traces" / f"{i:03d}.json").write_text(json.dumps(run))
    except Exception as error:  # a crash is recorded as a miss, never hidden
        row = {"i": i, "truth": truth, "box": None, "hit": False, "iou": 0.0, "calls": None,
               "error": str(error)[:300], "seconds": round(time.time() - t0, 1)}
    return row


def draw_map(board0, rows, path):
    img = Image.eval(board0, lambda v: v * 0.3).convert("RGB")
    d = ImageDraw.Draw(img)
    for r in rows:
        x0, y0, x1, y1 = r["truth"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        color = (255, 60, 60) if not r["hit"] else (0, 230, 110) if r["calls"] == 2 else (255, 200, 0)
        d.ellipse((cx - 11, cy - 11, cx + 11, cy + 11), fill=color, outline=(0, 0, 0), width=2)
    img.save(path)


def draw_grid(board0, rows, path, cell=150, cols=10):
    rows = sorted(rows, key=lambda r: r["i"])
    grid = Image.new("RGB", (cols * cell, math.ceil(len(rows) / cols) * cell), (0, 0, 0))
    for k, r in enumerate(rows):
        lx, ly = r["truth"][:2]
        board = board_at(board0, lx, ly)
        x0, y0, x1, y1 = r["box"] or r["truth"]
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, 32
        tile = board.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half)))
        tile = tile.resize((cell - 8, cell - 8), Image.Resampling.LANCZOS)
        color = (255, 60, 60) if not r["hit"] else (0, 230, 110) if r["calls"] == 2 else (255, 200, 0)
        frame = Image.new("RGB", (cell - 2, cell - 2), color)
        frame.paste(tile, (3, 3))
        grid.paste(frame, ((k % cols) * cell + 1, (k // cols) * cell + 1))
    grid.save(path)


def summarize(rows):
    hits = [r for r in rows if r["hit"]]
    done = [r for r in rows if r.get("calls")]
    calls = [r["calls"] for r in done]
    secs = [r["seconds"] for r in done if r.get("seconds") is not None]
    api_secs = [r["api_seconds"] for r in done if r.get("api_seconds") is not None]
    cost_total = sum(r.get("cost_usd", 0) for r in rows)
    s = {"searches": len(rows), "found": len(hits),
         "calls_mean": round(sum(calls) / max(1, len(calls)), 2),
         "calls_hist": {c: calls.count(c) for c in sorted(set(calls))},
         "iou_mean_hits": round(sum(r["iou"] for r in hits) / max(1, len(hits)), 3),
         "cost_total_usd": round(cost_total, 4),
         "cost_mean_usd": round(cost_total / max(1, len(rows)), 5),
         "errors": sum(1 for r in rows if r.get("error")),
         "retries": sum(r.get("retries", 0) for r in rows)}
    if secs:
        s["seconds_median"] = round(statistics.median(secs), 2)
        s["seconds_mean"] = round(sum(secs) / len(secs), 2)
        s["seconds_min"] = round(min(secs), 2)
        s["seconds_max"] = round(max(secs), 2)
    if api_secs:
        s["api_seconds_median"] = round(statistics.median(api_secs), 2)
        s["api_seconds_mean"] = round(sum(api_secs) / len(api_secs), 2)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("n", nargs="?", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--one-call", action="store_true", help="benchmark the single-request mode into bench_onecall/")
    ap.add_argument("--out", default=None, help="output directory (relative to repo root or absolute)")
    args = ap.parse_args()
    global OUT, FINDER
    if args.one_call:
        OUT, FINDER = em_find.HERE / "bench_onecall", em_find.find_one_call
    if args.out:
        p = Path(args.out)
        OUT = p if p.is_absolute() else em_find.HERE / p
    OUT.mkdir(exist_ok=True)
    board0 = Image.open(em_find.HERE / "ref" / "puzzle.jpg").convert("RGB")
    logo = Image.open(em_find.HERE / "ref" / "logo.png").convert("RGB")
    W, H = board0.size
    key = em_find.load_key()
    log = OUT / "results.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done[r["i"]] = r
    todo = [(i, p) for i, p in enumerate(positions(args.n, args.seed, W, H)) if i not in done]
    print(f"{len(done)} done, {len(todo)} to run with {args.workers} workers", flush=True)
    lock = threading.Lock()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_one, i, lx, ly, board0, logo, key) for i, (lx, ly) in todo]
        for f in as_completed(futures):
            r = f.result()
            with lock:
                done[r["i"]] = r
                with log.open("a") as fh:
                    fh.write(json.dumps(r) + "\n")
                hits = sum(x["hit"] for x in done.values())
                print(f"[{len(done)}/{args.n}] #{r['i']:03d} {'HIT ' if r['hit'] else 'MISS'} "
                      f"calls={r['calls']} iou={r['iou']:.2f} {r['seconds']}s "
                      f"{r.get('error', '')} | running {hits}/{len(done)}", flush=True)
    rows = [done[i] for i in sorted(done)]
    draw_map(board0, rows, OUT / "hit_map.png")
    draw_grid(board0, rows, OUT / "grid.png")
    s = summarize(rows)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
