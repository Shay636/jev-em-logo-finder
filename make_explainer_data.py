#!/usr/bin/env python3
"""Pack real run traces (and Run 1 + Run 2 benchmarks) into explainer/runs.json,
and copy the images the page needs. Nothing here is made up: it is all trace data."""
import json
import math
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "explainer"
LOGO = (1176, 599, 1197, 629)
W, H = 1671, 941
SHIFTS = [(0, 0), (-679, -321), (236, -441), (-955, 136), (93, 219)]


def r(v, n=1):
    if isinstance(v, (list, tuple)):
        return [r(x, n) for x in v]
    return round(v, n) if isinstance(v, float) else v


def truth_for(dx, dy):
    lx, ly = (LOGO[0] + dx) % W, (LOGO[1] + dy) % H
    return [lx, ly, lx + 21, ly + 30]


def iou(b, t):
    ix = max(0, min(b[2], t[2]) - max(b[0], t[0]))
    iy = max(0, min(b[3], t[3]) - max(b[1], t[1]))
    i = ix * iy
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (t[2] - t[0]) * (t[3] - t[1]) - i)


def pack(path, dx, dy, label):
    t = json.loads(Path(path).read_text())
    truth = truth_for(dx, dy)
    rounds = []
    for s in t["trace"]:
        rounds.append({
            "region": s["regions"][0], "tiles": s["tiles"], "probs": r(s["probs"], 4),
            "none": r(s.get("none", 0), 3), "confidence": r(s.get("confidence") or 0, 3),
            "components": [{"weight": r(c["weight"], 3), "mean": r(c["mean"]), "cov": r(c["cov"])}
                           for c in s.get("components", [])],
            "next": s.get("next", []),
            "candidates": [{"region": c["region"], "box": r(c["box"]), "present": r(c["present"], 3),
                            "conf": r(c.get("box_confidence") or 0, 3)} for c in s.get("candidates", [])],
            "groups": s.get("groups"),
        })
    final = None
    spec = {tuple(map(tuple, [c["region"]])) for s in t["trace"] for c in s.get("candidates", [])}
    for a in t.get("attempts", []):
        if a.get("region") and (tuple(a["region"]),) not in spec:
            final = {"region": a["region"], "box": r(a["box"]), "present": r(a["present"], 3)}
    return {"label": label, "dx": dx, "dy": dy, "truth": truth, "box": r(t["box"]),
            "iou": round(iou(t["box"], truth), 3), "calls": t["calls"],
            "cost": round(t["cost_usd"], 5), "present": round(t["present"], 3),
            "seconds": t.get("seconds"), "api_seconds": t.get("api_seconds"),
            "rounds": rounds, "final": final}


def load_bench_dir(dirname, grid_out_name):
    log = HERE / dirname / "results.jsonl"
    if not log.exists():
        return None
    rows = {}
    for line in log.read_text().splitlines():
        x = json.loads(line)
        rows[x["i"]] = x
    rows = [rows[i] for i in sorted(rows)]
    s_path = HERE / dirname / "summary.json"
    summary = json.loads(s_path.read_text()) if s_path.exists() else None
    a_path = HERE / dirname / "ablation.json"
    ablation = json.loads(a_path.read_text()) if a_path.exists() else None
    grid_src = HERE / dirname / "grid.png"
    if grid_src.exists():
        g = Image.open(grid_src).convert("RGB")
        g.thumbnail((1200, 1200))
        g.save(OUT / grid_out_name, quality=85)
    return {
        "summary": summary,
        "ablation": ablation,
        "grid": grid_out_name if grid_src.exists() else None,
        "rows": [{"truth": x["truth"], "hit": x["hit"], "calls": x["calls"],
                  "iou": x["iou"], "cost_usd": round(x.get("cost_usd", 0), 5)} for x in rows],
    }


def center_hits_for(dirname):
    log = HERE / dirname / "results.jsonl"
    if not log.exists():
        return None
    hits = 0
    for line in log.read_text().splitlines():
        x = json.loads(line)
        if not x.get("box"):
            continue
        x0, y0, x1, y1 = x["truth"]
        bx0, by0, bx1, by1 = x["box"]
        cx, cy = (math.floor(bx0) + math.ceil(bx1)) / 2, (math.floor(by0) + math.ceil(by1)) / 2
        if x0 <= cx < x1 and y0 <= cy < y1:
            hits += 1
    return hits


def main():
    OUT.mkdir(exist_ok=True)
    run_dir = "runs/v4_final" if (HERE / "runs/v4_final/pos0/trace.json").exists() else "runs/consensus2"
    runs = [pack(HERE / f"{run_dir}/pos{i}/trace.json", dx, dy, f"Position {i + 1}")
            for i, (dx, dy) in enumerate(SHIFTS)]
    unsure = HERE / "runs/consensus1/pos4/trace.json"
    if unsure.exists():
        runs.append(pack(unsure, *SHIFTS[4], "An unsure run"))
    one = HERE / "runs/onecall/pos0/trace.json"
    if one.exists():
        runs.append(pack(one, 0, 0, "One call"))
    onecall = []
    for i, (dx, dy) in enumerate(SHIFTS):
        f = HERE / f"runs/onecall/pos{i}/trace.json"
        if f.exists():
            p = pack(f, dx, dy, "")
            onecall.append({"iou": p["iou"], "calls": p["calls"], "cost": p["cost"],
                            "tokens": json.loads(f.read_text())["input_tokens"],
                            "hit": p["iou"] >= 0.5})
    bench1 = load_bench_dir("bench", "grid.jpg")
    bench2 = load_bench_dir("bench_v3", "grid_v2.jpg")
    abl = bench1["ablation"] if bench1 else None
    one_sum_p = HERE / "bench_onecall/summary.json"
    one_bench = json.loads(one_sum_p.read_text()) if one_sum_p.exists() else None
    if one_bench is not None:
        one_bench["center_hits"] = center_hits_for("bench_onecall")
    seq_em_p = HERE / "runs/v4_final/summary.json"
    seq_one_p = HERE / "runs/onecall_timed/summary.json"
    timing = {
        "em_sequential": json.loads(seq_em_p.read_text()) if seq_em_p.exists() else None,
        "onecall_sequential": json.loads(seq_one_p.read_text()) if seq_one_p.exists() else None,
    }
    payload = {
        "runs": runs,
        "bench": bench1,
        "bench_v2": bench2,
        "ablation": abl,
        "onecall": onecall,
        "onecall_bench": one_bench,
        "timing": timing,
    }
    (OUT / "runs.json").write_text(json.dumps(payload, separators=(",", ":")))
    Image.open(HERE / "ref/puzzle.jpg").convert("RGB").save(OUT / "puzzle.jpg", quality=88)
    logo = Image.open(HERE / "ref/logo.png").convert("RGB")
    logo.thumbnail((240, 240))
    logo.save(OUT / "logo.png")
    print(f"{len(runs)} runs, r1={'yes' if bench1 else 'no'}, r2={'yes' if bench2 else 'no'}, "
          f"runs.json {(OUT / 'runs.json').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
