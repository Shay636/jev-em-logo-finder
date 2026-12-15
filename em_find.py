#!/usr/bin/env python3
"""Jev + EM: find a needle (the TypeSafe logo) in a haystack image.

Every round is ONE Jev request.

  E-step  Tile the current search region(s) with overlapping square tiles and ask a
          single Choice question whose options ARE the tiles (images as criteria).
          Jev returns a calibrated probability for every tile: a posterior over
          where the logo is.
  M-step  Fit a 1- or 2-component Gaussian mixture to that posterior with weighted
          EM (tile centers weighted by Jev's probabilities, plus each tile's own
          spread). Each component's mean and 2-sigma extent becomes the next region.
          A confident Jev means a tight Gaussian, so the zoom is driven by Jev's
          own uncertainty, not by fixed quadrants.

When the region is about logo-sized, one last request asks a Box (where exactly)
and a Noul (is it really there). If the Noul says no, we backtrack to the
runner-up mixture component.

Usage:  python em_find.py [haystack] [needle] [--out out_dir]
Needs:  TYPESAFE_API_KEY in the environment or in a .env file (cwd, script dir, ~).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.14.0"
PRICE_PER_TOKEN = 42 / 1e9

DESCRIPTION = (
    "the TypeSafe logo: a tall, narrow, angular 'S' built from two interlocking "
    "isometric blocks, drawn as a wireframe of thin outlines (not a filled shape). "
    "In the scene it is small, drawn in thin pink lines on black, surrounded by "
    "many filled pink blobs and some other outline icons such as hexagons, cubes "
    "and triangles. Match it by shape, not color: the reference is shown in other colors."
)

FIRST_TILE = int(os.environ.get("EM_FIRST_TILE", 280))   # tile side (px) in round 1
FIRST_GRID = (8, 4)                                      # 32 overlapping tiles in round 1 (81x59 px overlap)
TILE_DIV = float(os.environ.get("EM_TILE_DIV", 2.5))     # later tiles: 4x4 overlapping fallback grid
TILE_PX = 448           # tiles are resized to at least this many px per side
STOP_SIDE = int(os.environ.get("EM_STOP", 160))         # stop zooming once a region is this small (px)
MAX_ROUNDS = 5
MAX_CALLS = 10
MIN_COMPONENT = 0.2     # mixture weight needed to keep a second component
ACCEPT = 0.35           # final Noul needed to accept a box
SPECULATE_SIDE = int(os.environ.get("EM_SPEC", 180))    # regions this small get a single Box + Noul
FANOUT_SIDE = int(os.environ.get("EM_FANOUT", 450))      # up to this, fan out 3x3 speculative crops
SPECULATE_ACCEPT = 0.6  # Noul needed to stop early on a speculative Box
SCENE_PX = 1100         # a region sent for Box is resized to at least this


# ---------------------------------------------------------------- Jev client
def load_key() -> str:
    if os.environ.get("TYPESAFE_API_KEY"):
        return os.environ["TYPESAFE_API_KEY"].strip()
    for env in (Path.cwd() / ".env", HERE / ".env", Path.home() / ".env"):
        if env.is_file():
            found = None
            for line in env.read_text().splitlines():
                name, _, value = line.strip().partition("=")
                if name.removeprefix("export ").strip() == "TYPESAFE_API_KEY" and value:
                    found = value.strip().strip("'\"")  # last one wins, like a shell
            if found:
                return found
    sys.exit("TYPESAFE_API_KEY not found (environment or .env in cwd, script dir or ~).")


class Jev:
    def __init__(self, key: str):
        self.key, self.calls, self.tokens, self.retries = key, 0, 0, 0
        self.api_seconds = 0.0
        self.call_seconds = []

    def ask(self, state, assets, questions) -> dict:
        if self.calls >= MAX_CALLS:
            raise RuntimeError(f"call budget of {MAX_CALLS} used up")
        body = json.dumps({"model": MODEL, "state": state, "assets": assets,
                           "questions": questions}).encode()
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   "TypeSafe-Danger-Zone-Images": "true",
                   "TypeSafe-Danger-Zone-Long-Context": "true"}
        tries = 10
        for attempt in range(tries):
            request = urllib.request.Request(URL, body, headers, method="POST")
            try:
                t_call = time.perf_counter()
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = json.load(response)
                dt = time.perf_counter() - t_call
                self.api_seconds += dt
                self.call_seconds.append(round(dt, 2))
                break
            except urllib.error.HTTPError as error:
                if error.code in (429, 500, 502, 503, 529) and attempt < tries - 1:
                    self.retries += 1
                    wait = float(error.headers.get("retry-after") or min(60, 2 ** attempt))
                    time.sleep(wait + random.random())
                    continue
                raise RuntimeError(f"Jev HTTP {error.code}: {error.read().decode()[:500]}") from None
            except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
                if attempt < tries - 1:  # dropped connection: safe to resend, nothing was answered
                    self.retries += 1
                    time.sleep(min(60, 2 ** attempt) + random.random())
                    continue
                raise RuntimeError(f"Jev unreachable: {error}") from None
        self.calls += 1
        self.tokens += data.get("usage", {}).get("input_tokens", 0)
        return data["answers"]


def asset(img: Image.Image, min_side: int = TILE_PX, fmt: str = "jpg") -> tuple[str, dict]:
    """Resize into Jev's 280..1568 px window and return (reference, asset)."""
    w, h = img.size
    scale = max(1.0, min_side / min(w, h))
    scale = min(scale, 1568 / max(w, h))
    if scale != 1.0:
        img = img.resize((max(280, round(w * scale)), max(280, round(h * scale))),
                         Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if fmt == "jpg":
        img.save(buf, "JPEG", quality=95)
    else:
        img.save(buf, "PNG", compress_level=6)
    ref = f"img-{uuid.uuid4().hex[:12]}"
    return ref, {"type": "image", "format": fmt,
                 "data_base64": base64.b64encode(buf.getvalue()).decode()}


# ---------------------------------------------------------------- geometry
def clamp_box(cx, cy, side, W, H):
    side = min(side, W, H)
    x0 = min(max(0, cx - side / 2), W - side)
    y0 = min(max(0, cy - side / 2), H - side)
    return (round(x0), round(y0), round(x0 + side), round(y0 + side))


def grid_tiles(region, nx, ny, side):
    """Fixed nx x ny grid of square tiles of `side` px spanning `region` edge to edge."""
    x0, y0, x1, y1 = region
    side = min(side, x1 - x0, y1 - y0)
    xs = [round(x0 + i * (x1 - x0 - side) / max(1, nx - 1)) for i in range(nx)]
    ys = [round(y0 + j * (y1 - y0 - side) / max(1, ny - 1)) for j in range(ny)]
    return [(x, y, x + side, y + side) for y in ys for x in xs]


def round_tiles(region, tile_side, round_no, board_size):
    """Call 1 uses 8x4 overlapping 280 px tiles (32 total); later rounds use a 4x4 fallback grid."""
    if round_no == 1 and tuple(region) == (0, 0, board_size[0], board_size[1]):
        return grid_tiles(region, *FIRST_GRID, tile_side)
    rside = max(region[2] - region[0], region[3] - region[1])
    return grid_tiles(region, 4, 4, max(90, math.ceil(rside * 0.4)))


def tile_region(region, side):
    """Square tiles of `side` px, stride side/2, covering `region` edge to edge."""
    x0, y0, x1, y1 = region
    side = min(side, x1 - x0, y1 - y0)

    def starts(a, b):
        n = max(1, math.ceil((b - a - side) / (side / 2)) + 1)
        return [round(a + i * (b - a - side) / max(1, n - 1)) for i in range(n)]

    return [(x, y, x + side, y + side) for y in starts(y0, y1) for x in starts(x0, x1)]


# ---------------------------------------------------------------- the EM bits
def mvn_logpdf(X, mu, cov):
    diff = X - mu
    inv = np.linalg.inv(cov)
    return -0.5 * (np.einsum("ni,ij,nj->n", diff, inv, diff)
                   + np.log(np.linalg.det(cov)) + 2 * math.log(2 * math.pi))


def fit_mixture(X, w, tile_var, k, iters=100):
    """Weighted EM for a k-component Gaussian mixture over tile centers.

    X: (n,2) tile centers, w: (n,) Jev probabilities, tile_var: (n,) the variance a
    uniform position inside each tile adds (side^2/12 per axis)."""
    w = w / w.sum()
    mu = [X[np.argmax(w)]]
    if k == 2:
        far = w * np.linalg.norm(X - mu[0], axis=1)
        mu.append(X[np.argmax(far)])
    mu = np.array(mu, float)
    base = float(np.average(tile_var, weights=w))
    cov = np.array([np.eye(2) * base * 4 for _ in range(k)])
    pi = np.full(k, 1 / k)
    for _ in range(iters):
        logp = np.stack([np.log(pi[j] + 1e-12) + mvn_logpdf(X, mu[j], cov[j]) for j in range(k)], 1)
        logp -= logp.max(1, keepdims=True)
        r = np.exp(logp)
        r /= r.sum(1, keepdims=True)
        rw = r * w[:, None]
        nk = rw.sum(0) + 1e-12
        pi = nk / nk.sum()
        mu = (rw.T @ X) / nk[:, None]
        for j in range(k):
            d = X - mu[j]
            spread = (rw[:, j, None] * d).T @ d / nk[j]
            within = float((rw[:, j] * tile_var).sum() / nk[j])
            cov[j] = spread + np.eye(2) * within
    return pi, mu, cov


GRID = 6  # px between posterior samples


def posterior_map(tiles, probs, W, H, normalize: bool = True):
    """Pixel posterior from overlapping tiles: average probability per covering
    tile so edges (1-2 tiles) sit on the same scale as the interior (4 tiles),
    then square so high-agreement regions dominate."""
    gx = np.arange(GRID / 2, W, GRID)
    gy = np.arange(GRID / 2, H, GRID)
    dens = np.zeros((len(gy), len(gx)))
    cnt = np.zeros((len(gy), len(gx)))
    for (a, b, c, d), p in zip(tiles, probs):
        ys = slice(np.searchsorted(gy, b), np.searchsorted(gy, d))
        xs = slice(np.searchsorted(gx, a), np.searchsorted(gx, c))
        dens[ys, xs] += p
        cnt[ys, xs] += 1.0
    if normalize:
        dens = np.where(cnt > 0, dens / np.maximum(cnt, 1.0), 0.0)
    dens = dens ** 2
    return gx, gy, dens / max(dens.sum(), 1e-12)


def m_step(tiles, probs, W, H):
    gx, gy, dens = posterior_map(tiles, probs, W, H)
    keep = dens > dens.max() * 0.02
    yy, xx = np.nonzero(keep)
    X = np.stack([gx[xx], gy[yy]], 1)
    w = dens[keep]
    floor = np.full(len(X), GRID ** 2 / 12)
    pi, mu, cov = fit_mixture(X, w, floor, 1)
    side = tiles[0][2] - tiles[0][0]
    if len(X) >= 3:
        pi2, mu2, cov2 = fit_mixture(X, w, floor, 2)
        if pi2.min() >= MIN_COMPONENT and np.linalg.norm(mu2[0] - mu2[1]) > side / 2:
            pi, mu, cov = pi2, mu2, cov2
    order = np.argsort(-pi)
    return [{"weight": float(pi[j]), "mean": mu[j].tolist(), "cov": cov[j].tolist()} for j in order]


def next_region(component, tile_side, prev_side, W, H):
    sd = math.sqrt(max(np.linalg.eigvalsh(np.array(component["cov"]))))
    side = 4 * sd                                   # mean +- 2 sigma
    side = max(side, 0.6 * tile_side, 160)          # keep a margin around the overlap
    side = min(side, 0.75 * prev_side)              # always make progress
    return clamp_box(*component["mean"], side, W, H)


# ---------------------------------------------------------------- search
def locate_questions(scene="scene", suffix=""):
    return {
        "box" + suffix: {"type": "box", "instructions": f"the target logo in `{scene}`: " + DESCRIPTION +
                         " The reference image is `logo`."},
        "present" + suffix: {"type": "noul", "instructions": "The target is " + DESCRIPTION +
                             f" The reference image is `logo`. Does `{scene}` contain the complete "
                             "target logo, not merely a similar outline icon?"},
    }


def read_box(ans, region, suffix=""):
    b = ans["box" + suffix]["box"]
    x0, y0, x1, y1 = region
    w, h = x1 - x0, y1 - y0
    box = (x0 + b["left"] * w, y0 + b["top"] * h, x0 + b["right"] * w, y0 + b["bottom"] * h)
    return {"region": region, "box": [round(v, 1) for v in box],
            "present": ans["present" + suffix]["noul"],
            "box_confidence": ans["box" + suffix].get("confidence")}


def speculative_crops(region):
    """Crops small enough for a reliable Box: the region itself if tiny, or 5
    overlapping crops (4 corners + center) covering the region with wide overlap."""
    x0, y0, x1, y1 = region
    side = max(x1 - x0, y1 - y0)
    if side <= SPECULATE_SIDE:
        return [region]
    if side <= FANOUT_SIDE:
        cs = round(side * 0.62)
        corners = grid_tiles(region, 2, 2, cs)
        mx = round((x0 + x1 - cs) / 2)
        my = round((y0 + y1 - cs) / 2)
        return corners + [(mx, my, mx + cs, my + cs)]
    return []


def consensus(candidates):
    """Cluster agreeing boxes by location, then take the symmetric weighted median
    of each edge in the winning cluster. Weight = Noul presence x Box confidence."""
    groups = group_votes(candidates)
    members = groups[0]["members"] if groups else candidates
    w = np.array([c["present"] * (c["box_confidence"] or 0.5) for c in members]) + 1e-9

    def wmedian(values):
        order = np.argsort(values)
        v, wo = np.array(values)[order], w[order]
        cw = np.cumsum(wo) - 0.5 * wo
        return float(np.interp(0.5 * wo.sum(), cw, v))

    box = [round(wmedian([c["box"][k] for c in members]), 1) for k in range(4)]
    return {"region": None, "box": box, "votes": len(members),
            "present": float(np.average([c["present"] for c in members], weights=w)),
            "box_confidence": float(np.average([c["box_confidence"] or 0.5 for c in members], weights=w))}


def e_step(jev, board, logo_ref, logo_asset, regions, round_no):
    """One request: Choice over overlapping tiles (E-step)."""
    tiles, owner = [], []
    for i, (region, tile_side) in enumerate(regions):
        for t in round_tiles(region, tile_side, round_no, board.size):
            tiles.append(t)
            owner.append(i)
    assets = {logo_ref: logo_asset}
    state = {"logo": logo_ref}
    criteria = {}
    for i, t in enumerate(tiles):
        ref, a = asset(board.crop(t))
        assets[ref] = a
        criteria[f"tile_{i:02d}"] = ref
    criteria["none"] = "None of the tiles contains the complete logo."
    questions = {"where": {
        "type": "choice",
        "instructions": ("The target is " + DESCRIPTION + " The reference image is `logo`. "
                         "Each option is a crop of one large scene. Which crop contains the "
                         "complete target logo? Overlapping crops may both contain it; pick "
                         "the one that shows it most completely. Similar-looking hexagon or "
                         "cube outlines are not the target."),
        "criteria": criteria}}
    answers = jev.ask(state, assets, questions)
    probs = answers["where"]["probabilities"]
    p = [probs.get(f"tile_{i:02d}", 0.0) for i in range(len(tiles))]
    return {"round": round_no, "regions": [r for r, _ in regions], "tiles": tiles,
            "probs": p, "none": probs.get("none", 0.0),
            "confidence": answers["where"].get("confidence"),
            "candidates": []}


def speculate_only(jev, board, logo_ref, logo_asset, region, round_no):
    """One request: Box + Noul on 5 overlapping crops (4 corners + center), no fallback Choice."""
    crops = speculative_crops(region)
    assets = {logo_ref: logo_asset}
    state = {"logo": logo_ref}
    questions = {}
    for k, crop in enumerate(crops):
        ref, a = asset(board.crop(crop), SCENE_PX)
        assets[ref] = a
        state[f"scene_{k}"] = ref
        questions.update(locate_questions(f"scene_{k}", f"_{k}"))
    answers = jev.ask(state, assets, questions)
    return {"round": round_no, "regions": [region], "tiles": [],
            "probs": [], "none": 0.0, "confidence": None,
            "candidates": [read_box(answers, c, f"_{k}") for k, c in enumerate(crops)],
            "components": [], "next": []}


def locate(jev, board, logo_ref, logo_asset, region):
    ref, a = asset(board.crop(region), SCENE_PX)
    ans = jev.ask({"logo": logo_ref, "scene": ref}, {logo_ref: logo_asset, ref: a}, locate_questions())
    return read_box(ans, region)


def find(board: Image.Image, logo: Image.Image, key: str | None = None, log=print):
    t0 = time.perf_counter()
    jev = Jev(key or load_key())
    W, H = board.size
    logo_ref, logo_asset = asset(logo.convert("RGB"), 400)
    trace, attempts, backlog, tried_spec = [], [], [], set()
    regions = [((0, 0, W, H), FIRST_TILE)]
    prev_side = max(W, H)
    result = None
    for round_no in range(1, MAX_ROUNDS + 1):
        if len(regions) == 1:
            reg = regions[0][0]
            rside = max(reg[2] - reg[0], reg[3] - reg[1])
            if rside <= FANOUT_SIDE and reg not in tried_spec:
                tried_spec.add(reg)
                step = speculate_only(jev, board, logo_ref, logo_asset, reg, round_no)
                trace.append(step)
                log(f"round {round_no}: {len(step['candidates'])} crops (box + noul)")
                for spec in step["candidates"]:
                    attempts.append(spec)
                    log(f"  speculative box {spec['box']} present={spec['present']:.2f}")
                agree = [c for c in step["candidates"] if c["present"] >= SPECULATE_ACCEPT]
                if agree:
                    result = consensus(agree)
                    log(f"  consensus of {len(agree)} crops: {result['box']}")
                    break
                continue
        step = e_step(jev, board, logo_ref, logo_asset, regions, round_no)
        tile_side = regions[0][1]
        comps = m_step(step["tiles"], step["probs"], W, H)
        step["components"] = comps
        nxt = [next_region(c, tile_side, prev_side, W, H) for c in comps]
        step["next"] = nxt
        trace.append(step)
        top = max(step["probs"])
        log(f"round {round_no}: {len(step['tiles'])} tiles, top p={top:.2f}, none={step['none']:.2f}, "
            f"{len(comps)} component(s) w={[round(c['weight'], 2) for c in comps]}")
        backlog = [(n, round_no) for n in nxt[1:]] + backlog
        side = nxt[0][2] - nxt[0][0]
        if side <= STOP_SIDE:
            break
        prev_side = side
        regions = [(nxt[0], max(90, round(side / TILE_DIV)))]
    # Final: Box + Noul on the best region; backtrack to runner-up components if rejected.
    last_next = next((s["next"][0] for s in reversed(trace) if s.get("next")), regions[0][0])
    candidates = [] if result else [last_next] + [n for n, _ in backlog]
    for region in candidates:
        if jev.calls >= MAX_CALLS:
            break
        attempt = locate(jev, board, logo_ref, logo_asset, region)
        attempts.append(attempt)
        log(f"locate {region}: present={attempt['present']:.2f} box={attempt['box']}")
        if attempt["present"] >= ACCEPT:
            result = attempt
            break
    if result is None and attempts:
        result = max(attempts, key=lambda a: a["present"])
    return {"found": bool(result and result["present"] >= ACCEPT),
            "box": result["box"] if result else None,
            "present": result["present"] if result else 0.0,
            "calls": jev.calls, "input_tokens": jev.tokens, "retries": jev.retries,
            "cost_usd": jev.tokens * PRICE_PER_TOKEN,
            "seconds": round(time.perf_counter() - t0, 2),
            "api_seconds": round(jev.api_seconds, 2),
            "call_seconds": list(jev.call_seconds),
            "trace": trace, "attempts": attempts}


# ---------------------------------------------------------------- one call
ONE_CALL_CROP = int(os.environ.get("EM_ONE_CROP", 216))  # crop side (px), Box is reliable at this size
ONE_CALL_PX = int(os.environ.get("EM_ONE_PX", 560))      # each crop is sent at least this big
GROUP_RADIUS = 25                                         # yes-votes this close are the same object
ONE_CALL_VOTE = float(os.environ.get("EM_ONE_VOTE", 0.3)) # crops at or above this vote; grouping decides


def group_votes(candidates):
    """Group yes-votes whose boxes land on the same spot. The real logo sits in several
    overlapping crops that agree; a lookalike usually fools only one."""
    groups = []
    for c in sorted(candidates, key=lambda c: -c["present"]):
        cx, cy = (c["box"][0] + c["box"][2]) / 2, (c["box"][1] + c["box"][3]) / 2
        for g in groups:
            if abs(g["cx"] - cx) <= GROUP_RADIUS and abs(g["cy"] - cy) <= GROUP_RADIUS:
                g["members"].append(c)
                break
        else:
            groups.append({"cx": cx, "cy": cy, "members": [c]})
    for g in groups:
        g["weight"] = sum(m["present"] * (m["box_confidence"] or 0.5) for m in g["members"])
    return sorted(groups, key=lambda g: -g["weight"])


def find_one_call(board: Image.Image, logo: Image.Image, key: str | None = None, log=print):
    """Everything in ONE request: Box + Noul on every overlapping crop of the whole image."""
    t0 = time.perf_counter()
    jev = Jev(key or load_key())
    W, H = board.size
    logo_ref, logo_asset = asset(logo.convert("RGB"), 400)
    crops = tile_region((0, 0, W, H), ONE_CALL_CROP)
    assets, questions = {logo_ref: logo_asset}, {}
    for k, crop in enumerate(crops):
        ref, a = asset(board.crop(crop), ONE_CALL_PX, "jpg")
        assets[ref] = a
        # The crop goes inside its own two questions, so each question sees only its crop.
        questions[f"box_{k}"] = {"type": "box", "instructions":
                                 f"the target logo in this image: {ref} . " + DESCRIPTION +
                                 " The reference image is `logo`."}
        questions[f"present_{k}"] = {"type": "noul", "instructions":
                                     "The target is " + DESCRIPTION + " The reference image is "
                                     "`logo`. Does this image contain the complete target logo, "
                                     f"not merely a similar outline icon? {ref}"}
    log(f"one call: {len(crops)} crops, {len(questions)} questions")
    ans = jev.ask({"logo": logo_ref}, assets, questions)
    cands = [read_box(ans, c, f"_{k}") for k, c in enumerate(crops)]
    yes = [c for c in cands if c["present"] >= ONE_CALL_VOTE]
    groups = group_votes(yes)
    log(f"  {len(yes)} crops say yes, in {len(groups)} spot(s): "
        f"{[(len(g['members']), round(g['weight'], 2)) for g in groups[:4]]}")
    if groups:
        result = consensus(groups[0]["members"])
    else:
        best = max(cands, key=lambda c: c["present"])
        result = best
    total = sum(c["present"] for c in cands) or 1.0
    step = {"round": 1, "regions": [(0, 0, W, H)], "tiles": crops,
            "probs": [c["present"] / total for c in cands], "none": 0.0, "confidence": None,
            "components": [], "next": [], "candidates": cands,
            "groups": [{"cx": g["cx"], "cy": g["cy"], "votes": len(g["members"]),
                        "weight": g["weight"]} for g in groups]}
    return {"found": bool(result["present"] >= ACCEPT), "box": result["box"],
            "present": result["present"], "calls": jev.calls, "input_tokens": jev.tokens,
            "retries": jev.retries, "cost_usd": jev.tokens * PRICE_PER_TOKEN,
            "seconds": round(time.perf_counter() - t0, 2),
            "api_seconds": round(jev.api_seconds, 2),
            "call_seconds": list(jev.call_seconds),
            "trace": [step], "attempts": cands}


# ---------------------------------------------------------------- pictures
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def heat_frame(board, step=None, result=None, label=""):
    W, H = board.size
    base = np.asarray(board.convert("RGB"), float) * 0.35
    if step is not None and step.get("tiles"):
        _, _, small = posterior_map(step["tiles"], step["probs"], W, H)
        dens = np.asarray(Image.fromarray((small / max(small.max(), 1e-12) * 255).astype("uint8"))
                          .resize((W, H), Image.Resampling.BILINEAR), float)
        if dens.max() > 0:
            v = (dens / dens.max())[..., None] ** 0.5
            heat = np.concatenate([np.clip(v * 2 - 1, 0, 1), np.clip(v * 2, 0, 1), np.clip(v * 2, 0, 1)], 2)
            base = base * (1 - 0.75 * v) + 255 * heat * 0.75 * v
    img = Image.fromarray(base.clip(0, 255).astype("uint8"))
    draw = ImageDraw.Draw(img)
    if step is not None:
        for r in step["regions"]:
            draw.rectangle(r, outline=(90, 160, 255), width=3)
        for comp in step["components"]:
            (mx, my), cov = comp["mean"], np.array(comp["cov"])
            vals, vecs = np.linalg.eigh(cov)
            ang = np.linspace(0, 2 * math.pi, 90)
            pts = (vecs @ (2 * np.sqrt(vals)[:, None] * np.stack([np.cos(ang), np.sin(ang)]))).T + (mx, my)
            draw.line([tuple(p) for p in pts] + [tuple(pts[0])], fill=(255, 220, 0), width=3)
            draw.ellipse((mx - 5, my - 5, mx + 5, my + 5), fill=(255, 220, 0))
        for n in step["next"]:
            draw.rectangle(n, outline=(255, 255, 255), width=2)
    if result and result.get("box"):
        x0, y0, x1, y1 = result["box"]
        draw.rectangle((x0 - 6, y0 - 6, x1 + 6, y1 + 6), outline=(0, 255, 90), width=5)
    if label:
        f = _font(max(18, W // 55))
        draw.rectangle((0, 0, W, f.size + 18), fill=(0, 0, 0))
        draw.text((12, 8), label, fill=(255, 255, 255), font=f)
    return img


def save_pictures(board, run, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    frames = [heat_frame(board, label="Jev + EM: where is the TypeSafe logo?")]
    for step in run["trace"]:
        n = len(step["tiles"])
        if n:
            lbl = (f"Call {step['round']}: 1 Choice over {n} tiles. E-step = Jev's posterior, "
                   f"M-step = Gaussian (yellow) sets the next zoom (white)")
        else:
            lbl = f"Call {step['round']}: {len(step['candidates'])} overlapping crops (Box + Noul)"
        frames.append(heat_frame(board, step, label=lbl))
    final = heat_frame(board, run["trace"][-1], run, label=(
        f"Found in {run['calls']} Jev calls  ·  present {run['present']:.0%}  ·  "
        f"${run['cost_usd']:.5f}" if run["found"] else f"Not found ({run['calls']} calls)"))
    if run.get("box"):
        # Zoomed inset so the find is visible at tweet size, linked to the spot.
        x0, y0, x1, y1 = run["box"]
        pad = 30
        crop = (round(x0) - pad, round(y0) - pad, round(x1) + pad, round(y1) + pad)
        inset = board.crop(crop)
        scale = max(4, round(board.height * 0.42 / inset.height))
        inset = inset.resize((inset.width * scale, inset.height * scale), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(inset)
        d.rectangle(((x0 - crop[0]) * scale, (y0 - crop[1]) * scale, (x1 - crop[0]) * scale, (y1 - crop[1]) * scale),
                    outline=(0, 255, 90), width=max(3, scale // 2))
        ix = 20 if (x0 + x1) / 2 > board.width / 2 else board.width - inset.width - 20
        iy = board.height - inset.height - 20
        fd = ImageDraw.Draw(final)
        fd.line(((x0 + x1) / 2, (y0 + y1) / 2, ix + inset.width / 2, iy + inset.height / 2),
                fill=(0, 255, 90), width=3)
        fd.rectangle((ix - 4, iy - 4, ix + inset.width + 4, iy + inset.height + 4), fill=(0, 255, 90))
        final.paste(inset, (ix, iy))
    frames.append(final)
    width = 1200
    frames = [f.resize((width, round(f.height * width / f.width)), Image.Resampling.LANCZOS) for f in frames]
    frames[0].save(out / "em_search.gif", save_all=True, append_images=frames[1:],
                   duration=[1200] + [1800] * (len(frames) - 2) + [4000], loop=0)
    frames[-1].save(out / "result.png")
    if run.get("box"):
        x0, y0, x1, y1 = run["box"]
        pad = 40
        zoom = board.crop((round(x0) - pad, round(y0) - pad, round(x1) + pad, round(y1) + pad))
        zoom.resize((zoom.width * 6, zoom.height * 6), Image.Resampling.NEAREST).save(out / "zoom.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("haystack", nargs="?", default=str(HERE / "ref" / "puzzle.jpg"))
    ap.add_argument("needle", nargs="?", default=str(HERE / "ref" / "logo.png"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--one-call", action="store_true", help="everything in a single Jev request")
    args = ap.parse_args()
    board = ImageOps.exif_transpose(Image.open(args.haystack)).convert("RGB")
    logo = ImageOps.exif_transpose(Image.open(args.needle)).convert("RGB")
    run = (find_one_call if args.one_call else find)(board, logo)
    out = Path(args.out)
    save_pictures(board, run, out)
    (out / "trace.json").write_text(json.dumps(run, indent=1))
    summary = {k: run[k] for k in ("found", "box", "present", "calls", "input_tokens", "cost_usd")}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
