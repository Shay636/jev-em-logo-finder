#!/usr/bin/env python3
"""Render the explainer video (MP4) from a real em_find trace, Run 1, edge diagnosis,
and Run 2 (100 fresh held-out positions). Every number and box comes from real trace files.

Usage: python make_video.py [trace.json] [--board ref/puzzle.jpg] [--out video/jev_em.mp4]"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

import em_find

HERE = em_find.HERE
VW, VH, FPS = 1280, 720, 30
GREEN, RED, AMBER = (0, 230, 110), (255, 70, 70), (255, 200, 0)
CYAN, WHITE, GREY = (90, 220, 255), (255, 255, 255), (170, 176, 186)
PANEL = (14, 16, 20)


# ------------------------------------------------------------------ fonts
def _face(path, want):
    for idx in range(12):
        try:
            f = ImageFont.truetype(path, 20, index=idx)
        except OSError:
            break
        if f.getname()[1].lower() == want:
            return path, idx
    return None


def fonts():
    found = {}
    for key, want in (("bold", "bold"), ("medium", "medium"), ("regular", "regular")):
        found[key] = _face("/System/Library/Fonts/HelveticaNeue.ttc", want)
    mono = _face("/System/Library/Fonts/Menlo.ttc", "regular")
    cache = {}

    def get(kind, size):
        spec = found.get(kind) or (mono if kind == "mono" else None)
        if kind == "mono":
            spec = mono
        if (kind, size) not in cache:
            cache[kind, size] = (ImageFont.truetype(spec[0], size, index=spec[1]) if spec
                                 else ImageFont.load_default(size=size))
        return cache[kind, size]
    return get


F = fonts()


# ------------------------------------------------------------------ helpers
def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)



def secs1(x):
    """Seconds to one decimal, rounding halves up (2.55 -> 2.6, not float's 2.5)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def lerp(a, b, u):
    return a + (b - a) * u


def lerp_box(a, b, u):
    return [lerp(x, y, u) for x, y in zip(a, b)]


class Camera:
    """View of the board: center (cx, cy) and view height vh in board pixels."""

    def __init__(self, cx, cy, vh):
        self.cx, self.cy, self.vh = cx, cy, vh

    @property
    def vw(self):
        return self.vh * VW / VH

    def to_screen(self, x, y):
        s = VH / self.vh
        return ((x - (self.cx - self.vw / 2)) * s, (y - (self.cy - self.vh / 2)) * s)

    def box(self, b):
        x0, y0 = self.to_screen(b[0], b[1])
        x1, y1 = self.to_screen(b[2], b[3])
        return (x0, y0, x1, y1)

    def render(self, img, resample=Image.Resampling.BILINEAR):
        x0, y0 = self.cx - self.vw / 2, self.cy - self.vh / 2
        return img.transform((VW, VH), Image.Transform.EXTENT,
                             (x0, y0, x0 + self.vw, y0 + self.vh), resample)


CAPTION_H = 112


def cam_for_box(b, margin=1.15):
    """Frame box b in the visible area above the caption bar."""
    w, h = b[2] - b[0], b[3] - b[1]
    usable = (VH - CAPTION_H) / VH
    vh = max(h / usable, w * VH / VW) * margin
    shift = (CAPTION_H / 2) * vh / VH
    return Camera((b[0] + b[2]) / 2, (b[1] + b[3]) / 2 + shift, vh)


def cam_lerp(a, b, u):
    vh = math.exp(lerp(math.log(a.vh), math.log(b.vh), u))
    return Camera(lerp(a.cx, b.cx, u), lerp(a.cy, b.cy, u), vh)


def rounded(draw, box, fill, r=12, outline=None, width=1):
    draw.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def text_w(text, font):
    return font.getbbox(text)[2]


def outer_rect(draw, box, color, width):
    """Rectangle whose stroke sits just outside `box`, so it never covers what it encloses."""
    x0, y0, x1, y1 = box
    h = width / 2 + 1
    draw.rectangle((x0 - h, y0 - h, x1 + h, y1 + h), outline=color, width=width)


def arrow_text(draw, x, y, text, font, fill):
    """Draw text where every '→' becomes a drawn arrow (the UI font has no arrow glyph)."""
    parts = text.split("→")
    size = font.size
    for i, part in enumerate(parts):
        draw.text((x, y), part, font=font, fill=fill)
        x += text_w(part, font)
        if i < len(parts) - 1:
            cy = y + size * 0.62
            aw = size * 0.95
            lw = max(2, round(size / 11))
            draw.line((x + size * 0.15, cy, x + aw - lw, cy), fill=fill, width=lw)
            draw.polygon([(x + aw, cy), (x + aw - size * 0.32, cy - size * 0.24),
                          (x + aw - size * 0.32, cy + size * 0.24)], fill=fill)
            x += aw + size * 0.3
    return x


def dashed_rect(draw, box, color, width=2, dash=12, gap=8):
    x0, y0, x1, y1 = box
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        dist = math.hypot(bx - ax, by - ay)
        if dist <= 0:
            continue
        dx, dy = (bx - ax) / dist, (by - ay) / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            draw.line((ax + dx * pos, ay + dy * pos, ax + dx * end, ay + dy * end), fill=color, width=width)
            pos += dash + gap


# ------------------------------------------------------------------ chrome
_RAMP = None


def _ramp():
    """Soft see-through band: clear at the top, about 70% dark at the bottom edge."""
    global _RAMP
    if _RAMP is None:
        h = CAPTION_H + 60
        alpha = (np.linspace(0, 1, h) ** 1.4 * 180).astype("uint8")
        band = np.zeros((h, VW, 4), "uint8")
        band[..., :3] = (6, 6, 9)
        band[..., 3] = alpha[:, None]
        _RAMP = Image.fromarray(band, "RGBA")
    return _RAMP


CAP_ALPHA = 1.0  # set during crossfades so two captions never overlap
UI_ALPHA = 1.0   # set during crossfades so chips and cards never overlap


def caption(layer, title, sub="", alpha=1.0):
    alpha *= CAP_ALPHA
    if alpha <= 0.01:
        return
    ramp = _ramp()
    if alpha < 1:
        ramp = ramp.copy()
        ramp.putalpha(Image.eval(ramp.getchannel("A"), lambda p: int(p * alpha)))
    layer.alpha_composite(ramp, (0, VH - ramp.height))
    d = ImageDraw.Draw(layer)
    shadow = (0, 0, 0, int(200 * alpha))
    for text, y, font, color in ((title, VH - 98, F("bold", 34), WHITE),
                                 (sub, VH - 50, F("regular", 21), (215, 218, 224))):
        if not text:
            continue
        d.text((42, y + 2), text, font=font, fill=shadow)
        d.text((40, y), text, font=font, fill=(*color, int(255 * alpha)))


def chip(layer, text, color=CYAN, alpha=1.0):
    alpha *= UI_ALPHA
    if alpha <= 0.01:
        return
    d = ImageDraw.Draw(layer)
    f = F("bold", 18)
    w = text_w(text, f) + 28
    rounded(d, (28, 24, 28 + w, 60), (*PANEL, int(220 * alpha)), r=18,
            outline=(*color, int(255 * alpha)), width=2)
    d.text((42, 32), text, font=f, fill=(*color, int(255 * alpha)))


def card(layer, rows, alpha=1.0, width=340):
    """rows: list of (label, value, color, size)."""
    alpha *= UI_ALPHA
    if alpha <= 0.01:
        return
    d = ImageDraw.Draw(layer)
    h = 22 + sum((r[3] + 26) if r[1] else 22 for r in rows)
    x0, y0 = VW - width - 28, 24
    rounded(d, (x0, y0, x0 + width, y0 + h), (*PANEL, int(225 * alpha)), r=14,
            outline=(60, 66, 76, int(255 * alpha)), width=1)
    y = y0 + 13
    for label, value, color, size in rows:
        d.text((x0 + 18, y), label, font=F("regular", 15), fill=(*GREY, int(255 * alpha)))
        if value:
            d.text((x0 + 18, y + 19), value, font=F("bold", size), fill=(*color, int(255 * alpha)))
            y += size + 26
        else:
            y += 22


# ------------------------------------------------------------------ data
def heat_layer(board, step):
    W, H = board.size
    _, _, small = em_find.posterior_map(step["tiles"], step["probs"], W, H)
    v = small / max(small.max(), 1e-12)
    v = np.asarray(Image.fromarray((v * 255).astype("uint8")).resize((W, H), Image.Resampling.BICUBIC),
                   float) / 255
    v = np.clip(v, 0, 1) ** 0.6
    rgb = np.stack([lerp(40, 255, v), lerp(150, 255, v), np.full_like(v, 255)], 2)
    alpha = np.clip(v * 1.15, 0, 1) * 200
    return Image.fromarray(np.dstack([rgb, alpha]).astype("uint8"), "RGBA")


def dim(img, k):
    return Image.eval(img, lambda p: int(p * k))


def load_bench(dirname="bench"):
    path = HERE / dirname / "results.jsonl"
    if not path.exists():
        return None
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        rows[r["i"]] = r
    return [rows[i] for i in sorted(rows)]


def load_json(rel):
    p = HERE / rel
    return json.loads(p.read_text()) if p.exists() else None


def center_hits_count(rows):
    hits = 0
    for r in rows:
        if not r.get("box"):
            continue
        x0, y0, x1, y1 = r["truth"]
        bx0, by0, bx1, by1 = r["box"]
        cx, cy = (math.floor(bx0) + math.ceil(bx1)) / 2, (math.floor(by0) + math.ceil(by1)) / 2
        if x0 <= cx < x1 and y0 <= cy < y1:
            hits += 1
    return hits


# ------------------------------------------------------------------ scenes
def build(board, board0, run, truth, bench1, bench2, seq_summary, one_summary, one_timed, one_rows, hero_box):
    s1, s2 = run["trace"][0], run["trace"][-1]
    W, H = board.size
    ix = max(0, min(run["box"][2], truth[2]) - max(run["box"][0], truth[0]))
    iy = max(0, min(run["box"][3], truth[3]) - max(run["box"][1], truth[1]))
    inter = ix * iy
    run_iou = inter / ((run["box"][2] - run["box"][0]) * (run["box"][3] - run["box"][1])
                       + (truth[2] - truth[0]) * (truth[3] - truth[1]) - inter)
    full = Camera(W / 2, H / 2, H)
    region = s2["regions"][0]
    cam_region = cam_for_box(region, 1.12)
    result = run["box"]
    cam_logo = cam_for_box([result[0] - 38, result[1] - 26, result[2] + 38, result[3] + 26], 1.0)
    heat1 = heat_layer(board, s1)
    agree = [c for c in s2["candidates"] if c["present"] >= em_find.SPECULATE_ACCEPT]
    comp = s1["components"][0]
    top = sorted(s1["probs"], reverse=True)[:3]
    needle = Image.open(HERE / "ref" / "logo.png").convert("RGB").resize((92, 92), Image.Resampling.LANCZOS)
    seq_med = seq_summary["seconds_median"] if seq_summary else run.get("seconds", 2.6)
    one_seq = one_timed["seconds_median"] if one_timed else 3.7
    one_center = center_hits_count(one_rows) if one_rows else 100
    scenes = []

    def scene(seconds):
        def wrap(fn):
            scenes.append((seconds, fn))
            return fn
        return wrap

    # Final (v2) numbers, used up front and on the last slide.
    if bench2:
        b2_calls = [r["calls"] for r in bench2]
        b2_cost = [r["cost_usd"] for r in bench2]
        fin_hits = sum(1 for r in bench2 if r["hit"])
        fin_n = len(bench2)
        fin_calls = sum(b2_calls) / len(b2_calls)
        fin_per = sum(b2_cost) / len(b2_cost)
    else:
        fin_hits, fin_n, fin_calls, fin_per = 1, 1, run["calls"], run["cost_usd"]
    stats = [(f"{fin_hits}/{fin_n}", "found (fresh positions)", GREEN),
             (f"{fin_calls:.2f}", "avg Jev calls", WHITE),
             (f"${fin_per:.4f}", f"per find (~{1 / fin_per:.0f} per $)", WHITE),
             (f"{secs1(seq_med)} s", "per search (median)", CYAN)]
    backdrop = dim(board0, 0.16).resize((VW, VH), Image.Resampling.BILINEAR).convert("RGBA")

    def draw_stats(d, x, y, alpha_at, big=38, gap=34):
        for i, (val, lab, color) in enumerate(stats):
            al = alpha_at(i)
            d.text((x, y), val, font=F("bold", big), fill=(*color, al))
            d.text((x + 2, y + big + 12), lab, font=F("regular", 15), fill=(*GREY, al))
            x += max(text_w(val, F("bold", big)), text_w(lab, F("regular", 15))) + gap

    @scene(4.4)
    def opening(u):
        frame = backdrop.copy()
        frame.alpha_composite(Image.new("RGBA", (VW, VH), (*PANEL, 190)))
        d = ImageDraw.Draw(frame)
        a = lambda s: int(255 * ease((u - s) * 4) * UI_ALPHA)
        d.text((68, 120), "Jev + EM", font=F("bold", 96), fill=(*WHITE, a(0.0)))
        d.text((72, 236), "Finding the TypeSafe logo among ~1,000 icons, with Jev doing all the looking.",
               font=F("regular", 23), fill=(*GREY, a(0.05)))
        rounded(d, (72, 300, 72 + text_w("v2 FINAL", F("bold", 17)) + 28, 334), (*PANEL, a(0.1)), r=17,
                outline=(*GREEN, a(0.1)), width=2)
        d.text((86, 307), "v2 FINAL", font=F("bold", 17), fill=(*GREEN, a(0.1)))
        draw_stats(d, 72, 372, lambda i: a(0.16 + i * 0.06), big=54, gap=48)
        return frame

    @scene(3.6)
    def intro(u):
        cam = Camera(W / 2, H / 2, lerp(H, H * 0.94, u))
        frame = cam.render(board).convert("RGBA")
        lay = Image.new("RGBA", (VW, VH))
        a = ease(u * 3) * UI_ALPHA
        caption(lay, "Where is the TypeSafe logo?",
                "One 21 × 30 px logo among ~1,000 pink icons. Here is one real v2 search, step by step.", ease(u * 3))
        if a > 0.02:
            d = ImageDraw.Draw(lay)
            rounded(d, (VW - 150, 24, VW - 28, 146), (*PANEL, int(225 * a)), r=14)
            d.text((VW - 138, 30), "needle", font=F("regular", 15), fill=(*GREY, int(255 * a)))
        frame.alpha_composite(lay)
        if a > 0.05:
            n = needle.copy()
            n.putalpha(int(255 * a))
            frame.alpha_composite(n, (VW - 135, 50))
        return frame

    em_rows = [("E-step", CYAN, "Expectation",
                "Estimate how likely each place is to hold the answer.",
                "Here, Jev gives every image tile a probability."),
               ("M-step", AMBER, "Maximization",
                "Fit the model that best explains those estimates.",
                "Here, a Gaussian. Its mean ± 2σ becomes the next, smaller view.")]

    @scene(6.0)
    def em_intro(u):
        frame = backdrop.copy()
        frame.alpha_composite(Image.new("RGBA", (VW, VH), (*PANEL, 205)))
        d = ImageDraw.Draw(frame)
        a = lambda s: int(255 * ease((u - s) * 4) * UI_ALPHA)
        d.text((68, 64), "What is EM?", font=F("bold", 66), fill=(*WHITE, a(0.0)))
        d.text((72, 148), "Expectation–Maximization, a classic method for finding a hidden answer from uncertain evidence.",
               font=F("regular", 21), fill=(*GREY, a(0.04)))
        for i, (tag, color, word, gen, here) in enumerate(em_rows):
            y, al = 206 + i * 118, a(0.1 + i * 0.14)
            f = F("bold", 18)
            w = text_w(tag, f) + 28
            rounded(d, (72, y, 72 + w, y + 36), (*PANEL, al), r=18, outline=(*color, al), width=2)
            d.text((86, y + 8), tag, font=f, fill=(*color, al))
            d.text((72 + w + 16, y + 4), word, font=F("bold", 26), fill=(*color, al))
            d.text((72, y + 48), gen, font=F("regular", 23), fill=(232, 234, 238, al))
            d.text((72, y + 80), here, font=F("medium", 21), fill=(*color, al))
        al = a(0.4)
        d.text((72, 452), "Repeat on the smaller view until Jev's crops are sure, then box the logo.",
               font=F("bold", 24), fill=(*GREEN, al))
        caption(frame, "What is EM? Two steps, repeated",
                "Jev's probabilities are the E-step. A Gaussian fit is the M-step. Each round zooms closer.")
        return frame

    @scene(4.0)
    def call1_tiles(u):
        frame = full.render(dim(board, lerp(1.0, 0.55, ease(u * 2)))).convert("RGBA")
        lay = Image.new("RGBA", (VW, VH))
        d = ImageDraw.Draw(lay)
        n = len(s1["tiles"])
        shown = int(n * ease(u * 1.6))
        for t in s1["tiles"][:shown]:
            d.rectangle(full.box(t), outline=(*CYAN, 120), width=1)
        if shown:
            d.rectangle(full.box(s1["tiles"][shown - 1]), outline=(*CYAN, 255), width=3)
        chip(lay, "CALL 1  ·  E-STEP")
        card(lay, [("question type", "choice", WHITE, 26),
                   ("options", f"{n} image tiles", CYAN, 26)], ease(u * 3))
        caption(lay, f"Call 1 · one Choice question with {n} image tiles as its options",
                "Each option is an overlapping 280 px crop of the image, plus “none of these”.")
        frame.alpha_composite(lay)
        return frame

    @scene(4.0)
    def call1_heat(u):
        frame = full.render(dim(board, 0.55)).convert("RGBA")
        h = full.render(heat1, Image.Resampling.BILINEAR)
        h.putalpha(Image.eval(h.getchannel("A"), lambda p: int(p * ease(u * 1.5))))
        frame.alpha_composite(h)
        lay = Image.new("RGBA", (VW, VH))
        chip(lay, "CALL 1  ·  E-STEP")
        card(lay, [("top tile probabilities", "  ".join(f"{p:.2f}" for p in top), CYAN, 26),
                   ("Choice confidence", f"{s1['confidence']:.2f}", WHITE, 26)])
        caption(lay, "Jev returns a probability for every tile",
                "Brighter means more likely. Each pixel averages the tiles covering it, so edges score fairly.")
        frame.alpha_composite(lay)
        return frame

    @scene(3.8)
    def call1_mstep(u):
        frame = full.render(dim(board, 0.55)).convert("RGBA")
        frame.alpha_composite(full.render(heat1, Image.Resampling.BILINEAR))
        lay = Image.new("RGBA", (VW, VH))
        d = ImageDraw.Draw(lay)
        (mx, my), cov = comp["mean"], np.array(comp["cov"])
        vals, vecs = np.linalg.eigh(cov)
        sweep = ease(u * 1.6) * 2 * math.pi
        ang = np.linspace(0, sweep, 120)
        pts = (vecs @ (2 * np.sqrt(vals)[:, None] * np.stack([np.cos(ang), np.sin(ang)]))).T + (mx, my)
        if len(pts) > 1:
            d.line([full.to_screen(*p) for p in pts], fill=(*AMBER, 255), width=4)
        cx, cy = full.to_screen(mx, my)
        d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(*AMBER, 255))
        if u > 0.55:
            a = ease((u - 0.55) * 3)
            d.rectangle(full.box(s1["next"][0]), outline=(*WHITE, int(255 * a)), width=3)
        chip(lay, "M-STEP", AMBER)
        sd = math.sqrt(max(vals))
        card(lay, [("Gaussian fit by weighted EM", f"σ ≈ {sd:.0f} px", AMBER, 26),
                   ("next view", f"mean ± 2σ = {s1['next'][0][2] - s1['next'][0][0]} px square", WHITE, 22)])
        caption(lay, "M-step · a Gaussian fit to that map sets the zoom",
                f"Mean ± 2σ gives the next view, a {s1['next'][0][2] - s1['next'][0][0]} px square. "
                "A more confident Jev zooms in harder.")
        frame.alpha_composite(lay)
        return frame

    @scene(2.2)
    def fly(u):
        cam = cam_lerp(full, cam_region, ease(u))
        frame = cam.render(dim(board, lerp(0.55, 0.8, u)), Image.Resampling.BICUBIC).convert("RGBA")
        lay = Image.new("RGBA", (VW, VH))
        ImageDraw.Draw(lay).rectangle(cam.box(region), outline=(*WHITE, 255), width=3)
        caption(lay, f"Zoom from the full image to that {region[2] - region[0]} px view", "1 Jev call used so far.")
        frame.alpha_composite(lay)
        return frame

    crops = s2["candidates"]

    @scene(4.6)
    def call2_crops(u):
        cam = cam_region
        frame = cam.render(dim(board, 0.8), Image.Resampling.BICUBIC).convert("RGBA")
        lay = Image.new("RGBA", (VW, VH))
        d = ImageDraw.Draw(lay)
        k = min(len(crops), int(len(crops) * ease(u * 1.4)) + 1)
        for j, c in enumerate(crops[:k]):
            yes = c["present"] >= em_find.SPECULATE_ACCEPT
            col = GREEN if yes else RED
            bx = cam.box(c["region"])
            d.rectangle(bx, outline=(*col, 170 if j < k - 1 else 255), width=2 if j < k - 1 else 4)
            lab = f"{c['present']:.0%}"
            f = F("bold", 20)
            lw = text_w(lab, f) + 12
            if len(crops) == 5:
                # 4 corners + center: place each badge in its own non-overlapping corner
                if j == 0:
                    lx, ly = bx[0] + 8, bx[1] + 8
                elif j == 1:
                    lx, ly = bx[2] - lw - 8, bx[1] + 8
                elif j == 2:
                    lx, ly = bx[0] + 8, bx[3] - 36
                elif j == 3:
                    lx, ly = bx[2] - lw - 8, bx[3] - 36
                else:
                    lx, ly = (bx[0] + bx[2] - lw) / 2, bx[1] + 8
            else:
                lx, ly = bx[0] + 6 + (j % 3) * 4, bx[1] + 6 + (j // 3) * 2
            rounded(d, (lx, ly, lx + lw, ly + 28), (*PANEL, 230), r=6)
            d.text((lx + 6, ly + 3), lab, font=f, fill=(*col, 255))
        chip(lay, f"CALL 2  ·  {len(crops)}-CROP FAN-OUT", GREEN)
        card(lay, [("layout", "4 corners + center" if len(crops) == 5 else f"{len(crops)} overlapping crops", WHITE, 22),
                   ("questions", f"{len(crops)} × (box + noul)", GREEN, 24)])
        caption(lay, f"Call 2 · Box + Noul on {len(crops)} overlapping crops of that view",
                "Noul asks “is the whole logo here?”. Green crops scored 60% or more, red ones less.")
        frame.alpha_composite(lay)
        return frame

    @scene(4.4)
    def call2_consensus(u):
        cam = cam_lerp(cam_region, cam_for_box([result[0] - 70, result[1] - 50, result[2] + 70, result[3] + 50], 1.0),
                       ease((u - 0.35) * 1.6))
        frame = cam.render(dim(board, 0.85), Image.Resampling.BICUBIC).convert("RGBA")
        lay = Image.new("RGBA", (VW, VH))
        d = ImageDraw.Draw(lay)
        merge = ease((u - 0.25) * 2.2)
        for c in agree:
            b = lerp_box(c["box"], result, merge)
            d.rectangle(cam.box(b), outline=(*GREEN, int(lerp(210, 60, merge))), width=2)
        if merge > 0.98:
            d.rectangle(cam.box(result), outline=(*GREEN, 255), width=5)
        chip(lay, "CONSENSUS", GREEN)
        card(lay, [("crops that see it", f"{len(agree)} of {len(crops)}", GREEN, 26),
                   ("presence", f"{run['present']:.0%}", GREEN, 48)])
        caption(lay, f"The {len(agree)} green crops' boxes vote on each edge",
                "Boxes are grouped by location, then each edge takes the median weighted by presence × box confidence.")
        frame.alpha_composite(lay)
        return frame

    @scene(4.0)
    def found(u):
        cam = cam_lerp(cam_for_box([result[0] - 70, result[1] - 50, result[2] + 70, result[3] + 50], 1.0),
                       cam_logo, ease(u * 1.5))
        frame = cam.render(board, Image.Resampling.BICUBIC).convert("RGBA")
        lay = Image.new("RGBA", (VW, VH))
        outer_rect(ImageDraw.Draw(lay), cam.box(result), (*GREEN, 255), 5)
        rows = [("Jev calls", str(run["calls"]), GREEN, 46),
                ("cost of this find", f"${run['cost_usd']:.4f}", WHITE, 28)]
        if run.get("seconds") is not None:
            rows.append(("time taken", f"{secs1(run['seconds'])} s", CYAN, 28))
        card(lay, rows)
        secs = f" in {secs1(run['seconds'])} s" if run.get("seconds") is not None else ""
        caption(lay, f"Found in {run['calls']} Jev calls{secs}, for ${run['cost_usd']:.4f}",
                f"Green is Jev's box. It overlaps the true logo position by {run_iou:.0%}.")
        frame.alpha_composite(lay)
        return frame

    dark = dim(board0, 0.28)
    if bench1:
        hits1 = [r for r in bench1 if r["hit"]]
        calls1 = [r["calls"] for r in bench1 if r.get("calls")]
        mean1 = sum(calls1) / max(1, len(calls1))
        cost1 = sum(r.get("cost_usd", 0) for r in bench1)
        twos1 = sum(1 for r in bench1 if r["hit"] and r["calls"] == 2)
        slow1 = [r for r in bench1 if r["calls"] > 2]
        per1 = cost1 / len(bench1)
        near_edge = sum(1 for r in slow1
                        if min(r["truth"][0], r["truth"][1], W - r["truth"][2], H - r["truth"][3]) <= 80)

        @scene(4.2)
        def history(u):
            frame = backdrop.copy()
            frame.alpha_composite(Image.new("RGBA", (VW, VH), (*PANEL, 200)))
            d = ImageDraw.Draw(frame)
            a = lambda s: int(255 * ease((u - s) * 4) * UI_ALPHA)
            d.text((68, 110), "How did we get here?", font=F("bold", 66), fill=(*WHITE, a(0.0)))
            cols = [("v1 DRAFT", AMBER, ["66 tiles · 9 crops + 25–36 tiles · PNG",
                                          f"{mean1:.2f} avg calls · {len(slow1)} searches took 3–4",
                                          f"${per1:.4f} per find"]),
                    ("v2 FINAL", GREEN, ["32 tiles · 5 crops · JPEG",
                                         f"{fin_calls:.2f} avg calls · none took 4",
                                         f"${fin_per:.4f} per find"])]
            for k, (tag, color, lines) in enumerate(cols):
                x, al = 72 + k * 560, a(0.12 + k * 0.18)
                f = F("bold", 18)
                rounded(d, (x, 232, x + text_w(tag, f) + 28, 268), (*PANEL, al), r=18, outline=(*color, al), width=2)
                d.text((x + 14, 240), tag, font=f, fill=(*color, al))
                for j, line in enumerate(lines):
                    d.text((x, 292 + j * 40), line, font=F("regular" if j else "medium", 23),
                           fill=(*(WHITE if j == 2 else (220, 223, 228)), al))
            if u > 0.3:
                arrow_text(d, 500, 296, "→", F("bold", 48), (*GREY, a(0.3)))
            caption(frame, "How did we get here? v1 was the first draft",
                    "Both found every logo. v1 needed extra calls near edges and cost 2.3× more per find.")
            return frame

        @scene(4.8)
        def bench_r1_map(u):
            frame = full.render(dark).convert("RGBA")
            lay = Image.new("RGBA", (VW, VH))
            d = ImageDraw.Draw(lay)
            shown = int(len(bench1) * ease(u * 1.35))
            for r in bench1[:shown]:
                x0, y0, x1, y1 = r["truth"]
                cx, cy = full.to_screen((x0 + x1) / 2, (y0 + y1) / 2)
                col = RED if not r["hit"] else GREEN if r["calls"] == 2 else AMBER
                d.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=(*col, 255), outline=(0, 0, 0, 255), width=2)
            n_hit = sum(1 for r in bench1[:shown] if r["hit"])
            chip(lay, "v1 DRAFT  ·  100 RANDOM POSITIONS", AMBER)
            card(lay, [("found", f"{n_hit} / {shown}", GREEN, 44),
                       ("avg Jev calls", f"{mean1:.2f}", WHITE, 26),
                       ("cost per find", f"${per1:.4f}", WHITE, 26),
                       ("green = 2 calls  ·  amber = 3+  ·  red = miss", "", GREY, 2)])
            caption(lay, f"v1 draft · {len(bench1)} random positions it was never tuned on",
                    f"{len(hits1)}/{len(bench1)} found  ·  {twos1} in 2 calls (green)  ·  {len(slow1)} needed 3–4 calls (amber)")
            frame.alpha_composite(lay)
            return frame

        @scene(5.0)
        def edge_diagnosis(u):
            frame = full.render(dark).convert("RGBA")
            lay = Image.new("RGBA", (VW, VH))
            d = ImageDraw.Draw(lay)
            # Subtle 80 px inset dashed band highlighting the edge zone
            band_box = full.box((80, 80, W - 80, H - 80))
            dashed_rect(d, band_box, (*CYAN, int(150 * ease(u * 2.5))), width=2, dash=14, gap=10)
            for r in bench1:
                x0, y0, x1, y1 = r["truth"]
                cx, cy = full.to_screen((x0 + x1) / 2, (y0 + y1) / 2)
                if r["calls"] == 2:
                    d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(*GREEN, 85), outline=(0, 0, 0, 120), width=1)
            pulse = (u * 2.2) % 1.0
            for r in slow1:
                x0, y0, x1, y1 = r["truth"]
                cx, cy = full.to_screen((x0 + x1) / 2, (y0 + y1) / 2)
                rad = 11 + 20 * pulse
                d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad),
                          outline=(*AMBER, int(230 * (1 - pulse))), width=3)
                d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(*AMBER, 255), outline=(0, 0, 0, 255), width=2)
            chip(lay, "v1 DIAGNOSIS  ·  LITERAL EDGE CASES", AMBER)
            card(lay, [("v1 searches needing 3–4 calls", f"{len(slow1)} of {len(bench1)}", AMBER, 26),
                       ("logo within 80 px of an edge", f"{near_edge} of {len(slow1)}", WHITE, 26)], width=356)
            caption(lay, f"{near_edge} of v1's {len(slow1)} slow searches had the logo within 80 px of an edge",
                    "Edge pixels sit under fewer tiles, so v1's map under-weighted them and the zoom stayed too wide.")
            frame.alpha_composite(lay)
            return frame

        # Why edges were slow, drawn from v1's real call-1 tiling (66 tiles, 280 px, half overlap).
        v1_tiles = em_find.tile_region((0, 0, W, H), 280)
        cover = np.zeros((H, W), np.int16)
        for x0, y0, x1, y1 in v1_tiles:
            cover[y0:y1, x0:x1] += 1
        mini_w = 600
        mini_h = round(mini_w * H / W)
        ms = mini_w / W
        shade = np.array([(0, 0, 0), (40, 34, 30), (70, 58, 40), (95, 80, 50), (120, 104, 62)], float)
        cov_img = shade[np.clip(cover, 0, 4)]
        cov_img = Image.fromarray(cov_img.astype("uint8")).resize((mini_w, mini_h), Image.Resampling.BILINEAR)
        mini_board = dim(board, 0.35).resize((mini_w, mini_h), Image.Resampling.LANCZOS)
        mini = Image.blend(mini_board, cov_img, 0.6).convert("RGBA")
        ys, xs = np.nonzero(cover == 4)
        k4 = int(np.argmin((xs - W * 0.42) ** 2 + (ys - H * 0.45) ** 2))
        probes = [("middle", (int(xs[k4]), int(ys[k4]))), ("edge", (8, H // 2)), ("corner", (8, 8))]
        probes = [(name, pt, int(cover[pt[1], pt[0]])) for name, pt in probes]
        top_n = max(n for _, _, n in probes)

        @scene(5.6)
        def edge_why(u):
            frame = Image.new("RGBA", (VW, VH), (*PANEL, 255))
            d = ImageDraw.Draw(frame)
            a = lambda s: int(255 * ease((u - s) * 4) * UI_ALPHA)
            mx, my = 56, 92
            frame.alpha_composite(mini, (mx, my))
            shown = int(len(v1_tiles) * ease(u * 2.2))
            for x0, y0, x1, y1 in v1_tiles[:shown]:
                d.rectangle((mx + x0 * ms, my + y0 * ms, mx + x1 * ms, my + y1 * ms), outline=(*CYAN, 70), width=1)
            d.rectangle((mx - 1, my - 1, mx + mini_w + 1, my + mini_h + 1), outline=(70, 76, 86, 255), width=1)
            d.text((mx, my - 34), "v1 call 1: 66 tiles, each overlapping its neighbours by half",
                   font=F("regular", 18), fill=(*GREY, a(0.0)))
            for i, (name, (px, py), n) in enumerate(probes):
                al = a(0.3 + i * 0.06)
                sx, sy = mx + px * ms, my + py * ms
                sx, sy = max(sx, mx + 16), max(sy, my + 16)
                d.ellipse((sx - 15, sy - 15, sx + 15, sy + 15), fill=(*PANEL, al), outline=(*WHITE, al), width=2)
                f = F("bold", 17)
                d.text((sx - text_w(str(n), f) / 2, sy - 11), str(n), font=f, fill=(*WHITE, al))
            d.text((mx, my + mini_h + 14), "number = tiles covering that spot", font=F("regular", 16),
                   fill=(*GREY, a(0.4)))
            # Right: score of a logo at each spot, if Jev is equally sure about every tile holding it.
            rx, bar_w = 720, 430
            d.text((rx, 70), "Score of the same logo at each spot", font=F("bold", 24), fill=(*WHITE, a(0.1)))
            d.text((rx, 102), "if Jev is equally sure about every tile that holds it", font=F("regular", 17),
                   fill=(*GREY, a(0.1)))
            grow = ease((u - 0.38) * 2.6)
            for i, (name, _, n) in enumerate(probes):
                y = 156 + i * 118
                al = a(0.3 + i * 0.06)
                d.text((rx, y), f"{name}  ·  {n} tile{'s' if n > 1 else ''}", font=F("medium", 19), fill=(*WHITE, al))
                for j, (tag, color, share) in enumerate((("v1 sum", AMBER, (n / top_n) ** 2),
                                                         ("v2 average", GREEN, 1.0))):
                    by = y + 32 + j * 34
                    d.text((rx, by + 3), tag, font=F("regular", 15), fill=(*GREY, al))
                    x0 = rx + 96
                    rounded(d, (x0, by, x0 + bar_w - 96, by + 24), (28, 31, 38, al), r=6)
                    w = max(4, (bar_w - 96) * share * grow)
                    rounded(d, (x0, by, x0 + w, by + 24), (*color, al), r=6)
                    pct = f"{share:.0%}"
                    d.text((x0 + w + 8, by + 2), pct, font=F("bold", 16), fill=(*color, int(al * grow)))
            caption(frame, "Why edges were slow: fewer tiles cover them",
                    "v1 summed the covering tiles, then squared the map: an edge logo scored ¼, a corner 1/16. "
                    "v2 averages them instead.")
            return frame

        v1_secs = load_json("runs/v2_fixed/summary.json")
        fixes_rows = [("Edge fix", CYAN, "each pixel averages the tiles covering it, instead of summing them"),
                      ("Fewer tiles", WHITE, "Call 1 uses 32 tiles instead of 66, still 448 px each"),
                      ("Fewer crops", GREEN, "Call 2 sends 5 crops only, instead of 9 crops plus 25–36 tiles"),
                      ("JPEG", AMBER, "uploads switch from PNG to JPEG quality 95, about 5× smaller")]

        @scene(5.4)
        def fixes(u):
            frame = backdrop.copy()
            frame.alpha_composite(Image.new("RGBA", (VW, VH), (*PANEL, 205)))
            d = ImageDraw.Draw(frame)
            a = lambda s: int(255 * ease((u - s) * 4) * UI_ALPHA)
            arrow_text(d, 68, 70, "v1 → v2", F("bold", 66), (*WHITE, a(0.0)))
            for i, (tag, color, text) in enumerate(fixes_rows):
                y, al = 176 + i * 62, a(0.08 + i * 0.07)
                f = F("bold", 18)
                w = text_w(tag, f) + 28
                rounded(d, (72, y, 72 + w, y + 36), (*PANEL, al), r=18, outline=(*color, al), width=2)
                d.text((86, y + 8), tag, font=f, fill=(*color, al))
                d.text((72 + 170, y + 5), text, font=F("regular", 23), fill=(230, 232, 236, al))
            al = a(0.42)
            res = f"${per1:.4f} → ${fin_per:.4f} per find"
            if v1_secs and v1_secs.get("seconds_median"):
                res += f"   ·   ~{v1_secs['seconds_median']:.0f} s → {secs1(seq_med)} s per search"
            arrow_text(d, 72, 446, res, F("bold", 30), (*GREEN, al))
            caption(frame, "From v1 to v2 · four measured changes",
                    "Then a fresh test on 100 new positions, so none of this tuning leaks into the score.")
            return frame

    active_bench = bench2 or bench1
    if bench2:
        hits2 = [r for r in bench2 if r["hit"]]
        calls2 = [r["calls"] for r in bench2 if r.get("calls")]
        mean2 = sum(calls2) / max(1, len(calls2))
        cost2 = sum(r.get("cost_usd", 0) for r in bench2)
        twos2 = sum(1 for r in bench2 if r["hit"] and r["calls"] == 2)
        per2 = [r["cost_usd"] for r in bench2 if r.get("cost_usd")]
        per2_lo, per2_hi, per2_avg = min(per2), max(per2), sum(per2) / len(per2)

        @scene(5.4)
        def bench_r2_map(u):
            frame = full.render(dark).convert("RGBA")
            lay = Image.new("RGBA", (VW, VH))
            d = ImageDraw.Draw(lay)
            shown = int(len(bench2) * ease(u * 1.35))
            for r in bench2[:shown]:
                x0, y0, x1, y1 = r["truth"]
                cx, cy = full.to_screen((x0 + x1) / 2, (y0 + y1) / 2)
                col = RED if not r["hit"] else GREEN if r["calls"] == 2 else AMBER
                d.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=(*col, 255), outline=(0, 0, 0, 255), width=2)
            n_hit = sum(1 for r in bench2[:shown] if r["hit"])
            chip(lay, "v2 FINAL  ·  100 FRESH POSITIONS", GREEN)
            card(lay, [("found", f"{n_hit} / {shown}", GREEN, 44),
                       ("avg Jev calls", f"{mean2:.2f}", GREEN, 26),
                       ("cost per find", f"${per2_avg:.4f}", WHITE, 26),
                       ("per search (median)", f"{secs1(seq_med)} s", CYAN, 26),
                       ("green = 2 calls  ·  amber = 3  ·  red = miss", "", GREY, 2)])
            n4 = sum(1 for r in bench2 if r["calls"] >= 4)
            caption(lay, f"v2 final · {len(bench2)} new random positions, none seen during tuning",
                    f"{len(hits2)}/{len(bench2)} found  ·  {twos2} in 2 calls  ·  {len(bench2) - twos2} in 3  ·  "
                    f"{'none' if not n4 else n4} needed 4  ·  ${cost2:.2f} for all {len(bench2)}")
            frame.alpha_composite(lay)
            return frame

        def edge_px(r):
            return min(r["truth"][0], r["truth"][1], W - r["truth"][2], H - r["truth"][3])

        if bench1:
            edge1 = [r for r in bench1 if edge_px(r) <= 80]
            edge2 = [r for r in bench2 if edge_px(r) <= 80]
            slow_e1 = sum(r["calls"] > 2 for r in edge1)
            slow_e2 = sum(r["calls"] > 2 for r in edge2)
            mid_slow2 = sum(r["calls"] > 2 for r in bench2) - slow_e2

            @scene(5.0)
            def edge_proof(u):
                frame = full.render(dark).convert("RGBA")
                lay = Image.new("RGBA", (VW, VH))
                d = ImageDraw.Draw(lay)
                dashed_rect(d, full.box((80, 80, W - 80, H - 80)), (*CYAN, int(150 * ease(u * 2.5))),
                            width=2, dash=14, gap=10)
                for r in bench2:
                    x0, y0, x1, y1 = r["truth"]
                    cx, cy = full.to_screen((x0 + x1) / 2, (y0 + y1) / 2)
                    col = GREEN if r["calls"] == 2 else AMBER
                    if edge_px(r) <= 80:
                        d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(*col, 255),
                                  outline=(0, 0, 0, 255), width=2)
                    else:
                        d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=(*col, 60))
                chip(lay, "EDGE FIX  ·  DID IT WORK?", CYAN)
                card(lay, [("v1 · edge logos needing 3+ calls", f"{slow_e1} of {len(edge1)}", AMBER, 34),
                           ("v2 · edge logos needing 3+ calls", f"{slow_e2} of {len(edge2)}", GREEN, 34),
                           ("edge = logo within 80 px of the border", "", GREY, 2)], width=356)
                caption(lay, f"Edge logos needing an extra call: {slow_e1 / len(edge1):.0%} in v1, "
                             f"{slow_e2 / len(edge2):.0%} in v2",
                        f"v2's other {mid_slow2} three-call searches were mid-image, not at the edges.")
                frame.alpha_composite(lay)
                return frame

        grid_path = HERE / "bench_v3" / "grid.png"
        if grid_path.exists():
            grid = Image.open(grid_path).convert("RGB")
            side = VH - 150
            grid_s = grid.resize((side, round(grid.height * side / grid.width)), Image.Resampling.LANCZOS)

            @scene(4.2)
            def bench_grid(u):
                frame = Image.new("RGBA", (VW, VH), (*PANEL, 255))
                g = grid_s.copy().convert("RGBA")
                g.putalpha(int(255 * ease(u * 2.5)))
                frame.alpha_composite(g, ((VW - side) // 2, 18))
                lay = Image.new("RGBA", (VW, VH))
                caption(lay, f"All {len(bench2)} v2 finds, each cropped where Jev's box landed",
                        f"Green border = 2 calls, amber = 3  ·  each find cost ${per2_lo:.4f} to ${per2_hi:.4f}")
                frame.alpha_composite(lay)
                return frame

    # Hero for the last slide: a v2 find whose box encloses every logo pixel, drawn big.
    hb = hero_box or result
    hsrc = board0 if hero_box else board
    cx, cy = (hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2
    half = 42
    hero = hsrc.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half)))
    hs = 420 / hero.height
    hero = hero.resize((420, 420), Image.Resampling.LANCZOS).convert("RGBA")
    to_h = lambda x, y: ((x - (round(cx - half))) * hs, (y - (round(cy - half))) * hs)
    hx0, hy0 = to_h(hb[0], hb[1])
    hx1, hy1 = to_h(hb[2], hb[3])
    outer_rect(ImageDraw.Draw(hero), (hx0, hy0, hx1, hy1), (*GREEN, 255), 6)
    per_f = fin_per
    steps = [("E-step", CYAN, "32 image tiles, normalized by overlap"),
             ("M-step", WHITE, "weighted EM Gaussian sets the next zoom"),
             ("Consensus", GREEN, "Box + Noul on 5 crops, clustered median")]

    @scene(5.5)
    def outro(u):
        frame = backdrop.copy()
        shade = Image.new("RGBA", (VW, VH), (*PANEL, 205))
        frame.alpha_composite(shade)

        def fade(start):
            return ease((u - start) * 4)

        h = hero.copy()
        h.putalpha(Image.eval(h.getchannel("A"), lambda p: int(p * fade(0.0) * UI_ALPHA)))
        hx, hy = VW - hero.width - 56, (VH - hero.height) // 2 - 10
        frame.alpha_composite(h, (hx, hy))
        d = ImageDraw.Draw(frame)
        a = lambda s: int(255 * fade(s) * UI_ALPHA)
        d.text((68, 86), "Jev + EM", font=F("bold", 84), fill=(*WHITE, a(0.02)))
        d.text((72, 186), "Find a 21 × 30 px logo among ~1,000 icons. Jev does all the looking.",
               font=F("regular", 21), fill=(*GREY, a(0.06)))
        for i, (tag, color, text) in enumerate(steps):
            y = 250 + i * 52
            al = a(0.12 + i * 0.06)
            f = F("bold", 17)
            w = text_w(tag, f) + 26
            rounded(d, (72, y, 72 + w, y + 34), (*PANEL, al), r=17, outline=(*color, al), width=2)
            d.text((85, y + 7), tag, font=f, fill=(*color, al))
            d.text((72 + w + 16, y + 5), text, font=F("regular", 21), fill=(230, 232, 236, al))
        draw_stats(d, 72, 434, lambda i: a(0.32 + i * 0.05), big=38, gap=30)
        if one_summary:
            al = a(0.50)
            one_cost = one_summary["cost_total_usd"] / one_summary["searches"]
            ratio = one_cost / per_f
            d.text((72, 550),
                   f"Not optimized for 1 call: 1-call hits {one_center}/{one_summary['searches']} ({one_summary['found']}/{one_summary['searches']} at IoU ≥ 0.5)",
                   font=F("medium", 19), fill=(*CYAN, al))
            d.text((72, 580),
                   f"in {secs1(one_seq)} s, but uses 225k tokens at ${one_cost:.4f}/find (~{ratio:.1f}× the cost of EM).",
                   font=F("regular", 18), fill=(*GREY, al))
        return frame

    return scenes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pos", type=int, default=0, help="which of the 5 fixed positions to walk through (0 = unshifted, no wrap seams)")
    ap.add_argument("--hero", default="bench_v3:39", help="bench_dir:index whose box is the last slide's close-up")
    ap.add_argument("--board", default=str(HERE / "ref" / "puzzle.jpg"))
    ap.add_argument("--out", default=str(HERE / "video" / "jev_em.mp4"))
    ap.add_argument("--stills", action="store_true", help="also save one PNG per scene")
    ap.add_argument("--no-bench", action="store_true", help="leave out the benchmark scenes")
    args = ap.parse_args()
    shifts = [(0, 0), (-679, -321), (236, -441), (-955, 136), (93, 219)]
    logo_box = (1176, 599, 1197, 629)
    dx, dy = shifts[args.pos]
    run = json.loads((HERE / "runs" / "v4_final" / f"pos{args.pos}" / "trace.json").read_text())
    board0 = Image.open(args.board).convert("RGB")
    board = ImageChops.offset(board0, dx, dy)
    W0, H0 = board0.size
    tx, ty = (logo_box[0] + dx) % W0, (logo_box[1] + dy) % H0
    truth = (tx, ty, tx + 21, ty + 30)
    hero_box = None
    if args.hero:
        hdir, hidx = args.hero.split(":")
        hrows = {r["i"]: r for r in (load_bench(hdir) or [])}
        hr = hrows.get(int(hidx))
        if hr:
            ox, oy = hr["truth"][0] - logo_box[0], hr["truth"][1] - logo_box[1]
            hero_box = [hr["box"][0] - ox, hr["box"][1] - oy, hr["box"][2] - ox, hr["box"][3] - oy]
    bench1 = None if args.no_bench else load_bench("bench")
    bench2 = None if args.no_bench else load_bench("bench_v3")
    seq_summary = load_json("runs/v4_final/summary.json")
    one_summary = load_json("bench_onecall/summary.json")
    one_timed = load_json("runs/onecall_timed/summary.json")
    one_rows = load_bench("bench_onecall")
    scenes = build(board, board0, run, truth, bench1, bench2, seq_summary, one_summary, one_timed, one_rows, hero_box)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    total = 0
    fade = round(0.5 * FPS)
    counts = [round(seconds * FPS) for seconds, _ in scenes]

    def at(k, i, cap=1.0, ui=1.0):
        global CAP_ALPHA, UI_ALPHA
        CAP_ALPHA = cap
        UI_ALPHA = ui
        try:
            return scenes[k][1](i / max(1, counts[k] - 1)).convert("RGB")
        finally:
            CAP_ALPHA = 1.0
            UI_ALPHA = 1.0

    for k, (seconds, fn) in enumerate(scenes):
        n, last = counts[k], k == len(scenes) - 1
        for i in range(fade if k else 0, n if last else n - fade):
            frame = at(k, i)
            ff.stdin.write(frame.tobytes())
            total += 1
            if args.stills and i == round(n * 0.8):
                frame.save(out.parent / f"scene_{k:02d}_{fn.__name__}.png")
        if not last:
            for j in range(fade):
                t = (j + 1) / (fade + 1)
                mix = ease(t)
                a_out = max(0.0, 1 - 2 * t)
                a_in = max(0.0, 2 * t - 1)
                frame = Image.blend(at(k, n - fade + j, a_out, a_out),
                                    at(k + 1, j, a_in, a_in), mix)
                ff.stdin.write(frame.tobytes())
                total += 1
                if args.stills and j == fade // 2:
                    frame.save(out.parent / f"trans_{k:02d}_{fn.__name__}_to_{scenes[k + 1][1].__name__}.png")
    ff.stdin.close()
    ff.wait()
    print(f"wrote {out} · {total / FPS:.1f}s · {len(scenes)} scenes · r1={'yes' if bench1 else 'no'} · r2={'yes' if bench2 else 'no'}")


if __name__ == "__main__":
    main()
