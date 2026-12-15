"""Offline dry run: a fake Jev that 'sees' the true logo box, plus noise and a decoy."""
import json, random, sys
from pathlib import Path
from PIL import Image, ImageChops
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import em_find

TRUE = (1176, 599, 1197, 629)
SHIFTS = [(0, 0), (-679, -321), (236, -441), (-955, 136), (93, 219)]

def overlap(t, b):
    w = max(0, min(t[2], b[2]) - max(t[0], b[0])); h = max(0, min(t[3], b[3]) - max(t[1], b[1]))
    return w * h / ((b[2] - b[0]) * (b[3] - b[1]))

def make_fake(board_box, decoy):
    class FakeJev(em_find.Jev):
        def __init__(self, key): super().__init__(key); self.crops = {}
        def ask(self, state, assets, questions):
            self.calls += 1; self.tokens += 300 * len(assets)
            out = {}
            if "where" in questions:
                tiles = FakeJev.pending
                score = [3 * overlap(t, board_box) + 0.6 * overlap(t, decoy) + random.random() * 0.05 for t in tiles]
                tot = sum(score) + 0.05
                probs = {f"tile_{i:02d}": s / tot for i, s in enumerate(score)}
                probs["none"] = 0.05 / tot
                out["where"] = {"probabilities": probs, "confidence": 0.5}
                crops = {}
            elif "box_0" in questions:
                crops = FakeJev.crops_now
            else:
                crops = {"": FakeJev.region}
            for suffix, r in crops.items():
                x0, y0, x1, y1 = r; w, h = x1 - x0, y1 - y0
                inside = overlap(r, board_box)
                b = board_box if inside > 0.9 else decoy
                out["box" + suffix] = {"box": {"left": (b[0]-x0)/w, "top": (b[1]-y0)/h, "right": (b[2]-x0)/w, "bottom": (b[3]-y0)/h}, "confidence": .8}
                out["present" + suffix] = {"noul": 0.9 if inside > 0.9 else 0.1}
            return out
    return FakeJev

orig_e, orig_s, orig_l = em_find.e_step, em_find.speculate_only, em_find.locate
def e_step(jev, board, lr, la, regions, n):
    type(jev).pending = [t for r, s in regions for t in em_find.round_tiles(r, s, n, board.size)]
    return orig_e(jev, board, lr, la, regions, n)
def speculate_only(jev, board, lr, la, region, n):
    type(jev).crops_now = {f"_{k}": c for k, c in enumerate(em_find.speculative_crops(region))}
    return orig_s(jev, board, lr, la, region, n)
def locate(jev, board, lr, la, region):
    type(jev).region = region
    return orig_l(jev, board, lr, la, region)
em_find.e_step, em_find.speculate_only, em_find.locate = e_step, speculate_only, locate

board0 = Image.open(em_find.HERE / "ref" / "puzzle.jpg").convert("RGB")
W, H = board0.size
for dx, dy in SHIFTS:
    random.seed(dx * 7 + dy)
    board = ImageChops.offset(board0, dx, dy)
    tb = ((TRUE[0] + dx) % W, (TRUE[1] + dy) % H); tb = (*tb, tb[0] + 21, tb[1] + 30)
    decoy = ((tb[0] + 500) % (W - 40), (tb[1] + 200) % (H - 40)); decoy = (*decoy, decoy[0] + 25, decoy[1] + 25)
    em_find.Jev = make_fake(tb, decoy)
    run = em_find.find(board, Image.open(em_find.HERE / "ref" / "logo.png"), key="mock", log=lambda *a: None)
    hit = run["box"] and abs(run["box"][0] - tb[0]) < 3 and abs(run["box"][1] - tb[1]) < 3
    print((dx, dy), "hit" if hit else "MISS", "calls", run["calls"], "rounds", len(run["trace"]),
          [len(s["tiles"]) or len(s["candidates"]) for s in run["trace"]])
    if (dx, dy) == (0, 0):
        em_find.save_pictures(board, run, em_find.HERE / "tests" / "mock_out")
