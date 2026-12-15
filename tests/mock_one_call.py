"""Offline check of the one-call mode: fake Jev that sees the logo plus one lookalike decoy."""
import random, sys
from pathlib import Path
from PIL import Image, ImageChops
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import em_find
TRUE = (1176, 599, 1197, 629)

def inside(c, b):
    return c[0] <= b[0] and c[1] <= b[1] and c[2] >= b[2] and c[3] >= b[3]

for dx, dy in [(0, 0), (-679, -321), (236, -441)]:
    W, H = 1671, 941
    tb = ((TRUE[0] + dx) % W, (TRUE[1] + dy) % H); tb = (*tb, tb[0] + 21, tb[1] + 30)
    decoy = ((tb[0] + 500) % (W - 40), (tb[1] + 200) % (H - 40)); decoy = (*decoy, decoy[0] + 25, decoy[1] + 25)
    crops = em_find.tile_region((0, 0, W, H), em_find.ONE_CALL_CROP)
    class Fake(em_find.Jev):
        def ask(self, state, assets, questions):
            self.calls += 1; self.tokens += 400 * len(assets); out = {}
            for k, c in enumerate(crops):
                hit = inside(c, tb); fool = inside(c, decoy) and random.random() < 0.4
                b = tb if hit else decoy if fool else (c[0] + 5, c[1] + 5, c[0] + 30, c[1] + 30)
                w, h = c[2] - c[0], c[3] - c[1]
                out[f"box_{k}"] = {"box": {"left": (b[0]-c[0])/w, "top": (b[1]-c[1])/h, "right": (b[2]-c[0])/w, "bottom": (b[3]-c[1])/h}, "confidence": .7 if hit or fool else .05}
                out[f"present_{k}"] = {"noul": .9 if hit else .8 if fool else random.random() * .3}
            return out
    em_find.Jev = Fake
    random.seed(1)
    board = ImageChops.offset(Image.open(em_find.HERE / "ref/puzzle.jpg").convert("RGB"), dx, dy)
    run = em_find.find_one_call(board, Image.open(em_find.HERE / "ref/logo.png"), key="mock", log=print)
    ok = abs(run["box"][0] - tb[0]) < 3 and abs(run["box"][1] - tb[1]) < 3
    print((dx, dy), "hit" if ok else "MISS", "calls", run["calls"], "crops", len(crops))
