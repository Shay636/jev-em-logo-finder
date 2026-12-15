# Jev + EM: finding the TypeSafe logo in 2 calls

![Jev + EM finding the TypeSafe logo](video/jev_em.gif)

<sub>36 s highlight. Full video with the benchmark: [`video/jev_em.mp4`](video/jev_em.mp4)</sub>

Built for [@prodnotgod's challenge](https://x.com/prodnotgod/status/2132626327610278035): use [Jev](https://typesafe.ai) to find the TypeSafe logo. The logo is 21 × 30 px and hides among ~1,000 pink lookalike icons in a 1671 × 941 image. Jev does all the looking. There is no OpenCV and no template matching.

| Tested on 100 fresh random positions | |
| - | - |
| Found (box center on the logo, IoU ≥ 0.5) | **100 / 100** |
| Jev calls per search | **2.05** (95 in 2 calls, 5 in 3) |
| Cost per find | **$0.0015** (about 648 finds per dollar) |
| Time per search | **2.6 s** (median of 5 searches run one at a time) |

## What is EM?

**Expectation–Maximization** is a classic statistics method ([Dempster, Laird and Rubin, 1977](#references)) for finding something hidden when every clue is uncertain. Think of a game of hot-and-cold: you get a rough sense of where the answer is, narrow the search area to match, then ask again. EM repeats two steps.

1. **E-step (Expectation).** Given what you know, estimate how likely each possibility is.
2. **M-step (Maximization).** Fit the simplest model that explains those estimates, and use it to decide where to look next.

Here the hidden thing is the logo's position.

- **E-step:** Jev looks at tiles of the image and gives each one a probability of holding the logo.
- **M-step:** a Gaussian (a bell-shaped blob) is fit to those probabilities. Its center ± 2σ becomes the next, smaller view.

How far it zooms depends on how sure Jev is. A confident Jev gives a tight blob and a big zoom. An unsure Jev gives a wide blob and a gentle zoom, so the logo is never cropped out.

## How it works

```
call 1  Choice over 32 image tiles (280 px each)   ->  probability per tile     (E-step)
        Gaussian fit, mean ± 2σ                     ->  a much smaller view      (M-step)
call 2  Box + Noul on 5 overlapping crops           ->  consensus box, done
```

1. **Call 1.** One `choice` question whose options are 32 overlapping tiles of the image, sent as images. Jev returns a calibrated probability for every tile.
2. **Zoom.** Each pixel gets the average probability of the tiles covering it. A Gaussian mixture is fit to that map with weighted EM, and mean ± 2σ sets the next view.
3. **Call 2.** Five overlapping crops of that view (four corners plus the center) each get a `box` question ("where is it?") and a `noul` question ("is the whole logo here?").
4. **Consensus.** Crops scoring 0.60 or more are grouped by where their boxes land. Each edge of the answer is the median of the winning group, weighted by presence × box confidence.

If no crop reaches 0.60, a third call runs another Choice round on the smaller view instead of guessing.

## From v1 to v2

The first version (v1) also found all 100 logos, but 7 searches needed 3 or 4 calls. **Six of those 7 had the logo within 80 px of the image border.**

### Logos at the border

Call 1's tiles overlap their neighbours by half. So a spot in the middle of the image sits under 4 tiles, a spot on an edge under 2, and a corner under 1. v1 built its map by **adding up** the probabilities of every tile covering a pixel, then squaring the map. Suppose Jev is equally sure about every tile that holds the logo. Then the same logo scored:

| Logo position | Tiles covering it | v1 score (sum, then square) | v2 score (average, then square) |
| - | - | - | - |
| middle | 4 | 100% | 100% |
| edge | 2 | 25% | 100% |
| corner | 1 | 6% | 100% |

So v1 trusted edge evidence less, its Gaussian stayed wide, and the view handed to call 2 was too big to finish in one more step. v2 **averages** the covering tiles instead, so a logo scores the same wherever it is. No padding or mirroring of the image was needed. (Mirroring would also have created a mirror-image copy of the logo right next to the real one.)

| Logos within 80 px of the border | Needed 3+ calls |
| - | - |
| v1 (sum) | 6 of 25 (24%) |
| v2 (average) | **1 of 34 (3%)** |

v2's other 4 three-call searches had the logo 213–259 px from any border, so they are not edge cases.

### All four changes

Four changes made v2. It was then tested on 100 new positions, so none of the tuning leaked into the score.

| Change | v1 | v2 |
| - | - | - |
| Edge fix | sum of covering tiles | average of covering tiles |
| Call 1 | 66 tiles | 32 tiles (same 448 px resolution) |
| Call 2 | 9 crops + 25–36 Choice tiles | 5 crops only |
| Upload format | PNG | JPEG quality 95 (about 5× smaller) |

| 100 random positions each | Found | Avg calls | Cost per find | Time per search |
| - | - | - | - | - |
| **v2** (seed 2028) | **100 / 100** | **2.05** | **$0.0015** | **2.6 s** |
| v1 (seed 2026) | 100 / 100 | 2.10 | $0.0035 | ~14 s |

Times are medians of 5 searches run one at a time.

## Why not 1 call?

`python em_find.py --one-call` skips the zoom. One request asks Box and Noul on all 120 overlapping 216 px crops of the image (240 questions) and groups agreeing boxes by location. On v1's 100 positions it put the box center on the logo 100/100 times, and 98/100 passed IoU ≥ 0.5.

Because every crop goes at high resolution, it costs 225k tokens and $0.0094 per find (about 6× v2) and takes 3.7 s. Zooming first is cheaper and faster.

## What EM adds

In call 1, Jev's single most likely tile held the logo 100/100 times. In zoomed-in rounds the tiles are small and the logo often straddles their edges. There, trusting the top tile alone would have lost the logo in 4 of 108 rounds. The Gaussian view, which pools all the overlapping tiles, lost it in none. (Counted on v1's real Jev answers.)

## Run it

```bash
pip install Pillow numpy
export TYPESAFE_API_KEY=...
# put puzzle.jpg and logo.png from jonathanmelian/jev-disappearing-logo in ref/
python em_find.py                                # one search; writes out/ (GIF, result, trace)
python eval_live.py --out-dir runs/v4_final      # the 5 fixed positions
python bench.py 100 --seed 2028 --out bench_v3   # 100 random positions, hit map and grid
python make_video.py                             # the video, from the runs above
python make_music.py                             # adds the soundtrack to the video
```

| Path | What it is |
| - | - |
| `em_find.py` | the search (`--one-call` for the single-request version) |
| `eval_live.py`, `bench.py` | fixed-position grader and random-position benchmark |
| `bench_v3/`, `bench/`, `bench_onecall/` | v2, v1 and one-call results: `results.jsonl`, `hit_map.png`, `grid.png` |
| `make_video.py` | renders `video/jev_em.mp4` from real traces |
| `make_music.py` | composes the video's original soundtrack in code (no samples, no third-party music) |
| `explainer/` | an interactive replay of real runs (run `make_explainer_data.py` first) |
| `tests/` | offline tests against a simulated Jev |

## References

- A. P. Dempster, N. M. Laird and D. B. Rubin. [Maximum Likelihood from Incomplete Data via the EM Algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x). *Journal of the Royal Statistical Society, Series B*, 39(1), 1977. The original EM paper.
- P. Wu and S. Xie. [V\*: Guided Visual Search as a Core Mechanism in Multimodal LLMs](https://arxiv.org/abs/2312.14135). CVPR 2024. Related work: a model guides where to zoom in a high-resolution image.
- ZoomEye: [Enhancing Multimodal LLMs with Human-Like Zooming Capabilities through Tree-Based Image Exploration](https://arxiv.org/abs/2411.16044). 2024. Related work: tree-based zooming guided by model confidence.

This project's twist is using Jev's calibrated Choice probabilities as the E-step, so a fitted Gaussian sets how far each zoom goes.

## Credits

The puzzle image, logo reference and 5 fixed test positions come from [jonathanmelian/jev-disappearing-logo](https://github.com/jonathanmelian/jev-disappearing-logo). The grading rule is the same: box center on the logo and IoU ≥ 0.5. The original puzzle is [@prodnotgod's](https://x.com/prodnotgod/status/2132626327610278035). Jev and the TypeSafe logo belong to [TypeSafe](https://typesafe.ai).

## License

[MIT](LICENSE) © 2026 Shay McDonnell. Use it freely, but keep the copyright notice. The puzzle image and the TypeSafe logo are not covered.
