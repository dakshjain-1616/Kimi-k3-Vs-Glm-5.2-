"""Render comparison-short.gif — the numbers only, ~6 s loop.

Same figures and palette as make_gif.py, whose helpers this imports.
`python3 make_gif_short.py`
"""
from PIL import Image, ImageDraw

from make_gif import (W, BG, RULE, TEXT, MUTED, DIM, KIMI, GLM, RED, GREEN,
                      f, seg, ease, fade, mix, txt, warn, check)

OUT_NAME = "comparison-short.gif"
H = 592                     # tighter than the long card — no footer chrome here
DELAY, N = 80, 76           # 6.1 s
COL_K, COL_G, LABEL_X = 610, 940, 60

# label, kimi, glm, decimals
ROWS = [
    ("Source LOC", 2562, 5761, 0),
    ("Tests passing", 45, 83, 0),
    ("Titanic ROC-AUC", 0.9161, 1.0000, 4),
]


def num(v, dp, p):
    v = v * ease(p)
    return f"{v:,.0f}" if dp == 0 else f"{v:.{dp}f}"


def frame(t):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    a = seg(t, 0.0, 0.12)
    txt(d, (LABEL_X, 62), "KIMI K3  vs  GLM 5.2", f("Black", 15), fade(DIM, a))
    txt(d, (COL_K, 100), "KIMI K3", f("Black", 26), fade(KIMI, a), "ra")
    txt(d, (COL_G, 100), "GLM 5.2", f("Black", 26), fade(GLM, a), "ra")
    d.line([(LABEL_X, 148), (COL_G, 148)], fill=fade(RULE, a), width=1)

    for i, (label, kv, gv, dp) in enumerate(ROWS):
        p = seg(t, 0.12 + i * 0.10, 0.46 + i * 0.10)
        if p <= 0:
            continue
        y = 176 + i * 66
        hot = seg(t, 0.62, 0.72) if i == 2 else 0.0
        txt(d, (LABEL_X, y + 10), label, f("Regular", 19), fade(MUTED, min(1, p * 4)))
        txt(d, (COL_K, y), num(kv, dp, p), f("Black", 34), fade(TEXT, min(1, p * 4)), "ra")
        txt(d, (COL_G, y), num(gv, dp, p), f("Black", 34),
            mix(fade(TEXT, min(1, p * 4)), RED, hot), "ra")

    lk = seg(t, 0.66, 0.78)
    if lk > 0:
        warn(d, LABEL_X + 9, 388, 9, fade(RED, lk))
        txt(d, (LABEL_X + 30, 377), "perfect on all six metrics — `alive` leaked the target",
            f("Regular", 17), fade(RED, lk))

    s = seg(t, 0.72, 0.90)
    if s > 0:
        d.line([(LABEL_X, 430), (COL_G, 430)], fill=fade(RULE, s), width=1)
        txt(d, (LABEL_X, 474), "BENCHMARK SCORE", f("Black", 17), fade(DIM, s))
        txt(d, (LABEL_X, 504), "14 categories, weighted by production impact",
            f("Regular", 15), fade(DIM, s))
        for x, v, c in [(COL_K, 68, KIMI), (COL_G, 54, GLM)]:
            txt(d, (x, 452), f"{round(v * ease(s))}", f("Black", 62), fade(c, s), "ra")
            txt(d, (x, 528), "/ 100", f("Bold", 15), fade(DIM, s), "ra")
        check(d, COL_K - 96, 486, 9, fade(GREEN, seg(t, 0.86, 0.94)))

    return img


def main():
    from pathlib import Path
    out = Path(__file__).parent / OUT_NAME
    flat = Image.new("RGB", (W, H), BG)
    frames = []
    for i in range(N):
        t = i / (N - 1)
        alpha = min(seg(t, 0.0, 0.06), 1 - seg(t, 0.96, 1.0) * 0.9)
        img = frame(t)
        frames.append(Image.blend(flat, img, alpha) if alpha < 1 else img)

    picks = frames[::8]
    sample = Image.new("RGB", (W, H * len(picks)))
    for i, fr in enumerate(picks):
        sample.paste(fr, (0, i * H))
    pal = sample.quantize(colors=200, method=Image.MEDIANCUT)
    seq = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    seq[0].save(out, save_all=True, append_images=seq[1:], duration=DELAY,
                loop=0, optimize=True, disposal=1)
    frames[-6].save(out.parent / "stills" / "short-card.png")
    print(f"{out}  {N} frames  {N * DELAY / 1000:.1f}s  {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
    assert num(2562, 0, 1.0) == "2,562" and num(1.0, 4, 1.0) == "1.0000"
    print("self-check ok")
