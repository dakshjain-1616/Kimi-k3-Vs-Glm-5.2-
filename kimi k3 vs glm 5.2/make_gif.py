"""Render comparison.gif — Kimi K3 vs GLM 5.2, from REPORT.md / BLOG.md figures.

Pure Pillow, no other deps. `python3 make_gif.py` rewrites comparison.gif and stills/.
Every number here is cited in ../REPORT.md; edit there first, then mirror it below.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

W, H = 1000, 620
OUT = Path(__file__).parent

BG      = (15, 17, 23)
PANEL   = (23, 26, 34)
RULE    = (42, 47, 60)
TEXT    = (232, 234, 240)
MUTED   = (139, 146, 166)
DIM     = (95, 102, 120)
KIMI    = (76, 201, 240)
GLM     = (199, 125, 255)
RED     = (255, 92, 92)
GREEN   = (61, 220, 151)

LATO = "/usr/share/fonts/truetype/lato/Lato-%s.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono%s.ttf"
_fonts = {}


def f(weight, size):
    key = (weight, size)
    if key not in _fonts:
        path = MONO % ("" if weight == "mono" else "-Bold") if weight.startswith("mono") \
            else LATO % weight
        _fonts[key] = ImageFont.truetype(path, size)
    return _fonts[key]


# ---------------------------------------------------------------- primitives

def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def seg(t, a, b):
    """Progress of t through the sub-window [a, b], clamped to 0..1."""
    return clamp((t - a) / (b - a)) if b > a else float(t >= b)


def ease(t):
    return 1 - (1 - t) ** 3


def mix(c1, c2, t):
    t = clamp(t)
    return tuple(round(a + (b - a) * t) for a, b in zip(c1, c2))


def fade(c, a, bg=BG):
    return mix(bg, c, a)


def txt(d, xy, s, font, fill, anchor="la"):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def bar(d, x, y, w, h, color, radius=None):
    w = round(w)
    if w <= 0:
        return
    r = radius if radius is not None else min(h // 2, w // 2)
    d.rounded_rectangle([x, y, x + w, y + h], radius=r, fill=color)


def check(d, cx, cy, r, color, w=3):
    d.line([(cx - r, cy), (cx - r * 0.25, cy + r * 0.7), (cx + r, cy - r * 0.8)],
           fill=color, width=w, joint="curve")


def warn(d, cx, cy, r, color):
    """Triangle-bang — drawn, not a glyph (Lato has no U+26A0)."""
    d.polygon([(cx, cy - r), (cx + r * 0.92, cy + r * 0.7), (cx - r * 0.92, cy + r * 0.7)],
              outline=color, width=3)
    d.line([(cx, cy - r * 0.35), (cx, cy + r * 0.16)], fill=color, width=3)
    d.ellipse([cx - 1.6, cy + r * 0.34, cx + 1.6, cy + r * 0.34 + 3.2], fill=color)


SCENES = 6


def base(idx):
    """Fresh frame with the persistent chrome: eyebrow, scene dots, footer."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    txt(d, (60, 34), "KIMI K3  vs  GLM 5.2", f("Bold", 13), DIM)
    for i in range(SCENES):
        x = W - 60 - (SCENES - 1 - i) * 16
        d.ellipse([x - 3, 37, x + 3, 43], fill=TEXT if i == idx else RULE)
    d.line([(60, H - 62), (W - 60, H - 62)], fill=RULE, width=1)
    txt(d, (60, H - 48), "Production ML engineering benchmark  ·  findings verified by execution",
        f("Regular", 13), DIM)
    txt(d, (W - 60, H - 48), "n = 1 per model", f("Regular", 13), DIM, anchor="ra")
    return img, d


# ------------------------------------------------------------------- scene 1

def scene_title(t):
    img, d = base(0)
    a = seg(t, 0.0, 0.30)
    lift = round((1 - ease(a)) * 18)
    big = f("Black", 62)
    parts = [("KIMI K3", KIMI), ("vs", DIM), ("GLM 5.2", GLM)]
    gap = 34
    widths = [d.textlength(s, font=big if c is not DIM else f("Bold", 34)) for s, c in parts]
    x = (W - (sum(widths) + gap * 2)) / 2
    y = 210 + lift
    for (s, c), w in zip(parts, widths):
        if c is DIM:
            txt(d, (x, y + 22), s, f("Bold", 34), fade(c, a))
        else:
            txt(d, (x, y), s, big, fade(c, a))
        x += w + gap

    b = seg(t, 0.22, 0.55)
    txt(d, (W / 2, 320), "Two frontier models, one brief:", f("Regular", 22), fade(MUTED, b), "ma")
    txt(d, (W / 2, 350), "build a production-ready ML automation framework.",
        f("Regular", 22), fade(MUTED, b), "ma")

    c = seg(t, 0.48, 0.80)
    txt(d, (W / 2, 416), "Both shipped.  Both test suites green.  Then we ran them.",
        f("Bold", 26), fade(TEXT, c), "ma")
    return img


# ------------------------------------------------------------------- scene 2

ROWS2 = [
    ("Source LOC  (src/)", "2,562", "5,761"),
    ("Test LOC",           "588",   "1,140"),
    ("Tests passing",      "45 / 45", "83 / 83"),
    ("Docs (lines)",       "700",   "797"),
    ("README (lines)",     "108",   "266"),
    ("Models · CLI cmds",  "9 · 9", "9 · 9"),
]


def scene_surface(t):
    img, d = base(1)
    a = seg(t, 0.0, 0.18)
    txt(d, (60, 76), "PASS 1  ·  THE SURFACE READ", f("Black", 15), fade(DIM, a))
    txt(d, (60, 100), "File tree, manifests, pytest output.", f("Regular", 21), fade(TEXT, a))

    for i, (x0, name, colr, key) in enumerate(
            [(60, "KIMI K3", KIMI, 1), (520, "GLM 5.2", GLM, 2)]):
        pa = seg(t, 0.10 + i * 0.06, 0.34 + i * 0.06)
        d.rounded_rectangle([x0, 152, x0 + 420, 470], radius=10,
                            fill=mix(BG, PANEL, pa), outline=fade(RULE, pa), width=1)
        txt(d, (x0 + 26, 176), name, f("Black", 22), fade(colr, pa))
        txt(d, (x0 + 394, 182), "automl" if key == 1 else "mlforge",
            f("mono", 14), fade(DIM, pa), "ra")
        d.line([(x0 + 26, 216), (x0 + 394, 216)], fill=fade(RULE, pa), width=1)
        for j, row in enumerate(ROWS2):
            ra = seg(t, 0.22 + j * 0.05, 0.40 + j * 0.05)
            y = 238 + j * 38
            txt(d, (x0 + 26, y), row[0], f("Regular", 17), fade(MUTED, ra))
            txt(d, (x0 + 394, y - 3), row[key], f("Bold", 21),
                fade(TEXT if j != 2 else GREEN, ra), "ra")

    c = seg(t, 0.66, 0.88)
    txt(d, (W / 2, 500), "More code. More tests. More docs.  Static review favored GLM 5.2.",
        f("Bold", 21), fade(TEXT, c), "ma")
    return img


# ------------------------------------------------------------------- scene 3

def scene_execution(t):
    img, d = base(2)
    a = seg(t, 0.0, 0.14)
    txt(d, (60, 76), "PASS 3  ·  EXECUTION", f("Black", 15), fade(DIM, a))
    txt(d, (60, 100), "Same dataset (Titanic, 891 × 15). Reported test ROC-AUC.",
        f("Regular", 21), fade(TEXT, a))

    alarm = seg(t, 0.60, 0.72)
    x0, maxw = 60, 720
    for i, (name, val, colr) in enumerate([("KIMI K3", 0.9161, KIMI), ("GLM 5.2", 1.0000, GLM)]):
        y = 188 + i * 138
        fill = ease(seg(t, 0.16 + i * 0.10, 0.58 + i * 0.10))
        hot = alarm if i == 1 else 0.0
        c = mix(colr, RED, hot)
        txt(d, (x0, y - 34), name, f("Black", 19), fade(c, 1))
        d.rounded_rectangle([x0, y, x0 + maxw, y + 30], radius=15, fill=PANEL)
        bar(d, x0, y, maxw * val * fill, 30, c)
        shown = val * fill
        txt(d, (x0 + maxw + 24, y - 5), f"{shown:.4f}", f("Black", 30),
            mix(TEXT, RED, hot), "la")

    ka = seg(t, 0.44, 0.62)
    check(d, 74, 268, 8, fade(GREEN, ka))
    txt(d, (94, 256), "Dropping ID/leakage columns: ['alive']",
        f("mono", 15), fade(GREEN, ka))

    if alarm > 0:
        warn(d, 74, 400, 9, fade(RED, alarm))
        txt(d, (94, 388), "accuracy · precision · recall · F1 · ROC-AUC · PR-AUC  —  all exactly 1.000",
            f("mono", 15), fade(RED, alarm))

    c2 = seg(t, 0.76, 0.94)
    d.rounded_rectangle([60, 448, W - 60, 528], radius=10,
                        fill=mix(BG, (34, 22, 26), c2), outline=fade(RED, c2 * 0.7), width=1)
    txt(d, (86, 468), "`alive` is a verbatim proxy for `survived`. It reached the model.",
        f("Bold", 20), fade(TEXT, c2))
    txt(d, (86, 496), "GLM 5.2's own validation report for this run: PASSED — 0 errors.",
        f("Regular", 17), fade(MUTED, c2))
    return img


# ------------------------------------------------------------------- scene 4

CODE = [
    ("# glm-5.2/src/mlforge/data/validator.py:131-155", DIM),
    ("def _check_leakage(self, df, target, report) -> None:", TEXT),
    ("    for col in df.columns:", TEXT),
    ("        try:", TEXT),
    ("            grouped = df.groupby(col, dropna=False)[target]", TEXT),
    ("            n_groups = grouped.ngroups()", RED),
    ("            ...", TEXT),
    ("        except Exception:", TEXT),
    ("            continue", RED),
]


def scene_bug(t):
    img, d = base(3)
    a = seg(t, 0.0, 0.14)
    txt(d, (60, 76), "PASS 4  ·  ADVERSARIAL", f("Black", 15), fade(DIM, a))
    txt(d, (60, 100), "GLM 5.2 built the defense. One character disarmed it.",
        f("Regular", 21), fade(TEXT, a))

    d.rounded_rectangle([60, 150, W - 60, 372], radius=10,
                        fill=mix(BG, PANEL, a), outline=fade(RULE, a), width=1)
    mf = f("mono", 16)
    total = sum(len(s) for s, _ in CODE)
    typed = int(total * ease(seg(t, 0.08, 0.50)))
    used = 0
    for i, (s, colr) in enumerate(CODE):
        take = clamp(typed - used, 0, len(s))
        used += len(s)
        if take <= 0:
            continue
        txt(d, (86, 172 + i * 22), s[:int(take)], mf, colr)

    b = seg(t, 0.54, 0.70)
    txt(d, (60, 404), "`ngroups` is a property, not a method. Every column raises.",
        f("Bold", 21), fade(TEXT, b))
    c = seg(t, 0.66, 0.82)
    txt(d, (60, 438), "Every exception is swallowed by the blanket `except`.",
        f("Regular", 19), fade(MUTED, c))

    e = seg(t, 0.78, 0.94)
    d.line([(60, 476), (W - 60, 476)], fill=fade(RULE, e), width=1)
    txt(d, (60, 494), "TypeError: 'int' object is not callable", f("mono", 16), fade(RED, e))
    txt(d, (60, 520), "leakage issues found: []", f("mono", 16), fade(RED, e))
    txt(d, (W - 60, 494), "The detector has never flagged a column", f("Regular", 17),
        fade(MUTED, e), "ra")
    txt(d, (W - 60, 518), "on any dataset, in the life of the repo.", f("Regular", 17),
        fade(MUTED, e), "ra")
    return img


# ------------------------------------------------------------------- scene 5

CATS = [
    ("Repository Architecture", 10, 7.5, 7.0),
    ("Project Organization",     5, 3.5, 4.0),
    ("Config & Reproducibility",10, 7.0, 4.0),
    ("Data Pipeline",           10, 7.0, 3.5),
    ("Training Pipeline",       10, 6.0, 5.0),
    ("Hyperparameter Opt.",      5, 3.5, 2.5),
    ("Evaluation",              10, 7.0, 6.5),
    ("Explainability",           5, 3.5, 3.5),
    ("Experiment Tracking",      5, 3.5, 2.0),
    ("Deployment",              10, 6.0, 4.5),
    ("Testing",                  5, 3.5, 3.0),
    ("Documentation",            5, 3.5, 3.5),
    ("Code Quality",             5, 3.5, 3.0),
    ("Production Readiness",     5, 3.0, 2.0),
]
MID_L, MID_R, SPAN = 372, 628, 240


def scene_scorecard(t):
    img, d = base(4)
    a = seg(t, 0.0, 0.12)
    txt(d, (60, 76), "SCORECARD  ·  14 CATEGORIES, WEIGHTED BY PRODUCTION IMPACT",
        f("Black", 15), fade(DIM, a))
    txt(d, (MID_L - 14, 104), "KIMI K3", f("Black", 16), fade(KIMI, a), "ra")
    txt(d, (MID_R + 14, 104), "GLM 5.2", f("Black", 16), fade(GLM, a), "la")
    txt(d, (W / 2, 104), "share of category max", f("Regular", 13), fade(DIM, a), "ma")

    for i, (name, mx, ka, gb) in enumerate(CATS):
        p = ease(seg(t, 0.10 + i * 0.025, 0.42 + i * 0.025))
        y = 134 + i * 26
        txt(d, (W / 2, y), name, f("Regular", 15), fade(MUTED, min(1, p * 3)), "ma")
        wl, wr = SPAN * (ka / mx) * p, SPAN * (gb / mx) * p
        bar(d, MID_L - wl, y + 1, wl, 13, KIMI)
        bar(d, MID_R, y + 1, wr, 13, GLM)
        if p > 0.6:
            al = seg(p, 0.6, 1.0)
            txt(d, (120, y - 1), f"{ka:g}/{mx}", f("Bold", 14), fade(DIM, al), "ra")
            txt(d, (880, y - 1), f"{gb:g}/{mx}", f("Bold", 14), fade(DIM, al), "la")

    tot = seg(t, 0.72, 0.92)
    d.line([(60, 490), (W - 60, 490)], fill=fade(RULE, tot), width=1)
    txt(d, (MID_L - 14, 500), f"{round(68 * ease(tot))}", f("Black", 36), fade(KIMI, tot), "ra")
    txt(d, (MID_R + 14, 500), f"{round(54 * ease(tot))}", f("Black", 36), fade(GLM, tot), "la")
    txt(d, (W / 2, 512), "/ 100", f("Bold", 16), fade(DIM, tot), "ma")
    return img


# ------------------------------------------------------------------- scene 6

def scene_verdict(t):
    img, d = base(5)
    a = seg(t, 0.0, 0.22)
    txt(d, (W / 2, 126), "Static review favored the larger artifact.",
        f("Regular", 24), fade(MUTED, a), "ma")
    b = seg(t, 0.14, 0.36)
    txt(d, (W / 2, 162), "Execution inverted the ranking.", f("Black", 34), fade(TEXT, b), "ma")

    c = seg(t, 0.30, 0.52)
    for x, name, score, colr in [(300, "KIMI K3", "68", KIMI), (700, "GLM 5.2", "54", GLM)]:
        txt(d, (x, 244), name, f("Black", 19), fade(colr, c), "ma")
        txt(d, (x, 274), score, f("Black", 84), fade(colr, c), "ma")
        txt(d, (x, 372), "/ 100", f("Bold", 17), fade(DIM, c), "ma")

    e = seg(t, 0.50, 0.72)
    txt(d, (W / 2, 424), "Kimi K3's defects are mechanical.  GLM 5.2's are epistemic —",
        f("Bold", 21), fade(TEXT, e), "ma")
    txt(d, (W / 2, 454), "the framework does not know its own outputs are wrong.",
        f("Bold", 21), fade(TEXT, e), "ma")

    g = seg(t, 0.68, 0.90)
    txt(d, (W / 2, 498), "Neither artifact is production-ready.", f("Regular", 19),
        fade(MUTED, g), "ma")
    txt(d, (W / 2, 524), "n=1 per model — this characterizes two artifacts, not two models.",
        f("Regular", 16), fade(DIM, g), "ma")
    return img


# ------------------------------------------------------------------------ run

TIMELINE = [
    (scene_title,     26, "01-title"),
    (scene_surface,   46, "02-surface-read"),
    (scene_execution, 54, "03-execution"),
    (scene_bug,       46, "04-one-character"),
    (scene_scorecard, 58, "05-scorecard"),
    (scene_verdict,   40, "06-verdict"),
]
DELAY = 80  # ms/frame


def build():
    flat = Image.new("RGB", (W, H), BG)
    frames, stills = [], {}
    for fn, n, name in TIMELINE:
        for i in range(n):
            t = i / (n - 1)
            img = fn(t)
            # cross-fade the seams so scene changes don't strobe
            alpha = min(seg(t, 0.0, 0.08), 1 - seg(t, 0.94, 1.0) * 0.85)
            frames.append(Image.blend(flat, img, alpha) if alpha < 1 else img)
            if i == n - 2:
                stills[name] = img
    return frames, stills


def main():
    frames, stills = build()
    (OUT / "stills").mkdir(exist_ok=True)
    for name, img in stills.items():
        img.save(OUT / "stills" / f"{name}.png")

    # one shared palette for every frame: no per-frame flicker, much smaller file.
    # sample frames at full resolution — downscaling first averages the flat brand
    # colours into mush and the palette comes back desaturated.
    picks = frames[::18]
    sample = Image.new("RGB", (W, H * len(picks)))
    for i, fr in enumerate(picks):
        sample.paste(fr, (0, i * H))
    pal = sample.quantize(colors=200, method=Image.MEDIANCUT)
    seq = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]

    gif = OUT / "comparison.gif"
    seq[0].save(gif, save_all=True, append_images=seq[1:], duration=DELAY,
                loop=0, optimize=True, disposal=1)
    print(f"{gif}  {len(seq)} frames  {len(seq) * DELAY / 1000:.1f}s  "
          f"{gif.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
    # self-check: the two things easy to get silently wrong
    assert [round(seg(0.5, 0.0, 1.0), 2), seg(-1, 0, 1), seg(9, 0, 1)] == [0.5, 0.0, 1.0]
    assert sum(c[1] for c in CATS) == 100, "category maxima must total 100"
    assert (round(sum(c[2] for c in CATS)), round(sum(c[3] for c in CATS))) == (68, 54)
    print("self-check ok")
