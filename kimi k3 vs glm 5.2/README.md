# Kimi K3 vs GLM 5.2 — animated summary

Shareable visual summary of [`../REPORT.md`](../REPORT.md) and [`../BLOG.md`](../BLOG.md).

| File | What it is |
|---|---|
| `comparison.gif` | The full story. 1000×620, 21.6 s, loops, 1.65 MB. Six scenes. |
| `comparison-short.gif` | Numbers only. 1000×592, 6.1 s, loops, 0.30 MB — for a tweet or a slide. |
| `stills/*.png` | Peak frame of each scene, plus `short-card.png`. |
| `make_gif.py` · `make_gif_short.py` | Generators. Run either to rewrite its GIF. Pillow only. |

**Long version:** title → the surface read (LOC, tests, docs) → execution (0.9161 vs 1.0000)
→ the `ngroups()` bug → 14-category scorecard → verdict (68 vs 54).

**Short version:** one card — LOC, tests, ROC-AUC and the final score counting up. It keeps
the leakage annotation on the 1.0000; without it the card reads as a GLM 5.2 win.

Every figure is transcribed from `REPORT.md` §2, §3.2 and §7. The code block in scene 4
is `glm-5.2/src/mlforge/data/validator.py:131-155` verbatim. If a number changes in the
report, change it in `make_gif.py` and re-run — the script's self-check asserts the
category maxima total 100 and the per-column sums still equal 68 and 54.
