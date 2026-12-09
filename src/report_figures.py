"""Combine notebook figures into wide panels for the written report.

Run after the notebook: python src/report_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"


def side_by_side(names, out, height=440):
    ims = [Image.open(FIG / n).convert("RGB") for n in names]
    ims = [im.resize((int(im.width * height / im.height), height), Image.LANCZOS) for im in ims]
    canvas = Image.new("RGB", (sum(im.width for im in ims) + 20 * (len(ims) - 1), height), "white")
    x = 0
    for im in ims:
        canvas.paste(im, (x, 0))
        x += im.width + 20
    canvas.save(FIG / out)


side_by_side(["pr_curves.png", "threshold.png"], "report_fig2_curves_threshold.png")
side_by_side(["confusion_test.png", "gains.png"], "report_fig3_confusion_gains.png")

imp = pd.read_csv(ROOT / "results" / "permutation_importance.csv", index_col=0).iloc[:, 0]
top = imp.sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(11, 3.0), dpi=110)
ax.bar(top.index, top.values, color="#2a6fb0")
ax.set_ylabel("Drop in PR-AUC")
ax.set_title("Permutation importance on validation (top 12 features)")
ax.spines[["top", "right"]].set_visible(False)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(FIG / "report_fig4_importance.png", bbox_inches="tight")
print("done")
