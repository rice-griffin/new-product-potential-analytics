# -*- coding: utf-8 -*-
"""从 research/oof_results.csv 重画逐批曲线与边际稳健性图（不重训模型）。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

oof = pd.read_csv(os.path.join(HERE, "oof_results.csv"))


def fig_batch():
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    x = np.arange(len(oof))
    ax.plot(x, oof["total1.2"], marker="o", label="本方案（margin=1.2）")
    ax.plot(x, oof["total0.0"], marker="s", ls="--", label="本方案（不设边际）")
    ax.axhline(0.0222, color="gray", ls=":", label="类目先验基线 0.022")
    ax.set_xticks(x)
    ax.set_xticklabels(oof["batch"])
    ax.set_ylabel("综合得分（批次回溯）")
    ax.set_title("逐批回溯表现：越靠后的批次历史越充分")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_batch.png"))
    plt.close(fig)


def fig_margin():
    margins = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8]
    means = [oof[f"total{m}"].mean() for m in margins]
    best = margins[int(np.argmax(means))]

    fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=200)
    ax.plot(margins, means, marker="o")
    ax.axvline(best, color="tab:red", ls="--", alpha=.6)
    ax.annotate(f"选定 {best}", (best, max(means)), xytext=(6, -14),
                textcoords="offset points", color="tab:red", fontsize=8)
    ax.set_xlabel("决策边际 margin")
    ax.set_ylabel("四批平均综合得分")
    ax.set_title("决策边际的稳健性（B02–B05 平均）")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_margin.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_batch()
    fig_margin()
    print("redrawn: results/fig_batch.png, results/fig_margin.png")
