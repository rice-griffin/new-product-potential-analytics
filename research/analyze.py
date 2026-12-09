# -*- coding: utf-8 -*-
"""生成报告用的图表与归因分析（特征重要性 / 决策翻转质量 / 分批曲线）。"""
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import predict as P  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Serif CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)


def main():
    data = os.path.join(ROOT, "..", "data", "raw")
    rd = lambda n: P.read_csv(os.path.join(data, n))
    train, shop = rd("train.csv"), rd("shop.csv")
    hist, trend = rd("shop_hist_monthly.csv"), rd("category_trend.csv")

    tr = train[train["listing_batch"] < "B05"]
    va = train[train["listing_batch"] == "B05"].drop(columns=["tier"])
    Ftr, Fte, y, te = P.build_features(tr, va, shop, hist, trend)
    p = dict(P.PARAMS); p["seed"] = 42
    clf = lgb.LGBMClassifier(n_estimators=P.N_EST, **p)
    clf.fit(Ftr, y, categorical_feature=P.CAT_COLS)
    prob = clf.predict_proba(Fte)

    imp = pd.DataFrame({"feature": Ftr.columns,
                        "gain": clf.booster_.feature_importance("gain")})
    imp["gain_pct"] = imp["gain"] / imp["gain"].sum() * 100
    imp = imp.sort_values("gain", ascending=False)
    imp.to_csv(os.path.join(OUT, "feature_importance.csv"), index=False)
    print(imp.head(20).to_string(index=False))

    # 决策翻转分析
    truth = dict(zip(train["item_id"], train["tier"]))
    tiers = te["item_id"].map(truth).values
    floor = np.array(["放行" if m == "全托管" else "驳回"
                      for m in te["fulfillment_mode"].astype(str)])
    dec = P.decide(prob, floor, margin=P.MARGIN)
    rows = []
    for name, d in [("地板", floor), ("本方案", dec)]:
        loss = np.mean([P.COST[(t, x)] for t, x in zip(tiers, d)])
        rows.append({"方案": name, "平均损失": round(float(loss), 4),
                     "放行数": int((d == "放行").sum()), "驳回数": int((d == "驳回").sum())})
    flip_rej = (floor == "放行") & (dec == "驳回")
    flip_allow = (floor == "驳回") & (dec == "放行")
    stats = {
        "翻转总数": int(flip_rej.sum() + flip_allow.sum()),
        "改判驳回": int(flip_rej.sum()),
        "改判驳回中真实C/D占比": float(np.mean(np.isin(tiers[flip_rej], ["C", "D"]))) if flip_rej.sum() else 0,
        "改判放行": int(flip_allow.sum()),
        "改判放行中真实S/A占比": float(np.mean(np.isin(tiers[flip_allow], ["S", "A"]))) if flip_allow.sum() else 0,
        "未翻转占比": float(np.mean(floor == dec)),
    }
    with open(os.path.join(OUT, "flip_analysis.md"), "w", encoding="utf-8") as f:
        f.write("# 决策翻转分析（B05 验证批）\n\n")
        f.write(pd.DataFrame(rows).to_markdown(index=False) + "\n\n")
        for k, v in stats.items():
            f.write("- %s: %s\n" % (k, round(v, 4) if isinstance(v, float) else v))
    print(stats)

    # 图1：分批客观分
    oof = pd.read_csv(os.path.join(HERE, "oof_results.csv"))
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    x = np.arange(len(oof))
    ax.plot(x, oof["total1.2"], marker="o", label="本方案（margin=1.2）")
    ax.plot(x, oof["total0.0"], marker="s", ls="--", label="本方案（不设边际）")
    ax.axhline(0.0222, color="gray", ls=":", label="类目先验基线 0.022")
    ax.set_xticks(x); ax.set_xticklabels(oof["batch"])
    ax.set_ylabel("客观总分（时间外）")
    ax.set_title("逐批时间外表现：越靠后批次历史越充分")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_batch.png")); plt.close(fig)

    # 图2：margin 曲线
    fig, ax = plt.subplots(figsize=(6.0, 3.2), dpi=200)
    ms = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8]
    means = [oof["total%.1f" % m].mean() for m in ms]
    ax.plot(ms, means, marker="o")
    ax.axvline(P.MARGIN, color="tab:red", ls="--", alpha=.6)
    ax.annotate("选定 1.2", (P.MARGIN, max(means)), textcoords="offset points",
                xytext=(6, -14), color="tab:red", fontsize=8)
    ax.set_xlabel("决策边际 margin"); ax.set_ylabel("四批平均客观分")
    ax.set_title("决策边际的稳健性（B02–B05 平均）")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_margin.png")); plt.close(fig)

    # 图3：特征重要性 Top15
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    ax.barh(top["feature"], top["gain_pct"], color="#4C78A8")
    ax.set_xlabel("LightGBM gain 占比（%）")
    ax.set_title("模型真正依赖的信号（B05 训练口径）")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_features.png")); plt.close(fig)
    print("图已写入", OUT)


if __name__ == "__main__":
    main()
