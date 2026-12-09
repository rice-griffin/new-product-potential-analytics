# -*- coding: utf-8 -*-
"""逐批时间外（OOF）评估：B02–B05 每批「用更早批次训练 → 预测本批」。

用途
  1) 给出比单批验证更稳的分数区间，支撑报告里的结果表；
  2) 用 4 个批次共同选决策 margin，避免在单批上过拟合；
  3) 输出 research/oof_results.csv 与 markdown 表。

用法
  python3 research/oof.py --data-dir ../data/raw --eval-dir ../data/raw
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import predict as P  # noqa: E402

MARGINS = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8]


def load_eval(eval_dir):
    sys.path.insert(0, os.path.abspath(eval_dir))
    import evaluate as ev
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "..", "data", "raw"))
    ap.add_argument("--eval-dir", default=os.path.join(ROOT, "..", "data", "raw"))
    ap.add_argument("--batches", default="B02,B03,B04,B05")
    a = ap.parse_args()
    ev = load_eval(a.eval_dir)

    rd = lambda n: P.read_csv(os.path.join(a.data_dir, n))
    train_all, shop = rd("train.csv"), rd("shop.csv")
    hist, trend = rd("shop_hist_monthly.csv"), rd("category_trend.csv")
    truth_all = dict(zip(train_all["item_id"], train_all["tier"]))

    rows = []
    for b in [x.strip() for x in a.batches.split(",") if x.strip()]:
        tr = train_all[train_all["listing_batch"] < b]
        va = train_all[train_all["listing_batch"] == b].drop(columns=["tier"])
        if len(tr) < 1000 or len(va) == 0:
            continue
        Ftr, Fte, y, te = P.build_features(tr, va, shop, hist, trend)
        prob = None
        for sd in P.SEEDS:
            p = dict(P.PARAMS)
            p["seed"] = sd
            import lightgbm as lgb
            clf = lgb.LGBMClassifier(n_estimators=P.N_EST, **p)
            clf.fit(Ftr, y, categorical_feature=P.CAT_COLS)
            pr = clf.predict_proba(Fte)
            prob = pr if prob is None else prob + pr
        prob /= float(len(P.SEEDS))

        gain = prob @ np.array([15.0, 7.0, 3.0, 1.0, 0.0])
        score = {i: float(s) for i, s in zip(te["item_id"], np.clip(gain / 15.0, 0, 1))}
        truth = {i: truth_all[i] for i in te["item_id"]}
        group = {i: (g or "ALL") for i, g in zip(te["item_id"], te["shop_main_cate"])}
        shop_of = dict(zip(te["item_id"], te["shop_id"]))
        warm = set(tr["shop_id"].astype(str))
        is_cold = {i: shop_of[i] not in warm for i in truth}
        floor = np.array(["放行" if m == "全托管" else "驳回"
                          for m in te["fulfillment_mode"].astype(str)])

        macro_adj, _, _, _ = ev.eval_stratified(truth, score, group)
        cold = ev.eval_cold(truth, score, is_cold)
        ndcg_part = 0.8 * macro_adj + 0.2 * (cold[3] if cold else 0.0)
        line = {"batch": b, "n": len(te), "ndcg_part": ndcg_part,
                "macro_adj": macro_adj, "cold_adj": cold[3] if cold else np.nan}
        for m in MARGINS:
            dec = P.decide(prob, floor, margin=m)
            dec_d = dict(zip(te["item_id"], dec))
            avg, dec_score, _, _, _, _, _ = ev.eval_decision(truth, dec_d, score,
                                                             ev.floor_decisions(
                                                                 te.to_dict("records")))
            line["dec%.1f" % m] = dec_score
            line["total%.1f" % m] = 0.6 * ndcg_part + 0.4 * dec_score
        rows.append(line)
        print("%s n=%-5d ndcg=%.4f cold=%.4f total@1.2=%.4f"
              % (b, len(te), ndcg_part, line["cold_adj"], line["total1.2"]))

    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "oof_results.csv")
    df.to_csv(out, index=False)
    print("\n各 margin 的四批平均客观分：")
    for m in MARGINS:
        col = "total%.1f" % m
        print("  margin=%.1f  mean=%.4f  %s" % (m, df[col].mean(),
                                                " ".join("%.3f" % v for v in df[col])))
    best = max(MARGINS, key=lambda m: df["total%.1f" % m].mean())
    print("\n最优 margin=%.1f（均值 %.4f），当前代码默认 1.2；结果已写 %s"
          % (best, df["total%.1f" % best].mean(), out))


if __name__ == "__main__":
    main()
