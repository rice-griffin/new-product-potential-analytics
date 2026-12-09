# -*- coding: utf-8 -*-
"""候选精简版对比：B04 与 B05 两批交叉确认，避免单批过拟合。"""
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "data", "raw"))
import predict as P  # noqa: E402
import evaluate as ev  # noqa: E402

DATA = os.path.join(ROOT, "..", "data", "raw")

VARIANTS = {
    "A 全量": dict(drop_raw=False, drop_idcat=False, drop_svd=False),
    "B 去属性词指示": dict(drop_raw=True, drop_idcat=False, drop_svd=False),
    "C B+去ID类别": dict(drop_raw=True, drop_idcat=True, drop_svd=False),
    "D C+去SVD": dict(drop_raw=True, drop_idcat=True, drop_svd=True),
}


def evaluate_batch(batch, train, shop, hist, trend, cfg):
    tr = train[train["listing_batch"] < batch]
    va = train[train["listing_batch"] == batch].drop(columns=["tier"])
    Ftr, Fte, y, te = P.build_features(tr, va, shop, hist, trend)
    cols = list(Ftr.columns)
    if cfg["drop_raw"]:
        cols = [c for c in cols if not (c.startswith("tk") and c[2:].isdigit())]
    if cfg["drop_svd"]:
        cols = [c for c in cols if not c.startswith("svd")]
    if cfg["drop_idcat"]:
        cols = [c for c in cols if c not in ("shop_id", "supplier_id")]
    catf = [c for c in P.CAT_COLS if c in cols]
    prob = None
    for sd in P.SEEDS:
        p = dict(P.PARAMS); p["seed"] = sd
        clf = lgb.LGBMClassifier(n_estimators=P.N_EST, **p)
        clf.fit(Ftr[cols], y, categorical_feature=catf)
        pr = clf.predict_proba(Fte[cols])
        prob = pr if prob is None else prob + pr
    prob /= float(len(P.SEEDS))

    tm = dict(zip(train["item_id"], train["tier"]))
    truth = {i: tm[i] for i in te["item_id"]}
    group = {i: (g or "ALL") for i, g in zip(te["item_id"], te["shop_main_cate"])}
    shop_of = dict(zip(te["item_id"], te["shop_id"]))
    warm = set(tr["shop_id"].astype(str))
    is_cold = {i: shop_of[i] not in warm for i in truth}
    floor = np.array(["放行" if m == "全托管" else "驳回"
                      for m in te["fulfillment_mode"].astype(str)])
    gain = prob @ np.array([15, 7, 3, 1, 0], float)
    score = {i: float(s) for i, s in zip(te["item_id"], np.clip(gain / 15, 0, 1))}
    dec = dict(zip(te["item_id"], P.decide(prob, floor)))
    macro, _, _, _ = ev.eval_stratified(truth, score, group)
    cold = ev.eval_cold(truth, score, is_cold)
    ndcg_part = 0.8 * macro + 0.2 * cold[3]
    _, dec_score, *_ = ev.eval_decision(truth, dec, score,
                                        ev.floor_decisions(te.to_dict("records")))
    return {"n_feat": len(cols), "ndcg": ndcg_part, "cold": cold[3],
            "dec": dec_score, "total": 0.6 * ndcg_part + 0.4 * dec_score}


def main():
    rd = lambda n: P.read_csv(os.path.join(DATA, n))
    train, shop = rd("train.csv"), rd("shop.csv")
    hist, trend = rd("shop_hist_monthly.csv"), rd("category_trend.csv")
    rows = []
    for b in ["B04", "B05"]:
        for name, cfg in VARIANTS.items():
            r = evaluate_batch(b, train, shop, hist, trend, cfg)
            r.update({"batch": b, "variant": name})
            rows.append(r)
            print("%s %-16s feat=%-4d ndcg=%.4f cold=%.4f dec=%.4f total=%.4f"
                  % (b, name, r["n_feat"], r["ndcg"], r["cold"], r["dec"], r["total"]))
    df = pd.DataFrame(rows)[["batch", "variant", "n_feat", "ndcg", "cold", "dec", "total"]]
    df.to_csv(os.path.join(HERE, "variants_results.csv"), index=False)
    piv = df.pivot_table(index="variant", columns="batch", values="total")
    piv["mean"] = piv.mean(axis=1)
    print("\n" + piv.to_markdown(floatfmt=".4f"))


if __name__ == "__main__":
    main()
